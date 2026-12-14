"""QLoRA (4-bit NF4 + LoRA) fine-tuning script for Qwen2.5-3B-Instruct tool-calling.

Designed to fit comfortably inside a free 16 GB T4 GPU (Google Colab / Kaggle) using:
  - 4-bit NormalFloat (NF4) double quantization via BitsAndBytes
  - LoRA adapters (r=16, alpha=32) across all attention + MLP linear projections
  - Gradient checkpointing + paged_adamw_8bit optimizer + cosine LR schedule

Usage (on Colab/Kaggle GPU):
    python -m training.train_qlora \
        --base-model Qwen/Qwen2.5-3B-Instruct \
        --train-path data/processed/train.jsonl \
        --val-path data/processed/val.jsonl \
        --output-dir artifacts/qwen25-3b-toolcall-qlora
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import time
from pathlib import Path
from typing import Any


def _load_jsonl_messages(path: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            rows.append({"messages": item["messages"]})
    return rows


def train_qlora(
    base_model: str = "Qwen/Qwen2.5-3B-Instruct",
    train_path: str = "data/processed/train.jsonl",
    val_path: str = "data/processed/val.jsonl",
    output_dir: str = "artifacts/qwen25-3b-toolcall-qlora",
    epochs: int = 2,
    batch_size: int = 2,
    grad_accum: int = 8,
    learning_rate: float = 2e-4,
    max_seq_length: int = 1536,
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    push_to_hub_repo: str | None = None,
) -> dict[str, Any]:
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU is required for QLoRA fine-tuning. Run this script on Google Colab (T4) "
            "or Kaggle (T4x2) using notebooks/phase3_qlora_vllm_colab.ipynb."
        )

    major_cc, _ = torch.cuda.get_device_capability(0)
    use_bf16 = major_cc >= 8  # Native bf16 GEMM requires Ampere SM 8.0+ (false on T4 SM 7.5)
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16

    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )

    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        quantization_config=bnb_config,
        dtype=compute_dtype,
        device_map="auto",
        trust_remote_code=True,
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    lora_config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )
    model = get_peft_model(model, lora_config)
    # Keep trainable LoRA weights in fp32 for GradScaler; eliminate any stray bf16 on T4 (SM < 8.0)
    for param in model.parameters():
        if param.requires_grad:
            param.data = param.data.to(torch.float32)
        elif not use_bf16 and param.dtype == torch.bfloat16:
            param.data = param.data.to(torch.float16)

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_pct = round(trainable_params / max(1, total_params) * 100.0, 3)
    print(
        f"Trainable params: {trainable_params:,} / {total_params:,} ({trainable_pct}%) "
        f"| compute_dtype={compute_dtype}",
        flush=True,
    )

    def _format_records(path: str) -> Dataset:
        rows = _load_jsonl_messages(path)
        formatted = [
            {
                "text": tokenizer.apply_chat_template(
                    r["messages"], tokenize=False, add_generation_prompt=False
                )
            }
            for r in rows
        ]
        return Dataset.from_list(formatted)

    train_ds = _format_records(train_path)
    val_ds = _format_records(val_path)

    # Build version-compatible SFTConfig kwargs across Transformers v4/v5 and TRL 0.11..1.x
    sft_fields = {f.name for f in dataclasses.fields(SFTConfig)}
    raw_kwargs: dict[str, Any] = {
        "output_dir": output_dir,
        "num_train_epochs": epochs,
        "per_device_train_batch_size": batch_size,
        "per_device_eval_batch_size": batch_size,
        "gradient_accumulation_steps": grad_accum,
        "learning_rate": learning_rate,
        "lr_scheduler_type": "cosine",
        "warmup_steps": 10,
        "optim": "paged_adamw_8bit",
        "fp16": not use_bf16,
        "bf16": use_bf16,
        "logging_steps": 10,
        "save_strategy": "epoch",
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "report_to": "none",
        "seed": 42,
    }
    if "eval_strategy" in sft_fields:
        raw_kwargs["eval_strategy"] = "epoch"
    elif "evaluation_strategy" in sft_fields:
        raw_kwargs["evaluation_strategy"] = "epoch"

    if "max_length" in sft_fields:
        raw_kwargs["max_length"] = max_seq_length
    elif "max_seq_length" in sft_fields:
        raw_kwargs["max_seq_length"] = max_seq_length

    if "packing" in sft_fields:
        raw_kwargs["packing"] = False
    if "dataset_text_field" in sft_fields:
        raw_kwargs["dataset_text_field"] = "text"

    sft_kwargs = {k: v for k, v in raw_kwargs.items() if k in sft_fields}
    sft_config = SFTConfig(**sft_kwargs)

    trainer_kwargs: dict[str, Any] = {
        "model": model,
        "args": sft_config,
        "train_dataset": train_ds,
        "eval_dataset": val_ds,
    }
    # TRL >=0.12 uses processing_class; older TRL uses tokenizer
    import inspect

    trainer_sig = inspect.signature(SFTTrainer.__init__)
    if "processing_class" in trainer_sig.parameters:
        trainer_kwargs["processing_class"] = tokenizer
    else:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = SFTTrainer(**trainer_kwargs)

    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    train_output = trainer.train()
    elapsed_sec = round(time.perf_counter() - start, 2)
    eval_metrics = trainer.evaluate()
    peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024**2), 1)

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(str(out_path))
    tokenizer.save_pretrained(str(out_path))

    if push_to_hub_repo:
        model.push_to_hub(push_to_hub_repo)
        tokenizer.push_to_hub(push_to_hub_repo)

    summary = {
        "base_model": base_model,
        "gpu_name": torch.cuda.get_device_name(0),
        "trainable_params": trainable_params,
        "total_params": total_params,
        "trainable_pct": trainable_pct,
        "lora_r": lora_r,
        "lora_alpha": lora_alpha,
        "epochs": epochs,
        "effective_batch_size": batch_size * grad_accum,
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "train_loss": round(float(train_output.training_loss), 4),
        "eval_loss": round(float(eval_metrics.get("eval_loss", 0.0)), 4),
        "peak_vram_mb": peak_vram_mb,
        "training_wall_time_sec": elapsed_sec,
        "adapter_dir": str(out_path),
    }
    (out_path / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune Qwen2.5-3B-Instruct with QLoRA.")
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--train-path", default="data/processed/train.jsonl")
    parser.add_argument("--val-path", default="data/processed/val.jsonl")
    parser.add_argument("--output-dir", default="artifacts/qwen25-3b-toolcall-qlora")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--max-seq-length", type=int, default=1536)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--push-to-hub", default=None)
    args = parser.parse_args()

    train_qlora(
        base_model=args.base_model,
        train_path=args.train_path,
        val_path=args.val_path,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        learning_rate=args.lr,
        max_seq_length=args.max_seq_length,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        push_to_hub_repo=args.push_to_hub,
    )


if __name__ == "__main__":
    main()
