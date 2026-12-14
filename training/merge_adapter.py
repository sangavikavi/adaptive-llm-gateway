"""Merge a trained PEFT QLoRA adapter into float16 base weights for zero-overhead vLLM serving.

Usage:
    python -m training.merge_adapter \
        --base-model Qwen/Qwen2.5-3B-Instruct \
        --adapter-dir artifacts/qwen25-3b-toolcall-qlora \
        --output-dir artifacts/qwen25-3b-toolcall-merged
"""

from __future__ import annotations

import argparse
from pathlib import Path


def merge_adapter(
    base_model: str,
    adapter_dir: str,
    output_dir: str,
    push_to_hub_repo: str | None = None,
) -> Path:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )
    model = PeftModel.from_pretrained(model, adapter_dir)
    merged = model.merge_and_unload()

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(out_path), safe_serialization=True)
    tokenizer.save_pretrained(str(out_path))

    if push_to_hub_repo:
        merged.push_to_hub(push_to_hub_repo)
        tokenizer.push_to_hub(push_to_hub_repo)

    print(f"Merged float16 model saved to {out_path}")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge LoRA adapter into base weights for vLLM.")
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--adapter-dir", default="artifacts/qwen25-3b-toolcall-qlora")
    parser.add_argument("--output-dir", default="artifacts/qwen25-3b-toolcall-merged")
    parser.add_argument("--push-to-hub", default=None)
    args = parser.parse_args()

    merge_adapter(
        base_model=args.base_model,
        adapter_dir=args.adapter_dir,
        output_dir=args.output_dir,
        push_to_hub_repo=args.push_to_hub,
    )


if __name__ == "__main__":
    main()
