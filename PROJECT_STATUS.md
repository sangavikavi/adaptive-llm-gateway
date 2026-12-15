# Project Status & Roadmap — `adaptive-llm-gateway`

**Repository:** https://github.com/sangavikavi/adaptive-llm-gateway  
**Last Updated:** 2026-12-15  
**Test Suite:** 25/25 passing (`pytest`), `ruff check` clean (0 warnings/errors)

---

## Completed

### Phase 1 — Core Async Gateway & Telemetry
- [x] Isolated **Python 3.12** environment (`uv`) at `.venv` with all core, cache, and dev dependencies ([pyproject.toml](pyproject.toml)).
- [x] OpenAI-compatible async FastAPI server (`POST /v1/chat/completions` sync + SSE streaming + tool calls, `GET /health`, `GET /v1/stats`, `GET /metrics`) in [src/gateway/main.py](src/gateway/main.py).
- [x] Async **Google Gemini** provider (`google-genai`, active models `gemini-3.5-flash` frontier + `gemini-3.5-flash-lite` fast fallback) in [src/gateway/providers/gemini.py](src/gateway/providers/gemini.py).
- [x] Async OpenAI-compatible **vLLM** provider with automatic frontier fallback when unavailable in [src/gateway/providers/vllm.py](src/gateway/providers/vllm.py).
- [x] Token & $/1M cost accounting vs. always-frontier baseline in [src/gateway/pricing.py](src/gateway/pricing.py) and Prometheus histograms/counters (`TTFT`, `TPOT`, E2E latency, route split, cost saved) in [src/gateway/metrics.py](src/gateway/metrics.py).
- [x] Verified live end-to-end via [scripts/smoke_test.py](scripts/smoke_test.py) (**85.0% cost reduction** on mixed smoke traffic).

### Phase 2 — Multi-Tier Exact + FAISS HNSW Semantic Cache
- [x] Local CPU ONNX embeddings (`BAAI/bge-small-en-v1.5` via `fastembed` + `onnxruntime`) in [src/gateway/cache/embeddings.py](src/gateway/cache/embeddings.py).
- [x] Tier 1 Exact Cache (Redis + in-memory LRU fallback) + Tier 2 Namespace-partitioned **FAISS `IndexHNSWFlat`** semantic cache with multi-turn bypass, TTL expiration, and normalized numeric-token safety guard in [src/gateway/cache/semantic_cache.py](src/gateway/cache/semantic_cache.py).
- [x] Cache-before-router fast path optimization (`16.7 ms → 0.19 ms` exact hits; `14.36 ms` live semantic hit at `0.9579` cosine similarity vs. `1,054 ms` live LLM TTFT).
- [x] Reproducible threshold sweep benchmark ([benchmarks/semantic_cache_benchmark.py](benchmarks/semantic_cache_benchmark.py) → [benchmarks/results/semantic_cache_sweep.json](benchmarks/results/semantic_cache_sweep.json)):
  - Eliminated adversarial numeric-swap false hits (`5.0% → 0.0%` at `τ = 0.90`, **100% precision**, **24.3 ms p95**).
  - Reduced false hits **4×** at `τ = 0.86` (`20.0% → 5.0%`, **94.1% precision**, **14.5 ms p95**).

### Phase 3 — QLoRA Distillation & vLLM Serving Codebase (Ready for Cloud GPU Run)
- [x] Stratified dataset builder for ungated `NousResearch/hermes-function-calling-v1` (`1,500 train / 150 val / 200 test`, stratified `single_tool` vs `multi_tool`) in [training/dataset.py](training/dataset.py).
- [x] BFCL-style AST / JSON tool-calling evaluation harness (JSON validity, function match, arg keys, full AST exact match) in [training/evaluate.py](training/evaluate.py).
- [x] 4-bit NF4 QLoRA trainer (`PyTorch + PEFT + TRL + BitsAndBytes`, T4 SM 7.5 `fp16` + `fp32` LoRA safe, Transformers v5 compatible) in [training/train_qlora.py](training/train_qlora.py) and float16 merger in [training/merge_adapter.py](training/merge_adapter.py).
- [x] Async streaming **vLLM** concurrency & Automatic Prefix-Caching benchmark in [benchmarks/vllm_serving_benchmark.py](benchmarks/vllm_serving_benchmark.py).
- [x] Turnkey Cloud GPU notebook tuned for ~15-min T4 execution (`epochs=1, max_seq_length=1024`) in [notebooks/phase3_qlora_vllm_colab.ipynb](notebooks/phase3_qlora_vllm_colab.ipynb).
- [x] Unit tests for dataset parsing & AST evaluator in [tests/test_training_eval.py](tests/test_training_eval.py).

### Phase 4 — Learned ML Complexity Router & Pareto Frontier
- [x] Hybrid 392-dim `LearnedComplexityRouter` (shared ONNX `bge-small-en-v1.5` embeddings + 8 structural features → calibrated `LogisticRegression`) in [src/gateway/routing/learned_router.py](src/gateway/routing/learned_router.py).
- [x] RouteLLM-compatible training script ([training/train_router.py](training/train_router.py)) + trained artifact `artifacts/router_model.joblib`.
- [x] Leakage-free 5-fold out-of-fold Pareto benchmark ([benchmarks/router_pareto_benchmark.py](benchmarks/router_pareto_benchmark.py) → [benchmarks/results/router_pareto_frontier.json](benchmarks/results/router_pareto_frontier.json)):
  - **16.8× better calibration** over heuristic baseline (`Brier 0.3863 → 0.0230`, `ROC-AUC 0.9972`, `F1 0.9667`).
  - Retains **98.50% of frontier quality (95.2% APGR)** while cutting cost **47.0%** on a 50/50 mix (**70%+** on 80/20 production skew) at **27.2 ms p95**.

### Phase 5 — Shadow Evaluator, Judge Calibration & Quality Circuit Breaker
- [x] 3-state sliding-window `QualityCircuitBreaker` (`CLOSED → OPEN → HALF_OPEN`) with Prometheus gauges in [src/gateway/evaluation/circuit_breaker.py](src/gateway/evaluation/circuit_breaker.py).
- [x] Non-blocking async `ShadowEvaluator` + structured rubric LLM-as-a-Judge + `GET /v1/shadow/summary` & `POST /v1/circuit-breaker/reset` endpoints in [src/gateway/evaluation/shadow_eval.py](src/gateway/evaluation/shadow_eval.py).
- [x] Live 24-case Judge Calibration Benchmark ([benchmarks/judge_calibration_benchmark.py](benchmarks/judge_calibration_benchmark.py) → [benchmarks/results/judge_calibration.json](benchmarks/results/judge_calibration.json)):
  - **`Cohen's κ = 1.0000`** vs. human ground truth (24/24 exact agreement) and **`100.0%` position-swap consistency** (0 flips across 12 swapped checks) on `gemini-3.5-flash-lite`.

### Phase 6 — Ops, Load Testing, Documentation & Resume Integration
- [x] Locust mixed-workload concurrency load test in [benchmarks/locustfile.py](benchmarks/locustfile.py).
- [x] Production `Dockerfile`, `docker-compose.yml` (`Gateway + Redis + Prometheus + Grafana`), Prometheus scrape config, Grafana dashboard ([infra/grafana/gateway_dashboard.json](infra/grafana/gateway_dashboard.json)), and GitHub Actions CI ([.github/workflows/ci.yml](.github/workflows/ci.yml)).
- [x] Architecture & engineering trade-offs doc in [docs/ARCHITECTURE_TRADEOFFS.md](docs/ARCHITECTURE_TRADEOFFS.md).
- [x] Published to GitHub (`sangavikavi/adaptive-llm-gateway`) with structured Conventional Commits.
- [x] Updated LaTeX resume (`latest.tex`) with verified Phases 1, 2, 4, and 5 metrics and GitHub link.

---

## Pending

### 1. Execute Phase 3 GPU Run (Kaggle `GPU T4 x2` or Colab T4 after cooldown)
- [ ] Push latest local commits (`Sync Changes` in Antigravity IDE so `aabc65d` + this file are on `origin/main`).
- [ ] Run [notebooks/phase3_qlora_vllm_colab.ipynb](notebooks/phase3_qlora_vllm_colab.ipynb) on **Kaggle (`GPU T4 x2`, Internet ON)** or **Colab T4** (~15–25 min total).
- [ ] Download `phase3_benchmark_artifacts.zip` and extract these JSONs into `benchmarks/results/`:
  - `eval_base_qwen25_3b.json` (Base `Qwen2.5-3B` AST Exact Match %)
  - `eval_qlora_qwen25_3b.json` (QLoRA Fine-Tuned `Qwen2.5-3B` AST Exact Match %)
  - `vllm_benchmark.json` (vLLM `prefix_cache_off` vs `prefix_cache_on` TTFT, TPOT, QPS, tok/s)
  - `training_summary.json` (Peak VRAM MB, wall time, train/eval loss)

### 2. Plug Real Phase 3 GPU Numbers into Docs & Resume
- [ ] Populate the **End-to-End Gateway Benchmark Summary** table in [README.md](README.md) with real Base vs. QLoRA AST accuracy & vLLM prefix-caching TTFT/throughput gains.
- [ ] Optional: Retrain `LearnedComplexityRouter` on real Phase 3 RouteLLM preference outcomes (`python -m training.train_router --test-path ... --specialist-eval ... --frontier-eval ...`).
- [ ] Optional: Push the fine-tuned LoRA adapter to Hugging Face Hub (`sangavikavi/qwen25-3b-toolcall-qlora`) and link it in `README.md`.
- [ ] Add the exact QLoRA AST accuracy jump + vLLM prefix-cache TTFT speedup to Bullet 3 of `latest.tex` and compile the final 1-page PDF in Overleaf.

### 3. Optional Production Polish (Bonus FAANG Credibility)
- [ ] Install Docker Desktop, run `docker compose up --build`, execute a 30s headless Locust load test (`locust -f benchmarks/locustfile.py --headless -u 20 -r 5 -t 30s --host http://localhost:8000`), and add a Grafana screenshot + Locust p95/QPS table to `README.md`.
- [ ] Verify GitHub Actions CI badge is green on `main`.
