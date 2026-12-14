# Adaptive LLM Serving, Model-Routing & Distillation Gateway

A production-grade, OpenAI-compatible **LLM Serving & Cost-Aware Routing Gateway** engineered for low-latency inference, adaptive model cascading (QLoRA-distilled specialist model on **vLLM** + **Google Gemini** frontier fallback), multi-tier semantic caching, and automated drift protection.

---

## Architecture

```text
Client (OpenAI /v1/chat/completions — sync & SSE streaming + tool-calling)
   │
   ▼
FastAPI Async Gateway (Token & Cost Accounting + Prometheus Telemetry)
   │
   ├──► [1] Multi-Tier Cache (Exact Redis + Semantic FAISS HNSW) ──► Hit (<30ms)
   │
   ├──► [2] Complexity Router (CPU, <15ms)
   │          ├── Easy / Medium (score < τ) ──► Specialist Tier (vLLM QLoRA / Gemini Flash)
   │          └── Complex / Circuit Open ────► Frontier Tier (Gemini Pro)
   │
   └──► [3] Async Shadow Evaluator & Drift Monitor ──► Circuit Breaker + Prometheus/Grafana
```

---

## Key Engineering Features (6-Phase Roadmap)

- [x] **Phase 1 — Core Async Gateway & Telemetry:** OpenAI-compatible `/v1/chat/completions` (sync + SSE streaming + tool calls), Google Gemini provider (`google-genai`), OpenAI-compatible vLLM provider, exact $/1M token cost accounting, and Prometheus metrics (**TTFT**, **TPOT**, **p95 E2E latency**, route distribution, estimated cost savings).
- [x] **Phase 2 — Multi-Tier Exact + Semantic Cache:** Redis/LRU exact cache + namespace-partitioned **FAISS HNSW** (`IndexHNSWFlat`) semantic cache with local ONNX embeddings (`BAAI/bge-small-en-v1.5`), numeric-token safety guard, and threshold vs. false-hit benchmark.
- [x] **Phase 3 — QLoRA Specialist Distillation & vLLM Serving (`training/` + `notebooks/`):** Stratified `NousResearch/hermes-function-calling-v1` dataset builder, 4-bit NF4 QLoRA trainer (`PyTorch + PEFT + TRL`), BFCL-style AST/JSON tool-call evaluator, float16 adapter merger, vLLM prefix-caching benchmark, and turnkey Colab/Kaggle GPU notebook.
- [x] **Phase 4 — Learned ML Complexity Router & Pareto Frontier:** Hybrid 392-dim (`BAAI/bge-small-en-v1.5` ONNX embeddings + 8 structural features) calibrated classifier (`LearnedComplexityRouter`), RouteLLM outcome training support, and leakage-free 5-fold out-of-fold Cost vs. Accuracy Pareto benchmark.
- [x] **Phase 5 — Shadow Evaluation & Quality Circuit Breaker:** Non-blocking async shadow sampling, reference-guided rubric LLM-as-a-Judge calibrated against human ground truth (`Cohen's κ = 1.00`, 100% swap consistency), and 3-state rolling-window `QualityCircuitBreaker` (`CLOSED → OPEN → HALF_OPEN`).
- [x] **Phase 6 — Concurrency Load Testing, Observability & Docs:** Locust mixed-workload load driver (`benchmarks/locustfile.py`), Grafana dashboard (`infra/grafana/gateway_dashboard.json`), Docker Compose stack (`Redis + Prometheus + Grafana`), GitHub Actions CI, and [Architecture & Engineering Trade-Offs](docs/ARCHITECTURE_TRADEOFFS.md).

---

## Quick Start

### 1. Activate Virtual Environment
```powershell
cd D:\Projects\adaptive-llm-gateway
.\.venv\Scripts\Activate.ps1
```

### 2. Configure Environment
```powershell
Copy-Item .env.example .env
# Edit .env and add your GEMINI_API_KEY from https://aistudio.google.com/apikey
```

### 3. Run the Gateway
```powershell
uvicorn gateway.main:app --reload --port 8000
```

### 4. Test Endpoints
- Health: `GET http://localhost:8000/health`
- Prometheus Metrics: `GET http://localhost:8000/metrics`
- Gateway Stats: `GET http://localhost:8000/v1/stats`
- Chat Completions (OpenAI-compatible): `POST http://localhost:8000/v1/chat/completions`

### 5. Run Tests
```powershell
pytest -v
```

---

## Phase 2 Benchmark: Semantic Cache Threshold Sweep (`FAISS HNSW` + `bge-small-en-v1.5` ONNX)

Evaluated on 20 cached seeds + 20 true paraphrases + 20 adversarial near-misses (entity/numeric/concept swaps) via `benchmarks/semantic_cache_benchmark.py`:

| Config | Threshold | True Hit Rate | False-Hit Rate | Precision | F1 | p50 Lookup | p95 Lookup |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Naive Cosine (no guard) | `0.86` | 85.0% | 20.0% | 81.0% | 82.9% | 10.2 ms | 13.9 ms |
| Naive Cosine (no guard) | `0.90` | 60.0% | 5.0% | 92.3% | 72.7% | 11.8 ms | 15.6 ms |
| **With Numeric Guard** | `0.86` | 80.0% | **5.0%** (4× lower) | **94.1%** | **86.5%** | 10.5 ms | 14.5 ms |
| **With Numeric Guard (Default)** | **`0.90`** | **55.0%** | **0.0%** | **100.0%** | 71.0% | **16.9 ms** | **24.3 ms** |

*Key finding:* Without the numeric-token guard, adversarial numeric swaps (`order #1042` vs `order #1099`, `100 req/s` vs `500 req/s`) still triggered a **5.0% false-hit rate even at threshold `0.96`**. Adding the guard eliminated false hits to **0.0% at `0.90`** while serving semantic hits in **<25 ms p95** (vs ~1,200 ms live LLM TTFT).

---

## Phase 4 Benchmark: Heuristic vs. Learned ML Router (5-Fold Out-of-Fold Pareto Frontier)

Evaluated via `benchmarks/router_pareto_benchmark.py` (5-fold cross-validated probabilities, N=120 balanced 50/50 simple-vs-complex queries, vLLM `Qwen2.5-3B` vs `gemini-3.5-flash` pricing):

| Router | ROC-AUC | Brier Score | F1 (@0.50) | Frontier Quality Retained (@0.50) | APGR (@0.50) | Cost Saved (@0.50) | p95 Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Heuristic Baseline (`regex`) | 0.9825 | 0.3863 | 0.0000 | 68.69% | 0.0% | 93.9% *(under-routes)* | 0.09 ms |
| **Learned ML Router (`BGE+Struct`)** | **0.9972** | **0.0230** | **0.9667** | **98.50%** | **95.2%** | **47.0%** *(50/50 mix)* | **27.2 ms** |

*Key finding:* The regex heuristic was severely miscalibrated (`Brier = 0.386`), failing to escalate short, conceptually dense system-design prompts (`0% APGR` at `τ = 0.50`). Our learned hybrid router improved probability calibration by **16.8×** (`Brier = 0.023`), retaining **98.5% of frontier quality (95.2% APGR)** while offloading half of a 50/50 workload (70%+ under realistic 80/20 production skew).

---

## Phase 5 Benchmark: Live LLM-as-a-Judge Calibration (`Cohen's κ` & Position Bias)

Evaluated via `benchmarks/judge_calibration_benchmark.py` on 24 human-labeled cases (12 PASS including concise paraphrases & reordered parallel tool calls; 12 FAIL including numerical hallucinations, wrong tool arguments, SQL injection bugs, inverted systems claims, and false refusals) with 12 swapped-order consistency checks:

| Judge Model | Golden Cases | Cohen's $\kappa$ (Normal) | Cohen's $\kappa$ (Swapped) | Position Consistency | Precision / Recall / F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`gemini-3.5-flash-lite`** | 24 (12 swapped) | **1.0000** | **1.0000** | **100.0%** (0 flips) | **100% / 100% / 100%** |

---

## End-to-End Gateway Benchmark Summary *(Populated with Phase 3 Cloud GPU Run)*

| Configuration | Accuracy / Win-Rate | Avg Cost / 1M Tokens | p95 TTFT (ms) | p95 TPOT (ms) |
| :--- | :---: | :---: | :---: | :---: |
| Always Frontier (`gemini-3.5-flash`) | *TBD* | *TBD* | *TBD* | *TBD* |
| Always Small Base (`Qwen2.5-3B`) | *TBD* | *TBD* | *TBD* | *TBD* |
| Distilled QLoRA (`vLLM`) + Learned Router | *TBD* | *TBD* | *TBD* | *TBD* |
| Distilled + Router + Semantic Cache | *TBD* | *TBD* | *TBD* | *TBD* |
