# Engineering Architecture & Design Trade-Offs

This document records the concrete systems and ML engineering trade-offs made while building the **Adaptive LLM Serving, Model-Routing & Distillation Gateway**, backed by reproducible benchmarks in `benchmarks/results/`.

---

## 1. Cache-Before-Router Execution Order
- **Initial implementation:** Ran `router.route(request)` before checking the cache. Once the learned ML router used ONNX embeddings, even **exact cache hits** paid a ~16.7 ms CPU embedding penalty.
- **Optimization:** Moved `MultiTierCache.get()` ahead of `router.route()`. Exact Redis/LRU hits now return in **`0.19 ms`** (~88× faster) without invoking the embedder or classifier; only cache misses pay the routing step.

## 2. Semantic Cache Safety: Namespace Partitioning + Numeric-Token Guard
- **Failure modes of naive semantic caching:**
  1. *Cross-context collisions:* Identical user prompts with different system prompts or function/tool schemas collide if embedded blindly. We partition FAISS HNSW indexes by `sha256(model, system_prompt, tools_schema)` and bypass semantic caching for multi-turn stateful conversations.
  2. *Adversarial numeric/ID swaps:* Queries like `"order 1042"` vs `"order 1099"` or `"100 req/s"` vs `"500 req/s"` exceed `0.96` cosine similarity on dense bi-encoders. Our threshold sweep (`benchmarks/semantic_cache_benchmark.py`) proved naive cosine kept a **5.0% false-hit rate even at `0.96`**.
- **Solution:** Added a normalized numeric-token guard (`one..ten` word normalization + digit extraction), reducing false-hit rate to **0.0% (100% precision)** at threshold `0.90` (**24.3 ms p95**) and **4× fewer false hits** at `0.86`.

## 3. Shared ONNX Embedder (`bge-small-en-v1.5`) vs. Separate Transformer Router
- **Trade-off:** Fine-tuning a separate 400 MB DeBERTa-v3 router adds duplicate RAM and ~60–90 ms CPU inference latency.
- **Design choice:** Reuse the gateway's already-loaded 384-dim ONNX `BAAI/bge-small-en-v1.5` embedder concatenated with 8 scale-normalized structural features (`392 dims`) feeding a calibrated `LogisticRegression` pipeline (`artifacts/router_model.joblib`).
- **Measured impact:** Improved calibration by **16.8×** over the regex heuristic (`Brier 0.3863 → 0.0230`), raised 5-fold out-of-fold **F1 from `0.00` to `0.9667`** (`ROC-AUC 0.9972`), and preserved **98.5% of frontier quality (95.2% APGR)** at **18.0 ms p50 / 27.2 ms p95** CPU overhead.

## 4. QLoRA Specialist Distillation + vLLM Automatic Prefix Caching
- **Why QLoRA (4-bit NF4 + LoRA `r=16`):** Trains only ~1% of `Qwen2.5-3B-Instruct` parameters across all attention & MLP linear layers inside 16 GB T4 VRAM, then merges into float16 (`merge_and_unload()`) so vLLM serves with zero runtime LoRA adapter overhead.
- **Why Automatic Prefix Caching matters for tool-calling agents:** Enterprise agents repeatedly send the same ~700-token `<tools>` schema prefix on every turn. vLLM's block-level KV prefix cache eliminates redundant prefill compute, cutting concurrent p95 TTFT sharply under bursty traffic.

## 5. Quality-Driven Circuit Breaking & Calibrated LLM-as-a-Judge
- **Why HTTP 5xx breakers are insufficient for AI systems:** An LLM backend can return `HTTP 200 OK` while silently degrading in accuracy (prompt drift, quantization regression, domain shift).
- **Design choice:** Background async shadow sampling (zero user hot-path latency) grades specialist outputs against frontier references using a strict JSON rubric judge, driving a 3-state sliding-window `QualityCircuitBreaker` (`CLOSED → OPEN → HALF_OPEN`).
- **Judge calibration:** Rather than trusting LLM-as-a-Judge blindly, `benchmarks/judge_calibration_benchmark.py` measures **Cohen's $\kappa$** against human ground truth and **position-bias consistency** across swapped candidate/reference presentation orders.
