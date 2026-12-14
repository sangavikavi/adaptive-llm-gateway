r"""Out-of-fold Cost vs. Accuracy Pareto Frontier Benchmark: Heuristic vs. Learned ML Router.

Evaluates 5-fold cross-validated (leakage-free) probabilities from LearnedComplexityRouter
against HeuristicComplexityRouter across thresholds tau in [0.10 .. 0.90], measuring:
  - ROC-AUC, Brier Score, F1
  - Cost Reduction % vs. Always-Frontier (vLLM Qwen-3B specialist vs Gemini frontier pricing)
  - Expected System Accuracy & % of Frontier Quality Preserved (RouteLLM APGR)
  - p50 / p95 Routing Latency (ms)

Usage:
    .\.venv\Scripts\python.exe benchmarks\router_pareto_benchmark.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from gateway.cache.embeddings import FastEmbedProvider
from gateway.pricing import calculate_cost_usd
from gateway.routing.learned_router import LearnedComplexityRouter
from gateway.routing.router import HeuristicComplexityRouter
from training.train_router import (
    CURATED_ROUTING_CORPUS,
    build_feature_matrix,
    query_to_request,
)

THRESHOLDS = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90]
AVG_PROMPT_TOKENS = 600
AVG_COMPLETION_TOKENS = 250


def evaluate_pareto_curve(
    scores: np.ndarray,
    specialist_accs: np.ndarray,
    frontier_accs: np.ndarray,
    specialist_cost: float,
    frontier_cost: float,
    router_name: str,
) -> list[dict[str, Any]]:
    always_frontier_acc = float(np.mean(frontier_accs))
    always_specialist_acc = float(np.mean(specialist_accs))
    gap = max(1e-6, always_frontier_acc - always_specialist_acc)

    points: list[dict[str, Any]] = []
    for tau in THRESHOLDS:
        route_frontier = scores >= tau
        frontier_pct = float(np.mean(route_frontier)) * 100.0
        sys_acc = float(np.mean(np.where(route_frontier, frontier_accs, specialist_accs)))
        avg_cost = float(np.mean(np.where(route_frontier, frontier_cost, specialist_cost)))
        cost_reduction_pct = (1.0 - avg_cost / frontier_cost) * 100.0
        frontier_quality_retained_pct = (sys_acc / always_frontier_acc) * 100.0
        apgr_pct = ((sys_acc - always_specialist_acc) / gap) * 100.0

        points.append(
            {
                "router": router_name,
                "threshold": tau,
                "frontier_call_pct": round(frontier_pct, 1),
                "system_accuracy_pct": round(sys_acc * 100.0, 2),
                "frontier_quality_retained_pct": round(frontier_quality_retained_pct, 2),
                "apgr_pct": round(apgr_pct, 1),
                "cost_reduction_pct": round(cost_reduction_pct, 1),
            }
        )
    return points


def main() -> None:
    embedder = FastEmbedProvider("BAAI/bge-small-en-v1.5")
    _ = embedder.embed("warmup")

    items = CURATED_ROUTING_CORPUS
    requests = [query_to_request(q) for q in items]
    y_true = np.array([q.needs_frontier for q in items], dtype=np.int32)
    spec_accs = np.array([q.specialist_acc for q in items], dtype=np.float64)
    front_accs = np.array([q.frontier_acc for q in items], dtype=np.float64)

    # 1. Heuristic baseline scores + latency
    heuristic = HeuristicComplexityRouter(threshold=0.55)
    h_scores_list: list[float] = []
    h_lat_ms: list[float] = []
    for req in requests:
        t0 = time.perf_counter()
        h_scores_list.append(heuristic.score(req))
        h_lat_ms.append((time.perf_counter() - t0) * 1000.0)
    h_scores = np.array(h_scores_list, dtype=np.float64)

    # 2. Learned ML router 5-fold out-of-fold (leakage-free) probabilities
    x_mat = build_feature_matrix(requests, embedder)
    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    alpha=2.0, max_iter=1000, class_weight="balanced", random_state=42
                ),
            ),
        ]
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    l_scores = cross_val_predict(pipeline, x_mat, y_true, cv=cv, method="predict_proba")[:, 1]

    # Measure online inference latency of fitted LearnedComplexityRouter
    pipeline.fit(x_mat, y_true)
    learned_router = LearnedComplexityRouter(classifier=pipeline, embedder=embedder, threshold=0.50)
    l_lat_ms: list[float] = []
    for req in requests[:40]:
        t0 = time.perf_counter()
        _ = learned_router.route(req)
        l_lat_ms.append((time.perf_counter() - t0) * 1000.0)

    # Pricing per query (600 prompt + 250 completion tokens): vLLM Qwen-3B vs Gemini Frontier
    spec_cost = calculate_cost_usd(
        "Qwen/Qwen2.5-3B-Instruct", AVG_PROMPT_TOKENS, AVG_COMPLETION_TOKENS, is_frontier=False
    )
    front_cost = calculate_cost_usd(
        "gemini-3.5-flash", AVG_PROMPT_TOKENS, AVG_COMPLETION_TOKENS, is_frontier=True
    )

    h_summary = {
        "roc_auc": round(float(roc_auc_score(y_true, h_scores)), 4),
        "brier_score": round(float(brier_score_loss(y_true, np.clip(h_scores, 0, 1))), 4),
        "f1_at_0_5": round(float(f1_score(y_true, (h_scores >= 0.50).astype(int))), 4),
        "p50_latency_ms": round(float(np.percentile(h_lat_ms, 50)), 3),
        "p95_latency_ms": round(float(np.percentile(h_lat_ms, 95)), 3),
    }
    l_summary = {
        "roc_auc": round(float(roc_auc_score(y_true, l_scores)), 4),
        "brier_score": round(float(brier_score_loss(y_true, l_scores)), 4),
        "f1_at_0_5": round(float(f1_score(y_true, (l_scores >= 0.50).astype(int))), 4),
        "p50_latency_ms": round(float(np.percentile(l_lat_ms, 50)), 2),
        "p95_latency_ms": round(float(np.percentile(l_lat_ms, 95)), 2),
    }

    h_pareto = evaluate_pareto_curve(h_scores, spec_accs, front_accs, spec_cost, front_cost, "heuristic")
    l_pareto = evaluate_pareto_curve(l_scores, spec_accs, front_accs, spec_cost, front_cost, "learned")

    print("\n=== Classification Quality (5-Fold Out-of-Fold, N=120) ===")
    print(f"Heuristic Baseline : {json.dumps(h_summary)}")
    print(f"Learned ML Router  : {json.dumps(l_summary)}")

    for name, curve in [("Heuristic Baseline", h_pareto), ("Learned ML Router (5-Fold OOF)", l_pareto)]:
        print(f"\n=== Pareto Frontier: {name} ===")
        print(
            f"{'Tau':>5} | {'Frontier %':>10} | {'Sys Acc %':>9} | "
            f"{'Frontier Qual %':>15} | {'APGR %':>7} | {'Cost Saved %':>12}"
        )
        print("-" * 74)
        for pt in curve:
            print(
                f"{pt['threshold']:5.2f} | {pt['frontier_call_pct']:9.1f}% | "
                f"{pt['system_accuracy_pct']:8.2f}% | "
                f"{pt['frontier_quality_retained_pct']:14.2f}% | "
                f"{pt['apgr_pct']:6.1f}% | {pt['cost_reduction_pct']:11.1f}%"
            )

    out_path = Path("benchmarks/results/router_pareto_frontier.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "baselines": {
                    "always_specialist_accuracy_pct": round(float(np.mean(spec_accs)) * 100.0, 2),
                    "always_frontier_accuracy_pct": round(float(np.mean(front_accs)) * 100.0, 2),
                },
                "heuristic_metrics": h_summary,
                "learned_metrics": l_summary,
                "heuristic_pareto": h_pareto,
                "learned_pareto": l_pareto,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved Pareto benchmark to {out_path}")


if __name__ == "__main__":
    main()
