from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd

from speclens.embed import Embedder
from speclens.search import SearchResult, dense, get_reranker, hybrid, rerank


def is_hit(result: SearchResult, relevant: list[dict[str, str]]) -> bool:
    for rel in relevant:
        if result.doc_path == rel["doc_path"] and result.heading_path == rel["heading_path"]:
            return True
    return False


def evaluate_mode(
    queries: list[dict],
    mode: str,
    tenant_id: str,
    embedder: Embedder,
    reranker,
    top_k: int = 5,
) -> dict:
    recalls: list[float] = []
    mrrs: list[float] = []
    latencies_ms: list[float] = []

    answerable = [q for q in queries if q.get("relevant")]
    for item in answerable:
        query = item["query"]
        relevant = item["relevant"]

        t0 = time.perf_counter()
        if mode == "dense":
            results = dense(query, tenant_id=tenant_id, top_k=top_k, embedder=embedder)
        elif mode == "hybrid":
            results = hybrid(query, tenant_id=tenant_id, top_k=top_k, embedder=embedder)
        elif mode == "hybrid_rerank":
            cands = hybrid(query, tenant_id=tenant_id, top_k=30, embedder=embedder)
            results = rerank(query, cands, top_k=top_k, model=reranker)
        else:
            raise ValueError(f"Unknown mode: {mode}")
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        hits = [idx + 1 for idx, r in enumerate(results) if is_hit(r, relevant)]
        recalls.append(1.0 if hits else 0.0)
        mrrs.append(1.0 / hits[0] if hits else 0.0)

    return {
        "mode": mode,
        "n_queries": len(answerable),
        "recall@5": round(sum(recalls) / len(recalls), 4) if recalls else 0.0,
        "mrr": round(sum(mrrs) / len(mrrs), 4) if mrrs else 0.0,
        "p50_latency_ms": round(float(pd.Series(latencies_ms).median()), 1) if latencies_ms else 0.0,
    }


def main() -> None:
    queries_path = Path("eval/queries.jsonl")
    queries = [json.loads(line) for line in queries_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    embedder = Embedder()
    reranker = get_reranker()

    rows = [
        evaluate_mode(queries, mode, tenant_id="k8s", embedder=embedder, reranker=reranker, top_k=5)
        for mode in ("dense", "hybrid", "hybrid_rerank")
    ]
    df = pd.DataFrame(rows)
    out_dir = Path("eval/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "baseline.csv"
    df.to_csv(out_path, index=False)

    print(df.to_string(index=False))
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()