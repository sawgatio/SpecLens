import sys
import time
from sentence_transformers import CrossEncoder

MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def main() -> None:
    t0 = time.perf_counter()
    model = CrossEncoder(MODEL_NAME)
    load_s = time.perf_counter() - t0
    print(f"model={MODEL_NAME} load_s={load_s:.2f} max_length={model.max_length}")

    query = "How do I handle ERR_409_CONFLICT retries?"
    good = "When the API returns ERR_409_CONFLICT, retry with exponential backoff and a new idempotency key."
    bad = "Kubernetes pod eviction occurs when a node runs low on memory or ephemeral storage."

    # 1. Sanity check: relevant passage must outscore irrelevant passage
    s_good, s_bad = model.predict([(query, good), (query, bad)])
    print(f"sanity_scores good={s_good:.4f} bad={s_bad:.4f}")
    assert s_good > s_bad, f"Expected good ({s_good}) > bad ({s_bad})"

    # 2. Benchmark 30 realistic ~350-word candidates on CPU
    long_chunk = (good + " ") * 25
    pairs = [(query, long_chunk) for _ in range(30)]
    t1 = time.perf_counter()
    scores = model.predict(pairs)
    rerank_ms = (time.perf_counter() - t1) * 1000
    print(f"rerank_30_pairs_ms={rerank_ms:.1f} count={len(scores)}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"RERANK_CHECK_FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)