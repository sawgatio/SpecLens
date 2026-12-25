from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from sentence_transformers import CrossEncoder

from speclens.db import get_conn
from speclens.embed import Embedder

RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
_reranker_cache: CrossEncoder | None = None


@dataclass(frozen=True)
class SearchResult:
    chunk_id: str
    doc_path: str
    heading_path: str
    chunk_index: int
    content: str
    score: float
    vector_rank: int | None = None
    keyword_rank: int | None = None


def get_reranker() -> CrossEncoder:
    """Load the CrossEncoder once per process."""
    global _reranker_cache
    if _reranker_cache is None:
        _reranker_cache = CrossEncoder(RERANK_MODEL)
    return _reranker_cache


def dense(
    query: str,
    tenant_id: str = "k8s",
    top_k: int = 5,
    embedder: Embedder | None = None,
) -> list[SearchResult]:
    emb = embedder or Embedder()
    qvec = emb.embed_query(query)

    with get_conn() as conn:
        with conn.transaction():
            conn.execute("SET LOCAL hnsw.iterative_scan = 'relaxed_order';")
            rows = conn.execute(
                """
                SELECT
                    c.id::text,
                    d.path,
                    c.heading_path,
                    c.chunk_index,
                    c.content,
                    1.0 - (c.embedding <=> %(qvec)s) AS score
                FROM chunks c
                JOIN documents d ON d.id = c.doc_id
                WHERE c.tenant_id = %(tenant)s
                ORDER BY c.embedding <=> %(qvec)s
                LIMIT %(top_k)s;
                """,
                {"tenant": tenant_id, "qvec": qvec, "top_k": top_k},
            ).fetchall()

    return [
        SearchResult(
            chunk_id=r[0],
            doc_path=r[1],
            heading_path=r[2],
            chunk_index=r[3],
            content=r[4],
            score=float(r[5]),
            vector_rank=idx + 1,
        )
        for idx, r in enumerate(rows)
    ]


def hybrid(
    query: str,
    tenant_id: str = "k8s",
    top_k: int = 30,
    rrf_k: int = 60,
    candidate_limit: int = 30,
    embedder: Embedder | None = None,
) -> list[SearchResult]:
    emb = embedder or Embedder()
    qvec = emb.embed_query(query)

    with get_conn() as conn:
        with conn.transaction():
            conn.execute("SET LOCAL hnsw.iterative_scan = 'relaxed_order';")
            rows = conn.execute(
                """
                WITH vector_search AS (
                    SELECT
                        id,
                        ROW_NUMBER() OVER (ORDER BY embedding <=> %(qvec)s) AS rnk
                    FROM chunks
                    WHERE tenant_id = %(tenant)s
                    ORDER BY embedding <=> %(qvec)s
                    LIMIT %(cand_limit)s
                ),
                keyword_search AS (
                    SELECT
                        id,
                        ROW_NUMBER() OVER (
                            ORDER BY ts_rank_cd(tsv, websearch_to_tsquery('english', %(query)s)) DESC
                        ) AS rnk
                    FROM chunks
                    WHERE tenant_id = %(tenant)s
                      AND tsv @@ websearch_to_tsquery('english', %(query)s)
                    ORDER BY ts_rank_cd(tsv, websearch_to_tsquery('english', %(query)s)) DESC
                    LIMIT %(cand_limit)s
                ),
                fused AS (
                    SELECT
                        COALESCE(v.id, k.id) AS chunk_id,
                        v.rnk AS vector_rank,
                        k.rnk AS keyword_rank,
                        (
                            COALESCE(1.0 / (%(rrf_k)s + v.rnk), 0.0) +
                            COALESCE(1.0 / (%(rrf_k)s + k.rnk), 0.0)
                        ) AS rrf_score
                    FROM vector_search v
                    FULL OUTER JOIN keyword_search k ON v.id = k.id
                )
                SELECT
                    c.id::text,
                    d.path,
                    c.heading_path,
                    c.chunk_index,
                    c.content,
                    f.rrf_score,
                    f.vector_rank,
                    f.keyword_rank
                FROM fused f
                JOIN chunks c ON c.id = f.chunk_id
                JOIN documents d ON d.id = c.doc_id
                ORDER BY f.rrf_score DESC
                LIMIT %(top_k)s;
                """,
                {
                    "tenant": tenant_id,
                    "qvec": qvec,
                    "query": query,
                    "rrf_k": rrf_k,
                    "cand_limit": candidate_limit,
                    "top_k": top_k,
                },
            ).fetchall()

    return [
        SearchResult(
            chunk_id=r[0],
            doc_path=r[1],
            heading_path=r[2],
            chunk_index=r[3],
            content=r[4],
            score=float(r[5]),
            vector_rank=r[6],
            keyword_rank=r[7],
        )
        for r in rows
    ]


def rerank(
    query: str,
    candidates: Sequence[SearchResult],
    top_k: int = 5,
    model: CrossEncoder | None = None,
) -> list[SearchResult]:
    if not candidates:
        return []
    reranker = model or get_reranker()
    pairs = [(query, c.content) for c in candidates]
    scores = reranker.predict(pairs)

    rescored = [
        SearchResult(
            chunk_id=c.chunk_id,
            doc_path=c.doc_path,
            heading_path=c.heading_path,
            chunk_index=c.chunk_index,
            content=c.content,
            score=float(s),
            vector_rank=c.vector_rank,
            keyword_rank=c.keyword_rank,
        )
        for c, s in zip(candidates, scores, strict=True)
    ]
    rescored.sort(key=lambda r: r.score, reverse=True)
    return rescored[:top_k]