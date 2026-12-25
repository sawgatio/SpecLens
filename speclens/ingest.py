from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

from speclens.chunking import chunk_markdown
from speclens.db import get_conn
from speclens.embed import Embedder


@dataclass(frozen=True)
class IngestStats:
    total_files: int
    ingested_files: int
    skipped_files: int
    chunks_written: int
    api_calls: int


def ingest_dir(
    data_dir: Path,
    tenant_id: str = "k8s",
    max_chars: int = 1800,
    prepend_header: bool = False,
    force: bool = False,
) -> IngestStats:
    files = sorted(data_dir.glob("*.md"))
    if not files:
        raise FileNotFoundError(f"No .md files found in {data_dir}")

    embedder = Embedder()
    ingested = 0
    skipped = 0
    chunks_written = 0

    with get_conn() as conn:
        for path in files:
            raw_bytes = path.read_bytes()
            sha = hashlib.sha256(raw_bytes).hexdigest()
            rel_path = path.name

            existing = conn.execute(
                "SELECT id, content_sha256 FROM documents WHERE tenant_id = %(t)s AND path = %(p)s;",
                {"t": tenant_id, "p": rel_path},
            ).fetchone()

            if existing and existing[1] == sha and not force:
                skipped += 1
                continue

            text = raw_bytes.decode("utf-8")
            drafts = chunk_markdown(
                text,
                doc_path=rel_path,
                max_chars=max_chars,
                prepend_header=prepend_header,
            )
            if not drafts:
                skipped += 1
                continue

            # Network call happens OUTSIDE the DB write transaction
            vectors = embedder.embed_texts([d.content for d in drafts])

            with conn.transaction():
                doc_id = conn.execute(
                    """
                    INSERT INTO documents (tenant_id, path, content_sha256, updated_at)
                    VALUES (%(t)s, %(p)s, %(sha)s, now())
                    ON CONFLICT (tenant_id, path)
                    DO UPDATE SET content_sha256 = EXCLUDED.content_sha256, updated_at = now()
                    RETURNING id;
                    """,
                    {"t": tenant_id, "p": rel_path, "sha": sha},
                ).fetchone()[0]

                conn.execute("DELETE FROM chunks WHERE doc_id = %(doc_id)s;", {"doc_id": doc_id})

                rows = [
                    {
                        "doc_id": doc_id,
                        "tenant_id": tenant_id,
                        "chunk_index": d.chunk_index,
                        "heading_path": d.heading_path,
                        "content": d.content,
                        "embedding": vec,
                    }
                    for d, vec in zip(drafts, vectors, strict=True)
                ]
                with conn.cursor() as cur:
                    cur.executemany(
                        """
                        INSERT INTO chunks (doc_id, tenant_id, chunk_index, heading_path, content, embedding)
                        VALUES (%(doc_id)s, %(tenant_id)s, %(chunk_index)s, %(heading_path)s, %(content)s, %(embedding)s);
                        """,
                        rows,
                    )

            ingested += 1
            chunks_written += len(rows)

    return IngestStats(
        total_files=len(files),
        ingested_files=ingested,
        skipped_files=skipped,
        chunks_written=chunks_written,
        api_calls=embedder.api_calls,
    )