import os
import sys
import numpy as np
import psycopg
from dotenv import load_dotenv
from pgvector.psycopg import register_vector


def main() -> None:
    load_dotenv()
    db_url = os.getenv("DATABASE_URL")
    if not db_url:
        raise RuntimeError("DATABASE_URL is missing in .env")

    with psycopg.connect(db_url) as conn:
        with conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
            cur.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector';")
            version = cur.fetchone()[0]
            print(f"pgvector_version={version}")
        conn.commit()

        register_vector(conn)

        # 1. Check HNSW iterative_scan support (pgvector 0.8+)
        try:
            with conn.transaction():
                conn.execute("SET LOCAL hnsw.iterative_scan = 'relaxed_order';")
            print("iterative_scan=SUPPORTED")
        except psycopg.Error as exc:
            print(f"iterative_scan=UNSUPPORTED ({exc})")

        # 2. Vector(768) NumPy round-trip on a scratch table
        v1 = np.zeros(768, dtype=np.float32)
        v1[0] = 1.0
        v2 = np.zeros(768, dtype=np.float32)
        v2[1] = 1.0

        with conn.transaction():
            conn.execute("DROP TABLE IF EXISTS _check_02_scratch;")
            conn.execute(
                "CREATE TABLE _check_02_scratch (label TEXT, embedding vector(768));"
            )
            conn.execute(
                "INSERT INTO _check_02_scratch (label, embedding) VALUES (%s, %s), (%s, %s);",
                ("v1", v1, "v2", v2),
            )
            row = conn.execute(
                """
                SELECT label, embedding <=> %(qvec)s AS dist
                FROM _check_02_scratch
                ORDER BY dist
                LIMIT 1;
                """,
                {"qvec": v1},
            ).fetchone()
            conn.execute("DROP TABLE _check_02_scratch;")

        print(f"nearest_neighbor label={row[0]} dist={row[1]:.6f}")
        assert row[0] == "v1" and row[1] < 1e-6, f"Unexpected NN result: {row}"

        # 3. Tokenization check: 'english' vs 'simple' on error codes
        tsv_row = conn.execute(
            """
            SELECT
                to_tsvector('english', 'ERR_409_CONFLICT'),
                to_tsvector('simple',  'ERR_409_CONFLICT');
            """
        ).fetchone()
        print(f"tsvector_english={tsv_row[0]}")
        print(f"tsvector_simple ={tsv_row[1]}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"DB_CHECK_FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)