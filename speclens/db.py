from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path
from collections.abc import Generator 

import psycopg
from dotenv import load_dotenv
from pgvector.psycopg import register_vector


def get_database_url() -> str:
    load_dotenv()
    url = os.getenv("DATABASE_URL")
    if not url:
        raise RuntimeError("DATABASE_URL is missing in .env")
    return url


@contextmanager
def get_conn() -> Generator[psycopg.Connection, None, None]:
    """Open a psycopg v3 connection with pgvector registered and deterministic cleanup."""
    with psycopg.connect(get_database_url(), connect_timeout=10, prepare_threshold=None) as conn:
        register_vector(conn)
        yield conn


def apply_schema(schema_path: Path = Path("sql/schema.sql")) -> None:
    sql = schema_path.read_text(encoding="utf-8")
    with psycopg.connect(get_database_url()) as conn:
        with conn.transaction():
            conn.execute(sql)