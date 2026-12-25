from __future__ import annotations

import os
import random
import time
from typing import Sequence
import re

import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import errors as genai_errors
from google.genai import types

EMBED_MODEL = "gemini-embedding-2"
EMBED_DIM = 768
RETRYABLE_CODES = {429, 500, 502, 503, 504}


class Embedder:
    def __init__(self, model: str = EMBED_MODEL, dim: int = EMBED_DIM) -> None:
        load_dotenv()
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is missing in .env")
        self.model = model
        self.dim = dim
        self.client = genai.Client(api_key=api_key)
        self.api_calls = 0

    def embed_texts(
        self,
        texts: Sequence[str],
        batch_size: int = 100,
        max_retries: int = 6,
    ) -> list[np.ndarray]:
        if not texts:
            return []

        vectors: list[np.ndarray] = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            vectors.extend(self._embed_batch(batch, max_retries=max_retries))
        return vectors

    def embed_query(self, query: str) -> np.ndarray:
        return self.embed_texts([query], batch_size=1)[0]

    def _embed_batch(self, batch: Sequence[str], max_retries: int) -> list[np.ndarray]:
        contents = [types.Content(parts=[types.Part(text=t)]) for t in batch]
        config = types.EmbedContentConfig(output_dimensionality=self.dim)

        for attempt in range(max_retries):
            try:
                self.api_calls += 1
                resp = self.client.models.embed_content(
                    model=self.model,
                    contents=contents,
                    config=config,
                )
                vecs = [np.asarray(e.values, dtype=np.float32) for e in resp.embeddings]
                assert len(vecs) == len(batch), (
                    f"Batch aggregation bug: sent {len(batch)}, got {len(vecs)}"
                )
                for v in vecs:
                    assert v.shape == (self.dim,), f"Expected ({self.dim},), got {v.shape}"
                    norm = float(np.linalg.norm(v))
                    assert abs(norm - 1.0) < 1e-4, f"Expected unit vector, got norm={norm:.6f}"
                return vecs
            except genai_errors.APIError as exc:
                if exc.code not in RETRYABLE_CODES or attempt == max_retries - 1:
                    raise
                match = re.search(r"retry in (\d+(?:\.\d+)?)s", str(exc), re.IGNORECASE)
                if match:
                    sleep_s = float(match.group(1)) + 1.0
                else:
                    sleep_s = min(65.0, (4.0 * (2**attempt))) + random.uniform(0.0, 1.0)
                print(f"Rate limited (HTTP {exc.code}); sleeping {sleep_s:.1f}s...", flush=True)
                time.sleep(sleep_s)

        raise RuntimeError("Unreachable: retry loop exhausted")