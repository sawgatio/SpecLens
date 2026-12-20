import os
import sys
import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types

MODEL = os.getenv("EMBED_MODEL", "gemini-embedding-2")
TARGET_DIM = 768

def main() -> None:
    load_dotenv()

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is missing or empty.")

    client = genai.Client(api_key=api_key)
    resp = client.models.embed_content(
        model=MODEL,
        contents="SpecLens Day 0 embedding smoke test.",
        config=types.EmbedContentConfig(output_dimensionality=TARGET_DIM),
    )

    vec = np.asarray(resp.embeddings[0].values, dtype=np.float32)
    norm = float(np.linalg.norm(vec))
    print(f"model={MODEL} dim={vec.shape[0]} l2_norm={norm:.6f}")

    if vec.shape[0] != TARGET_DIM:
        raise AssertionError(f"Expected dim={TARGET_DIM}, got {vec.shape[0]}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"EMBED_CHECK_FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)