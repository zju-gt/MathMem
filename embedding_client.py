from __future__ import annotations

import os
from functools import lru_cache
from typing import List, Sequence

try:
    from openai import OpenAI
except ImportError:  # pragma: no cover - optional dependency
    OpenAI = None  # type: ignore[assignment]

DEFAULT_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
DEFAULT_MODEL = os.getenv("EMBEDDING_MODEL_NAME", "text-embedding-v4")
DEFAULT_DIMENSION = "1024"


@lru_cache(maxsize=1)
def _load_client() -> OpenAI:
    """
    Create and cache the OpenAI client for embedding calls.
    """
    if OpenAI is None:
        raise RuntimeError("openai package is required for embedding support.")

    api_key = os.getenv("API_KEY")
    if not api_key:
        raise RuntimeError(
            "Missing embedding API key. "
            "Set EMBEDDING_API_KEY, DASHSCOPE_API_KEY, or OPENAI_API_KEY."
        )

    base_url = os.getenv("EMBEDDING_BASE_URL", DEFAULT_BASE_URL)
    return OpenAI(api_key=api_key, base_url=base_url)


def embeddings_available() -> bool:
    """
    Quick check to determine whether embedding calls can be issued.
    """
    if OpenAI is None:
        return False
    api_key = os.getenv("API_KEY")
    return bool(api_key)


@lru_cache(maxsize=512)
def _cached_embedding(text: str) -> tuple[float, ...]:
    """
    Cached embedding to avoid redundant API calls for identical inputs.
    """
    client = _load_client()
    payload: dict = {
        "model": DEFAULT_MODEL,
        "input": text,
        "encoding_format": "float",
    }
    if DEFAULT_DIMENSION:
        try:
            payload["dimensions"] = int(DEFAULT_DIMENSION)
        except ValueError:
            # Ignore invalid dimension overrides
            pass
    response = client.embeddings.create(**payload)
    values = response.data[0].embedding
    return tuple(float(x) for x in values)


def get_text_embedding(text: str) -> List[float]:
    """
    Public helper returning a mutable embedding list.
    """
    normalized = text.strip()
    if not normalized:
        return []
    return list(_cached_embedding(normalized))


def cosine_similarity(vec_a: Sequence[float] | None, vec_b: Sequence[float] | None) -> float:
    """
    Basic cosine similarity between two embedding vectors.
    """
    if not vec_a or not vec_b:
        return 0.0
    if len(vec_a) != len(vec_b):
        return 0.0
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for a, b in zip(vec_a, vec_b):
        dot += a * b
        norm_a += a * a
        norm_b += b * b
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / ((norm_a ** 0.5) * (norm_b ** 0.5))

