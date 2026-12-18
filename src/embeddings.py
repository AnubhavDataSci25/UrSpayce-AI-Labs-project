"""Encode text locally with Sentence Transformers on CPU."""

from functools import lru_cache

import numpy as np


@lru_cache(maxsize=1)
def load_model(model_name: str):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name, device="cpu")


def embed_texts(texts: list[str], model_name: str, *, model=None) -> np.ndarray:
    if not texts:
        raise ValueError("No texts to embed")
    if model is None:
        model = load_model(model_name)
    vectors = model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
    return np.ascontiguousarray(vectors, dtype=np.float32)
