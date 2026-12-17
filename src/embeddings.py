"""Encode text locally with Sentence Transformers on CPU."""

import numpy as np
from sentence_transformers import SentenceTransformer


def embed_texts(texts: list[str], model_name: str) -> np.ndarray:
    if not texts:
        raise ValueError("No texts to embed")
    model = SentenceTransformer(model_name, device="cpu")
    vectors = model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
    return np.ascontiguousarray(vectors, dtype=np.float32)
