"""Persist a flat inner-product index and its ordered chunk records."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import faiss
import numpy as np


def build_index(vectors: np.ndarray):
    if vectors.ndim != 2 or not all(vectors.shape):
        raise ValueError("Expected a non-empty matrix of embeddings")
    if not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5):
        raise ValueError("Embeddings must have unit length")
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return index


def _validate(index, metadata):
    chunks = metadata["chunks"]
    if index.ntotal != len(chunks) or index.d != metadata["dimensions"]:
        raise ValueError("FAISS index and metadata dimensions or counts differ")
    if len({chunk["chunk_id"] for chunk in chunks}) != len(chunks):
        raise ValueError("Duplicate chunk IDs")


def save_index(directory: Path, index, chunks, model_name, chunk_size, overlap):
    metadata = {
        "embedding_model": model_name,
        "dimensions": index.d,
        "chunk_size": chunk_size,
        "chunk_overlap": overlap,
        "chunks": chunks,
    }
    _validate(index, metadata)
    directory.mkdir(parents=True, exist_ok=True)
    # Finish writing both files before replacing a previous build.
    with TemporaryDirectory(dir=directory) as temp:
        binary = Path(temp) / "index.faiss"
        records = Path(temp) / "metadata.json"
        faiss.write_index(index, str(binary))
        metadata["index_sha256"] = hashlib.sha256(binary.read_bytes()).hexdigest()
        records.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
        binary.replace(directory / binary.name)
        records.replace(directory / records.name)


def load_index(directory: Path):
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    binary = directory / "index.faiss"
    if hashlib.sha256(binary.read_bytes()).hexdigest() != metadata["index_sha256"]:
        raise ValueError("FAISS checksum mismatch. Rebuild the index.")
    index = faiss.read_index(str(binary))
    _validate(index, metadata)
    return index, metadata
