"""Build and verify the local document index with python -m scripts.build_index."""

from threading import Lock

import numpy as np

from src import config
from src.document_loader import load_documents
from src.embeddings import embed_texts
from src.text_splitter import make_chunks
from src.vector_store import build_index, load_index, save_index

_build_lock = Lock()


def ensure_index(directory):
    """Serialize first use across Streamlit sessions sharing one filesystem."""
    files = [directory / name for name in ("index.faiss", "metadata.json")]
    with _build_lock:
        if not all(path.is_file() for path in files):
            build_document_index(directory, config.CHUNK_SIZE, config.CHUNK_OVERLAP)
        return tuple(path.stat().st_mtime_ns for path in files)


def build_document_index(directory, size, overlap):
    chunks = make_chunks(load_documents(config.DATA_DIR), size, overlap)
    count = len({chunk["document_id"] for chunk in chunks})
    print(f"Encoding {len(chunks)} chunks from {count} documents with {config.EMBEDDING_MODEL}")
    vectors = embed_texts([chunk["text"] for chunk in chunks], config.EMBEDDING_MODEL)
    index = build_index(vectors)
    save_index(
        directory, index, chunks, config.EMBEDDING_MODEL, size, overlap,
    )
    restored, metadata = load_index(directory)
    if metadata["chunks"] != chunks or not np.array_equal(
        restored.reconstruct_n(0, restored.ntotal), vectors
    ):
        raise RuntimeError("Saved vectors or chunk records changed during reload")
    print(f"Verified {restored.ntotal} vectors of dimension {restored.d} in {directory}")


def main():
    build_document_index(config.INDEX_DIR, config.CHUNK_SIZE, config.CHUNK_OVERLAP)


if __name__ == "__main__":
    main()
