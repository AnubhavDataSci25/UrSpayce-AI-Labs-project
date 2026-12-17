"""Build and verify the local document index with python -m scripts.build_index."""

import numpy as np

from src import config
from src.document_loader import load_documents
from src.embeddings import embed_texts
from src.text_splitter import make_chunks
from src.vector_store import build_index, load_index, save_index


def main():
    chunks = make_chunks(
        load_documents(config.DATA_DIR), config.CHUNK_SIZE, config.CHUNK_OVERLAP
    )
    count = len({chunk["document_id"] for chunk in chunks})
    print(f"Encoding {len(chunks)} chunks from {count} documents with {config.EMBEDDING_MODEL}")
    vectors = embed_texts([chunk["text"] for chunk in chunks], config.EMBEDDING_MODEL)
    index = build_index(vectors)
    save_index(
        config.INDEX_DIR, index, chunks, config.EMBEDDING_MODEL,
        config.CHUNK_SIZE, config.CHUNK_OVERLAP,
    )
    restored, metadata = load_index(config.INDEX_DIR)
    if metadata["chunks"] != chunks or not np.array_equal(
        restored.reconstruct_n(0, restored.ntotal), vectors
    ):
        raise RuntimeError("Saved vectors or chunk records changed during reload")
    print(f"Verified {restored.ntotal} vectors of dimension {restored.d} in {config.INDEX_DIR}")


if __name__ == "__main__":
    main()
