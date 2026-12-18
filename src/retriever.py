"""Find the closest indexed passages to a normalized question embedding."""

from src import config
from src.embeddings import embed_texts
from src.vector_store import load_index


def retrieve(question: str, top_k: int = config.TOP_K, *, index_dir=None, resources=None) -> list[dict]:
    question = question.strip()
    if not question or top_k < 1:
        raise ValueError("Provide a non-empty question and a positive top_k.")
    if resources is None:
        try:
            index, metadata = load_index(index_dir or config.INDEX_DIR)
        except FileNotFoundError as exc:
            raise ValueError("Missing index files. Run python -m scripts.build_index.") from exc
    else:
        index, metadata, model = resources
    if metadata["embedding_model"] != config.EMBEDDING_MODEL:
        raise ValueError("Embedding model differs from the index. Rebuild the index.")
    if not index.ntotal:
        raise ValueError("The index is empty. Rebuild the index.")

    options = {} if resources is None else {"model": model}
    query = embed_texts([question], config.EMBEDDING_MODEL, **options)
    if query.shape != (1, index.d):
        raise ValueError("Query embedding dimensions do not match the index.")
    scores, rows = index.search(query, min(top_k, index.ntotal))
    return [
        {**metadata["chunks"][row], "similarity_score": float(score)}
        for row, score in zip(rows[0], scores[0]) if row >= 0
    ]
