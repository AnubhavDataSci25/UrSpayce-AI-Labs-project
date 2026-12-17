"""Split each cleaned page into overlapping character windows."""


def split_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    if not 0 <= overlap < chunk_size:
        raise ValueError("Require 0 <= CHUNK_OVERLAP < CHUNK_SIZE")
    chunks = []
    for start in range(0, len(text), chunk_size - overlap):
        chunks.append(text[start : start + chunk_size])
        if start + chunk_size >= len(text):
            break
    return chunks


def make_chunks(documents, chunk_size: int, overlap: int) -> list[dict]:
    chunks = []
    for doc_id, name, pages in documents:
        number = 0
        for page, text in pages:
            for part in split_text(text, chunk_size, overlap):
                number += 1
                chunks.append({
                    "chunk_id": f"{doc_id}_CHUNK_{number:03d}",
                    "document_id": doc_id,
                    "document_name": name,
                    "page_number": page,
                    "text": part,
                })
    if not chunks:
        raise ValueError("No chunks to index")
    return chunks
