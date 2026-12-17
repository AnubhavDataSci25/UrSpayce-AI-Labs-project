import pytest

from src.config import DATA_DIR
from src.document_loader import load_documents
from src.text_splitter import make_chunks, split_text


def test_overlap_and_final_window():
    assert split_text("abcdefghij", 5, 2) == ["abcde", "defgh", "ghij"]
    assert split_text("abcdefgh", 5, 2) == ["abcde", "defgh"]
    assert split_text("abcd", 2, 0) == ["ab", "cd"]
    assert split_text("abc", 5, 2) == ["abc"]
    assert split_text("", 5, 2) == []


@pytest.mark.parametrize("size,overlap", [(0, 0), (5, -1), (5, 5), (5, 6)])
def test_invalid_windows(size, overlap):
    with pytest.raises(ValueError):
        split_text("text", size, overlap)


def test_page_boundaries_and_chunk_ids():
    docs = [("DOC013", "example.pdf", [(1, "abcdef"), (3, "ghi")])]
    chunks = make_chunks(docs, 4, 1)
    assert [c["text"] for c in chunks] == ["abcd", "def", "ghi"]
    assert chunks[-1] == {
        "chunk_id": "DOC013_CHUNK_003",
        "document_id": "DOC013",
        "document_name": "example.pdf",
        "page_number": 3,
        "text": "ghi",
    }


def test_baseline_chunks_reconstruct_every_page():
    documents = list(load_documents(DATA_DIR))
    chunks = make_chunks(documents, 500, 100)
    assert len({c["chunk_id"] for c in chunks}) == len(chunks)
    for doc_id, name, pages in documents:
        for page, text in pages:
            parts = [
                c["text"] for c in chunks
                if c["document_id"] == doc_id and c["document_name"] == name
                and c["page_number"] == page
            ]
            assert parts and all(0 < len(part) <= 500 for part in parts)
            for left, right in zip(parts, parts[1:]):
                assert len(left) == 500 and left[-100:] == right[:100]
            assert parts[0] + "".join(part[100:] for part in parts[1:]) == text
