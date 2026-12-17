import faiss
import numpy as np
import pytest

from src.vector_store import build_index, load_index, save_index


def test_round_trip(tmp_path):
    vectors = np.eye(3, 384, dtype=np.float32)
    chunks = [{"chunk_id": str(i), "text": f"sample {i}"} for i in range(3)]
    save_index(tmp_path, build_index(vectors), chunks, "test", 500, 100)
    index, metadata = load_index(tmp_path)
    assert index.metric_type == faiss.METRIC_INNER_PRODUCT
    assert index.d == 384 and index.ntotal == 3
    np.testing.assert_array_equal(index.reconstruct_n(0, 3), vectors)
    assert metadata["chunks"] == chunks
    (tmp_path / "index.faiss").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        load_index(tmp_path)


def test_invalid_vectors_and_records(tmp_path):
    with pytest.raises(ValueError, match="unit length"):
        build_index(np.zeros((2, 384), dtype=np.float32))
    index = build_index(np.eye(2, dtype=np.float32))
    with pytest.raises(ValueError, match="counts"):
        save_index(tmp_path, index, [], "test", 500, 100)
    with pytest.raises(ValueError, match="Duplicate"):
        save_index(tmp_path, index, [{"chunk_id": "a"}] * 2, "test", 500, 100)
