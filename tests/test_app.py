"""Run the Streamlit interface without a live Groq call or model download."""

from pathlib import Path
from unittest.mock import Mock

import pytest
from streamlit.testing.v1 import AppTest

from scripts import build_index
from src import config, dashboard, embeddings, rag_pipeline, vector_store


@pytest.fixture
def ui(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    app = AppTest.from_file(str(Path(__file__).parents[1] / "app.py"), default_timeout=60)
    app.run()
    assert not app.exception
    return app


def test_saved_data_filters_and_explorer(ui):
    assert len(ui.tabs) == 3
    assert len(ui.dataframe[0].value) == 30
    assert len(ui.get("plotly_chart")) == 1
    ui.selectbox[2].select("unanswerable").run()
    assert len(ui.dataframe[0].value) == 4
    assert ui.metric[0].value == "—"
    ui.selectbox[1].select(ui.selectbox[1].options[1]).run()
    assert ui.metric[0].label == "Hit rate @1"
    ui.selectbox[4].select("Generation error").run()
    assert "Q013" in ui.selectbox[5].options[0]
    assert not ui.exception


def test_experiment_passages_without_generated_indexes(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "INDEX_DIR", tmp_path)
    for path, k, size, overlap in dashboard.saved_runs(dashboard.experiments()).values():
        frame = dashboard.questions(path, k)
        assert not frame.empty
        chunks = dashboard.passages(frame.iloc[0], k, size, overlap)
        assert len(chunks) == k
        assert all(len(c["text"]) <= size for c in chunks)


def test_missing_files_and_empty_question(monkeypatch, tmp_path):
    monkeypatch.setattr(dashboard, "RESULTS", tmp_path)
    monkeypatch.setattr(config, "INDEX_DIR", tmp_path)
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    ui = AppTest.from_file(str(config.ROOT / "app.py"), default_timeout=60).run()
    assert any("No saved evaluations" in notice.value for notice in ui.info)
    ui.button[0].click().run()
    assert any("Enter a question" in notice.value for notice in ui.warning)
    ui.button[2].click().run()
    assert ui.text_area[0].value == "What is overfitting?"
    ui.button[1].click().run()
    assert "Search setup failed" in ui.error[0].value
    assert not ui.exception


@pytest.mark.parametrize("existing", [None, "index.faiss", "metadata.json"])
def test_first_requests_build_once(monkeypatch, tmp_path, existing):
    from concurrent.futures import ThreadPoolExecutor

    def build(directory, size, overlap):
        for name in ("index.faiss", "metadata.json"):
            (directory / name).touch()

    builder = Mock(side_effect=build)
    monkeypatch.setattr(build_index, "build_document_index", builder)
    if existing:
        (tmp_path / existing).touch()
    with ThreadPoolExecutor(max_workers=3) as pool:
        versions = list(pool.map(build_index.ensure_index, [tmp_path] * 3))
    assert len(set(versions)) == 1
    builder.assert_called_once_with(tmp_path, config.CHUNK_SIZE, config.CHUNK_OVERLAP)


def test_answer_preview_cache_and_api_failure(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "INDEX_DIR", tmp_path)
    for filename in ("index.faiss", "metadata.json"):
        (tmp_path / filename).touch()
    model = Mock(return_value=object())
    index = Mock(return_value=(object(), {}))
    monkeypatch.setattr(embeddings, "load_model", model)
    monkeypatch.setattr(vector_store, "load_index", index)
    chunk = dict(chunk_id="X", document_id="DOC001", document_name="sample.txt",
                 page_number=1, text="Supporting evidence", similarity_score=0.85)
    result = dict(retrieved_chunks=[chunk], retrieval_time_ms=4)
    pipeline = Mock(side_effect=[
        dict(result, answer="Answer [DOC001]", sources=["DOC001"], generation_time_ms=20),
        result, RuntimeError("Groq request failed (HTTP 429).")
    ])
    monkeypatch.setattr(rag_pipeline, "run_pipeline", pipeline)
    ui = AppTest.from_file(str(config.ROOT / "app.py"), default_timeout=60).run()
    ui.text_area[0].set_value("Example?").run()
    ui.button[0].click().run()
    assert any(t.value == "Answer [DOC001]" for t in ui.text)
    assert "0.850" in ui.expander[0].label
    ui.selectbox[2].select("factual").run()
    assert pipeline.call_count == 1
    ui.button[1].click().run()
    assert pipeline.call_args.kwargs["retrieve_only"]
    assert all(t.value != "Answer [DOC001]" for t in ui.text)
    ui.button[0].click().run()
    assert "HTTP 429" in ui.error[0].value
    assert not ui.exception
    assert model.call_count == index.call_count == 1
