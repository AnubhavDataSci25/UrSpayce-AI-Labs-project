"""Offline tests with a real FAISS index and simulated Groq responses."""

import json
import sys
from unittest.mock import Mock

import httpx
import numpy as np
import pytest
from groq import Groq

from src import config, rag_pipeline, retriever
from src.generator import REFUSAL, generate_answer
from src.vector_store import build_index, save_index


@pytest.fixture
def corpus(tmp_path, monkeypatch):
    chunks = [
        {"document_id": "DOC001", "document_name": "ols.txt", "page_number": 1,
         "chunk_id": "DOC001_CHUNK_001", "text": "OLS predicts disease progression."},
        {"document_id": "DOC002", "document_name": "logistic.pdf", "page_number": 2,
         "chunk_id": "DOC002_CHUNK_001", "text": "Logistic regression assigns 0 or 1."},
    ]
    index = build_index(np.eye(2, dtype=np.float32))
    save_index(tmp_path, index, chunks, "test-model", 500, 100)
    monkeypatch.setattr(config, "INDEX_DIR", tmp_path)
    monkeypatch.setattr(config, "EMBEDDING_MODEL", "test-model")
    monkeypatch.setattr(config, "GENERATION_MODEL", "test-generator")
    monkeypatch.setattr(retriever, "embed_texts", lambda texts, model: np.array(
        [[0.6, 0.8]], dtype=np.float32
    ))
    return chunks


def test_local_only_ranking_and_bounds(corpus, monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    result = rag_pipeline.run_pipeline(" Labels? ", 50, retrieve_only=True)
    assert result["question"] == "Labels?"
    assert "answer" not in result
    chunks = result["retrieved_chunks"]
    assert [c["document_id"] for c in chunks] == ["DOC002", "DOC001"]
    assert [c["similarity_score"] for c in chunks] == pytest.approx([0.8, 0.6])
    assert chunks[0]["page_number"] == 2
    assert retriever.retrieve("Labels?", 1) == chunks[:1]
    with pytest.raises(ValueError, match="GROQ_API_KEY"):
        rag_pipeline.run_pipeline("Labels?")


@pytest.mark.parametrize("question,k", [(" ", 3), ("test", 0), ("test", -1)])
def test_invalid_inputs(question, k):
    with pytest.raises(ValueError):
        rag_pipeline.run_pipeline(question, k)


def test_index_errors(corpus, monkeypatch, tmp_path):
    monkeypatch.setattr(config, "EMBEDDING_MODEL", "different")
    with pytest.raises(ValueError, match="Embedding model"):
        retriever.retrieve("test")
    monkeypatch.setattr(config, "INDEX_DIR", tmp_path / "missing")
    with pytest.raises(ValueError, match="build_index"):
        retriever.retrieve("test")


@pytest.mark.parametrize("question,answer,expected", [
    ("Which labels?", "0 or 1 [DOC002].", ["DOC002"]),
    ("Compare the targets.", "Progression [DOC001] versus labels [DOC002].", ["DOC001", "DOC002"]),
    ("Weather tomorrow?", REFUSAL, []),
])
def test_pipeline_with_simulated_http(corpus, monkeypatch, question, answer, expected):
    def respond(request):
        body = json.loads(request.content)
        assert body["model"] == "test-generator"
        assert body["temperature"] == config.LLM_TEMPERATURE
        assert REFUSAL in body["messages"][0]["content"]
        payload = json.loads(body["messages"][1]["content"])
        assert payload["question"] == question
        assert [c["text"] for c in payload["context"]] == [c["text"] for c in reversed(corpus)]
        return httpx.Response(200, json={
            "id": "test", "model": "test-generator", "object": "chat.completion", "created": 0,
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": answer}}],
        })

    client = Groq(api_key="test", http_client=httpx.Client(transport=httpx.MockTransport(respond)))
    monkeypatch.setattr(rag_pipeline, "create_client", lambda: client)
    result = rag_pipeline.run_pipeline(question, 2)
    assert result["answer"] == answer and result["sources"] == expected
    assert result["retrieval_time_ms"] >= 0 and result["generation_time_ms"] >= 0
    assert client.is_closed()


@pytest.mark.parametrize("answer", [
    "Uncited", "Unsupported [DOC001] [DOC999].", "From DOC999 [DOC001].", ""
])
def test_invalid_citations(corpus, answer):
    choice = Mock(finish_reason="stop")
    choice.message.content = answer
    client = Mock()
    client.chat.completions.create.return_value.choices = [choice]
    with pytest.raises(RuntimeError, match="citations"):
        generate_answer("test", corpus, client)


def test_incomplete_answer(corpus):
    client = Mock()
    client.chat.completions.create.return_value.choices = [Mock(finish_reason="length")]
    with pytest.raises(RuntimeError, match="complete answer"):
        generate_answer("test", corpus, client)


def test_no_context_skips_generation():
    client = Mock()
    assert generate_answer("test", [], client) == (REFUSAL, [])
    client.chat.completions.create.assert_not_called()


def test_cli_preserves_unicode_on_windows(monkeypatch, capsys):
    result = {"answer": "A single\u2011feature example [DOC001]."}
    monkeypatch.setattr(sys, "argv", ["rag_pipeline", "What is the example?"])
    monkeypatch.setattr(rag_pipeline, "run_pipeline", Mock(return_value=result))
    rag_pipeline.main()
    output = capsys.readouterr().out
    assert output.isascii()
    assert json.loads(output) == result


def test_service_failure_is_not_a_refusal(corpus):
    transport = httpx.MockTransport(lambda request: httpx.Response(429, json={"error": "limit"}))
    with Groq(api_key="test", max_retries=0, http_client=httpx.Client(transport=transport)) as client:
        with pytest.raises(RuntimeError, match="HTTP 429"):
            generate_answer("test", corpus, client)
