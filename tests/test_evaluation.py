import csv
import json
from contextlib import nullcontext
from unittest.mock import Mock

import httpx
import pytest
from groq import RateLimitError

from evaluation import run_evaluation as runner
from src import config
from src.generator import REFUSAL


def test_development_only():
    with (config.DATA_DIR / "test_question_ids.csv").open() as f:
        reserved = {r["question_id"] for r in csv.DictReader(f)}
    ids = {r["question_id"] for r in runner.development_questions()}
    assert len(ids) == 30 and ids.isdisjoint(reserved)


def setup_question(monkeypatch, answer):
    chunks = [{"document_id": f"D{i}", "chunk_id": str(i), "text": f"text {i}",
               "page_number": 1, "similarity_score": 1 / i} for i in range(1, 6)]
    pipeline = Mock(return_value={"retrieved_chunks": chunks, "retrieval_time_ms": 7})
    generate = Mock(return_value=(answer, ["D1"] if answer != REFUSAL else []))
    monkeypatch.setattr(runner, "run_pipeline", pipeline)
    monkeypatch.setattr(runner, "generate_answer", generate)
    monkeypatch.setattr(runner, "sleep", Mock())
    return {"question": "Question?", "expected_doc_ids": "D5", "reference_answer": "private"}


def test_context_limits_and_bad_json_retry(monkeypatch):
    sample = setup_question(monkeypatch, "Claim [D1]")
    client = Mock()
    bad = Mock(finish_reason="stop")
    bad.message.content = "invalid"
    good = Mock(finish_reason="stop")
    good.message.content = json.dumps({"total_claims": 1, "supported_claims": 1,
                                       "unsupported_claims": [], "reason": "Supported"})
    create = client.chat.completions.create
    create.side_effect = [Mock(choices=[bad]), Mock(choices=[good])]
    row = runner.evaluate_question(sample, client)
    assert row["judge_attempts"] == 2 and row["faithfulness"] == 1
    assert row["hit_at_3"] == 0 and row["hit_at_5"] == 1
    assert len(runner.generate_answer.call_args.args[1]) == 3
    payload = json.loads(create.call_args.kwargs["messages"][1]["content"])
    assert [c["text"] for c in payload["context"]] == ["text 1", "text 2", "text 3"]
    assert set(payload) == {"question", "context", "answer"}


def test_expected_and_unexpected_refusals(monkeypatch):
    sample = setup_question(monkeypatch, REFUSAL)
    client = Mock()
    row = runner.evaluate_question(sample, client)
    assert row["hit_at_5"] == 1 and "refusal_accuracy" not in row
    sample["expected_doc_ids"] = ""
    row = runner.evaluate_question(sample, client)
    assert row["refusal_accuracy"] == 1 and row["hit_at_5"] is None
    assert row["status"] == "refused" and "faithfulness" not in row
    client.chat.completions.create.assert_not_called()


def test_rate_limit_after_three_attempts(monkeypatch):
    sample = setup_question(monkeypatch, "")
    response = httpx.Response(429, headers={"retry-after": "5"},
                              request=httpx.Request("POST", "https://example.com"))
    error = RuntimeError("wrapped")
    error.__cause__ = RateLimitError("limit", response=response, body=None)
    runner.generate_answer.side_effect = error
    row = runner.evaluate_question(sample, Mock())
    assert row["status"] == "generation_error" and row["error"] == "HTTP 429"
    assert row["generation_attempts"] == 3 and runner.sleep.call_count == 2
    runner.sleep.assert_called_with(5)
    assert row["hit_at_5"] == 1 and "faithfulness" not in row


def test_judge_failure_preserves_answer(monkeypatch):
    sample = setup_question(monkeypatch, "Claim [D1]")
    monkeypatch.setattr(runner, "judge_answer", Mock(side_effect=ValueError("bad JSON")))
    row = runner.evaluate_question(sample, Mock())
    assert row["status"] == "judge_error" and row["answer"] == "Claim [D1]"
    assert row["judge_attempts"] == 3 and "faithfulness" not in row


def test_runner_outputs_and_interruption(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "JUDGE_MODEL", "test-judge")
    monkeypatch.setattr(runner, "RESULTS", tmp_path)
    monkeypatch.setattr(runner, "create_client", lambda: nullcontext(Mock()))
    monkeypatch.setattr(runner, "development_questions", lambda: [{"question_id": "Q001"}])
    row = {"question_id": "Q001", "status": "success", "hit_at_1": 1,
           "answer": "Nonbreaking\u2011hyphen, comma and\nnewline [DOC001]"}
    monkeypatch.setattr(runner, "evaluate_question", Mock(return_value=row))
    runner.main()
    csv_path = tmp_path / "baseline_results.csv"
    summary_path = tmp_path / "baseline_summary.json"
    with csv_path.open(encoding="utf-8", newline="") as file:
        saved = list(csv.DictReader(file))
    assert saved[0]["answer"] == row["answer"]
    report = json.loads(summary_path.read_text(encoding="utf-8"))
    assert report["hit_at_1"] == {"mean": 1, "count": 1}
    assert report["judge_model"] == "test-judge"
    original = csv_path.read_bytes(), summary_path.read_bytes()
    runner.evaluate_question.side_effect = ValueError("Missing index")
    with pytest.raises(ValueError, match="Missing index"):
        runner.main()
    assert original == (csv_path.read_bytes(), summary_path.read_bytes())
