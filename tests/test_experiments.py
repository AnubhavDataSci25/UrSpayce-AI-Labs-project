"""Offline checks for controlled comparisons, caching and holdout isolation."""

import json
from unittest.mock import Mock

import pytest

from evaluation import run_experiments as runner


def test_checkpoint_matches_equivalent_checkouts_and_rejects_changed_content(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "OUTPUT", tmp_path)
    monkeypatch.setattr(runner, "RESULTS", tmp_path)
    monkeypatch.setattr(runner.config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(runner.config, "INDEX_DIR", tmp_path)
    baseline = dict(generation_model=runner.config.GENERATION_MODEL,
                    judge_model=runner.config.JUDGE_MODEL, temperature=runner.config.LLM_TEMPERATURE,
                    top_k=3, split="development")
    (tmp_path / "baseline_summary.json").write_text(json.dumps(baseline))
    for name in ("baseline_results.csv", "evaluation_dataset.csv", "test_question_ids.csv"):
        (tmp_path / name).write_bytes(b"question_id\r\nQ001\r\n")

    def index(directory):
        size, overlap = (500, 100) if directory == tmp_path else map(int, directory.name.split("_"))
        return None, dict(chunk_size=size, chunk_overlap=overlap,
                          embedding_model=runner.config.EMBEDDING_MODEL, chunks=[{"text": "example"}])

    monkeypatch.setattr(runner, "load_index", index)
    runner.check_inputs([])
    (tmp_path / "baseline_results.csv").write_bytes(b"question_id\nQ001\n")
    runner.check_inputs([])
    (tmp_path / "baseline_results.csv").write_bytes(b"question_id\nQ002\n")
    with pytest.raises(ValueError, match="inputs changed"):
        runner.check_inputs([])


def test_unique_configurations():
    assert list(runner.SETTINGS.values()) == [
        (500, 100, 1), (500, 100, 3), (500, 100, 5), (300, 60, 3), (1000, 200, 3)
    ]
    assert runner.index_path(300, 60) != runner.index_path(500, 100)
    assert runner.index_path(1000, 200) != runner.index_path(300, 60)


def test_partial_retrieval_is_a_hit_but_not_complete():
    row = dict(expected_doc_ids="A;B", ranked_doc_ids="A;C;B;D;E", sources="A",
               status="success", hit_at_1=1, hit_at_3=1, hit_at_5=1,
               retrieval_time_ms="20", generation_time_ms="80", faithfulness="1.0")
    single = runner.comparison("E01", [row])
    assert single["hit_at_k"] == 1 and single["all_sources_retrieved"] == 0
    assert single["fully_supported_with_sources"] == 0
    assert single["avg_latency_ms"] == 100
    row["sources"] = "A;B"
    assert runner.comparison("E02", [row])["fully_supported_with_sources"] == 1
    row["faithfulness"] = 0.5
    assert runner.comparison("E02", [row])["fully_supported_with_sources"] == 0


def test_selection_requires_all_development_runs_and_ignores_holdout():
    rows = [dict(experiment=name, split="development", questions=30,
                 fully_supported_with_sources=15, refusal_accuracy=1,
                 faithfulness=0.9, avg_latency_ms=100) for name in runner.SETTINGS]
    with pytest.raises(ValueError):
        runner.select_winner(rows[:-1])
    rows[1]["avg_latency_ms"] = 80
    assert runner.select_winner(rows) == "E02"
    rows[2]["fully_supported_with_sources"] = 16
    rows.append(dict(rows[0], split="test", fully_supported_with_sources=30))
    assert runner.select_winner(rows) == "E03"


def test_checkpoint_reuses_rows_and_baseline(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "OUTPUT", tmp_path)
    monkeypatch.setattr(runner, "RESULTS", tmp_path)
    monkeypatch.setattr(runner, "search", Mock(return_value={}))
    evaluate = Mock(return_value={"question_id": "Q001", "status": "success"})
    monkeypatch.setattr(runner, "evaluate_question", evaluate)
    samples = [{"question_id": "Q001"}]
    runner.save_rows(tmp_path / "baseline_results.csv", samples)
    settings = {key: runner.SETTINGS[key] for key in ("E01", "E02")}
    for _ in range(2):
        runner.run_split(samples, settings, None)
    assert evaluate.call_count == 1
    assert evaluate.call_args.kwargs["context_size"] == 1
    assert not (tmp_path / "E02.csv").exists()
    assert runner.search.call_count == 1


def test_rate_limit_does_not_freeze_incomplete_scores(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "OUTPUT", tmp_path)
    monkeypatch.setattr(runner, "search", Mock(return_value={}))
    monkeypatch.setattr(runner, "evaluate_question",
                        Mock(return_value={"status": "generation_error", "error": "HTTP 429"}))
    with pytest.raises(SystemExit):
        runner.run_split([{"question_id": "Q001"}], {"E01": runner.SETTINGS["E01"]}, None)
    assert not (tmp_path / "E01.csv").exists()


def test_report_waits_for_complete_test_and_preserves_reviews(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "RESULTS", tmp_path)
    path = tmp_path / "failure_analysis.md"
    original = "<!-- outcome -->pending<!-- /outcome -->\nReviewed cases"
    path.write_text(original, encoding="utf-8")
    dev = dict(experiment="E02", split="development", top_k=3, chunk_size=500,
               overlap=100, fully_supported_with_sources=20, answerable=26, faithfulness=0.8)
    test = dict(dev, split="test", complete=False, scored=0, generation_errors=9,
                judge_errors=0, faithfulness=None, hit_at_k=0.5, refusal_accuracy=1)
    with pytest.raises(ValueError):
        runner.finish_report([dev, test], "E02")
    assert path.read_text(encoding="utf-8") == original
    test["complete"] = True
    for _ in range(2):
        runner.finish_report([dev, test], "E02")
    text = path.read_text(encoding="utf-8")
    assert text.count("Selected E02") == 1
    assert "N/A" in text and text.endswith("Reviewed cases")


def test_resume_skips_finished_test_questions(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "OUTPUT", tmp_path)
    monkeypatch.setattr(runner, "search", Mock(return_value={}))
    samples = [{"question_id": "A"}, {"question_id": "B"}]
    runner.save_rows(tmp_path / "held_out.csv", [
        {key: "A" if key == "question_id" else "" for key in runner.FIELDS}
    ])
    evaluate = Mock(return_value={"question_id": "B", "status": "success"})
    monkeypatch.setattr(runner, "evaluate_question", evaluate)
    for _ in range(2):
        rows = runner.run_split(samples, {"E03": runner.SETTINGS["E03"]}, None, test=True)
    assert [r["question_id"] for r in rows["E03"]] == ["A", "B"]
    assert evaluate.call_count == 1 and evaluate.call_args.kwargs["context_size"] == 5
