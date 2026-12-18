import json

import pytest

from evaluation.faithfulness import parse_judgment
from evaluation.metrics import faithfulness_score, hit_at_k, summarize


def test_hit_counts_chunk_positions_and_any_expected_document():
    ranked = ["A", "A", "B", "C", "D"]
    assert hit_at_k(["B", "D"], ranked, 1) == 0
    assert hit_at_k(["B", "D"], ranked, 3) == 1
    assert hit_at_k(["D"], ranked, 5) == 1
    assert hit_at_k(["B"], [], 3) == 0
    assert hit_at_k([], ranked, 3) is None
    with pytest.raises(ValueError):
        hit_at_k(["A"], ranked, 0)


def test_faithfulness():
    assert faithfulness_score(2, 3) == pytest.approx(2 / 3)
    assert faithfulness_score(0, 0) is None
    assert faithfulness_score(0, 1) == 0
    assert faithfulness_score(2, 2) == 1


@pytest.mark.parametrize("supported,total", [(-1, 2), (3, 2), (1.5, 2), (True, 1), (0, -1)])
def test_invalid_counts(supported, total):
    with pytest.raises(ValueError):
        faithfulness_score(supported, total)


def test_judge_score_is_computed_locally():
    data = {"total_claims": 2, "supported_claims": 1, "unsupported_claims": ["Claim B"],
            "reason": "Only A is supported.", "faithfulness": 1}
    assert parse_judgment(json.dumps(data))["faithfulness"] == 0.5
    data["unsupported_claims"] = []
    with pytest.raises(ValueError):
        parse_judgment(json.dumps(data))


@pytest.mark.parametrize("content", ["not JSON", "{}", "null", "[]", None])
def test_bad_json_or_schema(content):
    with pytest.raises(ValueError):
        parse_judgment(content)


def test_summary_keeps_valid_zeros_and_skips_missing_values():
    rows = [
        {"status": "success", "faithfulness": 0, "hit_at_3": 1},
        {"status": "refused", "refusal_accuracy": 1, "faithfulness": None},
        {"status": "generation_error", "hit_at_3": 0},
        {"status": "judge_error", "faithfulness": "", "refusal_accuracy": 0},
    ]
    summary = summarize(rows)
    assert summary["hit_at_3"] == {"mean": 0.5, "count": 2}
    assert summary["faithfulness"] == {"mean": 0, "count": 1}
    assert summary["refusal_accuracy"] == {"mean": 0.5, "count": 2}
    assert summary["generation_errors"] == summary["judge_errors"] == 1
    assert summarize([])["hit_at_1"] == {"mean": None, "count": 0}
