"""Question-level scores and averages over applicable observations."""

from statistics import mean


def hit_at_k(expected, ranked, k):
    if k < 1:
        raise ValueError("k must be positive")
    if not expected:
        return None
    return int(bool(set(expected).intersection(ranked[:k])))


def faithfulness_score(supported, total):
    if type(total) is not int or type(supported) is not int or not 0 <= supported <= total:
        raise ValueError("Invalid claim counts")
    return supported / total if total else None


def summarize(rows):
    summary = {
        "questions": len(rows),
        "generation_errors": sum(r["status"] == "generation_error" for r in rows),
        "judge_errors": sum(r["status"] == "judge_error" for r in rows),
        "refusals": sum(r["status"] == "refused" for r in rows),
    }
    for key in ("hit_at_1", "hit_at_3", "hit_at_5", "faithfulness", "refusal_accuracy",
                "retrieval_time_ms", "generation_time_ms"):
        values = [float(r[key]) for r in rows if r.get(key) not in (None, "")]
        summary[key] = {"mean": mean(values) if values else None, "count": len(values)}
    return summary
