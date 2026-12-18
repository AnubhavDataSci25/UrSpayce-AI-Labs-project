"""Run the Phase 4 development baseline with python -m evaluation.run_evaluation."""

import csv
import json
from time import perf_counter, sleep

from groq import APIError, APIStatusError

from evaluation.faithfulness import judge_answer
from evaluation.metrics import hit_at_k, summarize
from src import config
from src.generator import REFUSAL, create_client, generate_answer
from src.rag_pipeline import run_pipeline

RESULTS = config.ROOT / "results"
CONTEXT_SIZE = 3
FIELDS = (
    "question_id question category expected_doc_ids reference_answer ranked_doc_ids "
    "ranked_chunk_ids similarity_scores hit_at_1 hit_at_3 hit_at_5 answer sources "
    "total_claims supported_claims unsupported_claims judge_reason faithfulness "
    "refusal_accuracy retrieval_time_ms generation_time_ms generation_attempts "
    "judge_attempts status error"
).split()


def development_questions():
    with (config.DATA_DIR / "test_question_ids.csv").open(encoding="utf-8-sig", newline="") as f:
        held_out = {r["question_id"] for r in csv.DictReader(f)}
    with (config.DATA_DIR / "evaluation_dataset.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["question_id"] not in held_out]
    if len(held_out) != 10 or len(rows) != 30 or len({r["question_id"] for r in rows}) != 30:
        raise ValueError("Expected 30 development and 10 held-out questions")
    return rows


def call_with_retries(row, stage, function, *args):
    for attempt in range(1, 4):
        row[f"{stage}_attempts"] = attempt
        try:
            return function(*args)
        except (APIError, RuntimeError, ValueError) as exc:
            # The Phase 3 generator wraps SDK exceptions to keep CLI errors concise.
            error = exc.__cause__ if isinstance(exc.__cause__, APIError) else exc
            delay = 2 ** attempt
            if isinstance(error, APIStatusError):
                status = error.status_code
                message = f"HTTP {status}"
                retry = (
                    status == 429 or status >= 500
                    or getattr(error, "code", None) == "json_validate_failed"
                )
                if status == 429:
                    wait = error.response.headers.get("retry-after", "10")
                    delay = float(wait) if wait.replace(".", "", 1).isdigit() else 10
                    print(f"{stage} rate limit. Requested wait {delay:g}s, remaining daily "
                          f"requests {error.response.headers.get('x-ratelimit-remaining-requests', 'unknown')}",
                          flush=True)
            else:
                retry = True
                message = type(error).__name__ if isinstance(error, APIError) else str(error)
            if not retry or attempt == 3 or delay > 90:
                row.update(status=f"{stage}_error", error=message)
                return None
            sleep(delay)


def evaluate_question(sample, client, *, context_size=CONTEXT_SIZE, retrieval=None):
    row = dict(sample)
    question = row["question"]
    result = retrieval if retrieval is not None else run_pipeline(question, top_k=5, retrieve_only=True)
    ranked = result["retrieved_chunks"]
    ids = [chunk["document_id"] for chunk in ranked]
    expected = row["expected_doc_ids"].split(";") if row["expected_doc_ids"] else []
    row.update(
        ranked_doc_ids=";".join(ids),
        ranked_chunk_ids=";".join(c["chunk_id"] for c in ranked),
        similarity_scores=";".join(str(c["similarity_score"]) for c in ranked),
        retrieval_time_ms=result["retrieval_time_ms"],
    )
    for k in (1, 3, 5):
        row[f"hit_at_{k}"] = hit_at_k(expected, ids, k)

    context = ranked[:context_size]
    start = perf_counter()
    generated = call_with_retries(row, "generation", generate_answer, question, context, client)
    if generated is None:
        return row
    answer, sources = generated
    row.update(answer=answer, sources=";".join(sources),
               generation_time_ms=round((perf_counter() - start) * 1000, 2))
    if not expected:
        row["refusal_accuracy"] = int(answer == REFUSAL)
    if answer == REFUSAL:
        row.update(status="refused", total_claims=0, supported_claims=0, unsupported_claims="[]")
        return row
    judgment = call_with_retries(row, "judge", judge_answer, question, answer, context, client)
    if judgment is not None:
        row.update(judgment, status="success")
    return row


def main():
    if not config.JUDGE_MODEL:
        raise ValueError("Set JUDGE_MODEL in .env")
    samples = development_questions()
    RESULTS.mkdir(exist_ok=True)
    rows = []
    # Keep the last complete baseline available if a live run is interrupted.
    pending = RESULTS / "baseline_results.csv.tmp"
    with create_client() as client, pending.open(
        "w", encoding="utf-8", newline=""
    ) as output:
        writer = csv.DictWriter(output, fieldnames=FIELDS)
        writer.writeheader()
        for i, sample in enumerate(samples, 1):
            start = perf_counter()
            row = evaluate_question(sample, client)
            rows.append(row)
            writer.writerow(row)
            output.flush()
            print(f"{i}/{len(samples)} {row['question_id']} {row['status']}",
                  row.get("error", ""), flush=True)
            if i < len(samples):
                sleep(max(0, 6.2 - (perf_counter() - start)))
    summary = summarize(rows)
    summary.update(generation_model=config.GENERATION_MODEL, judge_model=config.JUDGE_MODEL,
                   top_k=CONTEXT_SIZE, temperature=config.LLM_TEMPERATURE, split="development")
    report = json.dumps(summary, indent=2)
    pending_summary = RESULTS / "baseline_summary.json.tmp"
    pending_summary.write_text(report + "\n", encoding="utf-8")
    pending.replace(RESULTS / "baseline_results.csv")
    pending_summary.replace(RESULTS / "baseline_summary.json")
    print(report)


if __name__ == "__main__":
    main()
