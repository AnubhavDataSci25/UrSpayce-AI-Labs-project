"""Compare five development configurations and evaluate the winner once."""

import argparse
import csv
import hashlib
import json
from statistics import mean
from time import perf_counter, sleep

from evaluation.faithfulness import PROMPT
from evaluation.metrics import hit_at_k, summarize
from evaluation.run_evaluation import FIELDS, RESULTS, development_questions, evaluate_question
from scripts.build_index import build_document_index
from src import config
from src.generator import SYSTEM_PROMPT, create_client
from src.retriever import retrieve
from src.vector_store import load_index


# E05 repeats E02. Each tuple is (chunk size, overlap, number of passages).
SETTINGS = {
    "E01": (500, 100, 1), "E02": (500, 100, 3), "E03": (500, 100, 5),
    "E04": (300, 60, 3), "E06": (1000, 200, 3),
}
OUTPUT = RESULTS / "experiments"


def index_path(size, overlap):
    if (size, overlap) == (500, 100):
        return config.INDEX_DIR
    return config.INDEX_DIR / f"{size}_{overlap}"


def prepare_indexes():
    for size, overlap in ((300, 60), (1000, 200)):
        build_document_index(index_path(size, overlap), size, overlap)


def search(sample, setting):
    size, overlap, _ = setting
    start = perf_counter()
    chunks = retrieve(sample["question"], 5, index_dir=index_path(size, overlap))
    return {"retrieved_chunks": chunks, "retrieval_time_ms": round((perf_counter() - start) * 1000, 2)}


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def save_rows(path, rows):
    temp = path.with_suffix(".csv.tmp")
    with temp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def input_fingerprint(samples):
    """Hash logical inputs so checkout line endings do not invalidate saved runs."""
    baseline = json.loads((RESULTS / "baseline_summary.json").read_text())
    for key, value in (("generation_model", config.GENERATION_MODEL),
                       ("judge_model", config.JUDGE_MODEL), ("temperature", config.LLM_TEMPERATURE),
                       ("top_k", 3), ("split", "development")):
        if baseline[key] != value:
            raise ValueError(f"Baseline mismatch: {key}")
    inputs = [SYSTEM_PROMPT, PROMPT, SETTINGS, baseline, samples]
    for path in (RESULTS / "baseline_results.csv", config.DATA_DIR / "evaluation_dataset.csv",
                 config.DATA_DIR / "test_question_ids.csv"):
        inputs.append(path.read_text(encoding="utf-8-sig"))
    for size, overlap in sorted({setting[:2] for setting in SETTINGS.values()}):
        directory = index_path(size, overlap)
        _, meta = load_index(directory)
        if (meta["chunk_size"], meta["chunk_overlap"], meta["embedding_model"]) != (
                size, overlap, config.EMBEDDING_MODEL):
            raise ValueError(f"Wrong index settings at {directory}")
        # load_index already verifies the binary. Equivalent CPU rebuilds can
        # differ in floating-point bytes while retaining the same source text.
        inputs.append({key: value for key, value in meta.items() if key != "index_sha256"})
    return hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()


def check_inputs(samples):
    fingerprint = input_fingerprint(samples)
    signature = OUTPUT / "inputs.sha256"
    if signature.exists():
        if signature.read_text().strip() != fingerprint:
            raise ValueError("Experiment inputs changed. Archive results/experiments before a new study.")
        return
    signature.write_text(fingerprint + "\n", encoding="ascii")


def run_split(samples, settings, client, *, test=False):
    """Checkpoint every request pair and resume without re-scoring completed rows."""
    paths = {name: OUTPUT / ("held_out.csv" if test else f"{name}.csv") for name in settings}
    cache = {}
    for name, path in paths.items():
        if not test and name == "E02":
            path = RESULTS / "baseline_results.csv"
        rows = read_rows(path) if path.exists() else []
        cache[name] = {r["question_id"]: r for r in rows}
        ids = [s["question_id"] for s in samples]
        if len(rows) != len(cache[name]) or not set(cache[name]).issubset(ids):
            raise ValueError(f"Invalid saved question IDs in {path}")
        if not test and name == "E02" and list(cache[name]) != ids:
            raise ValueError("Baseline questions differ from development split")
    next_start = 0
    for sample in samples:
        qid = sample["question_id"]
        for name, setting in settings.items():
            if qid in cache[name]:
                continue
            retrieval = search(sample, setting)
            sleep(max(0, next_start - perf_counter()))
            row = evaluate_question(sample, client, context_size=setting[2], retrieval=retrieval)
            next_start = perf_counter() + 6.2
            print(name, qid, row["status"], row.get("error", ""), flush=True)
            if row.get("error") in ("HTTP 429", "HTTP 401", "HTTP 403"):
                raise SystemExit("API limit or credentials blocked progress. Resume with the same command.")
            cache[name][qid] = {field: row.get(field, "") for field in FIELDS}
            save_rows(paths[name], list(cache[name].values()))
    return {name: [rows[q["question_id"]] for q in samples] for name, rows in cache.items()}


def retrieval_checks(samples):
    """Measure local coverage even when API access is unavailable."""
    checks = []
    for sample in samples:
        searches = {}
        for name, setting in SETTINGS.items():
            size, overlap, k = setting
            if size not in searches:
                searches[size] = search(sample, setting)["retrieved_chunks"]
            chunks = searches[size][:k]
            docs = [c["document_id"] for c in chunks]
            expected = set(filter(None, sample["expected_doc_ids"].split(";")))
            checks.append({
                "experiment": name, "question_id": sample["question_id"],
                "top_k": k, "chunk_size": size, "overlap": overlap,
                "chunk_ids": ";".join(c["chunk_id"] for c in chunks),
                "hit_at_k": hit_at_k(expected, docs, k),
                "all_sources": int(expected.issubset(docs)) if expected else None,
            })
    save_rows(OUTPUT / "retrieval.csv", checks)


def comparison(name, rows, split="development"):
    size, overlap, k = SETTINGS[name]
    metrics = summarize(rows)
    answerable = [r for r in rows if r["expected_doc_ids"]]
    complete = 0
    all_sources = 0
    for row in answerable:
        expected = set(row["expected_doc_ids"].split(";"))
        all_sources += expected.issubset(row["ranked_doc_ids"].split(";")[:k])
        if (row.get("faithfulness") not in ("", None) and float(row["faithfulness"]) == 1
                and expected.issubset(row["sources"].split(";"))):
            complete += 1
    times = [float(r["retrieval_time_ms"]) + float(r["generation_time_ms"])
             for r in rows if r.get("generation_time_ms") not in (None, "")]
    return {
        "experiment": name, "split": split, "top_k": k, "chunk_size": size, "overlap": overlap,
        "complete": len(rows) == (30 if split == "development" else 10),
        "questions": len(rows), "answerable": len(answerable),
        "hit_at_k": metrics[f"hit_at_{k}"]["mean"],
        "all_sources_retrieved": all_sources, "fully_supported_with_sources": complete,
        "faithfulness": metrics["faithfulness"]["mean"], "scored": metrics["faithfulness"]["count"],
        "refusal_accuracy": metrics["refusal_accuracy"]["mean"],
        "refusals": metrics["refusals"], "generation_errors": metrics["generation_errors"],
        "judge_errors": metrics["judge_errors"], "avg_latency_ms": mean(times) if times else None,
    }


def progress_summary():
    """Report partial API coverage separately from full local retrieval checks."""
    summaries = []
    for name in SETTINGS:
        path = RESULTS / "baseline_results.csv" if name == "E02" else OUTPUT / f"{name}.csv"
        if path.exists():
            summaries.append(comparison(name, read_rows(path)))
    if (OUTPUT / "held_out.csv").exists():
        name = (OUTPUT / "selected.txt").read_text().strip()
        summaries.append(comparison(name, read_rows(OUTPUT / "held_out.csv"), "test"))
    save_rows(RESULTS / "experiment_summary.csv", summaries)


def select_winner(summaries):
    def rank(row):
        return (row["fully_supported_with_sources"], row["refusal_accuracy"],
                row["faithfulness"], -row["avg_latency_ms"])

    candidates = [r for r in summaries if r["split"] == "development"]
    if (len(candidates) != len(SETTINGS) or {r["experiment"] for r in candidates} != set(SETTINGS)
            or any(r["questions"] != 30 or r["faithfulness"] is None
                   or r["refusal_accuracy"] is None for r in candidates)):
        raise ValueError("Complete all five development runs before selection")
    return max(candidates, key=rank)["experiment"]


def finish_report(summaries, winner):
    """Update the outcome after the test split completes, preserving the case reviews."""
    report = RESULTS / "failure_analysis.md"
    if not report.exists():
        return
    selected = next(r for r in summaries if r["split"] == "development" and r["experiment"] == winner)
    test = next(r for r in summaries if r["split"] == "test")
    if not test["complete"] or test["experiment"] != winner:
        raise ValueError("Final report requires the selected configuration's complete test split")

    def percent(value):
        return "N/A" if value is None else f"{value:.2%}"

    outcome = (
        f"**Selected {winner}** (K = {selected['top_k']}, {selected['chunk_size']} characters, "
        f"{selected['overlap']} overlap). It produced fully supported answers citing every "
        f"expected source for {selected['fully_supported_with_sources']} of "
        f"{selected['answerable']} answerable development questions. Mean development "
        f"faithfulness was {percent(selected['faithfulness'])}. On ten held-out questions, "
        f"Hit@{test['top_k']} was {percent(test['hit_at_k'])}, faithfulness averaged "
        f"{percent(test['faithfulness'])} over {test['scored']} scored answers, and refusal "
        f"accuracy was {percent(test['refusal_accuracy'])}. There were "
        f"{test['generation_errors']} generation errors and {test['judge_errors']} judge errors."
    )
    text = report.read_text(encoding="utf-8")
    start, end = "<!-- outcome -->", "<!-- /outcome -->"
    if start in text and end in text:
        before, rest = text.split(start, 1)
        after = rest.split(end, 1)[1]
        report.write_text(f"{before}{start}\n{outcome}\n{end}{after}", encoding="utf-8")


def held_out_questions():
    ids = {r["question_id"] for r in read_rows(config.DATA_DIR / "test_question_ids.csv")}
    samples = [r for r in read_rows(config.DATA_DIR / "evaluation_dataset.csv")
               if r["question_id"] in ids]
    if len(samples) != 10 or len({s["question_id"] for s in samples}) != 10:
        raise ValueError("Invalid test split")
    return samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retrieve-only", action="store_true", help="Local development coverage only")
    args = parser.parse_args()
    OUTPUT.mkdir(exist_ok=True)
    if any(not (index_path(size, overlap) / file).exists()
           for size, overlap in ((300, 60), (1000, 200))
           for file in ("metadata.json", "index.faiss")):
        prepare_indexes()
    samples = development_questions()
    check_inputs(samples)
    if not (OUTPUT / "retrieval.csv").exists():
        retrieval_checks(samples)
    if args.retrieve_only:
        return
    with create_client() as client:
        try:
            runs = run_split(samples, SETTINGS, client)
        except SystemExit:
            progress_summary()
            raise
        summaries = [comparison(name, rows) for name, rows in runs.items()]
        winner = select_winner(summaries)
        lock = OUTPUT / "selected.txt"
        if lock.exists() and lock.read_text().strip() != winner:
            raise ValueError("Development selection changed after the test split was unlocked")
        lock.write_text(winner + "\n", encoding="ascii")
        print("Selected", winner, flush=True)
        save_rows(RESULTS / "experiment_summary.csv", summaries)
        try:
            test = run_split(held_out_questions(), {winner: SETTINGS[winner]}, client, test=True)
        except SystemExit:
            progress_summary()
            raise
        summaries.append(comparison(winner, test[winner], "test"))
        save_rows(RESULTS / "experiment_summary.csv", summaries)
        finish_report(summaries, winner)


if __name__ == "__main__":
    main()
