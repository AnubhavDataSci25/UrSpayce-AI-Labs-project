"""Read saved evaluations and reconstruct the context used by each run."""

import json
from pathlib import Path

import pandas as pd

from src import config
from src.document_loader import load_documents
from src.text_splitter import make_chunks


RESULTS = config.ROOT / "results"
SCORES = ["hit_at_1", "hit_at_3", "hit_at_5", "faithfulness", "refusal_accuracy",
          "retrieval_time_ms", "generation_time_ms"]


def read_table(path: Path, required):
    frame = pd.read_csv(path, keep_default_na=False)
    if frame.empty or not set(required).issubset(frame.columns):
        raise ValueError(f"Empty or incomplete results in {path.name}")
    return frame


def experiments():
    frame = read_table(RESULTS / "experiment_summary.csv", [
        "experiment", "split", "top_k", "chunk_size", "overlap", "complete",
        "questions", "hit_at_k", "faithfulness", "avg_latency_ms", "scored",
    ])
    frame = frame[frame["split"] == "development"].copy()
    for key in ("hit_at_k", "faithfulness", "avg_latency_ms"):
        frame[key] = pd.to_numeric(frame[key], errors="coerce")
    frame["progress"] = frame["complete"].astype(str).str.lower().map(
        {"true": "Complete", "false": "Partial"}
    )
    return frame


def saved_runs(summary):
    runs = {}
    baseline = RESULTS / "baseline_results.csv"
    if baseline.exists():
        runs["E02 · Baseline"] = (baseline, 3, 500, 100)
    for row in summary.itertuples():
        if row.experiment not in {"E01", "E03", "E04", "E06"}:
            continue
        path = RESULTS / "experiments" / f"{row.experiment}.csv"
        if path.exists():
            label = f"{row.experiment} · K={row.top_k} · {row.chunk_size} characters · {row.progress}"
            runs[label] = (path, int(row.top_k), int(row.chunk_size), int(row.overlap))
    return runs


def failure_reasons(row, k):
    reasons = []
    expected = set(filter(None, row["expected_doc_ids"].split(";")))
    retrieved = set(row["ranked_doc_ids"].split(";")[:k])
    if expected and expected.isdisjoint(retrieved):
        reasons.append("Retrieval miss")
    elif expected - retrieved:
        reasons.append("Missing comparison source")
    if row["status"] == "generation_error":
        reasons.append("Generation error")
    if row["status"] == "judge_error":
        reasons.append("Judge error")
    if row["status"] == "refused" and expected:
        reasons.append("Unexpected refusal")
    if row["refusal_accuracy"] == 0:
        reasons.append("Failed to refuse")
    if row["faithfulness"] < 1:
        reasons.append("Unsupported claims")
    if row["sources"] and expected - set(row["sources"].split(";")):
        reasons.append("Missing expected citation")
    return reasons


def questions(path, k):
    frame = read_table(path, SCORES + [
        "question_id", "question", "category", "reference_answer", "answer", "sources",
        "expected_doc_ids", "ranked_doc_ids", "ranked_chunk_ids", "similarity_scores",
        "status", "error", "judge_reason", "unsupported_claims",
    ])
    for key in SCORES:
        frame[key] = pd.to_numeric(frame[key], errors="coerce")
    frame["issues"] = [failure_reasons(row, k) for row in frame.to_dict("records")]
    return frame


def passages(row, k, size, overlap):
    """Match saved ranks to the correct chunking configuration without running FAISS."""
    folder = config.INDEX_DIR
    if (size, overlap) != (500, 100):
        folder = folder / f"{size}_{overlap}"
    path = folder / "metadata.json"
    if path.is_file():
        metadata = json.loads(path.read_text(encoding="utf-8"))
        if (metadata["chunk_size"], metadata["chunk_overlap"]) != (size, overlap):
            raise ValueError("Index settings differ from the saved evaluation")
        records = metadata["chunks"]
    else:
        # The saved ranks already identify the passages. No embedding model is needed.
        records = make_chunks(load_documents(config.DATA_DIR), size, overlap)
    chunks = {chunk["chunk_id"]: chunk for chunk in records}
    ids = row["ranked_chunk_ids"].split(";")[:k]
    scores = row["similarity_scores"].split(";")[:k]
    return [{**chunks[key], "similarity_score": float(score)}
            for key, score in zip(ids, scores, strict=True)]
