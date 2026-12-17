"""Offline checks for the document collection and the fixed question split."""

import csv
from collections import Counter
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"


def read_rows(filename):
    with (DATA / filename).open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert all(None not in row and None not in row.values() for row in rows)
    return rows


def test_registry():
    docs = read_rows("document_registry.csv")
    assert len(docs) >= 20
    for key in ("document_id", "file_name", "source_url"):
        assert len({doc[key] for doc in docs}) == len(docs)
    folder = DATA / "documents"
    assert {p.name for p in folder.iterdir()} == {d["file_name"] for d in docs}
    assert (DATA / "COPYING").is_file()
    for doc in docs:
        assert all(value.strip() for value in doc.values())
        assert doc["source_url"].startswith("https://")
        assert doc["license"] == "BSD-3-Clause"
        path = folder / doc["file_name"]
        if path.suffix.lower() == ".txt":
            title, body = path.read_text(encoding="utf-8-sig").split("\n", 1)
            assert title == doc["title"] and body.strip()
        else:
            assert path.suffix.lower() == ".pdf" and path.stat().st_size > 0


def test_reference_links():
    ids = {doc["document_id"] for doc in read_rows("document_registry.csv")}
    questions = read_rows("evaluation_dataset.csv")
    assert len(questions) == len({q["question"] for q in questions}) == 40
    assert Counter(q["category"] for q in questions) == {
        "factual": 20, "conceptual": 10, "comparison": 5, "unanswerable": 5
    }
    covered = set()
    for row in questions:
        assert row["question"].strip()
        if row["category"] == "unanswerable":
            assert row["expected_doc_ids"] == row["reference_answer"] == ""
            continue
        sources = set(row["expected_doc_ids"].split(";"))
        assert sources <= ids and row["reference_answer"].strip()
        if row["category"] == "comparison":
            assert len(sources) >= 2
        covered.update(sources)
    assert covered == ids


def test_holdout():
    questions = read_rows("evaluation_dataset.csv")
    ids = {q["question_id"] for q in questions}
    assert ids == {f"Q{i:03}" for i in range(1, 41)}
    reserved = read_rows("test_question_ids.csv")
    held_out = {row["question_id"] for row in reserved}
    assert len(reserved) == len(held_out) == 10
    assert held_out < ids
    assert len(ids - held_out) == 30
    for split in (held_out, ids - held_out):
        assert len({q["category"] for q in questions if q["question_id"] in split}) == 4
