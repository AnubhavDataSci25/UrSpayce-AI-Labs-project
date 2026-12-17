"""Extract selectable text from registered documents, preserving page numbers."""

import csv
from pathlib import Path

import pymupdf


def load_pages(path: Path) -> list[tuple[int, str]]:
    """Treat a text file as one page. Skip blank PDF pages without renumbering."""
    suffix = path.suffix.lower()
    if suffix not in {".pdf", ".txt"}:
        raise ValueError(f"Unsupported document: {path}")
    try:
        if suffix == ".txt":
            texts = [path.read_text(encoding="utf-8-sig")]
        else:
            with pymupdf.open(path) as pdf:
                texts = [page.get_text("text", sort=True) for page in pdf]
    except Exception as exc:
        raise ValueError(f"Cannot extract text from {path}: {exc}") from exc

    pages = [(n, " ".join(text.split())) for n, text in enumerate(texts, 1) if text.strip()]
    if not pages:
        raise ValueError(f"No extractable text in {path}")
    return pages


def load_documents(data_dir: Path):
    """Yield each registry entry and its pages in CSV order."""
    with (data_dir / "document_registry.csv").open(encoding="utf-8-sig", newline="") as file:
        seen = set()
        for row in csv.DictReader(file):
            doc_id = row["document_id"].strip()
            name = row["file_name"].strip()
            if not doc_id or doc_id in seen:
                raise ValueError(f"Missing or duplicate document ID for {name}")
            if not name or Path(name).name != name:
                raise ValueError(f"Invalid document filename for {doc_id}: {name}")
            seen.add(doc_id)
            yield doc_id, name, load_pages(data_dir / "documents" / name)
