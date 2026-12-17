import pymupdf
import pytest

from src.document_loader import load_pages


def test_text_cleanup(tmp_path):
    path = tmp_path / "example.txt"
    path.write_text("  One\t two\n\n three   ", encoding="utf-8-sig")
    assert load_pages(path) == [(1, "One two three")]


def test_pdf_with_blank_middle_page(tmp_path):
    path = tmp_path / "example.pdf"
    with pymupdf.open() as pdf:
        pdf.new_page().insert_text((72, 72), "First   page")
        pdf.new_page()
        pdf.new_page().insert_text((72, 72), "Third page")
        pdf.save(path)
    assert load_pages(path) == [(1, "First page"), (3, "Third page")]


@pytest.mark.parametrize("name,content", [
    ("empty.txt", b" \n"), ("invalid.txt", b"\xff"), ("broken.pdf", b"bad PDF"),
    ("other.csv", b"abc"),
])
def test_errors_identify_source(tmp_path, name, content):
    path = tmp_path / name
    path.write_bytes(content)
    with pytest.raises(ValueError, match=name):
        load_pages(path)
