
import pytest
import pymupdf

from rag_assistant.ingestion.pdf_extractor import extract_pdf


@pytest.fixture
def sample_pdf(tmp_path):
    """Create a temporary two-page PDF for testing."""
    pdf_path = tmp_path / "sample.pdf"

    with pymupdf.open() as document:
        page1 = document.new_page()
        page1.insert_text((72, 72), "Company revenue increased in 2025.")

        page2 = document.new_page()
        page2.insert_text((72, 72), "Operating costs decreased in 2025.")

        document.save(pdf_path)

    return pdf_path


def test_extract_pdf(sample_pdf):
    pages = extract_pdf(sample_pdf)

    assert len(pages) == 2

    assert pages[0]["source"] == "sample.pdf"
    assert pages[0]["page"] == 1
    assert "Company revenue" in pages[0]["text"]

    assert pages[1]["page"] == 2
    assert "Operating costs" in pages[1]["text"]


def test_missing_pdf(tmp_path):
    with pytest.raises(FileNotFoundError):
        extract_pdf(tmp_path / "missing.pdf")


def test_invalid_extension(tmp_path):
    file_path = tmp_path / "document.txt"
    file_path.write_text("Example text")

    with pytest.raises(ValueError):
        extract_pdf(file_path)


def test_empty_pdf_page(tmp_path):
    pdf_path = tmp_path / "empty.pdf"

    with pymupdf.open() as document:
        document.new_page()
        document.save(pdf_path)

    assert extract_pdf(pdf_path) == []
