
import pymupdf
import pytest

from rag_assistant.config import settings
from rag_assistant.ingestion.document_manager import (
    ingest_document,
    DuplicateDocumentError,
)
from rag_assistant.ingestion.document_registry import load_registry
from rag_assistant.retrieval.vector_store import (
    load_vector_store,
    search_documents,
)


@pytest.fixture
def isolated_environment(tmp_path, monkeypatch):
    """Keep test documents and FAISS indexes isolated."""

    monkeypatch.setattr(settings, "UPLOAD_DIR", tmp_path / "uploads")
    monkeypatch.setattr(
        settings, "VECTOR_STORE_PATH", tmp_path / "vector_store"
    )

    return tmp_path


def create_pdf(text: str) -> bytes:
    """Create a synthetic PDF in memory."""

    with pymupdf.open() as document:
        page = document.new_page()
        page.insert_text((72, 72), text)
        return document.tobytes()


def test_ingest_multiple_documents(isolated_environment):
    pdf1 = create_pdf(
        "Acme Corporation reported revenue of 15 million euros."
    )
    pdf2 = create_pdf(
        "Employees receive 25 days of annual leave."
    )

    result1 = ingest_document(pdf1, "financial_report.pdf")
    result2 = ingest_document(pdf2, "hr_policy.pdf")

    assert result1["document_id"] != result2["document_id"]
    assert result1["total_vectors"] == 1
    assert result2["total_vectors"] == 2

    registry = load_registry()
    assert len(registry) == 2

    store = load_vector_store()
    assert store.index.ntotal == 2

    results = search_documents(
        store,
        "How many days of annual leave do employees receive?",
        k=1,
    )

    assert results[0][0].metadata["source"] == "hr_policy.pdf"
    assert results[0][0].metadata["document_id"] == result2["document_id"]


def test_duplicate_document_rejected(isolated_environment):
    pdf = create_pdf("Company headquarters are in Luxembourg.")

    first = ingest_document(pdf, "first.pdf")

    with pytest.raises(DuplicateDocumentError):
        ingest_document(pdf, "second.pdf")

    registry = load_registry()
    assert len(registry) == 1

    store = load_vector_store()
    assert store.index.ntotal == first["total_vectors"]


def test_original_filename_preserved(isolated_environment):
    pdf = create_pdf("The company employs 120 people.")

    result = ingest_document(pdf, "employee_report.pdf")

    store = load_vector_store()
    documents = store.similarity_search("number of employees", k=1)

    assert documents[0].metadata["source"] == "employee_report.pdf"
    assert documents[0].metadata["document_id"] == result["document_id"]


def test_invalid_pdf_rejected(isolated_environment):
    with pytest.raises(Exception):
        ingest_document(b"not a valid PDF", "invalid.pdf")

    assert load_registry() == {}
    assert list(settings.UPLOAD_DIR.glob("*.pdf")) == []


def test_no_extractable_text(isolated_environment):
    with pymupdf.open() as document:
        document.new_page()
        empty_pdf = document.tobytes()

    with pytest.raises(ValueError, match="No extractable text"):
        ingest_document(empty_pdf, "empty.pdf")

    assert load_registry() == {}
