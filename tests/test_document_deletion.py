
import pymupdf
import pytest

from rag_assistant.config import settings
from rag_assistant.ingestion.document_manager import (
    ingest_document,
    delete_document,
)
from rag_assistant.ingestion.document_registry import load_registry
from rag_assistant.retrieval.vector_store import load_vector_store


@pytest.fixture
def isolated_environment(tmp_path, monkeypatch):
    monkeypatch.setattr(
        settings, "UPLOAD_DIR", tmp_path / "uploads"
    )
    monkeypatch.setattr(
        settings, "VECTOR_STORE_PATH", tmp_path / "vector_store"
    )


def create_pdf(text: str) -> bytes:
    with pymupdf.open() as document:
        page = document.new_page()
        page.insert_text((72, 72), text)
        return document.tobytes()


def test_delete_preserves_other_documents(isolated_environment):
    first = ingest_document(
        create_pdf("Company revenue was 15 million euros."),
        "finance.pdf",
    )
    second = ingest_document(
        create_pdf("Employees receive 25 days of annual leave."),
        "hr.pdf",
    )

    result = delete_document(first["document_id"])

    assert result["deleted"] is True
    assert result["vectors_removed"] == 1

    registry = load_registry()
    assert first["document_id"] not in registry
    assert second["document_id"] in registry

    store = load_vector_store()
    assert store.index.ntotal == 1

    documents = store.similarity_search("annual leave", k=1)
    assert documents[0].metadata["source"] == "hr.pdf"


def test_delete_removes_stored_pdf(isolated_environment):
    result = ingest_document(
        create_pdf("The headquarters are in Luxembourg."),
        "headquarters.pdf",
    )

    registry = load_registry()
    stored_path = registry[result["document_id"]]["stored_path"]

    from pathlib import Path
    assert Path(stored_path).exists()

    delete_document(result["document_id"])

    assert not Path(stored_path).exists()


def test_delete_nonexistent_document(isolated_environment):
    with pytest.raises(FileNotFoundError):
        delete_document("nonexistent_id")
