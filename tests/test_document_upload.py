
import pymupdf
import pytest
from fastapi.testclient import TestClient

from rag_assistant.api.main import app
from rag_assistant.config import settings


client = TestClient(app)


@pytest.fixture
def upload_environment(tmp_path, monkeypatch):
    """Isolate uploads and indexes from real application data."""

    upload_dir = tmp_path / "uploads"
    index_dir = tmp_path / "vector_store"

    monkeypatch.setattr(settings, "UPLOAD_DIR", upload_dir)
    monkeypatch.setattr(settings, "VECTOR_STORE_PATH", index_dir)

    return upload_dir, index_dir


@pytest.fixture
def sample_pdf():
    """Generate a valid PDF entirely in memory."""

    with pymupdf.open() as document:
        page = document.new_page()
        page.insert_text((72, 72), "Company revenue was 15 million euros.")
        return document.tobytes()



def test_upload_pdf_success(
    upload_environment,
    sample_pdf,
    monkeypatch,
):
    def mock_ingest_document(content, filename):
        return {
            "document_id": "test_document_001",
            "filename": filename,
            "pages_indexed": 1,
            "chunks_created": 1,
            "total_vectors": 1,
        }

    monkeypatch.setattr(
        "rag_assistant.api.main.ingest_document",
        mock_ingest_document,
    )

    response = client.post(
        "/documents/upload",
        files={
            "file": (
                "report.pdf",
                sample_pdf,
                "application/pdf",
            )
        },
    )

    assert response.status_code == 201

    data = response.json()

    assert data["document_id"] == "test_document_001"
    assert data["filename"] == "report.pdf"
    assert data["pages_indexed"] == 1
    assert data["chunks_created"] == 1
    assert data["total_vectors"] == 1



def test_reject_unsupported_file(upload_environment):
    response = client.post(
        "/documents/upload",
        files={"file": ("malware.exe", b"test", "application/octet-stream")},
    )

    assert response.status_code == 400


def test_reject_empty_file(upload_environment):
    response = client.post(
        "/documents/upload",
        files={"file": ("empty.pdf", b"", "application/pdf")},
    )

    assert response.status_code == 400


def test_reject_invalid_pdf(upload_environment):
    response = client.post(
        "/documents/upload",
        files={"file": ("fake.pdf", b"not a pdf", "application/pdf")},
    )

    assert response.status_code == 400



def test_reject_duplicate_document(
    upload_environment,
    sample_pdf,
    monkeypatch,
):
    from rag_assistant.ingestion.document_manager import (
        DuplicateDocumentError,
    )

    def mock_duplicate(content, filename):
        raise DuplicateDocumentError(
            "Document already indexed"
        )

    monkeypatch.setattr(
        "rag_assistant.api.main.ingest_document",
        mock_duplicate,
    )

    response = client.post(
        "/documents/upload",
        files={
            "file": (
                "report.pdf",
                sample_pdf,
                "application/pdf",
            )
        },
    )

    assert response.status_code == 409
    assert "already indexed" in response.json()["detail"]



def test_reject_txt_until_supported(upload_environment):
    response = client.post(
        "/documents/upload",
        files={"file": ("notes.txt", b"Example text", "text/plain")},
    )

    assert response.status_code == 400



def test_indexing_failure_propagates(
    upload_environment,
    sample_pdf,
    monkeypatch,
):
    def mock_failed_ingestion(content, filename):
        raise RuntimeError("Simulated indexing failure")

    monkeypatch.setattr(
        "rag_assistant.api.main.ingest_document",
        mock_failed_ingestion,
    )

    with pytest.raises(
        RuntimeError,
        match="Simulated indexing failure",
    ):
        client.post(
            "/documents/upload",
            files={
                "file": (
                    "report.pdf",
                    sample_pdf,
                    "application/pdf",
                )
            },
        )

