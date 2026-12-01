
import pytest
from fastapi.testclient import TestClient

from rag_assistant.api.main import app
from rag_assistant.config import settings
from rag_assistant.ingestion.document_registry import save_registry


client = TestClient(app)


@pytest.fixture
def isolated_registry(tmp_path, monkeypatch):
    """Use a temporary document registry."""

    monkeypatch.setattr(
        settings,
        "UPLOAD_DIR",
        tmp_path / "uploads",
    )

    return tmp_path


def test_list_empty_documents(isolated_registry):
    response = client.get("/documents")

    assert response.status_code == 200
    assert response.json() == {
        "count": 0,
        "documents": [],
    }


def test_list_multiple_documents(isolated_registry):
    registry = {
        "doc_001": {
            "filename": "financial_report.pdf",
            "file_hash": "hash_001",
            "chunk_ids": ["chunk_001", "chunk_002"],
        },
        "doc_002": {
            "filename": "hr_policy.pdf",
            "file_hash": "hash_002",
            "chunk_ids": ["chunk_003"],
        },
    }

    save_registry(registry)

    response = client.get("/documents")

    assert response.status_code == 200

    data = response.json()

    assert data["count"] == 2

    documents = {
        doc["document_id"]: doc
        for doc in data["documents"]
    }

    assert documents["doc_001"]["filename"] == "financial_report.pdf"
    assert documents["doc_001"]["chunk_count"] == 2

    assert documents["doc_002"]["filename"] == "hr_policy.pdf"
    assert documents["doc_002"]["chunk_count"] == 1


def test_document_listing_does_not_expose_internal_paths(
    isolated_registry,
):
    registry = {
        "doc_001": {
            "filename": "report.pdf",
            "file_hash": "secret_hash",
            "stored_path": "C:/private/documents/report.pdf",
            "chunk_ids": ["chunk_001"],
        }
    }

    save_registry(registry)

    response = client.get("/documents")

    assert response.status_code == 200

    document = response.json()["documents"][0]

    assert "stored_path" not in document
    assert "file_hash" not in document
    assert "chunk_ids" not in document
 