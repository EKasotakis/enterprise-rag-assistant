
from fastapi.testclient import TestClient

from rag_assistant.api.main import app


client = TestClient(app)


def test_delete_document_success(monkeypatch):
    """Successful deletion returns the expected response."""

    def mock_delete(document_id):
        return {
            "document_id": document_id,
            "deleted": True,
            "vectors_removed": 3,
        }

    monkeypatch.setattr(
        "rag_assistant.api.main.delete_document",
        mock_delete,
    )

    response = client.delete("/documents/doc_001")

    assert response.status_code == 200
    assert response.json() == {
        "document_id": "doc_001",
        "deleted": True,
        "vectors_removed": 3,
    }


def test_delete_nonexistent_document(monkeypatch):
    """Missing documents should return HTTP 404."""

    def mock_delete(document_id):
        raise FileNotFoundError(
            f"Document not found: {document_id}"
        )

    monkeypatch.setattr(
        "rag_assistant.api.main.delete_document",
        mock_delete,
    )

    response = client.delete("/documents/missing_id")

    assert response.status_code == 404
    assert "not found" in response.json()["detail"].lower()


def test_delete_inconsistent_index(monkeypatch):
    """Index inconsistencies should return HTTP 409."""

    def mock_delete(document_id):
        raise ValueError(
            "The registry and FAISS index may be inconsistent."
        )

    monkeypatch.setattr(
        "rag_assistant.api.main.delete_document",
        mock_delete,
    )

    response = client.delete("/documents/doc_001")

    assert response.status_code == 409
    assert "inconsistent" in response.json()["detail"]
