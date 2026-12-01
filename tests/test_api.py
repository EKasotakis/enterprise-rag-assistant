
from fastapi.testclient import TestClient

from rag_assistant.api.main import app


client = TestClient(app)


def test_health_endpoint():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_empty_question():
    response = client.post(
        "/query",
        json={"question": "", "k": 4},
    )

    assert response.status_code == 422


def test_whitespace_question():
    response = client.post(
        "/query",
        json={"question": "   ", "k": 4},
    )

    assert response.status_code == 422


def test_invalid_retrieval_k():
    response = client.post(
        "/query",
        json={"question": "What is revenue?", "k": 0},
    )

    assert response.status_code == 422


def test_query_success(monkeypatch):
    def mock_generate_answer(question, k):
        return {
            "answer": "Revenue was 15 million euros [1].",
            "sources": [
                {
                    "id": 1,
                    "source": "report.pdf",
                    "page": 1,
                    "chunk_id": "test_chunk",
                    "score": 0.3,
                }
            ],
        }

    monkeypatch.setattr(
        "rag_assistant.api.main.generate_answer",
        mock_generate_answer,
    )

    response = client.post(
        "/query",
        json={"question": "What was revenue?", "k": 3},
    )

    assert response.status_code == 200
    assert response.json()["answer"] == "Revenue was 15 million euros [1]."
    assert response.json()["sources"][0]["source"] == "report.pdf"


def test_missing_index(monkeypatch):
    def mock_missing_index(question, k):
        raise FileNotFoundError("No index found")

    monkeypatch.setattr(
        "rag_assistant.api.main.generate_answer",
        mock_missing_index,
    )

    response = client.post(
        "/query",
        json={"question": "What is revenue?", "k": 4},
    )

    assert response.status_code == 404
