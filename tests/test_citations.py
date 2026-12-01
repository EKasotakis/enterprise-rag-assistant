
from langchain_core.documents import Document
from langchain_core.messages import AIMessage

from rag_assistant.generation import answer_generator


def test_retrieved_citation_text(monkeypatch):
    """Verify that source citations include their evidence text."""

    document = Document(
        page_content="Acme Corporation employs 120 people.",
        metadata={
            "source": "company_report.pdf",
            "page": 2,
            "chunk_id": "chunk_001",
        },
    )

    monkeypatch.setattr(
        answer_generator,
        "load_vector_store",
        lambda: object(),
    )

    monkeypatch.setattr(
        answer_generator,
        "search_documents",
        lambda store, question, k: [(document, 0.25)],
    )

    class MockChatOllama:
        def __init__(self, **kwargs):
            pass

        def invoke(self, messages):
            return AIMessage(
                content="Acme Corporation employs 120 people [1]."
            )

    monkeypatch.setattr(
        answer_generator,
        "ChatOllama",
        MockChatOllama,
    )

    result = answer_generator.generate_answer(
        "How many employees does Acme Corporation have?"
    )

    assert result["sources"][0]["source"] == "company_report.pdf"
    assert result["sources"][0]["page"] == 2
    assert result["sources"][0]["chunk_id"] == "chunk_001"
    assert result["sources"][0]["score"] == 0.25
    assert result["sources"][0]["text"] == (
        "Acme Corporation employs 120 people."
    )
    assert "[1]" in result["answer"]
