
import pymupdf

from rag_assistant.config import settings
from rag_assistant.ingestion.indexer import index_pdf
from rag_assistant.generation.answer_generator import generate_answer


def test_rag_end_to_end(tmp_path, monkeypatch):
    """Test PDF ingestion, retrieval, and local LLM generation."""

    # 1. Create a synthetic company report
    pdf_path = tmp_path / "company_report.pdf"

    with pymupdf.open() as document:
        page = document.new_page()
        page.insert_text(
            (72, 72),
            "The company reported revenue of 15 million euros in 2025."
        )
        document.save(pdf_path)

    # 2. Configure an isolated FAISS index
    index_path = tmp_path / "faiss_index"

    monkeypatch.setattr(
        settings,
        "VECTOR_STORE_PATH",
        index_path,
    )

    # 3. Index the document
    indexing_result = index_pdf(pdf_path, index_path)

    assert indexing_result["vectors_stored"] > 0

    # 4. Ask the RAG assistant a question
    result = generate_answer(
        "What was the company's revenue in 2025?"
    )

    # 5. Verify the response
    assert isinstance(result["answer"], str)
    assert result["answer"].strip()

    # 6. Verify supporting document metadata
    assert len(result["sources"]) >= 1
    assert result["sources"][0]["source"] == "company_report.pdf"
    assert result["sources"][0]["page"] == 1

    print("\nGenerated answer:")
    print(result["answer"])

    print("\nRetrieved sources:")
    print(result["sources"])
