
import pymupdf

from rag_assistant.ingestion.indexer import index_pdf
from rag_assistant.retrieval.vector_store import (
    load_vector_store,
    search_documents,
)


def test_pdf_indexing_and_retrieval(tmp_path):
    """Test PDF ingestion through semantic retrieval."""

    # Create a synthetic PDF
    pdf_path = tmp_path / "company_report.pdf"

    with pymupdf.open() as document:
        page = document.new_page()
        page.insert_text(
            (72, 72),
            "The company reported revenue of 15 million euros in 2025.",
        )
        document.save(pdf_path)

    # Index the PDF
    index_path = tmp_path / "faiss_index"

    result = index_pdf(pdf_path, index_path)

    assert result["filename"] == "company_report.pdf"
    assert result["pages_indexed"] == 1
    assert result["chunks_created"] >= 1
    assert result["vectors_stored"] == result["chunks_created"]

    # Reload the persisted vector index
    store = load_vector_store(index_path)

    # Retrieve supporting information
    results = search_documents(
        store,
        "What was the company's revenue in 2025?",
        k=1,
    )

    assert len(results) == 1

    retrieved_document, score = results[0]

    # Verify retrieved content
    assert "15 million euros" in retrieved_document.page_content

    # Verify citation metadata
    assert retrieved_document.metadata["source"] == "company_report.pdf"
    assert retrieved_document.metadata["page"] == 1
    assert retrieved_document.metadata["chunk_id"]

    # Verify that FAISS returned a distance score
    assert isinstance(float(score), float)
    assert float(score) >= 0
