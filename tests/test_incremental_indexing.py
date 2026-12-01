
import pytest
from langchain_core.documents import Document

from rag_assistant.retrieval.vector_store import (
    add_documents_to_store,
    load_vector_store,
    search_documents,
)


@pytest.fixture
def sample_documents():
    first = Document(
        page_content="Acme Corporation reported revenue of 15 million euros.",
        metadata={
            "source": "financial_report.pdf",
            "page": 1,
            "chunk_id": "financial_001",
        },
    )

    second = Document(
        page_content="Employees receive 25 days of annual leave.",
        metadata={
            "source": "hr_policy.pdf",
            "page": 2,
            "chunk_id": "hr_001",
        },
    )

    return first, second


def test_incremental_indexing(tmp_path, sample_documents):
    index_path = tmp_path / "faiss_index"
    first, second = sample_documents

    # Create an index containing the first document
    count = add_documents_to_store([first], index_path)
    assert count == 1

    # Add a second document without replacing the first
    count = add_documents_to_store([second], index_path)
    assert count == 2

    # Reload the persisted index
    store = load_vector_store(index_path)
    assert store.index.ntotal == 2

    # Both documents must remain available
    documents = store.similarity_search(
        "company revenue and employee leave",
        k=2,
    )

    sources = {doc.metadata["source"] for doc in documents}

    assert sources == {"financial_report.pdf", "hr_policy.pdf"}


def test_retrieval_after_incremental_indexing(
    tmp_path,
    sample_documents,
):
    index_path = tmp_path / "faiss_index"
    first, second = sample_documents

    add_documents_to_store([first], index_path)
    add_documents_to_store([second], index_path)

    store = load_vector_store(index_path)

    results = search_documents(
        store,
        "How many days of annual leave do employees receive?",
        k=1,
    )

    assert results[0][0].metadata["source"] == "hr_policy.pdf"
    assert "25 days" in results[0][0].page_content


def test_empty_incremental_indexing(tmp_path):
    with pytest.raises(ValueError, match="empty"):
        add_documents_to_store(
            [],
            tmp_path / "faiss_index",
        )


def test_append_preserves_chunk_metadata(
    tmp_path,
    sample_documents,
):
    index_path = tmp_path / "faiss_index"
    first, second = sample_documents

    add_documents_to_store([first], index_path)
    add_documents_to_store([second], index_path)

    store = load_vector_store(index_path)

    documents = store.similarity_search(
        "employee annual leave",
        k=2,
    )

    metadata = {
        doc.metadata["source"]: doc.metadata
        for doc in documents
    }

    assert metadata["financial_report.pdf"]["chunk_id"] == "financial_001"
    assert metadata["hr_policy.pdf"]["chunk_id"] == "hr_001"
    assert metadata["hr_policy.pdf"]["page"] == 2
