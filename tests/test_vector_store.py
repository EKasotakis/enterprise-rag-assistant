
import pytest
from langchain_core.documents import Document

from rag_assistant.retrieval.vector_store import (
    create_vector_store,
    save_vector_store,
    load_vector_store,
    search_documents,
)


@pytest.fixture
def sample_documents():
    return [
        Document(
            page_content="The company reported revenue of 15 million euros in 2025.",
            metadata={
                "source": "financial_report.pdf",
                "page": 1,
                "chunk_id": "chunk_001",
            },
        ),
        Document(
            page_content="Employees receive 25 days of annual leave.",
            metadata={
                "source": "hr_policy.pdf",
                "page": 3,
                "chunk_id": "chunk_002",
            },
        ),
        Document(
            page_content="The IT department manages cybersecurity and network infrastructure.",
            metadata={
                "source": "it_policy.pdf",
                "page": 2,
                "chunk_id": "chunk_003",
            },
        ),
    ]


@pytest.fixture(scope="module")
def embedding_store():
    documents = [
        Document(page_content="Revenue was 15 million euros."),
        Document(page_content="Employees receive annual leave."),
        Document(page_content="IT manages cybersecurity."),
    ]
    return create_vector_store(documents)


def test_create_vector_store(embedding_store):
    assert embedding_store.index.ntotal == 3


def test_semantic_retrieval(embedding_store):
    results = search_documents(
        embedding_store,
        "How much revenue did the company generate?",
        k=1,
    )

    assert len(results) == 1
    assert "Revenue" in results[0][0].page_content


def test_metadata_preservation(sample_documents):
    store = create_vector_store(sample_documents)

    results = search_documents(
        store,
        "How many annual leave days do employees receive?",
        k=1,
    )

    assert results[0][0].metadata["source"] == "hr_policy.pdf"
    assert results[0][0].metadata["page"] == 3
    assert results[0][0].metadata["chunk_id"] == "chunk_002"


def test_save_and_load(sample_documents, tmp_path):
    store = create_vector_store(sample_documents)
    index_path = tmp_path / "faiss_index"

    save_vector_store(store, index_path)

    assert (index_path / "index.faiss").exists()
    assert (index_path / "index.pkl").exists()

    loaded_store = load_vector_store(index_path)

    assert loaded_store.index.ntotal == 3

    results = search_documents(
        loaded_store,
        "What was the company revenue?",
        k=1,
    )

    assert results[0][0].metadata["source"] == "financial_report.pdf"


def test_empty_documents():
    with pytest.raises(ValueError):
        create_vector_store([])


def test_missing_index(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_vector_store(tmp_path / "missing")


@pytest.mark.parametrize("query,k", [
    ("", 1),
    ("   ", 1),
    ("Valid question", 0),
    ("Valid question", -1),
])
def test_invalid_search(embedding_store, query, k):
    with pytest.raises(ValueError):
        search_documents(embedding_store, query, k)
