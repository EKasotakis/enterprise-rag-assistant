
import pytest

from rag_assistant.ingestion.chunker import chunk_pages


@pytest.fixture
def sample_pages():
    return [
        {
            "source": "report.pdf",
            "page": 1,
            "text": "Revenue increased significantly. " * 50,
        },
        {
            "source": "report.pdf",
            "page": 2,
            "text": "Operating costs decreased. " * 50,
        },
    ]


def test_chunk_generation(sample_pages):
    chunks = chunk_pages(
        sample_pages,
        chunk_size=200,
        chunk_overlap=40,
    )

    assert len(chunks) > 2
    assert all(len(c.page_content) <= 200 for c in chunks)


def test_metadata_preservation(sample_pages):
    chunks = chunk_pages(
        sample_pages,
        chunk_size=200,
        chunk_overlap=40,
    )

    assert all(c.metadata["source"] == "report.pdf" for c in chunks)
    assert {c.metadata["page"] for c in chunks} == {1, 2}
    assert all("chunk_id" in c.metadata for c in chunks)


def test_stable_chunk_identifiers(sample_pages):
    first = chunk_pages(sample_pages, 200, 40)
    second = chunk_pages(sample_pages, 200, 40)

    assert [c.metadata["chunk_id"] for c in first] == [
        c.metadata["chunk_id"] for c in second
    ]


def test_empty_pages():
    pages = [
        {"source": "empty.pdf", "page": 1, "text": ""}
    ]

    assert chunk_pages(pages) == []


@pytest.mark.parametrize(
    "size,overlap",
    [
        (0, 0),
        (100, -1),
        (100, 100),
        (100, 150),
    ],
)
def test_invalid_chunk_settings(size, overlap):
    with pytest.raises(ValueError):
        chunk_pages([], size, overlap)
