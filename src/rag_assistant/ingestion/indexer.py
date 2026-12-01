
from pathlib import Path

from rag_assistant.ingestion.pdf_extractor import extract_pdf
from rag_assistant.ingestion.chunker import chunk_pages
from rag_assistant.retrieval.vector_store import (
    create_vector_store,
    save_vector_store,
)


def index_pdf(
    file_path: str | Path,
    index_path: str | Path | None = None,
) -> dict:
    """Extract, chunk, embed and index a PDF document."""

    file_path = Path(file_path)

    # Step 1: Extract text and page metadata
    pages = extract_pdf(file_path)

    if not pages:
        raise ValueError(
            "The PDF contains no extractable text."
        )

    # Step 2: Split pages into chunks
    chunks = chunk_pages(pages)

    if not chunks:
        raise ValueError(
            "No usable text chunks were generated."
        )

    # Step 3: Generate embeddings and create FAISS index
    vector_store = create_vector_store(chunks)

    # Step 4: Save the index
    save_vector_store(vector_store, index_path)

    return {
        "filename": file_path.name,
        "pages_indexed": len(pages),
        "chunks_created": len(chunks),
        "vectors_stored": vector_store.index.ntotal,
    }
