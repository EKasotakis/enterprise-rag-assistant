
import hashlib
from pathlib import Path
from uuid import uuid4

from rag_assistant.config import settings
from rag_assistant.ingestion.pdf_extractor import extract_pdf
from rag_assistant.ingestion.chunker import chunk_pages
from rag_assistant.ingestion.document_registry import (
    load_registry,
    save_registry,
    find_duplicate,
)
from rag_assistant.retrieval.vector_store import (
    add_documents_to_store,
)
from rag_assistant.retrieval.vector_store import (
    load_vector_store,
    save_vector_store,
)


class DuplicateDocumentError(ValueError):
    """Raised when a document has already been indexed."""


def ingest_document(
    content: bytes,
    filename: str,
) -> dict:
    """Index a PDF and register its metadata."""

    if not filename.lower().endswith(".pdf"):
        raise ValueError("Only PDF ingestion is implemented.")

    file_hash = hashlib.sha256(content).hexdigest()

    registry = load_registry()
    existing_id = find_duplicate(registry, file_hash)

    if existing_id:
        raise DuplicateDocumentError(
            f"Document already indexed with ID: {existing_id}"
        )

    document_id = uuid4().hex

    upload_dir = Path(settings.UPLOAD_DIR)
    upload_dir.mkdir(parents=True, exist_ok=True)

    saved_path = upload_dir / f"{document_id}.pdf"

    # Reject obviously invalid PDFs before saving them
    if not content.startswith(b"%PDF-"):
        raise ValueError("Invalid PDF file signature.")

    try:
        saved_path.write_bytes(content)
        pages = extract_pdf(saved_path)

        if not pages:
            raise ValueError("No extractable text found in PDF.")

        # Use the original filename for citations
        for page in pages:
            page["source"] = filename

        chunks = chunk_pages(pages)

        # Associate each chunk with its parent document
        for chunk in chunks:
            chunk.metadata["document_id"] = document_id

        total_vectors = add_documents_to_store(chunks)

        registry[document_id] = {
            "filename": filename,
            "file_hash": file_hash,
            "stored_path": str(saved_path),
            "chunk_ids": [
                chunk.metadata["chunk_id"]
                for chunk in chunks
            ],
        }

        save_registry(registry)

        return {
            "document_id": document_id,
            "filename": filename,
            "pages_indexed": len(pages),
            "chunks_created": len(chunks),
            "total_vectors": total_vectors,
        }

    except Exception:
        saved_path.unlink(missing_ok=True)
        raise



def delete_document(document_id: str) -> dict:
    """Remove a document from FAISS and the registry."""

    registry = load_registry()

    if document_id not in registry:
        raise FileNotFoundError(
            f"Document not found: {document_id}"
        )

    metadata = registry[document_id]
    index_path = Path(settings.VECTOR_STORE_PATH)

    # Load the existing vector index
    store = load_vector_store(index_path)

    # Find the FAISS document-store IDs belonging to this document
    vector_ids = [
        vector_id
        for vector_id, document in store.docstore._dict.items()
        if document.metadata.get("document_id") == document_id
    ]

    if not vector_ids:
        raise ValueError(
            "No vectors found for this document. "
            "The registry and FAISS index may be inconsistent."
        )

    # Remove the document's vectors
    store.delete(ids=vector_ids)

    # Save the updated index
    save_vector_store(store, index_path)

    # Update the registry
    del registry[document_id]
    save_registry(registry)

    # Remove the stored PDF, if present
    saved_path = Path(metadata["stored_path"])
    saved_path.unlink(missing_ok=True)

    return {
        "document_id": document_id,
        "deleted": True,
        "vectors_removed": len(vector_ids),
    }
