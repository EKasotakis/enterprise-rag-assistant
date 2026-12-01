
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from rag_assistant.ingestion.document_registry import load_registry
from rag_assistant.config import settings
from rag_assistant.generation.answer_generator import generate_answer
from pathlib import Path
from uuid import uuid4

from fastapi import File, UploadFile

from rag_assistant.ingestion.file_validator import validate_upload
from rag_assistant.ingestion.indexer import index_pdf

from rag_assistant.ingestion.document_manager import (
    ingest_document,
    DuplicateDocumentError,
)
from rag_assistant.ingestion.document_manager import delete_document


app = FastAPI(
    title=settings.APP_NAME,
    version="0.1.0",
    description="Enterprise RAG Knowledge Assistant API",
)


class QueryRequest(BaseModel):
    question: str = Field(min_length=1)
    k: int = Field(default=4, ge=1, le=20)


class SourceResponse(BaseModel):
    id: int
    source: str
    page: int
    chunk_id: str
    score: float
    text: str = ""


class QueryResponse(BaseModel):
    answer: str
    sources: list[SourceResponse]


@app.get("/health")
def health_check():
    """Verify that the API process is running."""
    return {
        "status": "ok",
        "service": settings.APP_NAME,
    }


@app.post("/query", response_model=QueryResponse)
def query_documents(request: QueryRequest):
    """Answer a question using indexed documents."""

    if not request.question.strip():
        raise HTTPException(
            status_code=422,
            detail="Question cannot be empty.",
        )

    try:
        result = generate_answer(
            question=request.question,
            k=request.k,
        )
        return result

    except FileNotFoundError:
        raise HTTPException(
            status_code=404,
            detail="No document index found. Upload and index a document first.",
        )




@app.post("/documents/upload", status_code=201)
async def upload_document(file: UploadFile = File(...)):
    """Upload a PDF and add it to the existing document index."""

    filename = file.filename or ""

    max_bytes = settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024
    content = await file.read(max_bytes + 1)
    await file.close()

    try:
        validate_upload(filename, content)
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    if Path(filename).suffix.lower() != ".pdf":
        raise HTTPException(
            status_code=400,
            detail="TXT ingestion is not implemented yet.",
        )

    try:
        return ingest_document(content, filename)

    except DuplicateDocumentError as exc:
        raise HTTPException(
            status_code=409,
            detail=str(exc),
        ) from exc

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc



@app.get("/documents")
def list_documents():
    """Return all registered documents."""

    registry = load_registry()

    documents = []

    for document_id, metadata in registry.items():
        documents.append({
            "document_id": document_id,
            "filename": metadata["filename"],
            "chunk_count": len(metadata["chunk_ids"]),
        })

    return {
        "count": len(documents),
        "documents": documents,
    }



@app.delete("/documents/{document_id}")
def delete_document_endpoint(document_id: str):
    """Delete an indexed document and its embeddings."""

    try:
        result = delete_document(document_id)
        return result

    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=404,
            detail=str(exc),
        ) from exc

    except ValueError as exc:
        raise HTTPException(
            status_code=409,
            detail=str(exc),
        ) from exc
