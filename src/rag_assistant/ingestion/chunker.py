
import hashlib

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag_assistant.config import settings


def chunk_pages(
    pages: list[dict],
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[Document]:
    """Split pages into chunks while preserving metadata."""

    size = chunk_size if chunk_size is not None else settings.CHUNK_SIZE
    overlap = (
        chunk_overlap
        if chunk_overlap is not None
        else settings.CHUNK_OVERLAP
    )

    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError("Invalid chunk size or overlap.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=size,
        chunk_overlap=overlap,
    )

    chunks = []

    for page in pages:
        source = page["source"]
        page_number = page["page"]
        text = page["text"]

        if not text.strip():
            continue

        documents = splitter.create_documents(
            [text],
            metadatas=[{
                "source": source,
                "page": page_number,
            }],
        )

        for index, document in enumerate(documents):
            identifier = (
                f"{source}:{page_number}:{index}:{document.page_content}"
            )

            chunk_id = hashlib.sha256(
                identifier.encode("utf-8")
            ).hexdigest()

            document.metadata["chunk_id"] = chunk_id
            chunks.append(document)

    return chunks
