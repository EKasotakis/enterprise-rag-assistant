
from pathlib import Path

from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS

from rag_assistant.config import settings
from rag_assistant.embeddings.embedder import get_embedding_model


def create_vector_store(documents: list[Document]) -> FAISS:
    """Create a FAISS index from document chunks."""

    if not documents:
        raise ValueError("Cannot create an index from empty documents.")

    embeddings = get_embedding_model()

    return FAISS.from_documents(
        documents=documents,
        embedding=embeddings,
    )


def save_vector_store(
    vector_store: FAISS,
    path: str | Path | None = None,
) -> None:
    """Persist a FAISS index to disk."""

    store_path = Path(path or settings.VECTOR_STORE_PATH)
    store_path.mkdir(parents=True, exist_ok=True)

    vector_store.save_local(str(store_path))


def load_vector_store(
    path: str | Path | None = None,
) -> FAISS:
    """Load a previously saved FAISS index."""

    store_path = Path(path or settings.VECTOR_STORE_PATH)

    if not (store_path / "index.faiss").is_file():
        raise FileNotFoundError(
            f"No FAISS index found at {store_path}"
        )

    return FAISS.load_local(
        str(store_path),
        get_embedding_model(),
        allow_dangerous_deserialization=True,
    )


def search_documents(
    vector_store: FAISS,
    query: str,
    k: int | None = None,
) -> list[tuple[Document, float]]:
    """Retrieve matching chunks and their FAISS distance scores."""

    top_k = k if k is not None else settings.RETRIEVAL_TOP_K

    if top_k <= 0:
        raise ValueError("k must be greater than zero.")

    if not query.strip():
        raise ValueError("Query cannot be empty.")

    return vector_store.similarity_search_with_score(
        query,
        k=top_k,
    )




def add_documents_to_store(
    documents: list[Document],
    path: str | Path | None = None,
) -> int:
    """Add document chunks to an existing or new FAISS index."""

    if not documents:
        raise ValueError("Cannot index empty documents.")

    store_path = Path(path or settings.VECTOR_STORE_PATH)

    # Reuse the existing index when available
    if (store_path / "index.faiss").exists():
        vector_store = load_vector_store(store_path)
        vector_store.add_documents(documents)
    else:
        vector_store = create_vector_store(documents)

    # Persist the updated index
    save_vector_store(vector_store, store_path)

    return vector_store.index.ntotal
