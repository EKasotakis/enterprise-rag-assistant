
from functools import lru_cache

from langchain_huggingface import HuggingFaceEmbeddings

from rag_assistant.config import settings


@lru_cache(maxsize=2)
def get_embedding_model(
    model_name: str | None = None,
) -> HuggingFaceEmbeddings:
    """Load and cache a local sentence-transformer model."""

    selected_model = model_name or settings.EMBEDDING_MODEL

    return HuggingFaceEmbeddings(
        model_name=selected_model,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
