
import os
from pathlib import Path

from dotenv import load_dotenv

# Find the project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Load environment variables
load_dotenv(PROJECT_ROOT / ".env")


class Settings:
    """Central configuration for the RAG application."""

    APP_NAME = os.getenv(
        "APP_NAME", "Enterprise RAG Knowledge Assistant"
    )

    APP_ENV = os.getenv("APP_ENV", "development")
    LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")

    OLLAMA_BASE_URL = os.getenv(
        "OLLAMA_BASE_URL", "http://localhost:11434"
    )
    OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3:8b")

    EMBEDDING_MODEL = os.getenv(
        "EMBEDDING_MODEL",
        "sentence-transformers/all-MiniLM-L6-v2",
    )

    VECTOR_STORE_PATH = Path(
        os.getenv("VECTOR_STORE_PATH", "./data/vector_store")
    )

    UPLOAD_DIR = Path(
        os.getenv("UPLOAD_DIR", "./data/uploads")
    )

    MAX_UPLOAD_SIZE_MB = int(os.getenv("MAX_UPLOAD_SIZE_MB", "20"))
    CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
    CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "200"))
    RETRIEVAL_TOP_K = int(os.getenv("RETRIEVAL_TOP_K", "4"))


settings = Settings()
