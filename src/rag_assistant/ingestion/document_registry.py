
import json
from pathlib import Path

from rag_assistant.config import settings


def get_registry_path() -> Path:
    return Path(settings.UPLOAD_DIR).parent / "documents.json"


def load_registry() -> dict:
    """Load registered documents."""

    path = get_registry_path()

    if not path.exists():
        return {}

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def save_registry(registry: dict) -> None:
    """Persist document metadata."""

    path = get_registry_path()
    path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = path.with_suffix(".tmp")

    with temporary_path.open("w", encoding="utf-8") as file:
        json.dump(registry, file, indent=2)

    temporary_path.replace(path)


def find_duplicate(registry: dict, file_hash: str) -> str | None:
    """Return the document ID for an existing file hash."""

    for document_id, metadata in registry.items():
        if metadata["file_hash"] == file_hash:
            return document_id

    return None
