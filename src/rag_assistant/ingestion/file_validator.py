
from pathlib import Path

from rag_assistant.config import settings


ALLOWED_EXTENSIONS = {".pdf", ".txt"}


def validate_upload(filename: str, content: bytes) -> None:
    """Validate an uploaded document's basic properties."""

    if not filename or not filename.strip():
        raise ValueError("Filename cannot be empty.")

    extension = Path(filename).suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise ValueError("Only PDF and TXT files are supported.")

    if not content:
        raise ValueError("Uploaded file is empty.")

    max_size = settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024

    if len(content) > max_size:
        raise ValueError(
            f"File exceeds the {settings.MAX_UPLOAD_SIZE_MB} MB limit."
        )

    if extension == ".pdf" and not content.startswith(b"%PDF-"):
        raise ValueError("Invalid PDF file signature.")
