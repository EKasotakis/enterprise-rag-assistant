
import pytest

from rag_assistant.ingestion.file_validator import validate_upload
from rag_assistant.config import settings


def test_valid_pdf():
    validate_upload(
        "report.pdf",
        b"%PDF-1.7\nexample content",
    )


def test_valid_txt():
    validate_upload(
        "notes.txt",
        b"Example company policy.",
    )


@pytest.mark.parametrize(
    "filename",
    ["", "   "],
)
def test_empty_filename(filename):
    with pytest.raises(ValueError, match="Filename"):
        validate_upload(filename, b"content")


@pytest.mark.parametrize(
    "filename",
    ["malware.exe", "archive.zip", "image.png"],
)
def test_unsupported_extension(filename):
    with pytest.raises(ValueError, match="Only PDF and TXT"):
        validate_upload(filename, b"content")


def test_empty_file():
    with pytest.raises(ValueError, match="empty"):
        validate_upload("report.pdf", b"")


def test_invalid_pdf_signature():
    with pytest.raises(ValueError, match="signature"):
        validate_upload(
            "report.pdf",
            b"This is not a PDF.",
        )


def test_file_size_limit(monkeypatch):
    monkeypatch.setattr(settings, "MAX_UPLOAD_SIZE_MB", 1)

    oversized_content = b"A" * (1024 * 1024 + 1)

    with pytest.raises(ValueError, match="exceeds"):
        validate_upload("notes.txt", oversized_content)


def test_exact_size_limit(monkeypatch):
    monkeypatch.setattr(settings, "MAX_UPLOAD_SIZE_MB", 1)

    content = b"A" * (1024 * 1024)

    validate_upload("notes.txt", content)
