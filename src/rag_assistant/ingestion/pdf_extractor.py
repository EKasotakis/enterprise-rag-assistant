
from pathlib import Path

import pymupdf


def extract_pdf(file_path: str | Path) -> list[dict]:
    """Extract text and page metadata from a PDF."""

    file_path = Path(file_path)

    if not file_path.is_file():
        raise FileNotFoundError(
            f"PDF not found: {file_path}"
        )

    if file_path.suffix.lower() != ".pdf":
        raise ValueError("Expected a PDF file.")

    pages = []

    with pymupdf.open(file_path) as document:
        for page_number, page in enumerate(document, start=1):
            text = page.get_text("text").strip()

            if not text:
                continue

            pages.append({
                "source": file_path.name,
                "page": page_number,
                "text": text,
            })

    return pages
