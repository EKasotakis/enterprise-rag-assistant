
from pathlib import Path

import pymupdf

from rag_assistant.config import settings
from rag_assistant.ingestion.indexer import index_pdf


def main():
    """Create and index a synthetic company document."""

    pdf_path = Path("data/sample_company_report.pdf")

    pdf_path.parent.mkdir(parents=True, exist_ok=True)

    with pymupdf.open() as document:
        page = document.new_page()

        page.insert_text(
            (72, 72),
            "Acme Corporation reported revenue of 15 million euros in 2025."
        )

        page.insert_text(
            (72, 100),
            "The company employs 120 people across three European offices."
        )

        page.insert_text(
            (72, 128),
            "Its headquarters are located in Luxembourg."
        )

        document.save(pdf_path)

    result = index_pdf(
        pdf_path,
        settings.VECTOR_STORE_PATH,
    )

    print("Indexing completed:")
    print(result)


if __name__ == "__main__":
    main()
