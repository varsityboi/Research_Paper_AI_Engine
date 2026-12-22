import re
from pathlib import Path

import pymupdf4llm
from pydantic import BaseModel, Field

from src.config import settings


class PageDocument(BaseModel):
    """Our standard 'box' holding one cleaned PDF page + its citation metadata."""

    source: str = Field(..., description="PDF filename, e.g., attention_is_all_you_need.pdf")
    paper_id: str = Field(..., description="Clean identifier derived from filename")
    page_number: int = Field(..., ge=1, description="1-indexed page number for citations")
    text: str = Field(..., description="Cleaned Markdown content of this page")
    char_count: int = Field(..., ge=0)


def clean_markdown(text: str) -> str:
    """Fix common academic PDF extraction artifacts without breaking Markdown."""
    # Rejoin hyphenated line breaks: "trans-\nformer" -> "transformer"
    text = re.sub(r"(\w+)-\n(\w+)", r"\1\2", text)

    # Collapse 3+ blank lines down to 2 so paragraph breaks stay tidy
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def ingest_pdf(pdf_path: Path) -> list[PageDocument]:
    """Parse one PDF into a list of PageDocument objects (one per non-empty page)."""
    # page_chunks=True splits output page-by-page so we keep exact page numbers
    raw_pages = pymupdf4llm.to_markdown(str(pdf_path), page_chunks=True)

    documents: list[PageDocument] = []
    paper_id = pdf_path.stem  # filename without ".pdf"

    for page_idx, page_data in enumerate(raw_pages, start=1):
        cleaned = clean_markdown(page_data.get("text", ""))
        if not cleaned:
            continue  # Skip completely blank pages

        documents.append(
            PageDocument(
                source=pdf_path.name,
                paper_id=paper_id,
                page_number=page_idx,
                text=cleaned,
                char_count=len(cleaned),
            )
        )

    return documents


def ingest_directory(data_dir: Path | None = None) -> list[PageDocument]:
    """Scan data/ for all PDFs and parse every page."""
    folder = data_dir or settings.data_dir
    pdf_files = sorted(folder.glob("*.pdf"))

    if not pdf_files:
        raise FileNotFoundError(
            f"No PDF files found in '{folder.resolve()}'. "
            "Drop at least one PDF into data/ and re-run."
        )

    all_pages: list[PageDocument] = []
    for pdf_path in pdf_files:
        pages = ingest_pdf(pdf_path)
        print(f"Loaded '{pdf_path.name}': {len(pages)} pages")
        all_pages.extend(pages)

    return all_pages


if __name__ == "__main__":
    pages = ingest_directory()
    print(f"\nTotal pages ingested: {len(pages)}")
    print("\n--- Preview of Page 1 ---")
    print(f"Source: {pages[0].source} | Page: {pages[0].page_number} | Chars: {pages[0].char_count}")
    print("-" * 50)
    print(pages[0].text[:800])