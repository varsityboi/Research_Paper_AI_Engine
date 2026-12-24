import re

from pydantic import BaseModel, Field

from src.config import settings
from src.ingest import PageDocument, ingest_directory

# Matches Markdown headings like "# Title" or "## **Abstract**"
HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")

# Split priority: biggest natural break first, raw characters only as a last resort
SEPARATORS = ["\n\n", "\n", ". ", " ", ""]


class Chunk(BaseModel):
    """A single searchable slice of a PDF page with full citation metadata."""

    chunk_id: str = Field(..., description="Deterministic ID, e.g., paper_p1_c0")
    source: str = Field(..., description="Original PDF filename")
    paper_id: str = Field(..., description="Clean identifier derived from filename")
    page_number: int = Field(..., ge=1, description="1-indexed page number")
    chunk_index: int = Field(..., ge=0, description="0-indexed order within the page")
    section_header: str = Field(default="Preamble", description="Nearest Markdown heading")
    text: str = Field(..., description="Chunk Markdown text")
    char_count: int = Field(..., ge=0)


def split_by_headers(
    text: str,
    start_header: str = "Preamble",
) -> tuple[list[tuple[str, str]], str]:
    """Split a page into (section_header, section_text) blocks.

    Keeps the heading line inside the text (like strip_headers=False) and returns
    the last active header so the next page can inherit it.
    """
    sections: list[tuple[str, str]] = []
    current_header = start_header
    buffer: list[str] = []

    for line in text.splitlines():
        match = HEADING_RE.match(line.strip())
        if match:
            content = "\n".join(buffer).strip()
            if content:
                sections.append((current_header, content))
            # Clean bold/italic markers PyMuPDF4LLM wraps around headings: "**Abstract**" -> "Abstract"
            current_header = match.group(2).strip("*_ \t") or current_header
            buffer = [line]
        else:
            buffer.append(line)

    content = "\n".join(buffer).strip()
    if content:
        sections.append((current_header, content))

    return sections, current_header


def _merge_splits(
    splits: list[str],
    chunk_size: int,
    chunk_overlap: int,
) -> list[str]:
    """Pack small pieces up to chunk_size while carrying tail overlap into the next chunk."""
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    for piece in splits:
        if not piece:
            continue

        if current and current_len + len(piece) > chunk_size:
            chunk_text = "".join(current).strip()
            if chunk_text:
                chunks.append(chunk_text)

            # Drop oldest pieces from the front until the next piece fits and tail stays near overlap
            while current and (
                current_len + len(piece) > chunk_size
                or (current_len > chunk_overlap and len(current) > 1)
            ):
                removed = current.pop(0)
                current_len -= len(removed)

        current.append(piece)
        current_len += len(piece)

    if current:
        chunk_text = "".join(current).strip()
        if chunk_text:
            chunks.append(chunk_text)

    return chunks


def recursive_split(
    text: str,
    chunk_size: int,
    chunk_overlap: int,
    separators: list[str] | None = None,
) -> list[str]:
    """Recursively break text down using SEPARATORS until every chunk fits chunk_size."""
    if chunk_overlap >= chunk_size:
        raise ValueError(
            f"chunk_overlap ({chunk_overlap}) must be smaller than chunk_size ({chunk_size})"
        )

    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    seps = SEPARATORS if separators is None else separators
    sep = seps[0]
    remaining_seps = seps[1:]

    # Base case: one giant unbroken string (no spaces/newlines) gets sliced directly
    if sep == "":
        step = chunk_size - chunk_overlap
        return [cleaned[i : i + chunk_size] for i in range(0, len(cleaned), step)]

    # If this separator isn't present, move down to the next finer separator
    if sep not in cleaned:
        return recursive_split(cleaned, chunk_size, chunk_overlap, remaining_seps)

    # Split while keeping the separator attached so we never lose periods or newlines
    raw_parts = cleaned.split(sep)
    parts = [p + sep for p in raw_parts[:-1]] + [raw_parts[-1]]

    final_chunks: list[str] = []
    good_splits: list[str] = []

    for part in parts:
        if len(part) <= chunk_size:
            good_splits.append(part)
        else:
            if good_splits:
                final_chunks.extend(_merge_splits(good_splits, chunk_size, chunk_overlap))
                good_splits = []
            # Only this oversized piece drops down to the next finer separator
            final_chunks.extend(
                recursive_split(part, chunk_size, chunk_overlap, remaining_seps)
            )

    if good_splits:
        final_chunks.extend(_merge_splits(good_splits, chunk_size, chunk_overlap))

    return final_chunks


def chunk_pages(
    pages: list[PageDocument],
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[Chunk]:
    """Convert PageDocuments into overlapping, heading-aware Chunk objects."""
    size = settings.chunk_size if chunk_size is None else chunk_size
    overlap = settings.chunk_overlap if chunk_overlap is None else chunk_overlap

    all_chunks: list[Chunk] = []
    active_header = "Preamble"
    last_paper_id: str | None = None

    for page in pages:
        # Reset heading memory whenever we move to a different paper
        if page.paper_id != last_paper_id:
            active_header = "Preamble"
            last_paper_id = page.paper_id

        sections, active_header = split_by_headers(page.text, start_header=active_header)
        chunk_idx = 0

        for header, section_text in sections:
            pieces = recursive_split(section_text, chunk_size=size, chunk_overlap=overlap)
            for piece in pieces:
                all_chunks.append(
                    Chunk(
                        chunk_id=f"{page.paper_id}_p{page.page_number}_c{chunk_idx}",
                        source=page.source,
                        paper_id=page.paper_id,
                        page_number=page.page_number,
                        chunk_index=chunk_idx,
                        section_header=header,
                        text=piece,
                        char_count=len(piece),
                    )
                )
                chunk_idx += 1

    return all_chunks


if __name__ == "__main__":
    pages = ingest_directory()
    chunks = chunk_pages(pages)

    if not chunks:
        print("No chunks created.")
        raise SystemExit(0)

    sizes = [c.char_count for c in chunks]
    print(f"\nPages in: {len(pages)} -> Chunks out: {len(chunks)}")
    print(f"Chunk sizes (chars): min={min(sizes)}, avg={sum(sizes) // len(sizes)}, max={max(sizes)}")

    print("\n--- First 3 Chunks ---")
    for c in chunks[:3]:
        print(
            f"\n[{c.chunk_id}] Source: {c.source} | Page: {c.page_number} "
            f"| Section: {c.section_header} | Chars: {c.char_count}"
        )
        print("-" * 50)
        print(c.text[:400])