from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Iterable, Iterator, List, Sequence, Optional

from slugify import slugify


def normalize_whitespace(text: str) -> str:
    """Collapse contiguous whitespace and normalize unicode spacing."""

    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def chunk_text(text: str, chunk_size: int, overlap: int) -> List[str]:
    """Split text into overlapping character-based chunks."""

    clean = normalize_whitespace(text)
    if not clean:
        return []

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    overlap = max(0, overlap)
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    chunks: List[str] = []
    start = 0
    length = len(clean)
    while start < length:
        end = start + chunk_size
        chunks.append(clean[start:end])
        if end >= length:
            break
        start = end - overlap
    return chunks


def slugify_text(*parts: Sequence[str]) -> str:
    """Generate a stable slug from multiple text fragments."""

    joined = "-".join(p for part in parts for p in part.split() if p)
    return slugify(joined, lowercase=True, separator="-")


@dataclass(slots=True)
class ChunkRecord:
    """A normalized chunk ready for indexing."""

    chunk_id: str
    book_id: str
    page_number: int
    chunk_index: int
    text: str
    markdown: str
    formulae: List[str]
    image_captions: List[str]
    image_paths: List[str]
    section: Optional[str] = None
    heading: Optional[str] = None


def batched(iterable: Iterable, batch_size: int) -> Iterator[List]:
    """Yield lists of size `batch_size` from iterable."""

    batch = []
    for item in iterable:
        batch.append(item)
        if len(batch) == batch_size:
            yield batch
            batch = []
    if batch:
        yield batch

