from __future__ import annotations

import argparse
import logging
import sys
from collections import defaultdict
from dataclasses import dataclass
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import pdfplumber
import weaviate
import weaviate.util
from rich.progress import track

from .config import settings
from .utils import ChunkRecord, chunk_text, normalize_whitespace, slugify_text
from .weaviate_client import ensure_schema, get_client
from docling.document_converter import DocumentConverter

try:
    from pix2tex.cli import LatexOCR
except ImportError:  # pragma: no cover - optional dependency
    LatexOCR = None

logger = logging.getLogger(__name__)


@dataclass
class IngestConfig:
    pdf_path: Path
    book_id: str
    grade: Optional[int] = None
    subject: Optional[str] = None
    language: Optional[str] = None
    overwrite: bool = False


class FormulaExtractor:
    """Best-effort LaTeX extractor using Pix2Tex."""

    def __init__(self, device: str, checkpoint: Optional[Path]):
        self.available = LatexOCR is not None
        self._ocr: Optional[LatexOCR] = None
        self.device = device
        self.checkpoint = checkpoint

    def _load(self) -> None:
        if not self.available or self._ocr is not None:
            return
        logger.info("Loading Pix2Tex on device %s", self.device)
        self._ocr = LatexOCR(checkpoint=str(self.checkpoint) if self.checkpoint else None, device=self.device)

    def extract(self, images: Iterable) -> List[str]:
        if not self.available:
            return []
        self._load()
        if self._ocr is None:
            return []

        formulas: List[str] = []
        for image in images:
            try:
                latex = self._ocr(image)
                normalized = normalize_whitespace(latex)
                if normalized:
                    formulas.append(normalized)
            except Exception as exc:  # pragma: no cover - best effort
                logger.debug("Pix2Tex failed: %s", exc)
        return formulas


class PDFIngestor:
    """Convert PDF pages into chunk records ready for Weaviate."""

    HEADING_KEYWORDS: Tuple[str, ...] = (
        "глава",
        "раздел",
        "параграф",
        "section",
        "chapter",
        "lesson",
        "unit",
        "topic",
        "part",
    )
    NUMERIC_HEADING_RE = re.compile(r"^\d+(?:\.\d+)*\s+")
    ROMAN_HEADING_RE = re.compile(r"^(?:[IVXLCDM]+)\.?\s+", re.IGNORECASE)
    HEADING_MAX_LEN = 120
    HEADING_MAX_WORDS = 12
    UPPERCASE_THRESHOLD = 0.6

    def __init__(self, config: IngestConfig):
        self.config = config
        self.document_converter = DocumentConverter()
        self.output_dir = Path("output") / self.config.book_id
        self.images_dir = self.output_dir / "images"
        self.images_dir.mkdir(parents=True, exist_ok=True)

    def run(self) -> None:
        ensure_schema()
        client = get_client()

        book_uuid = weaviate.util.generate_uuid5(self.config.book_id)
        exists = self._object_exists(client, book_uuid)
        if exists and not self.config.overwrite:
            logger.warning("Book %s already exists. Use --overwrite to re-ingest.", self.config.book_id)
            return

        metadata = self._prepare_book_metadata()
        if exists and self.config.overwrite:
            try:
                client.data_object.delete(book_uuid, class_name="Book")
                logger.info("Deleted existing book %s for overwrite", self.config.book_id)
            except Exception as exc:  # pragma: no cover
                logger.warning("Failed to delete book %s: %s", self.config.book_id, exc)

        client.data_object.create(
            data_object=metadata,
            class_name="Book",
            uuid=book_uuid,
        )

        chunks = self._extract_chunks()
        logger.info("Uploading %s chunks to Weaviate", len(chunks))

        client.batch.configure(batch_size=20)
        with client.batch as batch:
            for record in chunks:
                batch.add_data_object(
                    data_object={
                        "chunk_id": record.chunk_id,
                        "book_id": record.book_id,
                        "page_number": record.page_number,
                        "chunk_index": record.chunk_index,
                        "text": record.text,
                        "markdown": record.markdown,
                        "section": record.section,
                        "heading": record.heading,
                        "formulae": record.formulae,
                        "image_captions": record.image_captions,
                    },
                    class_name="Chunk",
                    uuid=weaviate.util.generate_uuid5(f"{record.book_id}-{record.chunk_id}"),
                )

        logger.info("Ingestion completed successfully")

    def _prepare_book_metadata(self) -> dict:
        with pdfplumber.open(self.config.pdf_path) as pdf:
            doc_info = pdf.doc.info or [{}]
            title = doc_info[0].get("Title") if doc_info else None

        return {
            "book_id": self.config.book_id,
            "title": title or self.config.pdf_path.stem,
            "subject": self.config.subject,
            "grade": self.config.grade,
            "language": self.config.language or "ru",
        }

    def _extract_chunks(self) -> List[ChunkRecord]:
        pdf_path = self.config.pdf_path
        logger.info("Parsing PDF with docling: %s", pdf_path)
        docling_result = self.document_converter.convert(str(pdf_path))
        docling_doc = docling_result.document
        
        chunks: List[ChunkRecord] = []
        chunk_counters: Dict[int, int] = defaultdict(int)

        current_chapter = None
        current_section = None
        caption_buffer: List[str] = []
        image_path_buffer: List[str] = []
        image_counter = 0

        # NOTE: Assuming page numbers from docling are 1-based. 
        # If not, adjust page_number logic.
        for element in track(docling_doc.elements, description="Processing document elements"):
            page_number = element.page_number or 1

            if element.category == "Title" and element.level is not None:
                if element.level == 1:
                    current_chapter = element.text
                    current_section = None
                elif element.level > 1:
                    current_section = element.text
                caption_buffer.clear()
                image_path_buffer.clear()

            elif element.category in ("Figure", "Image"):
                if element.content:
                    image_counter += 1
                    # Assuming element.content has image bytes and docling provides a format hint or we default to png
                    ext = element.properties.get("format", "png")
                    image_filename = f"page_{page_number}_{image_counter}.{ext}"
                    image_path = self.images_dir / image_filename
                    with open(image_path, "wb") as f:
                        f.write(element.content)
                    image_path_buffer.append(str(image_path))

            elif element.category in ("FigureCaption", "ImageCaption", "Caption"):
                if element.text:
                    caption_buffer.append(normalize_whitespace(element.text))

            elif element.category in ["Paragraph", "ListItem"]:
                plain_text = normalize_whitespace(element.text)
                if not plain_text:
                    continue

                page_chunk_index = chunk_counters[page_number]
                chunk_counters[page_number] += 1
                chunk_id = slugify_text(self.config.book_id, str(page_number), str(page_chunk_index))
                
                # Formula extraction is not straightforward here as we don't have images per element.
                # This part is simplified and might need a better approach.
                chunks.append(
                    ChunkRecord(
                        chunk_id=chunk_id,
                        book_id=self.config.book_id,
                        page_number=page_number,
                        chunk_index=page_chunk_index,
                        text=plain_text,
                        markdown=plain_text, # Simplified, was composed before
                        formulae=[], # Simplified
                        image_captions=caption_buffer, # Simplified
                        image_paths=image_path_buffer, # Simplified
                        section=current_chapter,
                        heading=current_section,
                    )
                )
                # Clear buffer after attaching captions to the first paragraph chunk that follows.
                if caption_buffer or image_path_buffer:
                    caption_buffer = []
                    image_path_buffer = []
        return chunks


    @staticmethod
    def _object_exists(client: weaviate.Client, uuid: str) -> bool:
        try:
            return bool(client.data_object.exists(uuid))
        except AttributeError:
            try:
                client.data_object.get(uuid, class_name="Book")
                return True
            except Exception:
                return False


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ingest textbook PDFs into Weaviate")
    parser.add_argument("--book", required=True, type=Path, help="Path to the PDF file")
    parser.add_argument("--book-id", required=True, help="Stable identifier for the book")
    parser.add_argument("--grade", type=int, help="Numeric grade level, e.g., 7")
    parser.add_argument("--subject", help="Subject, e.g., mathematics")
    parser.add_argument("--language", help="Language code, defaults to ru")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Delete existing book objects before ingesting",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s - %(message)s",
    )
    args = parse_args(argv)
    config = IngestConfig(
        pdf_path=args.book,
        book_id=args.book_id,
        grade=args.grade,
        subject=args.subject,
        language=args.language,
        overwrite=args.overwrite,
    )

    if not config.pdf_path.exists():
        logger.error("PDF file %s does not exist", config.pdf_path)
        sys.exit(1)

    ingestor = PDFIngestor(config)
    ingestor.run()


if __name__ == "__main__":
    main()

