from __future__ import annotations

import argparse
import logging
from typing import Any, Dict

import weaviate
from weaviate.classes.config import Property, PropertyTokenization
from weaviate.exceptions import UnexpectedStatusCodeException

from .config import settings

logger = logging.getLogger(__name__)


def get_client() -> weaviate.Client:
    """Create a configured Weaviate client."""

    auth = None
    if settings.weaviate_api_key:
        auth = weaviate.AuthApiKey(api_key=settings.weaviate_api_key)

    client = weaviate.Client(
        url=settings.weaviate_url,
        auth_client_secret=auth,
        additional_headers={"X-OpenAI-Api-Key": settings.weaviate_api_key}
        if settings.weaviate_api_key
        else None,
    )
    return client


BOOK_SCHEMA: Dict[str, Any] = {
    "class": "Book",
    "description": "Metadata about an ingested book or textbook",
    "vectorizer": "none",
    "properties": [
        Property(
            name="book_id",
            data_type="text",
            description="Stable identifier for the book",
            index_filterable=True,
            index_searchable=True,
            tokenization=PropertyTokenization.LOWERCASE,
        ).to_dict(),
        Property(
            name="title",
            data_type="text",
            description="Title parsed from the PDF metadata",
            index_filterable=True,
            index_searchable=True,
        ).to_dict(),
        Property(
            name="subject",
            data_type="text",
            description="Subject domain (e.g. mathematics, physics)",
            index_filterable=True,
            index_searchable=True,
        ).to_dict(),
        Property(
            name="grade",
            data_type="int",
            description="Intended grade or education level",
            index_filterable=True,
        ).to_dict(),
        Property(
            name="language",
            data_type="text",
            description="Primary language of the content",
            index_filterable=True,
            index_searchable=True,
        ).to_dict(),
    ],
}

CHUNK_SCHEMA: Dict[str, Any] = {
    "class": "Chunk",
    "description": "Chunked segments of the book for hybrid retrieval",
    "vectorizer": "text2vec-transformers",
    "moduleConfig": {"text2vec-transformers": {"vectorizeClassName": False}},
    "properties": [
        Property(
            name="chunk_id",
            data_type="text",
            description="Deterministic identifier for the chunk",
            index_filterable=True,
            index_searchable=True,
            tokenization=PropertyTokenization.LOWERCASE,
        ).to_dict(),
        Property(
            name="book_id",
            data_type="text",
            description="Associated book identifier",
            index_filterable=True,
            index_searchable=True,
            tokenization=PropertyTokenization.LOWERCASE,
        ).to_dict(),
        Property(
            name="page_number",
            data_type="int",
            description="Page number where the chunk originates",
            index_filterable=True,
        ).to_dict(),
        Property(
            name="chunk_index",
            data_type="int",
            description="Sequential chunk index within the page",
            index_filterable=True,
        ).to_dict(),
        Property(
            name="text",
            data_type="text",
            description="Plain text content",
            index_filterable=False,
            index_searchable=True,
        ).to_dict(),
        Property(
            name="markdown",
            data_type="text",
            description="Markdown-formatted representation",
            index_filterable=False,
            index_searchable=True,
        ).to_dict(),
        Property(
            name="section",
            data_type="text",
            description="High-level section inferred from headings",
            index_filterable=True,
            index_searchable=True,
        ).to_dict(),
        Property(
            name="heading",
            data_type="text",
            description="Closest heading detected on the page",
            index_filterable=True,
            index_searchable=True,
        ).to_dict(),
        Property(
            name="formulae",
            data_type="text[]",
            description="LaTeX formulas detected within the chunk",
            index_filterable=False,
            index_searchable=True,
        ).to_dict(),
        Property(
            name="image_captions",
            data_type="text[]",
            description="Image captions or inferred alt text",
            index_filterable=False,
            index_searchable=True,
        ).to_dict(),
    ],
}


def ensure_schema() -> None:
    """Ensure the expected schema exists in Weaviate."""

    client = get_client()
    existing = {cls["class"] for cls in client.schema.get()["classes"]}

    try:
        if "Book" not in existing:
            logger.info("Creating Book schema")
            client.schema.create_class(BOOK_SCHEMA)
        if "Chunk" not in existing:
            logger.info("Creating Chunk schema")
            client.schema.create_class(CHUNK_SCHEMA)
    except UnexpectedStatusCodeException as exc:
        logger.error("Could not create schema: %s", exc)
        raise


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Weaviate administration utilities")
    parser.add_argument(
        "--init",
        action="store_true",
        help="Ensure the Book and Chunk classes exist",
    )
    parser.add_argument(
        "--drop",
        action="store_true",
        help="Drop the Book and Chunk classes (dangerous: deletes data)",
    )
    return parser.parse_args()


def drop_schema() -> None:
    client = get_client()
    for class_name in ("Chunk", "Book"):
        try:
            client.schema.delete_class(class_name)
            logger.warning("Deleted class %s", class_name)
        except UnexpectedStatusCodeException:
            logger.debug("Class %s does not exist", class_name)


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    args = parse_args()
    if args.drop:
        drop_schema()
    if args.init:
        ensure_schema()


if __name__ == "__main__":
    main()

