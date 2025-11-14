from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List, Optional

import httpx

from .config import settings
from .weaviate_client import get_client

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class Citation:
    chunk_id: str
    book_id: str
    page_number: int
    chunk_index: int
    heading: Optional[str]
    section: Optional[str]
    score: float

    @property
    def label(self) -> str:
        return f"стр. {self.page_number}, блок {self.chunk_index}"


@dataclass(slots=True)
class RetrievedChunk:
    text: str
    markdown: str
    citation: Citation


@dataclass(slots=True)
class AnswerBundle:
    answer: str
    citations: List[Citation]
    context: str


def hybrid_search(question: str, book_id: str, limit: int | None = None) -> List[RetrievedChunk]:
    """Hybrid semantic + keyword retrieval for a specific book."""

    limit = limit or settings.max_chunks
    client = get_client()

    where_filter = {
        "path": ["book_id"],
        "operator": "Equal",
        "valueText": book_id,
    }

    response = (
        client.query.get(
            "Chunk",
            [
                "chunk_id",
                "book_id",
                "page_number",
                "chunk_index",
                "text",
                "markdown",
                "section",
                "heading",
            ],
        )
        .with_hybrid(query=question, alpha=settings.hybrid_alpha, vectorize_query=True)
        .with_where(where_filter)
        .with_additional(["score"])
        .with_limit(limit)
        .do()
    )

    raw_chunks = response["data"]["Get"].get("Chunk", [])

    retrieved: List[RetrievedChunk] = []
    for item in raw_chunks:
        score = float(item["_additional"].get("score", 0.0))
        citation = Citation(
            chunk_id=item["chunk_id"],
            book_id=item["book_id"],
            page_number=item["page_number"],
            chunk_index=item["chunk_index"],
            heading=item.get("heading"),
            section=item.get("section"),
            score=score,
        )
        retrieved.append(
            RetrievedChunk(
                text=item["text"],
                markdown=item["markdown"],
                citation=citation,
            )
        )
    return retrieved


def build_context(chunks: List[RetrievedChunk]) -> str:
    """Combine Markdown snippets into a single context string."""

    sections = []
    for chunk in chunks:
        heading = chunk.citation.heading or ""
        section_label = chunk.citation.section or ""
        meta = " — ".join(filter(None, [heading, section_label, chunk.citation.label]))
        sections.append(f"### {meta}\n\n{chunk.markdown.strip()}")
    return "\n\n---\n\n".join(sections)


def build_quote_answer(chunks: List[RetrievedChunk]) -> str:
    """Construct a deterministic answer formed purely from citations."""

    lines: List[str] = []
    for chunk in chunks:
        citation = chunk.citation
        lines.append(f"> {chunk.text.strip()}\n>\n> [{citation.label}]")
    if not lines:
        return "Источники не найдены для данного вопроса."
    return "\n\n".join(lines)


def call_vllm(prompt: str) -> Optional[str]:
    """Call an optional vLLM endpoint to synthesize an answer."""

    if not settings.vllm_endpoint:
        return None

    payload = {
        "prompt": prompt,
        "max_tokens": 512,
        "temperature": 0.1,
    }
    try:
        response = httpx.post(settings.vllm_endpoint, json=payload, timeout=60)
        response.raise_for_status()
        data = response.json()
        return data.get("text") or data.get("choices", [{}])[0].get("text")
    except Exception as exc:  # pragma: no cover - network
        logger.warning("vLLM call failed: %s", exc)
        return None


def answer_question(question: str, book_id: str, limit: Optional[int] = None) -> AnswerBundle:
    retrieved = hybrid_search(question, book_id, limit)

    if not retrieved:
        return AnswerBundle(
            answer="Источники не найдены для данного вопроса.",
            citations=[],
            context="",
        )

    context = build_context(retrieved)

    llm_answer = call_vllm(
        prompt=(
            "Ответь строго на русском языке, используя только приведённые цитаты.\n"
            "Формат ответа: короткий конспект с прямыми цитатами и списком ссылок.\n\n"
            f"Вопрос: {question}\n\nКонтекст:\n{context}"
        )
    )

    answer = llm_answer.strip() if llm_answer else build_quote_answer(retrieved)
    citations = [chunk.citation for chunk in retrieved]

    return AnswerBundle(answer=answer, citations=citations, context=context)

