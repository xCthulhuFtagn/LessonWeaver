from __future__ import annotations

import logging
from typing import List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .config import settings
from .rag_graph import AnswerBundle, answer_question

logger = logging.getLogger(__name__)

app = FastAPI(
    title="GPTeacher RAG API",
    version="0.1.0",
    description="Grounded QA endpoint backed by Weaviate and Markdown/LaTeX context.",
)


class CitationOut(BaseModel):
    chunk_id: str
    book_id: str
    page_number: int
    chunk_index: int
    heading: Optional[str]
    section: Optional[str]
    score: float
    label: str


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=512)
    book_id: str = Field(..., min_length=1, max_length=128)
    limit: Optional[int] = Field(default=None, ge=1, le=20)


class AskResponse(BaseModel):
    answer: str
    citations: List[CitationOut]
    context: str


@app.get("/healthz", tags=["system"])
def healthcheck() -> dict:
    return {"status": "ok", "weaviate_url": settings.weaviate_url}


def transform_bundle(bundle: AnswerBundle) -> AskResponse:
    citations = [
        CitationOut(
            chunk_id=c.chunk_id,
            book_id=c.book_id,
            page_number=c.page_number,
            chunk_index=c.chunk_index,
            heading=c.heading,
            section=c.section,
            score=c.score,
            label=c.label,
        )
        for c in bundle.citations
    ]
    return AskResponse(answer=bundle.answer, citations=citations, context=bundle.context)


@app.post("/ask", response_model=AskResponse, tags=["qa"])
def ask(payload: AskRequest) -> AskResponse:
    try:
        bundle = answer_question(
            question=payload.question,
            book_id=payload.book_id,
            limit=payload.limit,
        )
    except Exception as exc:  # pragma: no cover - runtime guard
        logger.exception("Failed to answer question")
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    if not bundle.citations:
        raise HTTPException(
            status_code=404,
            detail="Не удалось найти релевантные цитаты для данного вопроса.",
        )

    return transform_bundle(bundle)

