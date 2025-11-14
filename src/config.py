from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application configuration loaded from environment variables."""

    model_config = SettingsConfigDict(env_prefix="RAG_", env_file=".env", extra="ignore")

    weaviate_url: str = Field(default="http://localhost:8080")
    weaviate_api_key: Optional[str] = Field(default=None)

    chunk_size: int = Field(default=1200, ge=200, description="Target characters per chunk")
    chunk_overlap: int = Field(default=200, ge=0, description="Character overlap between chunks")

    pix2tex_device: str = Field(default="cpu")
    pix2tex_checkpoint: Optional[Path] = Field(default=None)

    vllm_endpoint: Optional[str] = Field(
        default=None,
        description="Optional HTTP endpoint that follows the vLLM serve API",
    )

    max_chunks: int = Field(default=8, ge=1, description="Maximum chunks to fetch per query")
    hybrid_alpha: float = Field(default=0.5, ge=0.0, le=1.0)


@lru_cache
def get_settings() -> Settings:
    """Load and cache settings."""

    return Settings()


settings = get_settings()

