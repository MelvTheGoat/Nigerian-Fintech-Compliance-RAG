"""Request bodies for the HTTP API."""

from __future__ import annotations

import json
from datetime import date
from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field, field_validator

from src.retrieval.index import SearchFilters


class Filters(BaseModel):
    """Restrict a question or search to part of the library."""

    issuers: list[str] = Field(default_factory=list, description="CBN and/or NDPC")
    doc_types: list[str] = Field(default_factory=list, description="e.g. circular, regulation")
    categories: list[str] = Field(default_factory=list)
    document_ids: list[str] = Field(default_factory=list)
    date_from: date | None = None
    date_to: date | None = None
    include_superseded: bool = True
    include_drafts: bool = True

    def to_search(self) -> SearchFilters:
        """Convert to the retrieval layer's filter object."""
        return SearchFilters(
            issuers=self.issuers,
            doc_types=self.doc_types,
            categories=self.categories,
            document_ids=self.document_ids,
            date_from=self.date_from,
            date_to=self.date_to,
            include_superseded=self.include_superseded,
            include_drafts=self.include_drafts,
        )


class Turn(BaseModel):
    """One earlier message in the conversation."""

    role: Literal["user", "assistant"]
    content: str = Field(max_length=12000)


class AskRequest(BaseModel):
    """A question, optionally following earlier turns."""

    question: str = Field(min_length=1, max_length=4000)
    history: list[Turn] = Field(default_factory=list, max_length=20)
    filters: Filters | None = None
    top_k: int | None = Field(default=None, ge=1, le=20)
    stream: bool = Field(default=False, description="Stream as server-sent events")


class SearchRequest(BaseModel):
    """A passage search without answer generation."""

    query: str = Field(min_length=1, max_length=2000)
    filters: Filters | None = None
    top_k: int = Field(default=10, ge=1, le=50)
    rerank: bool = True


class FeedbackRequest(BaseModel):
    """A rating left on an answer."""

    question: str = Field(max_length=4000)
    answer: str = Field(default="", max_length=20000)
    rating: Literal["up", "down"]
    comment: str = Field(default="", max_length=4000)
    sources: list[Annotated[str, Field(max_length=200)]] = Field(
        default_factory=list, max_length=50
    )
    meta: dict[str, Any] = Field(default_factory=dict, description="Up to 4 KB of client context")

    @field_validator("meta")
    @classmethod
    def _small_meta(cls, value: dict[str, Any]) -> dict[str, Any]:
        if len(json.dumps(value, default=str)) > 4096:
            raise ValueError("meta must be at most 4 KB of JSON")
        return value


class SyncRequest(BaseModel):
    """Start an update run now."""

    sources: list[str] = Field(default_factory=list, description="cbn and/or ndpc; empty = all")
