from pydantic import BaseModel, Field

from app.schemas.context import ContextSource, ContextStats
from app.schemas.search import SearchRequest


class RAGRetrieveRequest(SearchRequest):
    token_budget: int = Field(default=4000, ge=1)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    top_p: float = Field(default=0.9, gt=0.0, le=1.0)
    generation_top_k: int = Field(default=40, ge=1)


class RAGAnswerResponse(BaseModel):
    answer: str
    sources: list[ContextSource]
    stats: ContextStats
    generation_skipped: bool
