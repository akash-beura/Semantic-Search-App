from pydantic import BaseModel, Field

from app.schemas.context import ContextSource, ContextStats
from app.schemas.search import SearchRequest


class RAGRetrieveRequest(SearchRequest):
    token_budget: int = Field(default=4000, ge=1)


class RAGAnswerResponse(BaseModel):
    answer: str
    sources: list[ContextSource]
    stats: ContextStats
    generation_skipped: bool
