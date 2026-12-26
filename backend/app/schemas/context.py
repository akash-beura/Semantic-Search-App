from pydantic import BaseModel, Field
from uuid import UUID
from app.schemas.search import SearchRequest

class ContextSource(BaseModel):
    chunk_id: UUID
    document_id: UUID
    filename: str
    chunk_index: int
    page_number: int | None = None
    source: str
    cosine_similarity: float

class ContextStats(BaseModel):
    retrieved_chunks: int
    included_chunks: int
    skipped_empty_chunks: int
    skipped_token_budget: int
    context_tokens: int
    token_budget: int
    budget_utilization: float

class ContextBuilderResult(BaseModel):
    context: str
    sources: list[ContextSource]
    total_chunks: int
    stats: ContextStats


class RAGRetrieveRequest(SearchRequest):
    token_budget: int = Field(default=4000, ge=1)