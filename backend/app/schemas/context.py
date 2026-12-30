from pydantic import BaseModel, Field
from uuid import UUID

## Metadata and relevance scores for a chunk included in the context
class ContextSource(BaseModel):
    chunk_id: UUID
    document_id: UUID
    filename: str
    chunk_index: int
    page_number: int | None = None
    source: str

    cosine_similarity: float | None = None
    rrf_score: float | None = None
    reranking_score: float | None = None
    original_rank: int | None = None
    reranking_rank: int | None = None

## Chunk counts and token budget usage from the context builder
class ContextStats(BaseModel):
    retrieved_chunks: int
    included_chunks: int
    skipped_empty_chunks: int
    skipped_token_budget: int
    context_tokens: int
    token_budget: int
    budget_utilization: float

## Output from the context builder with text, sources, and stats
class ContextBuilderResult(BaseModel):
    context: str
    sources: list[ContextSource]
    total_chunks: int
    stats: ContextStats
