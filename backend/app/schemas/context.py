from pydantic import BaseModel
from uuid import UUID

class ContextSource(BaseModel):
    chunk_id: UUID
    document_id: UUID
    filename: str
    chunk_index: int
    page_number: int | None = None
    source: str
    cosine_similarity: float

class ContextBuilderResult(BaseModel):
    context: str
    sources: list[ContextSource]
    total_chunks: int

