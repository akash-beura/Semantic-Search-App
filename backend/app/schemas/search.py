from uuid import UUID
from pydantic import BaseModel, Field

class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=50)
    document_id: UUID | None = None
    page_number: int | None = Field(default=None, ge=1)
    source: str | None = Field(default=None, min_length=1)

class SearchResult(BaseModel):
    chunk_id: UUID
    document_id: UUID
    chunk_index: int
    filename: str
    title: str
    page_number: int | None = None
    source: str
    content: str

    cosine_distance: float
    cosine_similarity: float

class SearchResponse(BaseModel):
    query: str
    total_results: int
    results: list[SearchResult]