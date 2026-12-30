from uuid import UUID
from pydantic import BaseModel, Field

class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=50)
    document_id: UUID | None = None
    page_number: int | None = Field(default=None, ge=1)
    source: str | None = Field(default=None, min_length=1)

class SearchResultBase(BaseModel):
    chunk_id: UUID
    document_id: UUID
    filename: str
    chunk_index: int
    page_number: int | None = None
    source: str
    title: str
    content: str

##from DBRecord -> DTO: pgvector flow
class SearchResult(SearchResultBase):
    cosine_distance: float
    cosine_similarity: float
    @property
    def relevance_score(self) -> float:
        return self.cosine_similarity
    
##from DBRecord -> DTO: bm25 flow
class BM25SearchResult(SearchResultBase):
    bm25_score: float

## api response from search endpoint
class SearchResponse(BaseModel):
    query: str
    total_results: int
    results: list[SearchResult]

## api response from bm25 endpoit
class BM25SearchResponse(BaseModel):
    query: str
    total_results: int
    results: list[BM25SearchResult]

## mapped response from db to HybridDTO(bm25 and semantic combined)
class HybridCandidate(SearchResultBase):

    cosine_distance: float | None = None
    cosine_similarity: float | None = None

    bm25_score: float | None = None

    semantic_rank: int | None = None
    bm25_rank: int | None = None

##response from rrf service...
class HybridSearchResult(HybridCandidate):
    rrf_score: float
    @property
    def relevance_score(self) -> float:
        return self.rrf_score

##final response from api
class HybridSearchResponse(BaseModel):
    query: str
    total_results: int
    results: list[HybridSearchResult]
    
RankedSearchResult = SearchResult | HybridSearchResult

class RerankedSearchResult(HybridSearchResult):
    original_rank: int
    reranking_score: float
    reranking_rank: int

    @property
    def relevance_score(self) -> float:
        return self.reranking_score