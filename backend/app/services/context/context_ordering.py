from typing import Literal
from app.schemas.search import SearchResult

OrderingStrategy = Literal["relevance_desc", "relevance_asc"]

def order_context_chunks(search_results: list[SearchResult],
                         strategy: OrderingStrategy = "relevance_desc") -> list[SearchResult]:
    
    if strategy == "relevance_desc":
        return sorted(
            search_results,
            key = lambda result: result.cosine_similarity,
            reverse=True
        )
    if strategy == "relevance_asc":
        return sorted(
            search_results,
            key = lambda result: result.cosine_similarity
        )
    
    raise ValueError(f"Unsupported ordering strategy: {strategy}")
