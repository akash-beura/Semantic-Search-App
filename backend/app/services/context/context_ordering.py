from typing import Literal
from collections.abc import Sequence
from app.schemas.search import RankedSearchResult

OrderingStrategy = Literal["relevance_desc", "relevance_asc"]

def order_context_chunks(search_results: Sequence[RankedSearchResult],
                         strategy: OrderingStrategy = "relevance_desc") -> list[RankedSearchResult]:
    
    if strategy == "relevance_desc":
        return sorted(
            search_results,
            key = lambda result: result.relevance_score,
            reverse=True
        )
    if strategy == "relevance_asc":
        return sorted(
            search_results,
            key = lambda result: result.relevance_score
        )
    
    raise ValueError(f"Unsupported ordering strategy: {strategy}")
