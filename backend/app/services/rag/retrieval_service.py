from uuid import UUID

from sqlalchemy.orm import Session

from app.schemas.context import ContextBuilderResult
from app.schemas.search import(
    RankedSearchResult,
    RerankedSearchResult
)
from app.services.reranking.reranking_service import (
    get_reranking_service
)
from app.services.search.hybrid_search_service import hybrid_search
from app.services.context.context_builder import (
    build_context,
    DEFAULT_MAX_CONTEXT_TOKENS,
)
from app.services.context.context_ordering import OrderingStrategy




def retrieve_context(
    db: Session,
    query: str,
    top_k: int = 5,
    document_id: UUID | None = None,
    page_number: int | None = None,
    source: str | None = None,
    token_budget: int = DEFAULT_MAX_CONTEXT_TOKENS,
    ordering_strategy: OrderingStrategy = "relevance_desc",
    enable_reranking: bool = True,
    reranking_top_n: int = 5
) -> ContextBuilderResult:

    # 1. Hybrid retrieval
    search_results = hybrid_search(
        db=db,
        query=query,
        top_k=top_k,
        document_id=document_id,
        page_number=page_number,
        source=source
    )

    ranked_results: list[RankedSearchResult] = list(
        search_results
    )

    # 2. Reranking
    if enable_reranking and search_results:

        reranker = get_reranking_service()

        reranked_chunks = reranker.rerank(
            query=query,
            chunks=search_results,
            top_n=reranking_top_n
        )

        ranked_results = [
            RerankedSearchResult(
                **result.chunk.model_dump(),
                original_rank=result.original_rank,
                reranking_score=result.reranking_score,
                reranking_rank=result.reranking_rank
            )
            for result in reranked_chunks
        ]

    # 3. Context construction
    return build_context(
        search_results=ranked_results,
        token_budget=token_budget,
        ordering_strategy=ordering_strategy
    )
