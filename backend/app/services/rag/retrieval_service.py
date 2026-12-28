from uuid import UUID

from sqlalchemy.orm import Session
from app.schemas.context import ContextBuilderResult
from app.services.search.search_service import semantic_search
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
        ordering_strategy: OrderingStrategy = "relevance_desc"
) -> ContextBuilderResult:
    # 1. retrieve the relevant chunks using semantic search

    search_results = semantic_search(db=db,
                                      query=query,
                                        top_k=top_k,
                                          document_id=document_id,
                                            page_number=page_number,
                                              source=source,
    )

    #2. buold context
    context_result = build_context(
        search_results=search_results,
        token_budget=token_budget,
        ordering_strategy=ordering_strategy
    )

    return context_result