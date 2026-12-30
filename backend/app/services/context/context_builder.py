from app.schemas.context import ContextSource, ContextBuilderResult, ContextStats
from app.schemas.search import SearchResult, RankedSearchResult
from app.services.context.context_ordering import order_context_chunks, OrderingStrategy
from app.services.context.token_counter import count_tokens
from collections.abc import Sequence

DEFAULT_MAX_CONTEXT_TOKENS = 4000
def build_context(search_results: Sequence[RankedSearchResult],
                   token_budget: int = DEFAULT_MAX_CONTEXT_TOKENS,
                   ordering_strategy: OrderingStrategy = "relevance_desc") -> ContextBuilderResult:
    """
    So we are building this to prepare the context string for the LLM result generation
    """
    if token_budget < 1:
        raise ValueError("Token budget must be greater than zero")
    
    ordered_search_results = order_context_chunks(search_results, ordering_strategy)
    context_parts: list[str] = []
    sources: list[ContextSource] = []
    skipped_empty_chunks = 0
    skipped_token_budget = 0
    context_tokens = 0
    for result in ordered_search_results:
        content = result.content.strip()
    
        if not content:
            skipped_empty_chunks += 1
            continue

        current_context = f"[Chunk {len(context_parts) + 1}]\n{content}"

        total_context = context_parts + [current_context]
        total_context_content = "\n\n".join(total_context)
        new_context_token_count = count_tokens(total_context_content)
        if new_context_token_count > token_budget:
            skipped_token_budget+=1
            continue

        context_parts.append(current_context)
        context_tokens = new_context_token_count
        sources.append(
            ContextSource(
                chunk_id=result.chunk_id,
                document_id=result.document_id,
                filename=result.filename,
                chunk_index=result.chunk_index,
                page_number=result.page_number,
                source=result.source,
                cosine_similarity=result.cosine_similarity,
                rrf_score=getattr(result, "rrf_score", None),
                reranking_score=getattr(result, "reranking_score", None),
                original_rank=getattr(result, "original_rank", None),
                reranking_rank=getattr(result, "reranking_rank", None)
            )
        )

    budget_utilization = (
        (context_tokens / token_budget) * 100
    )
    stats = ContextStats(
        retrieved_chunks=len(search_results),
        included_chunks=len(sources),
        skipped_empty_chunks=skipped_empty_chunks,
        skipped_token_budget=skipped_token_budget,
        context_tokens=context_tokens,
        token_budget=token_budget,
        budget_utilization=round(budget_utilization, 2),
    )
    return ContextBuilderResult(
        context = "\n\n".join(context_parts),
        sources=sources,
        total_chunks=len(sources),
        stats=stats
    )