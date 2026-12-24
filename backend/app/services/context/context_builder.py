from app.schemas.context import ContextSource, ContextBuilderResult
from app.schemas.search import SearchResult
from app.services.context.context_ordering import order_context_chunks, OrderingStrategy
from app.services.context.token_counter import count_tokens

DEFAULT_MAX_CONTEXT_TOKENS = 4000
def build_context(search_results: list[SearchResult],
                   token_budget: int = DEFAULT_MAX_CONTEXT_TOKENS,
                   ordering_strategy: OrderingStrategy = "relevance_desc") -> ContextBuilderResult:
    """
    So we are building this to prepare the context string for the LLM result generation
    """
    
    ordered_search_results = order_context_chunks(search_results, ordering_strategy)
    context_parts: list[str] = []
    sources: list[ContextSource] = []

    for result in ordered_search_results:
        content = result.content.strip()

        if not content:
            continue

        current_context = f"[Chunk {len(context_parts) + 1}]\n{content}"

        total_context = context_parts + [current_context]
        total_context_content = "\n\n".join(total_context)

        if count_tokens(total_context_content) > token_budget:
            continue

        context_parts.append(current_context)
        sources.append(
            ContextSource(
                chunk_id=result.chunk_id,
                document_id=result.document_id,
                filename=result.filename,
                chunk_index=result.chunk_index,
                page_number=result.page_number,
                source=result.source,
                cosine_similarity=result.cosine_similarity,
            )
        )
    return ContextBuilderResult(
        context = "\n\n".join(context_parts),
        sources=sources,
        total_chunks=len(sources)
    )