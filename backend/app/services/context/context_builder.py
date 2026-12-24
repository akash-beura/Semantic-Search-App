from app.schemas.context import ContextSource, ContextBuilderResult
from app.schemas.search import SearchResult

def build_context(search_results: list[SearchResult]) -> ContextBuilderResult:
    """
    So we;re building this to prepare the context string for the LLM result geenration
    
    :param search_results: Description
    :type search_results: list[SearchResult]
    :return: Description
    :rtype: ContextBuilderResult
    """

    context_parts: list[str] = []
    sources: list[ContextSource] = []


    for index, result in enumerate(search_results, start=1):
        content = result.content.strip()

        if not content:
            continue

        context_parts.append(
            f"[Chunk {index}]\n{content}"
        )

        sources.append(
            ContextSource(**result.model_dump())
        )
    return ContextBuilderResult(
        context = "\n\n".join(context_parts),
        sources=sources,
        total_chunks=len(sources)
    )