from uuid import UUID

from sqlalchemy.orm import Session
from app.schemas.search import HybridCandidate, HybridSearchResult
from app.services.search.search_service import (
    semantic_search
)
from app.services.search.bm25_search_service import (
    bm25_search
)
from app.services.search.rank_fusion import (
    reciprocal_rank_fusion,
    DEFAULT_RRF_K_VALUE
)

def collect_hybrid_candidates(
        db: Session,
        query: str,
        candidate_k: int = 20,
        document_id: UUID | None = None,
    page_number: int | None = None,
    source: str | None = None
) -> list[HybridCandidate]:
    semantic_results = semantic_search(
        db=db,
        query=query,
        top_k=candidate_k,
        document_id=document_id,
        page_number=page_number,
        source=source
    )

    bm25_results = bm25_search(
        db=db,
        query=query,
        top_k=candidate_k,
        document_id=document_id,
        page_number=page_number,
        source=source
    )
    # from both the results, we store the same chunk only once so thaat to reduce duplicates
    candidates: dict[UUID, HybridCandidate] = {}

    for rank, result in enumerate(semantic_results, start=1):
        candidates[result.chunk_id] = HybridCandidate(
            **result.model_dump(),
            semantic_rank=rank
        )

    for rank, result in enumerate(bm25_results, start=1):
        if result.chunk_id in candidates:
            candidate = candidates[result.chunk_id]
            candidate.bm25_score = result.bm25_score
            candidate.bm25_rank = rank
        else:
            candidates[result.chunk_id] = HybridCandidate(
                **result.model_dump(),
                bm25_rank=rank
            )
    return list(candidates.values())
    

# flow: semantic_search + bm25 serch -> rrf sorting -> final output
def hybrid_search(
    db: Session,
    query: str,
    top_k: int = 5,
    candidate_k: int = 20,
    document_id: UUID | None = None,
    page_number: int | None = None,
    source: str | None = None,
    rrf_k: int = DEFAULT_RRF_K_VALUE
) -> list[HybridSearchResult]:
    # canidate_k -> max candidates from each retriever
    # topk -> final result after fusion
    # rrf_k -> rank smoothing constant for RRF
    candidates = collect_hybrid_candidates(db=db,
                                            query=query,
                                            candidate_k=max(candidate_k, top_k),
                                            document_id=document_id,
                                            page_number=page_number,
                                            source=source)
    
    return reciprocal_rank_fusion(candidates=candidates, top_k=top_k, k=rrf_k)