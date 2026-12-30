from app.schemas.search import (
    HybridCandidate,
    HybridSearchResult
)

DEFAULT_RRF_K_VALUE = 60


def calculate_rrf_score(candidate: HybridCandidate,
                         k: int = DEFAULT_RRF_K_VALUE) -> float:
    if k<=0:
        raise ValueError("RRF's K must be +ve")
    
    score = 0.0

    if candidate.semantic_rank is not None:
        score += 1 / (k + candidate.semantic_rank)

    if candidate.bm25_rank is not None:
        score += 1 / (k + candidate.bm25_rank)

    return score

def reciprocal_rank_fusion(candidates: list[HybridCandidate],
                           top_k: int = 5,
                           k: int = DEFAULT_RRF_K_VALUE) -> list[HybridSearchResult]:
    results = []

    for candidate in candidates:
        score = calculate_rrf_score = calculate_rrf_score(candidate, k)
        results.append(HybridSearchResult(
            **candidate.model_dump(),
            rrf_score=score
        ))

    results.sort(
        key = lambda result: (
            -result.rrf_score,
            str(result.chunk_id)
        )
    )
    return results[:top_k]