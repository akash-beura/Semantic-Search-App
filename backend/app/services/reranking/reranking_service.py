
from typing import TypeVar
from functools import lru_cache

from sentence_transformers import CrossEncoder

from app.schemas.search import SearchResultBase
from app.schemas.reranking_models import RerankedChunk


T = TypeVar("T", bound=SearchResultBase)


class RerankingService:

    def __init__(self):
        self.model = CrossEncoder(
            "cross-encoder/ms-marco-MiniLM-L6-v2"
        )

    def rerank(
        self,
        query: str,
        chunks: list[T],
        top_n: int = 5
    ) -> list[RerankedChunk[T]]:

        if not chunks or top_n <= 0:
            return []

        pairs = [
            (query, chunk.content)
            for chunk in chunks
        ]

        scores = self.model.predict(
            pairs,
            batch_size=16,
            show_progress_bar=False
        )

        ranked_results = sorted(
            enumerate(zip(chunks, scores), start=1),
            key=lambda item: float(item[1][1]),
            reverse=True
        )

        return [
            RerankedChunk[T](
                chunk=chunk,
                original_rank=original_rank,
                reranking_score=float(score),
                reranking_rank=new_rank
            )
            for new_rank, (
                original_rank, (chunk, score)
            ) in enumerate(
                ranked_results[:top_n],
                start=1
            )
        ]


@lru_cache(maxsize=1)
def get_reranking_service() -> RerankingService:
    return RerankingService()
