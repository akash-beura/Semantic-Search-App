from typing import Protocol, TypeVar
from sentence_transformers import CrossEncoder
from app.schemas.reranking_models import RerankedChunk
from functools import lru_cache

import asyncio

class ChunkWithContent(Protocol):
    @property
    def content(self) -> str:
        ...


T = TypeVar("T", bound=ChunkWithContent)


class RerankingService:
    def __init__(self):
        self.model = CrossEncoder(
            "cross-encoder/ms-marco-MiniLM-L6-v2"
        )

    async def rerank(
        self,
        query: str,
        chunks: list[T],
        top_n: int = 5
    ) -> list[RerankedChunk[T]]:
        return await asyncio.to_thread(
            self._rerank_sync,
            query,
            chunks,
            top_n
        )

    def _rerank_sync(
        self,
        query: str,
        chunks: list[T],
        top_n: int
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
            RerankedChunk(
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

"""
Produces something like below:-

[
    (1, (chunk_1, 2.31)),
    (2, (chunk_2, -1.42)),
    (3, (chunk_3, 8.72)),
    (4, (chunk_4, 6.21)),
    (5, (chunk_5, -3.42))
]

"""
