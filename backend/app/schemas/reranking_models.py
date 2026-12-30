
from typing import Generic, TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


class RerankedChunk(BaseModel, Generic[T]):
    chunk: T
    original_rank: int
    reranking_score: float
    reranking_rank: int
