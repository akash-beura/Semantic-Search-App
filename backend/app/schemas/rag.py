from pydantic import BaseModel, Field, model_validator

from app.schemas.context import ContextSource, ContextStats
from app.schemas.search import SearchRequest


class RAGRetrieveRequest(SearchRequest):
    top_k: int = Field(default=20, ge=1, le=50)
    token_budget: int = Field(default=4000, ge=1)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    top_p: float = Field(default=0.9, gt=0.0, le=1.0)
    generation_top_k: int = Field(default=40, ge=1)
    reranking_top_n: int = Field(default=5, ge=1, le=100)
    enable_reranking: bool = Field(default=True)

    @model_validator(mode="after")
    def validate_reranking_limits(self):
        if (
            self.enable_reranking
            and self.reranking_top_n > self.top_k
        ):
            raise ValueError(
               "reranking_top_n cannot exceed top_k"
            )

        return self


class RAGAnswerResponse(BaseModel):
    answer: str
    sources: list[ContextSource]
    stats: ContextStats
    generation_skipped: bool
