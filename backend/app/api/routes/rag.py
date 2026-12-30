
import logging

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.database import get_db
from app.schemas.context import ContextBuilderResult
from app.schemas.rag import RAGAnswerResponse, RAGRetrieveRequest

from app.services.rag.retrieval_service import retrieve_context
from app.services.rag.rag_service import generate_rag_answer

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/rag",
    tags=["RAGs"]
)


@router.post("/retrieve", response_model=ContextBuilderResult)
def retrieve_rag_context(
    request: RAGRetrieveRequest,
    db: Session = Depends(get_db)
):
    query = request.query.strip()

    if not query:
        raise HTTPException(
            status_code=422,
            detail="Query must not be blank"
        )

    try:
        return retrieve_context(
            db=db,
            query=query,
            top_k=request.top_k,
            document_id=request.document_id,
            page_number=request.page_number,
            source=request.source,
            token_budget=request.token_budget,
            enable_reranking=request.enable_reranking,
            reranking_top_n=request.reranking_top_n
        )
    except Exception as exc:
        logger.exception("Failed to retrieve RAG context")
        raise HTTPException(
            status_code=500,
            detail="Failed to retrieve RAG context"
        ) from exc


@router.post("/answer", response_model=RAGAnswerResponse)
def generate_rag_response(
    request: RAGRetrieveRequest,
    db: Session = Depends(get_db)
):
    query = request.query.strip()

    if not query:
        raise HTTPException(
            status_code=422,
            detail="Query must not be blank"
        )

    try:
        return generate_rag_answer(
            db=db,
            question=query,
            top_k=request.top_k,
            document_id=request.document_id,
            page_number=request.page_number,
            source=request.source,
            token_budget=request.token_budget,
            temperature=request.temperature,
            top_p=request.top_p,
            generation_top_k=request.generation_top_k,
            enable_reranking=request.enable_reranking,
            reranking_top_n=request.reranking_top_n
        )
    except Exception as exc:
        logger.exception("Failed to generate RAG answer")
        raise HTTPException(
            status_code=500,
            detail="Failed to generate RAG answer"
        ) from exc
