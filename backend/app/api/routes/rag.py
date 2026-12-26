import logging
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from app.database import get_db
from app.schemas.context import (
    RAGRetrieveRequest,
    ContextBuilderResult,
)

from app.services.rag.retrieval_service import retrieve_context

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

    try:
        return retrieve_context(
            db=db,
            query=query,
            top_k=request.top_k,
            document_id=request.document_id,
            page_number=request.page_number,
            source=request.source,
            token_budget=request.token_budget,
        )
    except Exception as ex:
        logger.exception("Failed to Retrieve RAG Context")