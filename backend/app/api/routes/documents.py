
import logging

import aiofiles
from app.exceptions.extraction_exceptions import DocumentExtractionError
from app.schemas.documents import DocumentChunk
from sqlalchemy.orm import Session
from app.database import get_db
from pathlib import Path
from uuid import UUID, uuid4
from fastapi import APIRouter, File, HTTPException, UploadFile, Depends
from app.core.file_config import CHUNK_SIZE, MAX_FILE_SIZE
from app.services.extractors.file_validator import (
    validate_extension,
    validate_mime_type,
    validate_signature,
)
from app.services.extractors.document_extractor import extract_document
from app.schemas.documents import DocumentUploadResponse
from app.services.cleaners.text_cleaner import clean_text
from app.services.chunkers.chunk_service import create_document_chunks
from app.services.embeddings.embeeding_service import embed_document_chunks_batch
from app.services.persistence.persistence_service import persist_document
from app.schemas.search import SearchRequest, SearchResponse, BM25SearchResponse, HybridSearchResponse
from app.services.search.search_service import semantic_search
from app.services.search.bm25_search_service import bm25_search
from app.services.search.hybrid_search_service import hybrid_search

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/documents",
    tags=["Documents"]
)

UPLOAD_DIR = Path("storage/uploads")


@router.post(
    "/upload",
    response_model=DocumentUploadResponse
)
async def upload_document(file: UploadFile = File(...), db: Session = Depends(get_db)):

    file_id = uuid4()

    final_path = None
    upload_completed = False

    try:
        # Steps 1-3: Validate extension, MIME type and signature
        extension = await validate_upload(file)

        # Steps 4-7: Store the upload, rejecting empty or oversized files
        final_path = await save_upload(file, file_id, extension)

        # Steps 8 onwards: Extract, clean and chunk the document
        document_chunks = process_document(
            final_path, extension, file_id, file.filename or "unnamed"
        )

        # Step 9: Create Embeddings
        embedded_document_chunks = embed_document_chunks_batch(document_chunks)

        #step 10 persistence
        persist_document(db=db, document_id=file_id, filename=file.filename,
                         content_type=file.content_type, chunks=embedded_document_chunks)

        # Upload and extraction succeeded
        upload_completed = True

        return DocumentUploadResponse(
            filename=file.filename or "unnamed",
            stored_filename=final_path.name,
            status="uploaded",
            message="Document uploaded, extracted and chunked successfully",
            total_chunks=len(document_chunks),
        )

    except HTTPException:
        raise
    except DocumentExtractionError as exc:
        logger.warning("Could not extract document %s", file_id, exc_info=True)
        raise HTTPException(
            status_code=422,
            detail=str(exc)
        ) from exc
    except Exception as exc:
        logger.exception("Failed to upload document %s", file_id)
        raise HTTPException(
            status_code=500,
            detail="Failed to upload document"
        ) from exc
    finally:
        if not upload_completed and final_path:
            final_path.unlink(missing_ok=True)
        await file.close()

@router.post(
    "/search",
    response_model=SearchResponse
)
def search_documents(request: SearchRequest, db: Session = Depends(get_db)):
    query = request.query.strip()
    if not query:
        raise HTTPException(
            status_code=422,
            detail="Query must not be blank"
        )
    try:
        result = semantic_search(
            db = db,
            query=query,
            top_k=request.top_k,
            document_id=request.document_id,
            page_number=request.page_number,
            source=request.source
        )
    except Exception as exc:
        logger.exception("Failed to search documents")
        raise HTTPException(
            status_code=500,
            detail="Failed to search documents"
        ) from exc

    return SearchResponse(
        query=query,
        total_results=len(result),
        results=result,
    )


@router.post("/search/bm25", response_model=BM25SearchResponse)
def search_documents_bm25(request: SearchRequest, db: Session = Depends(get_db)):
    query = request.query.strip()
    if not query:
        raise HTTPException(
            status_code=422,
            detail="Query must not be blank"
        )
    try:
        results = bm25_search(
            db=db,
            query=query,
            top_k=request.top_k,
            document_id=request.document_id,
            page_number=request.page_number,
            source=request.source
        )

    except Exception as exc:
        logger.exception("BM25 search failed")
        raise HTTPException(
            status_code=500,
            detail="Failed to perform BM25 search"
        ) from exc

    return BM25SearchResponse(
        query=query,
        total_results=len(results),
        results=results
    )


async def validate_upload(file: UploadFile) -> str:
    """Validate the extension, MIME type and signature. Return the extension."""
    extension = await validate_extension(file)
    await validate_mime_type(file, extension)

    header = await file.read(4)
    await file.seek(0)
    validate_signature(header, extension)

    return extension

async def save_upload(file: UploadFile, file_id: UUID, extension: str) -> Path:
    """Store the upload and return its path. No partial file is left on failure."""
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

    temp_path = UPLOAD_DIR / f"{file_id}.part"
    final_path = UPLOAD_DIR / f"{file_id}{extension}"

    try:
        total_size = await upload_file_in_chunks_and_get_size(file, temp_path)
        if total_size == 0:
            raise HTTPException(
                status_code=400,
                detail="Uploaded file is empty"
            )
        temp_path.replace(final_path)
    finally:
        # Already gone if the move succeeded
        temp_path.unlink(missing_ok=True)

    return final_path

def process_document(
    file_path: Path, extension: str, document_id: UUID, source: str
) -> list[DocumentChunk]:
    """Extract, clean and chunk a stored document."""

    #1. extrac the pages
    extracted_pages = extract_document(str(file_path), extension)

    #2. for each page, clean the text#
    for page in extracted_pages:
        page.text = clean_text(page.text)
        page.has_text = bool(page.text)

    calculate_extraction_details(extracted_pages)

    #3. for each page, generate the chunks along with metadata
    document_chunks = create_document_chunks(
        extracted_pages=extracted_pages,
        document_id=document_id,
        source=source,
    )

    return document_chunks

def calculate_extraction_details(extracted_pages):
    total_pages = len(extracted_pages)

    total_characters = sum(
            len(page.text) 
            for page in extracted_pages
        )

    print(f"Total pages/sections: {total_pages}")
    print(f"Total characters: {total_characters}")

async def upload_file_in_chunks_and_get_size(file, temp_path):
    total_size = 0
    async with aiofiles.open(temp_path, "wb") as destination:
        while True:
            chunk = await file.read(CHUNK_SIZE)
            if not chunk:
                break
            total_size += len(chunk)
            if total_size > MAX_FILE_SIZE:
                raise HTTPException(
                        status_code=413,
                        detail="Maximum file size is 10 MB"
                    )
            await destination.write(chunk)
    return total_size

@router.post(
    "/search/hybrid",
    response_model=HybridSearchResponse
)
def search_documents_hybrid(
    request: SearchRequest,
    db: Session = Depends(get_db)
):

    query = request.query.strip()

    if not query:
        raise HTTPException(
            status_code=422,
            detail="Query must not be blank"
        )

    try:
        results = hybrid_search(
            db=db,
            query=query,
            top_k=request.top_k,
            document_id=request.document_id,
            page_number=request.page_number,
            source=request.source
        )

    except Exception as exc:
        logger.exception("Hybrid search failed")

        raise HTTPException(
            status_code=500,
            detail="Failed to perform hybrid search"
        ) from exc

    return HybridSearchResponse(
        query=query,
        total_results=len(results),
        results=results
    )