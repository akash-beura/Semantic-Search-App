
import aiofiles
from app.schemas.documents import DocumentChunk, ExtractedRecord

from pathlib import Path
from uuid import uuid4
from fastapi import APIRouter, File, HTTPException, UploadFile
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

router = APIRouter(
    prefix="/documents",
    tags=["Documents"]
)

UPLOAD_DIR = Path("storage/uploads")


@router.post(
    "/upload",
    response_model=DocumentUploadResponse
)
async def upload_document(file: UploadFile = File(...)):

    file_id = uuid4()

    temp_path = None
    final_path = None
    upload_completed = False

    try:
        # Step 1: Validate extension
        extension = await validate_extension(file)

        # Step 2: Validate declared MIME type
        await validate_mime_type(file, extension)

        # Step 3: Validate actual file signature
        header = await file.read(4)
        await file.seek(0)

        validate_signature(header, extension)

        # Step 4: Prepare storage
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

        stored_filename = f"{file_id}{extension}"

        temp_path = UPLOAD_DIR / f"{file_id}.part"
        final_path = UPLOAD_DIR / stored_filename

        # Step 5: Stream upload with size restriction
        total_size = await upload_file_in_chunks_and_get_size(file, temp_path)
        # Step 6: Reject empty documents
        if total_size == 0:
            raise HTTPException(
                status_code=400,
                detail="Uploaded file is empty"
            )

        # Step 7: Move completed upload
        temp_path.replace(final_path)

        # Step 8: Extract document text
        extracted_pages = extract_document(str(final_path), extension)

        # Step 9: Clean the extracted page content/text
        for page in extracted_pages:
            page.text = clean_text(page.text)
            page.has_text = bool(page.text)
    
        # Step 10: Calculate extraction metadata
        calculate_extraction_details(extracted_pages)

        # Step 12: Generate chunks with metadata
        document_chunks = create_document_chunks(
            extracted_pages=extracted_pages,
            document_id=file_id,
            source=file.filename or "unnamed",
        )

        for chunk in document_chunks:
            print(f"{chunk.chunk_index} - {chunk.source} - {chunk.page_number}")

        # Upload and extraction succeeded
        upload_completed = True

        return DocumentUploadResponse(
            filename=file.filename or "unnamed",
            stored_filename=stored_filename,
            status="uploaded",
            message="Document uploaded, extracted and chunked successfully",
            total_chunks=len(document_chunks),
        )

    except HTTPException:
        raise

    except Exception as exc:
        print(exc)
        raise HTTPException(
            status_code=500,
            detail="Failed to upload document"
        ) from exc

    finally:
        if not upload_completed:
            if temp_path:
                temp_path.unlink(missing_ok=True)
            if final_path:
                final_path.unlink(missing_ok=True)
        await file.close()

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
