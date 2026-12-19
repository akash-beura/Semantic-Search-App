
from pathlib import Path
from uuid import uuid4

import aiofiles
from fastapi import APIRouter, File, HTTPException, UploadFile

from app.core.file_config import (
    CHUNK_SIZE,
    MAX_FILE_SIZE
)
from app.services.file_validator import (
    validate_extension,
    validate_mime_type,
    validate_signature
)
from app.schemas.documents import DocumentUploadResponse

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

    try:
        # Step 1: Validate extension
        extension = await validate_extension(file)
        # Step 2: Validate declared MIME type
        await validate_mime_type(file, extension)
        # Step 3: Inspect actual file content
        header = await file.read(4)
        await file.seek(0)
        validate_signature(header, extension)

        # Step 4: Prepare storage
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

        stored_filename = f"{file_id}{extension}"

        temp_path = UPLOAD_DIR / f"{file_id}.part"
        final_path = UPLOAD_DIR / stored_filename
        total_size = 0

        # Step 5: Stream upload with size restriction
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

        # Step 6: Reject empty documents
        if total_size == 0:
            raise HTTPException(
                status_code=400,
                detail="Uploaded file is empty"
            )

        # Step 7: Move completed upload to final location
        temp_path.replace(final_path)

        return DocumentUploadResponse(
            filename=file.filename or "unnamed",
            stored_filename=stored_filename,
            status="uploaded",
            message="File uploaded successfully"
        )

    except HTTPException:
        if temp_path:
            temp_path.unlink(missing_ok=True)
        raise

    except Exception:
        if temp_path:
            temp_path.unlink(missing_ok=True)

        raise HTTPException(
            status_code=500,
            detail="Failed to upload document"
        )

    finally:
        await file.close()
