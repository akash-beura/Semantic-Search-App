from pathlib import Path
from uuid import uuid4
from fastapi import APIRouter, File, HTTPException, UploadFile
import aiofiles
from app.schemas.documents import DocumentUploadResponse

router = APIRouter(
    prefix="/documents",
    tags=["Documents"]
)

UPLOAD_DIRECTORY = Path("storage/uploads")
CHUNK_SIZE = 1024 * 1024 ###1MB

@router.post("/upload", response_model=DocumentUploadResponse)
async def upload_document(file: UploadFile = File(...)):

    file_id = uuid4()
    extension = Path(file.filename or "").suffix
    stored_filename = f"{file_id}{extension}"

    # Create storage directory if it doesn't exist
    UPLOAD_DIRECTORY.mkdir(parents=True, exist_ok=True)

    file_path = UPLOAD_DIRECTORY / stored_filename

    try:
        async with aiofiles.open(file_path, "wb") as destination:
            while True:
                chunk = await file.read(CHUNK_SIZE)
                if not chunk:
                    break
                await destination.write(chunk)
        
        return DocumentUploadResponse(
            filename = file.filename or "unnamed",
            stored_filename = stored_filename,
            status = "uploaded"
            message = "file uploaded successfully"
        )
    except Exception:
        file_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=500,
            detail="Failed to upload document"
        )

    finally:
        await file.close()