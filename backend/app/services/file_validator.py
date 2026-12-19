
from pathlib import Path

from fastapi import HTTPException, UploadFile

from app.core.file_config import (
    ALLOWED_EXTENSIONS,
    ALLOWED_MIME_TYPES
)


async def validate_extension(file: UploadFile) -> str:

    filename = file.filename or ""
    extension = Path(filename).suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=415,
            detail="Unsupported file extension"
        )

    return extension


async def validate_mime_type(
    file: UploadFile,
    extension: str
) -> None:

    content_type = (file.content_type or "").lower()

    allowed_types = ALLOWED_MIME_TYPES[extension]

    if content_type not in allowed_types:
        raise HTTPException(
            status_code=415,
            detail="File MIME type does not match its extension"
        )



def validate_signature(header: bytes, extension: str) -> None:

    if extension == ".pdf":
        valid = header.startswith(b"%PDF")

    elif extension == ".docx":
        valid = header.startswith(b"PK")

    else:
        # TXT has no fixed magic-byte signature.
        valid = True

    if not valid:
        raise HTTPException(
            status_code=415,
            detail="File content does not match its extension"
        )

