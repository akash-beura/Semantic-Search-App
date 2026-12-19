from pydantic import BaseModel

class DocumentUploadResponse:
    filename: str
    stored_filename: str
    status: str
    message: str