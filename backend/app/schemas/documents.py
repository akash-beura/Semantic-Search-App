from pydantic import BaseModel

class DocumentUploadResponse(BaseModel):
    filename: str
    stored_filename: str
    status: str
    message: str
