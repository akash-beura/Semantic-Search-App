from pydantic import BaseModel, Field
from uuid import UUID

class DocumentUploadResponse(BaseModel):
    filename: str
    stored_filename: str
    status: str
    message: str
    total_chunks: int


class ExtractedPage(BaseModel):
    page_number: int | None = None
    text: str
    has_text: bool


class DocumentChunk(BaseModel):
    document_id: UUID
    chunk_index: int = Field(ge=0)
    page_number: int | None = None
    source: str
    content: str

class EmbeddedDocumentChunk(DocumentChunk):
    embedding: list[float]