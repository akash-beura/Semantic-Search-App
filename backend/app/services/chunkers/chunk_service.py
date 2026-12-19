from app.schemas.documents import DocumentChunk, ExtractedRecord
from uuid import UUID
from app.services.chunkers.recursive_text_chunker import chunk_text


def create_document_chunks(
    extracted_records: list[ExtractedRecord],
    document_id: UUID,
    source: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> list[DocumentChunk]:
    
    document_chunks = []
    chunk_index = 0

    for record in extracted_records:
        
        if not record.text.strip():
            continue

        chunks = chunk_text(
            record.text,
            chunk_size,
            chunk_overlap
        )

        for chunk in chunks:
            document_chunks.append(
                DocumentChunk(
                    document_id=document_id,
                    chunk_index=chunk_index,
                    page_number=record.page_number,
                    source=source,
                    content=chunk
                )
            )
            chunk_index+=1
    return document_chunks

