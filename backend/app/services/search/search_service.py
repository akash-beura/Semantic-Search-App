from sqlalchemy import select
from sqlalchemy.orm import Session
from uuid import UUID
from app.services.context.deduplication import remove_semantic_duplicates
from app.models import Document, DocumentChunkRecord
from app.schemas.search import SearchResult
from app.services.embeddings.embeeding_service import (
    EMBEDDING_MODEL,
    generate_embedding
)

def semantic_search(db: Session, query: str, top_k:int = 5,
                    document_id: UUID | None = None,
                    page_number: int | None = None,
                    source: str | None = None) -> list[SearchResult]:
    query = query.strip()
    #1.generate embeing
    query_embedding = generate_embedding(query)
    filters = [
        DocumentChunkRecord.embedding_model == EMBEDDING_MODEL
    ]

    add_filters(document_id, page_number, source, filters)

    similarity_threshold = 0.70

    #2. calculate cosing distance
    cosine_distance = DocumentChunkRecord.embedding.cosine_distance(query_embedding)

    #3. build. vector search query
    statement = (
        select(
            DocumentChunkRecord,
            Document,
            cosine_distance.label("cosine_distance"),
        )
        .join(Document, Document.id == DocumentChunkRecord.document_id)
        .where(*filters,
               cosine_distance <= 1-similarity_threshold)
        .order_by(cosine_distance.asc())
        .limit(top_k)
    )

    rows = db.execute(statement).all()
    if rows:
        rows = remove_semantic_duplicates(rows, 0.95)

    results = []
    for chunk, document, distance in rows:
        metadata = chunk.chunk_metadata
        distance = float(distance)

        results.append(
            SearchResult(
                chunk_id=chunk.id,
                document_id=chunk.document_id,
                filename=document.filename,
                title=document.title,
                chunk_index=chunk.chunk_index,
                content=chunk.content,
                page_number=metadata.get("page_number"),
                source=metadata.get("source", document.filename),
                cosine_distance=distance,
                cosine_similarity=1 - distance,
            )
        )
    return results

def add_filters(document_id, page_number, source, filters):
    if document_id is not None:
        filters.append(
            DocumentChunkRecord.document_id == document_id
        )
    if page_number is not None:
        filters.append(
            DocumentChunkRecord.chunk_metadata["page_number"].as_integer()
            == page_number
        )

    if source is not None:
        filters.append(
            DocumentChunkRecord.chunk_metadata["source"].as_string()
            == source
        )