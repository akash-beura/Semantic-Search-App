
import logging
from uuid import UUID

from sqlalchemy.orm import Session

from app.models import Document, DocumentChunkRecord
from app.schemas.documents import EmbeddedDocumentChunk

from app.services.embeddings.embeeding_service import (
    EMBEDDING_MODEL,
)


logger = logging.getLogger(__name__)


def persist_document(
    db: Session,
    document_id: UUID,
    filename: str,
    content_type: str,
    chunks: list[EmbeddedDocumentChunk],
) -> int:

    try:
        # Step 2: Create the parent document.
        document = Document(
            id=document_id,
            title=filename,
            filename=filename,
            content_type=content_type,
        )

        db.add(document)

        # Insert parent document within the current transaction.
        db.flush()

        # Step 3: Convert Pydantic chunks into SQLAlchemy records.
        chunk_records = []

        for chunk in chunks:

            record = DocumentChunkRecord(
                document_id=chunk.document_id,
                chunk_index=chunk.chunk_index,
                content=chunk.content,
                chunk_metadata={
                    "page_number": chunk.page_number,
                    "source": chunk.source,
                },
                embedding=chunk.embedding,
                embedding_model=EMBEDDING_MODEL,
            )

            chunk_records.append(record)

        # Step 4: Add all chunk records.
        db.add_all(chunk_records)

        # Step 5: Commit everything together.
        db.commit()

        logger.info(
            "Successfully persisted document %s with %d chunks",
            document_id,
            len(chunk_records),
        )

        return len(chunk_records)

    except Exception:

        db.rollback()

        logger.exception(
            "Failed to persist document %s",
            document_id,
        )
        raise
