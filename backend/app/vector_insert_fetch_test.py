from sqlalchemy import select

from app.database import SessionLocal
from app.models import Document, DocumentChunkRecord


# Create a 768-dimensional vector
sample_vector = [0.1] * 768

with SessionLocal() as db:

    # Insert a document and a chunk with its vector
    document = Document(
        title="Spring Boot",
        filename="spring_boot.txt",
        content_type="text/plain"
    )

    document.chunks.append(
        DocumentChunkRecord(
            chunk_index=0,
            content="Spring Boot is a Java framework",
            chunk_metadata={"topic": "Spring Boot"},
            embedding=sample_vector
        )
    )

    db.add(document)
    db.commit()

    print("Vector inserted successfully!")

    # Retrieve vectors
    chunks = db.scalars(select(DocumentChunkRecord)).all()

    for chunk in chunks:
        print(chunk.content)
        print("Vector dimensions:", len(chunk.embedding))
