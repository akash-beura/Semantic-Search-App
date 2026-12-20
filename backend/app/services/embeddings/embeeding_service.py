import ollama
import os

from dotenv import load_dotenv
from app.schemas.documents import (
    DocumentChunk,
    EmbeddedDocumentChunk,
)

load_dotenv()
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "nomic-embed-text")
EMBEDDING_DIMENSIONS = int(os.getenv("EMBEDDING_DIMENSIONS", "768"))


def generate_embedding(text: str) -> list[float]:
    if not text or not text.strip():
        raise ValueError("empty text..")
    
    response = ollama.embed(
        model=EMBEDDING_MODEL,
        input=text
    )

    embedding = response.embeddings[0]

    if len(embedding) != EMBEDDING_DIMENSIONS:
        raise ValueError(
            f"Expected {EMBEDDING_DIMENSIONS} dimensions, "
            f"received {len(embedding)}"
        )
    
    return embedding

def embed_document_chunk(chunk: DocumentChunk) -> EmbeddedDocumentChunk:
    return EmbeddedDocumentChunk(**chunk.model_dump(), 
                                 embedding=generate_embedding(chunk.content))


def embed_document_chunks_batch(chunks: list[DocumentChunk]) -> list[EmbeddedDocumentChunk]:
    if not chunks:
        return []
    
    texts = [chunk.content for chunk in chunks]

    if any(not text or not text.strip() for text in texts):
        raise ValueError("Cant emved empty content..")
    
    try:
        response = ollama.embed(
            model=EMBEDDING_MODEL,
            dimensions=EMBEDDING_DIMENSIONS,
            input=texts
        )

        embeddings = response.embeddings

        if len(embeddings) != len(chunks):
            raise ValueError(
                "Number of embeddings does not match number of chunks"
            )

        embedded_chunks = [EmbeddedDocumentChunk(**chunk.model_dump(), embedding=embedding) 
                           for chunk, embedding in zip(chunks, response.embeddings)]
           
        return embedded_chunks
    except Exception:
        raise

def generate_query_embs(query: str) -> list[float]:
    
    if not query or not query.strip():
        raise ValueError("invalid query...")
    
    return generate_embedding(query.strip())
    