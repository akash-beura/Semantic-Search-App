import re
from rank_bm25 import BM25Okapi

from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import Document, DocumentChunkRecord
from app.schemas.search import BM25SearchResult

def bm25_search(db: Session, query: str, top_k: int = 5,
           document_id: UUID | None = None,
           page_number: int | None = None,
           source: str | None = None) -> list[BM25SearchResult]:
    
    # 1. Add any requested filters
    filters = []
    add_filters(document_id, page_number, source, filters)

    # 2. Build the chunk query
    statement = (
        select(
            DocumentChunkRecord.id.label("chunk_id"),
            DocumentChunkRecord.document_id,
            DocumentChunkRecord.chunk_index,
            DocumentChunkRecord.content,
            DocumentChunkRecord.chunk_metadata,
            Document.filename,
            Document.title
        )
        .join(
            Document,
            Document.id == DocumentChunkRecord.document_id
        )
        .where(*filters)
        .order_by(DocumentChunkRecord.id)
    )
    # 3. Fetch matching chunks
    rows = db.execute(statement).all()

    # 4. Return early if no chunks match
    if not rows:
        return []
    
    # 5. Rank the chunks with BM25
    ranked_chunks = fetch_ranked_chunk(query, top_k, rows)

    # 6. Convert ranked chunks to search results
    results = []

    for i, score in ranked_chunks:
        row = rows[i]
        metadata = row.chunk_metadata or {}
        results.append(
            BM25SearchResult(
                chunk_id=row.chunk_id,
                document_id=row.document_id,
                filename=row.filename,
                title=row.title,
                chunk_index=row.chunk_index,
                content=row.content,
                page_number=metadata.get("page_number"),
                source=metadata.get("source") or row.filename,
                bm25_score=score
            )
        )
    return results

def fetch_ranked_chunk(query, top_k, rows):
    # 1. Extract chunk text
    contents = [
        row.content for row in rows
    ]
    # 2. Rank chunks by their text
    ranked_chunks = rank_chunks(contents=contents, query=query, top_k=top_k)
    return ranked_chunks



def add_filters(document_id, page_number, source, filters):
    # 1. Filter by document ID
    if document_id is not None:
        filters.append(
            DocumentChunkRecord.document_id == document_id
        )

    # 2. Filter by page number
    if page_number is not None:
        filters.append(
            DocumentChunkRecord.chunk_metadata[
                "page_number"
            ].as_integer() == page_number
        )

    # 3. Filter by source
    if source is not None:
        filters.append(
            DocumentChunkRecord.chunk_metadata[
                "source"
            ].as_string() == source
        )




def tokenize_to_words(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())

def rank_chunks(contents: list[str],
                 query: str, top_k: int=5) -> list[tuple[int, float]]:
    # 1. Tokenize the chunk text and query
    corpus = [tokenize_to_words(content) for content in contents]
    query_tokens = tokenize_to_words(query)

    # 2. Return early if ranking has no usable input
    if not any(corpus) or not query_tokens or top_k <= 0:
        return []
    
    # 3. Build the BM25 index
    bm25 = BM25Okapi(corpus)

    # 4. Score each chunk against the query
    scores = bm25.get_scores(query_tokens)

    # 5. Collect unique query terms
    query_terms = set(query_tokens)

    # 6. Keep chunks that contain a query term
    ranked_chunks = [
        (index, float(score))
        for index, score in enumerate(scores)
        if query_terms.intersection(corpus[index])
    ]

    # 7. Sort by score descending
    ranked_chunks.sort(
        key=lambda item: item[1],
        reverse=True
    )

    # 8. Return Top-K
    return ranked_chunks[:top_k]
