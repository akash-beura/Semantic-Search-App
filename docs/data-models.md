# Data models, schemas and DTOs

Every data structure in the backend, where it lives, and how they connect. For setup and the API, see the [README](../README.md).

The repo has no separate "DTO" package. Pydantic classes in `app/schemas/` fill that role, so this document groups them by what they do:

| Kind | Library | Location | Classes |
|---|---|---|---|
| Database models | SQLAlchemy | [`app/models.py`](../backend/app/models.py) | `Document`, `DocumentChunkRecord` |
| API schemas (request and response) | Pydantic | [`app/schemas/`](../backend/app/schemas/) | `DocumentUploadResponse`, `SearchRequest`, `SearchResult`, `SearchResponse` |
| Internal DTOs (passed between services) | Pydantic | [`app/schemas/documents.py`](../backend/app/schemas/documents.py) | `ExtractedPage`, `DocumentChunk`, `EmbeddedDocumentChunk` |
| Context builder DTOs (**not used yet**) | Pydantic | [`app/schemas/context.py`](../backend/app/schemas/context.py) | `ContextSource`, `ContextBuilderResult` |
| Settings | pydantic-settings | [`app/database.py`](../backend/app/database.py) | `Settings` |

## How they connect

```
UPLOAD   file → ExtractedPage → DocumentChunk → EmbeddedDocumentChunk → Document + DocumentChunkRecord
                (extract, clean)   (chunk)          (embed)                 (persist)
         response: DocumentUploadResponse

SEARCH   SearchRequest → query on DocumentChunkRecord ⋈ Document → SearchResult → SearchResponse
```

## Database models

Both inherit from `Base`, defined in `app/database.py`. One `Document` has many `DocumentChunkRecord`s.

```mermaid
erDiagram
    documents ||--o{ document_chunks : "has"
    documents {
        uuid id PK
        varchar(255) title
        varchar(255) filename
        varchar(100) content_type
        timestamptz created_at
    }
    document_chunks {
        uuid id PK
        uuid document_id FK
        int chunk_index
        text content
        jsonb metadata
        varchar(100) embedding_model
        vector(768) embedding
        timestamptz created_at
    }
```

### `Document` (table `documents`)

One row per uploaded file. All columns are `NOT NULL`.

| Attribute | Column type | Default | Notes |
|---|---|---|---|
| `id` | `UUID`, primary key | `uuid4()` | On upload, set explicitly to the ID also used for the stored filename |
| `title` | `VARCHAR(255)` | – | Currently always the same as `filename` |
| `filename` | `VARCHAR(255)` | – | Original name of the uploaded file |
| `content_type` | `VARCHAR(100)` | – | MIME type sent by the client |
| `created_at` | `TIMESTAMPTZ` | Current UTC time | |
| `chunks` | Relationship | – | `list[DocumentChunkRecord]`, cascade `all, delete-orphan` |

### `DocumentChunkRecord` (table `document_chunks`)

One row per chunk of text, with its embedding. All columns are `NOT NULL`.

| Attribute | Column type | Default | Notes |
|---|---|---|---|
| `id` | `UUID`, primary key | `uuid4()` | |
| `document_id` | `UUID`, foreign key | – | References `documents.id`, `ON DELETE CASCADE` |
| `chunk_index` | `INTEGER` | – | Zero-based position in the whole document, not per page |
| `content` | `TEXT` | – | Chunk text |
| `chunk_metadata` | `JSONB` | `{}` | **The column is named `metadata`**; see below |
| `embedding_model` | `VARCHAR(100)` | `nomic-embed-text` | Search only compares chunks made by the current model |
| `embedding` | `VECTOR(768)` | – | pgvector type |
| `created_at` | `TIMESTAMPTZ` | Current UTC time | |
| `document` | Relationship | – | The parent `Document` |

**Metadata.** The Python attribute is `chunk_metadata` because SQLAlchemy reserves `metadata` on model classes. The upload pipeline stores:

```json
{ "page_number": 3, "source": "guide.pdf" }
```

`page_number` is `null` for DOCX and TXT files.

**Constraints and indexes**

| Name | Definition |
|---|---|
| `uq_document_chunk_index` | Unique on (`document_id`, `chunk_index`) |
| `ix_document_chunks_embedding_hnsw` | HNSW on `embedding`, `vector_cosine_ops`, `m = 16`, `ef_construction = 64` |

The HNSW index exists only in the migration, not in `models.py`. Alembic autogenerate may therefore propose dropping it, so check generated migrations before applying them.

Defaults in the tables above are applied by SQLAlchemy, not the database. The one exception is `embedding_model`, which the migration also gives a server default.

### Migrations

| Order | Revision | Change |
|---|---|---|
| 1 | `31c3be1a925c` | Enables the `vector` extension and creates both tables |
| 2 | `4dd09e09c480` | Adds `embedding_model` and the unique constraint |
| 3 | `73ee88d6e9e0` | Adds the HNSW index |

## API schemas

### `DocumentUploadResponse`

Response of `POST /documents/upload`. The request is a multipart form, so it has no schema class.

| Field | Type | Notes |
|---|---|---|
| `filename` | `str` | Original filename |
| `stored_filename` | `str` | Name on disk: `<document id><extension>` |
| `status` | `str` | `"uploaded"` |
| `message` | `str` | Success message |
| `total_chunks` | `int` | Number of chunks created |

The document ID has no field of its own; it is the part of `stored_filename` before the extension.

### `SearchRequest`

Body of `POST /documents/search`.

| Field | Type | Default | Validation | Notes |
|---|---|---|---|---|
| `query` | `str` | Required | 1–2000 characters | The route also rejects whitespace-only queries |
| `top_k` | `int` | `5` | 1–50 | Maximum number of results |
| `document_id` | `UUID \| None` | `None` | Valid UUID | Limits search to one document |
| `page_number` | `int \| None` | `None` | ≥ 1 | Only matches PDF chunks |
| `source` | `str \| None` | `None` | At least 1 character | Exact, case-sensitive filename match |

### `SearchResult`

One matching chunk, combining fields from both tables.

| Field | Type | Comes from |
|---|---|---|
| `chunk_id` | `UUID` | `DocumentChunkRecord.id` |
| `document_id` | `UUID` | `DocumentChunkRecord.document_id` |
| `chunk_index` | `int` | `DocumentChunkRecord.chunk_index` |
| `filename` | `str` | `Document.filename` |
| `title` | `str` | `Document.title` |
| `page_number` | `int \| None` | Chunk metadata |
| `source` | `str` | Chunk metadata, or `Document.filename` if the key is missing |
| `content` | `str` | `DocumentChunkRecord.content` |
| `cosine_distance` | `float` | Computed by pgvector; lower is closer |
| `cosine_similarity` | `float` | `1 - cosine_distance`; higher is closer |

### `SearchResponse`

| Field | Type | Notes |
|---|---|---|
| `query` | `str` | The query with surrounding whitespace removed |
| `total_results` | `int` | Number of results returned, not the number of matches in the database |
| `results` | `list[SearchResult]` | Closest first |

## Internal DTOs

These never appear in an API response.

### `ExtractedPage`

Output of the extractors. A PDF produces one per page; DOCX and TXT files produce one for the whole file.

| Field | Type | Default | Notes |
|---|---|---|---|
| `page_number` | `int \| None` | `None` | Starts at 1 for PDFs; `None` for DOCX and TXT |
| `text` | `str` | Required | Replaced in place by the cleaned text |
| `has_text` | `bool` | Required | Recalculated after cleaning |

### `DocumentChunk`

Output of the chunker.

| Field | Type | Default | Notes |
|---|---|---|---|
| `document_id` | `UUID` | Required | |
| `chunk_index` | `int` | Required | ≥ 0 |
| `page_number` | `int \| None` | `None` | Copied from the `ExtractedPage` |
| `source` | `str` | Required | Original filename |
| `content` | `str` | Required | Chunk text |

### `EmbeddedDocumentChunk`

Extends `DocumentChunk` with one field:

| Field | Type | Notes |
|---|---|---|
| `embedding` | `list[float]` | The schema does not check its length; the database column requires 768 values |

When saved, it maps to `DocumentChunkRecord` field by field, except that `page_number` and `source` go into `chunk_metadata`.

## Context builder DTOs (not used yet)

Defined for the upcoming context builder. No service or route uses them, so the field meanings below are inferred from their names and from `SearchResult`.

### `ContextSource`

Appears to identify a chunk used in the context, so an answer can cite it. All its fields also exist on `SearchResult`.

| Field | Type | Default |
|---|---|---|
| `chunk_id` | `UUID` | Required |
| `document_id` | `UUID` | Required |
| `filename` | `str` | Required |
| `chunk_index` | `int` | Required |
| `page_number` | `int \| None` | `None` |
| `source` | `str` | Required |
| `cosine_similarity` | `float` | Required |

### `ContextBuilderResult`

| Field | Type | Likely meaning |
|---|---|---|
| `context` | `str` | Combined text of the selected chunks |
| `sources` | `list[ContextSource]` | Where that text came from |
| `total_chunks` | `int` | Number of chunks included |

## Settings

`Settings` reads `backend/.env` and ignores keys it doesn't define. Variables already set in the shell take precedence.

| Field | Type | Notes |
|---|---|---|
| `DATABASE_URL` | `str` | Required; the app fails on startup without it |

`EMBEDDING_MODEL` and `EMBEDDING_DIMENSIONS` are not part of this class. The [embedding service](../backend/app/services/embeddings/embeeding_service.py) reads them directly from the environment.
