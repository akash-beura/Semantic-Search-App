# DevDocs Finder

Upload PDF, DOCX and TXT documents, then search them by meaning instead of exact keywords.

The app splits each document into chunks, turns the chunks into vectors with a local [Ollama](https://ollama.com) model, and stores them in PostgreSQL with [pgvector](https://github.com/pgvector/pgvector). A search returns the passages closest in meaning to your question.

> **Known issue:** the backend currently fails to start with a `SyntaxError`. A comma is missing after `document_id=request.document_id` in [`documents.py`, line 113](backend/app/api/routes/documents.py#L113). Add it before following the steps below, then delete this note.

**Contents:** [Getting started](#getting-started) · [Configuration](#configuration) · [API](#api) · [How it works](#how-it-works) · [Project structure](#project-structure) · [Database migrations](#database-migrations) · [Status and limitations](#status-and-limitations)

## Tech stack

| Part | Technology |
|---|---|
| API | FastAPI, Uvicorn, Pydantic |
| Database | PostgreSQL 17 with pgvector, SQLAlchemy 2, Alembic, psycopg 3 |
| Embeddings | Ollama with `nomic-embed-text` (768 dimensions) |
| Text extraction | PyMuPDF (PDF), python-docx (DOCX) |
| Chunking | LangChain text splitters |
| Frontend | Plain HTML, CSS and JavaScript, served by FastAPI |

## Getting started

You need Python 3.10 or newer (developed on 3.14), Docker, and Ollama.

**1. Start the database** from the project root. It listens on port **5433**.

```bash
docker compose up -d
```

**2. Download the embedding model.** Ollama must be running.

```bash
ollama pull nomic-embed-text
```

**3. Install the Python packages.**

```bash
python3 -m venv backend/.venv
source backend/.venv/bin/activate
pip install -r backend/requirements.txt
```

**4. Create `backend/.env`.** These values match the local development database in `docker-compose.yml`.

```dotenv
DATABASE_URL=postgresql+psycopg://devdocs_user:devdocs_password@localhost:5433/devdocs
EMBEDDING_MODEL=nomic-embed-text
EMBEDDING_DIMENSIONS=768
```

**5. Create the tables** from the project root.

```bash
alembic upgrade head
```

**6. Run the app** from `backend/`, because uploads are saved relative to the current folder.

```bash
cd backend
uvicorn app.main:app --reload
```

| Address | What it is |
|---|---|
| http://localhost:8000 | Upload and search page |
| http://localhost:8000/docs | Interactive API documentation |

## Configuration

Environment variables, read from `backend/.env`. Variables already set in your shell take precedence.

| Variable | Required | Default | Purpose |
|---|---|---|---|
| `DATABASE_URL` | Yes | – | PostgreSQL connection string |
| `EMBEDDING_MODEL` | No | `nomic-embed-text` | Ollama model |
| `EMBEDDING_DIMENSIONS` | No | `768` | Expected vector length |

If you change the model, upload your documents again: search ignores chunks made by a different model. A model with a different vector length also needs a new `EMBEDDING_DIMENSIONS` value, a change to `Vector(768)` in `models.py`, and a migration.

These settings are in the code:

| Setting | Value | Location |
|---|---|---|
| Maximum file size | 10 MB | [`file_config.py`](backend/app/core/file_config.py) |
| Allowed file types | `.pdf`, `.docx`, `.txt` | [`file_config.py`](backend/app/core/file_config.py) |
| Chunk size and overlap | 1000 and 200 characters | [`chunk_service.py`](backend/app/services/chunkers/chunk_service.py) |
| Minimum similarity | 0.70 | [`search_service.py`](backend/app/services/search/search_service.py) |

## API

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/documents/upload` | Upload and index a document |
| `POST` | `/documents/search` | Search the indexed documents |
| `POST` | `/documents/search/bm25` | Rank chunks by keyword match. Accepts the same request fields as `/documents/search` and returns `bm25_score` for each result. |
| `GET` | `/health` | Check that the API is running |
| `GET` | `/health/db` | Check the database connection |
| `GET` | `/health/pgvector` | Check that pgvector is enabled |

All fields are described in [docs/data-models.md](docs/data-models.md).

### Upload a document

```bash
curl -F "file=@guide.pdf;type=application/pdf" http://localhost:8000/documents/upload
```

```json
{
  "filename": "guide.pdf",
  "stored_filename": "0b0f6c1e-5a55-4c0e-9d0c-2f4f1f5f7a11.pdf",
  "status": "uploaded",
  "message": "Document uploaded, extracted and chunked successfully",
  "total_chunks": 42
}
```

| Status | Reason |
|---|---|
| `400` | The TXT file is empty (an empty PDF or DOCX returns `415`) |
| `413` | The file is larger than 10 MB |
| `415` | Unsupported extension, or the MIME type or content doesn't match it |
| `422` | No file was sent, or its text can't be read: a corrupted file, a password-protected PDF, or a TXT file that isn't UTF-8 |
| `500` | Any other failure, such as Ollama or the database being unavailable |

### Search

Only `query` is required.

```bash
curl http://localhost:8000/documents/search \
  -H "Content-Type: application/json" \
  -d '{"query": "How do I configure a connection pool?", "top_k": 3, "source": "guide.pdf"}'
```

| Field | Default | Description |
|---|---|---|
| `query` | – | 1 to 2000 characters |
| `top_k` | `5` | Maximum number of results, 1 to 50 |
| `document_id` | – | Search one document only |
| `page_number` | – | Search one page number only (PDFs) |
| `source` | – | Search one filename only (exact match) |

```json
{
  "query": "How do I configure a connection pool?",
  "total_results": 1,
  "results": [
    {
      "chunk_id": "6f1c2a34-8f0b-4a56-b0f7-3a1f0f6f9d20",
      "document_id": "0b0f6c1e-5a55-4c0e-9d0c-2f4f1f5f7a11",
      "chunk_index": 7,
      "filename": "guide.pdf",
      "title": "guide.pdf",
      "page_number": 3,
      "source": "guide.pdf",
      "content": "To configure the connection pool...",
      "cosine_distance": 0.18,
      "cosine_similarity": 0.82
    }
  ]
}
```

An empty `results` list means no chunk matched the filters and reached the minimum similarity. Invalid or blank queries return `422`; other failures return `500`.

## How it works

**Upload**

1. **Validate** the extension, MIME type and first bytes of the file.
2. **Store** it in `backend/storage/uploads/` under a generated ID.
3. **Extract** the text: page by page for PDFs, as one block for DOCX and TXT.
4. **Clean** up extra spaces and blank lines.
5. **Chunk** the text, preferring to split at paragraphs, then lines, then words.
6. **Embed** all chunks in one Ollama request.
7. **Save** the document and its chunks in one database transaction.

If a step fails, the stored file is removed.

**Search**

1. **Embed** the query with the same model.
2. **Filter** by embedding model, plus any document, page or filename given.
3. **Rank** by cosine distance, keeping chunks with a similarity of at least 0.70.
4. **Return** up to `top_k` results, closest first.

An HNSW index on the embeddings lets PostgreSQL run an approximate search instead of comparing every chunk.

## Project structure

```
├── backend/
│   ├── app/
│   │   ├── main.py             App setup, health checks, frontend hosting
│   │   ├── database.py         Settings, engine and sessions
│   │   ├── models.py           Database tables
│   │   ├── api/routes/         Upload and search endpoints
│   │   ├── core/               File upload limits and types
│   │   ├── exceptions/         Extraction errors
│   │   ├── schemas/            Pydantic schemas and DTOs
│   │   └── services/
│   │       ├── extractors/     File validation and text extraction
│   │       ├── cleaners/       Text clean-up
│   │       ├── chunkers/       Splitting text into chunks
│   │       ├── embeddings/     Ollama calls
│   │       ├── persistence/    Saving documents and chunks
│   │       └── search/         Vector search
│   ├── storage/uploads/        Uploaded files
│   └── requirements.txt
├── docs/                       Further documentation
├── frontend/                   Web page
├── migrations/                 Alembic migrations
├── alembic.ini
└── docker-compose.yml          PostgreSQL with pgvector
```

## Database migrations

Run these from the project root with the virtual environment active.

```bash
alembic upgrade head                               # apply all migrations
alembic revision --autogenerate -m "description"   # create one after changing models.py
alembic downgrade -1                               # undo the latest
```

Review generated migrations before applying them. The HNSW index isn't declared in `models.py`, so autogenerate may try to drop it.

## Status and limitations

Upload, search and the web page are implemented. A **context builder**, which would combine search results into one block of text with its sources, is in progress: only its [schemas](backend/app/schemas/context.py) exist.

- There is no authentication, so don't expose the app publicly as it is.
- There are no endpoints to list or delete documents.
- There is no OCR. A file with no extractable text, such as a scanned PDF, uploads successfully with `total_chunks: 0` and can't be found.
- In DOCX files, all table text is placed after the paragraphs, not in its original position.
- Uploading the same file twice creates two documents.
- Uploaded files in `backend/storage/uploads/` are not ignored by Git, so take care not to commit them.
- The web page can filter by page and filename, but not by document ID.
- There is no automated test suite. `backend/app/vector_insert_fetch_test.py` is a manual script that **inserts a sample row** into the configured database.

## Further documentation

- [Data models, schemas and DTOs](docs/data-models.md)
- [Milestone 5: vector indexing and optimisation](docs/milestone-5-vector-indexing.md), a hands-on guide. Skip its index migration (Part 4.2), which already exists as `73ee88d6e9e0`. Its benchmark scripts, `models.py` change and `ef_search` tuning aren't in the repo.
