from pathlib import Path

from fastapi import FastAPI, Depends
from fastapi.staticfiles import StaticFiles

from sqlalchemy import text
from sqlalchemy.orm import Session

from app.database import get_db
from app.api.routes.documents import router as document_router
from app.api.routes.rag import router as rag_router

app = FastAPI(
    title="Decdocs Finder app",
    description="App to find tech related queries"
)
app.include_router(document_router)
app.include_router(rag_router)

@app.get("/health")
def health_check():
    return {
        "status": "healthy.."
    }

@app.get("/health/db")
def db_health_check(db: Session = Depends(get_db)):
    result = db.execute(
        text("SELECT version()")
    )

    return {
        "status": "connected",
        "database": result.scalar()
    }

@app.get("/health/pgvector")
def pgvector_health(db: Session = Depends(get_db)):

    result = db.execute(
        text("SELECT '[1,2,3]'::vector")
    )

    return {
        "pgvector": "enabled",
        "test_vector": str(result.scalar())
    }

# Mounted last so it doesn't shadow the API routes above
FRONTEND_DIR = Path(__file__).resolve().parents[2] / "frontend"
app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
