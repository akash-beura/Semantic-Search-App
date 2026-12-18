from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, DeclarativeBase
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

ENV_FILE = Path(__file__).resolve().parents[1] / ".env"  # backend/.env

class Settings(BaseSettings):
    DATABASE_URL: str

    model_config = SettingsConfigDict(env_file=ENV_FILE, extra="ignore")

settings = Settings()

#cr8s engine and establishes cnn betwen py and pg
engine = create_engine(
    settings.DATABASE_URL,
    pool_pre_ping = True
)

SessionLocal = sessionmaker(
    bind = engine,
    autoflush=False,
    autocommit = False
)

# This will be used with Entity classes for ORM mappng
class Base(DeclarativeBase):
    pass

def get_db():
    db = SessionLocal()

    try:
        yield db
    finally:
        db.close()