"""add hnsw vector index

Revision ID: 73ee88d6e9e0
Revises: 4dd09e09c480
Create Date: 2026-12-20 19:13:22.994249

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = '73ee88d6e9e0'
down_revision: Union[str, Sequence[str], None] = '4dd09e09c480'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.execute("""
        CREATE INDEX ix_document_chunks_embedding_hnsw
        ON document_chunks
        USING hnsw (embedding vector_cosine_ops)
        WITH (
            m = 16,
            ef_construction = 64
        );
    """)


def downgrade() -> None:
    """Downgrade schema."""
    op.execute("""
        DROP INDEX IF EXISTS ix_document_chunks_embedding_hnsw;
    """)
