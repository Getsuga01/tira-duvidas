"""Database models for document chunks with pgvector."""

from datetime import date

from pgvector.sqlalchemy import Vector
from sqlalchemy import BigInteger, Date, Index, Integer, String, Text, func
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    """Base class for all models."""
    pass


class DocumentChunk(Base):
    """SQLAlchemy model for document chunks with pgvector embeddings."""

    __tablename__ = "document_chunks"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    embedding: Mapped[list[float] | None] = mapped_column(Vector(768), nullable=True)
    source: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    article: Mapped[str | None] = mapped_column(String(255), nullable=True, index=True)
    section: Mapped[str | None] = mapped_column(String(255), nullable=True)
    page: Mapped[int | None] = mapped_column(Integer, nullable=True)
    created_at: Mapped[date] = mapped_column(
        Date, nullable=False, server_default=func.current_date()
    )

    # Table-level indexes for common query patterns
    __table_args__ = (
        Index("ix_document_chunks_source_article", "source", "article"),
    )

    def __repr__(self) -> str:
        return f"<DocumentChunk(id={self.id}, source={self.source}, article={self.article})>"
