"""Repository for document chunk database operations with pgvector."""


from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from tira_duvidas.db.models import DocumentChunk


class DocumentRepository:
    """Repository for document chunk CRUD and search operations using pgvector."""

    def __init__(self, session: AsyncSession):
        self.session = session

    async def upsert_chunks(self, chunks: list[DocumentChunk]) -> int:
        """Upsert multiple document chunks using PostgreSQL ON CONFLICT.

        Args:
            chunks: List of DocumentChunk objects to insert/update.

        Returns:
            Number of chunks processed.
        """
        if not chunks:
            return 0

        # Prepare data for bulk upsert
        chunk_data = []
        for chunk in chunks:
            chunk_data.append({
                "content": chunk.content,
                "embedding": chunk.embedding,
                "source": chunk.source,
                "article": chunk.article,
                "section": chunk.section,
                "page": chunk.page,
            })

        # Use PostgreSQL upsert (ON CONFLICT DO UPDATE)
        stmt = pg_insert(DocumentChunk).values(chunk_data)
        stmt = stmt.on_conflict_do_update(
            index_elements=["id"],  # Primary key
            set_={
                "content": stmt.excluded.content,
                "embedding": stmt.excluded.embedding,
                "source": stmt.excluded.source,
                "article": stmt.excluded.article,
                "section": stmt.excluded.section,
                "page": stmt.excluded.page,
            },
        )

        await self.session.execute(stmt)
        await self.session.commit()
        return len(chunks)

    async def similarity_search(
        self,
        query_embedding: list[float],
        k: int = 50,
        source: str | None = None,
        min_similarity: float = 0.0,
    ) -> list[DocumentChunk]:
        """Search for similar chunks using pgvector cosine similarity.

        Args:
            query_embedding: Query vector for similarity search.
            k: Number of results to return.
            source: Optional source filter.
            min_similarity: Minimum cosine similarity threshold (0-1).

        Returns:
            List of DocumentChunk ordered by similarity (highest first).
        """
        # Cosine similarity: 1 - (embedding <=> query_embedding)
        # pgvector uses <=> for cosine distance
        similarity_expr = 1 - DocumentChunk.embedding.cosine_distance(query_embedding)

        stmt = (
            select(DocumentChunk)
            .where(DocumentChunk.embedding.is_not(None))
            .order_by(DocumentChunk.embedding.cosine_distance(query_embedding))
            .limit(k)
        )

        if source:
            stmt = stmt.where(DocumentChunk.source == source)

        if min_similarity > 0:
            stmt = stmt.where(similarity_expr >= min_similarity)

        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def count_chunks(self) -> int:
        """Count total chunks in database."""
        stmt = select(func.count(DocumentChunk.id))
        result = await self.session.execute(stmt)
        return result.scalar_one()

    async def get_by_source(self, source: str) -> list[DocumentChunk]:
        """Get all chunks for a source."""
        stmt = (
            select(DocumentChunk)
            .where(DocumentChunk.source == source)
            .order_by(DocumentChunk.id)
        )
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def delete_by_source(self, source: str) -> int:
        """Delete all chunks for a source (useful for re-ingestion)."""
        from sqlalchemy import delete
        stmt = delete(DocumentChunk).where(DocumentChunk.source == source)
        result = await self.session.execute(stmt)
        await self.session.commit()
        return result.rowcount

    async def get_all_chunks(self) -> list[DocumentChunk]:
        """Get all chunks with embeddings for BM25 corpus building."""
        stmt = (
            select(DocumentChunk)
            .where(DocumentChunk.embedding.is_not(None))
            .order_by(DocumentChunk.id)
        )
        result = await self.session.execute(stmt)
        return list(result.scalars().all())
