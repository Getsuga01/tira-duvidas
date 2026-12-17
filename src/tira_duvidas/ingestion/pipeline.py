"""Ingestion Pipeline orchestration for document processing."""

import asyncio
from dataclasses import dataclass, field
from pathlib import Path

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from tira_duvidas.config import settings
from tira_duvidas.db.models import Base
from tira_duvidas.db.models import DocumentChunk as DBDocumentChunk
from tira_duvidas.db.repository import DocumentRepository
from tira_duvidas.ingestion.chunker import DocumentChunk, SemanticChunker
from tira_duvidas.ingestion.embedder import Embedder
from tira_duvidas.ingestion.parser import PDFParser


@dataclass
class IngestionResult:
    """Result of ingestion pipeline execution."""
    documents_processed: int = 0
    chunks_processed: int = 0
    errors: list[str] = field(default_factory=list)


class IngestionPipeline:
    """Orchestrates the document ingestion pipeline: parse -> chunk -> embed -> store."""

    def __init__(
        self,
        database_url: str | None = None,
        chunk_size: int = 512,
        chunk_overlap: int = 50,
        embedding_model: str | None = None,
    ):
        self.database_url = database_url or settings.database_url
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.embedding_model = embedding_model or settings.embedding_model

        # Components (initialized lazily)
        self._engine = None
        self._session_factory = None
        self._parser = None
        self._chunker = None
        self._embedder = None

    @property
    def parser(self) -> PDFParser:
        if self._parser is None:
            self._parser = PDFParser()
        return self._parser

    @property
    def chunker(self) -> SemanticChunker:
        if self._chunker is None:
            self._chunker = SemanticChunker(
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
            )
        return self._chunker

    @property
    def embedder(self) -> Embedder:
        if self._embedder is None:
            self._embedder = Embedder(model_name=self.embedding_model)
        return self._embedder

    @property
    def session_factory(self) -> async_sessionmaker[AsyncSession]:
        if self._session_factory is None:
            self._engine = create_async_engine(self.database_url, echo=False)
            self._session_factory = async_sessionmaker(
                self._engine, class_=AsyncSession, expire_on_commit=False
            )
        return self._session_factory

    async def initialize_database(self) -> None:
        """Create database tables if they don't exist."""
        if self._engine is None:
            self._engine = create_async_engine(self.database_url, echo=False)
        async with self._engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

    async def close(self) -> None:
        """Close database connections."""
        if self._engine:
            await self._engine.dispose()
            self._engine = None
            self._session_factory = None

    async def run(self, pdf_paths: list[Path | str]) -> IngestionResult:
        """Run the full ingestion pipeline on a list of PDF files.

        Args:
            pdf_paths: List of paths to PDF files to ingest.

        Returns:
            IngestionResult with counts and any errors.
        """
        await self.initialize_database()

        result = IngestionResult()

        try:
            for pdf_path in pdf_paths:
                try:
                    await self._process_document(Path(pdf_path), result)
                except Exception as e:
                    error_msg = f"Failed to process {pdf_path}: {e}"
                    result.errors.append(error_msg)
                    print(f"ERROR: {error_msg}")

        finally:
            await self.close()

        return result

    async def _process_document(self, pdf_path: Path, result: IngestionResult) -> None:
        """Process a single PDF document through the pipeline."""
        print(f"Processing: {pdf_path.name}")

        # 1. Parse PDF
        parsed_doc = self.parser.parse(pdf_path)
        print(f"  Parsed {len(parsed_doc.pages)} pages, source: {parsed_doc.source}")

        # 2. Chunk document
        chunks = self.chunker.chunk(parsed_doc)
        print(f"  Created {len(chunks)} chunks")

        if not chunks:
            print(f"  WARNING: No chunks created for {pdf_path.name}")
            return

        # 3. Generate embeddings
        texts = [chunk.content for chunk in chunks]
        print(f"  Generating embeddings for {len(texts)} chunks...")
        embeddings = self.embedder.embed_batch(texts)

        # Attach embeddings to chunks
        for chunk, embedding in zip(chunks, embeddings):
            chunk.embedding = embedding

        # 4. Store in database
        async with self.session_factory() as session:
            repo = DocumentRepository(session)

            # Convert to DB models
            db_chunks = [
                DBDocumentChunk(
                    content=chunk.content,
                    embedding=chunk.embedding,
                    source=chunk.source,
                    article=chunk.article,
                    section=chunk.section,
                    page=chunk.page,
                )
                for chunk in chunks
            ]

            inserted = await repo.upsert_chunks(db_chunks)
            result.chunks_processed += inserted
            result.documents_processed += 1

            print(f"  Inserted/updated {inserted} chunks")

    async def search_similar(
        self,
        query: str,
        k: int = 50,
        source: str | None = None,
        min_similarity: float = 0.0,
    ) -> list[DocumentChunk]:
        """Search for similar chunks using the query text.

        Args:
            query: Query text to search for.
            k: Number of results to return.
            source: Optional source filter.
            min_similarity: Minimum cosine similarity threshold.

        Returns:
            List of DocumentChunk with similarity scores.
        """
        await self.initialize_database()

        # Generate query embedding
        query_embedding = self.embedder.embed(query)

        async with self.session_factory() as session:
            repo = DocumentRepository(session)
            db_chunks = await repo.similarity_search(
                query_embedding=query_embedding,
                k=k,
                source=source,
                min_similarity=min_similarity,
            )

            # Convert to domain objects
            return [
                DocumentChunk(
                    content=chunk.content,
                    source=chunk.source,
                    article=chunk.article,
                    section=chunk.section,
                    page=chunk.page,
                    embedding=chunk.embedding,
                )
                for chunk in db_chunks
            ]

    async def get_stats(self) -> dict:
        """Get ingestion statistics."""
        await self.initialize_database()

        async with self.session_factory() as session:
            repo = DocumentRepository(session)
            total = await repo.count_chunks()

            # Get count by source
            from sqlalchemy import func, select
            stmt = select(
                DBDocumentChunk.source,
                func.count(DBDocumentChunk.id)
            ).group_by(DBDocumentChunk.source)
            result = await session.execute(stmt)
            by_source = dict(result.all())

            return {
                "total_chunks": total,
                "by_source": by_source,
            }


async def main():
    """Main entry point for running ingestion from command line."""
    import sys

    # Default to all PDFs in data/sources
    sources_dir = Path("data/sources")
    if not sources_dir.exists():
        print(f"Error: {sources_dir} does not exist")
        sys.exit(1)

    pdf_files = list(sources_dir.glob("*.pdf"))
    if not pdf_files:
        print(f"No PDF files found in {sources_dir}")
        sys.exit(1)

    print(f"Found {len(pdf_files)} PDF files:")
    for f in pdf_files:
        print(f"  - {f.name}")

    pipeline = IngestionPipeline()
    result = await pipeline.run(pdf_files)

    print("\n=== Ingestion Complete ===")
    print(f"Documents processed: {result.documents_processed}")
    print(f"Chunks processed: {result.chunks_processed}")
    if result.errors:
        print(f"Errors: {len(result.errors)}")
        for err in result.errors:
            print(f"  - {err}")

    # Print stats
    stats = await pipeline.get_stats()
    print("\nDatabase stats:")
    print(f"  Total chunks: {stats['total_chunks']}")
    for source, count in stats['by_source'].items():
        print(f"  {source}: {count} chunks")


if __name__ == "__main__":
    asyncio.run(main())
