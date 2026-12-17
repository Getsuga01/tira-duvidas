"""Retrieval Service orchestrating hybrid search + cross-encoder reranker."""


from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from tira_duvidas.config import settings
from tira_duvidas.db.repository import DocumentRepository
from tira_duvidas.ingestion.chunker import DocumentChunk
from tira_duvidas.ingestion.embedder import Embedder
from tira_duvidas.retrieval.hybrid_search import HybridSearch
from tira_duvidas.retrieval.reranker import CrossEncoderReranker


class RetrievalService:
    """Orchestrates the full retrieval pipeline: embed → hybrid search → rerank."""

    def __init__(
        self,
        database_url: str | None = None,
        embedding_model: str | None = None,
        reranker_model: str | None = None,
        retrieval_k: int = 50,
        rerank_top_k: int = 5,
        similarity_threshold: float = 0.3,
    ):
        self.database_url = database_url or settings.database_url
        self.embedding_model = embedding_model or settings.embedding_model
        self.reranker_model = reranker_model or settings.reranker_model
        self.retrieval_k = retrieval_k
        self.rerank_top_k = rerank_top_k
        self.similarity_threshold = similarity_threshold

        # Components (initialized lazily)
        self._engine = None
        self._session_factory = None
        self._embedder = None
        self._hybrid_search = None
        self._reranker = None

    @property
    def embedder(self) -> Embedder:
        if self._embedder is None:
            self._embedder = Embedder(model_name=self.embedding_model)
        return self._embedder

    @property
    def hybrid_search(self) -> HybridSearch:
        return self._hybrid_search

    @hybrid_search.setter
    def hybrid_search(self, value: HybridSearch) -> None:
        self._hybrid_search = value

    @property
    def reranker(self) -> CrossEncoderReranker:
        if self._reranker is None:
            self._reranker = CrossEncoderReranker(model_name=self.reranker_model)
        return self._reranker

    @reranker.setter
    def reranker(self, value: CrossEncoderReranker) -> None:
        self._reranker = value

    @property
    def session_factory(self) -> async_sessionmaker[AsyncSession]:
        if self._session_factory is None:
            self._engine = create_async_engine(self.database_url, echo=False)
            self._session_factory = async_sessionmaker(
                self._engine, class_=AsyncSession, expire_on_commit=False
            )
        return self._session_factory

    def _create_hybrid_search(self, session: AsyncSession) -> HybridSearch:
        """Create HybridSearch with repository for given session."""
        repo = DocumentRepository(session)
        return HybridSearch(repository=repo)

    async def search(
        self,
        query: str,
        top_k: int | None = None,
        rerank_top_k: int | None = None,
        source: str | None = None,
    ) -> list[DocumentChunk]:
        """Full retrieval pipeline: embed → hybrid search → rerank.

        Args:
            query: User's question.
            top_k: Number of results from hybrid search (before rerank).
            rerank_top_k: Number of results after reranking.
            source: Optional source filter.

        Returns:
            List of top-k reranked DocumentChunks with metadata.
        """
        k = top_k or self.retrieval_k
        final_k = rerank_top_k or self.rerank_top_k

        # 1. Generate query embedding
        query_embedding = self.embedder.embed(query)

        # 2. Hybrid search (vector + BM25 → RRF)
        # Use injected hybrid_search if available, otherwise create new one
        if self._hybrid_search is not None:
            hybrid_search = self._hybrid_search
            hybrid_results = await hybrid_search.search(
                query=query,
                query_embedding=query_embedding,
                k=k,
                source=source,
                min_similarity=self.similarity_threshold,
            )
        else:
            async with self.session_factory() as session:
                hybrid_search = self._create_hybrid_search(session)
                hybrid_results = await hybrid_search.search(
                    query=query,
                    query_embedding=query_embedding,
                    k=k,
                    source=source,
                    min_similarity=self.similarity_threshold,
                )

        if not hybrid_results:
            return []

        # Extract chunks from hybrid results
        candidate_chunks = [r.chunk for r in hybrid_results]

        # 3. Rerank with cross-encoder
        reranked_chunks = self.reranker.rerank(
            query=query,
            chunks=candidate_chunks,
            top_k=final_k,
        )

        return reranked_chunks

    async def search_with_scores(
        self,
        query: str,
        top_k: int | None = None,
        rerank_top_k: int | None = None,
        source: str | None = None,
    ) -> list[tuple[DocumentChunk, float]]:
        """Search returning chunks with their rerank scores."""
        k = top_k or self.retrieval_k
        final_k = rerank_top_k or self.rerank_top_k

        query_embedding = self.embedder.embed(query)

        # Use injected hybrid_search if available, otherwise create new one
        if self._hybrid_search is not None:
            hybrid_search = self._hybrid_search
            hybrid_results = await hybrid_search.search(
                query=query,
                query_embedding=query_embedding,
                k=k,
                source=source,
                min_similarity=self.similarity_threshold,
            )
        else:
            async with self.session_factory() as session:
                hybrid_search = self._create_hybrid_search(session)
                hybrid_results = await hybrid_search.search(
                    query=query,
                    query_embedding=query_embedding,
                    k=k,
                    source=source,
                    min_similarity=self.similarity_threshold,
                )

        if not hybrid_results:
            return []

        candidate_chunks = [r.chunk for r in hybrid_results]

        # Rerank with scores
        reranked = self.reranker.rerank_with_scores(
            query=query,
            chunks=candidate_chunks,
            top_k=final_k,
        )

        return reranked

    async def close(self) -> None:
        """Close database connections."""
        if self._engine:
            await self._engine.dispose()
            self._engine = None
            self._session_factory = None
