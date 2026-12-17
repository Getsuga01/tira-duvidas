"""Tests for hybrid search and reranker retrieval system."""

from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest

from tira_duvidas.db.models import DocumentChunk as DBDocumentChunk
from tira_duvidas.db.repository import DocumentRepository
from tira_duvidas.ingestion.chunker import DocumentChunk
from tira_duvidas.retrieval.hybrid_search import HybridSearch, RetrievalResult
from tira_duvidas.retrieval.reranker import CrossEncoderReranker
from tira_duvidas.retrieval.service import RetrievalService


class TestHybridSearch:
    """Tests for HybridSearch combining vector + BM25 with RRF."""

    @pytest.fixture
    def sample_chunks(self):
        """Create sample chunks for testing."""
        return [
            DocumentChunk(
                content="Art. 1º Institui o IBS.",
                source="Lei 14.934/2024",
                article="Art. 1º",
                page=1,
            ),
            DocumentChunk(
                content="Art. 2º Alíquota do IBS 17,7%.",
                source="Lei 14.934/2024",
                article="Art. 2º",
                page=1,
            ),
            DocumentChunk(
                content="Art. 3º Base de cálculo é faturamento.",
                source="Lei 14.934/2024",
                article="Art. 3º",
                page=2,
            ),
            DocumentChunk(
                content="Art. 4º Substitui ICMS e ISS.",
                source="LC 214/2025",
                article="Art. 4º",
                page=1,
            ),
            DocumentChunk(
                content="Art. 5º Transição em 50 anos.",
                source="LC 214/2025",
                article="Art. 5º",
                page=2,
            ),
        ]

    @pytest.fixture
    def mock_repository(self, sample_chunks):
        """Create mock repository with sample chunks."""
        # Use fixed seed for reproducible test vectors
        rng = np.random.default_rng(42)

        # Create embeddings with DIFFERENT cosine similarity to query [0.15]*768
        # Chunk 1: high similarity (~0.95) - closely aligned with query
        emb1 = np.full(768, 0.14) + rng.normal(0, 0.01, 768)
        emb1 = emb1 / np.linalg.norm(emb1) * np.sqrt(768) * 0.14

        # Chunk 2: medium similarity (~0.7) - partially aligned
        emb2 = np.full(768, 0.10) + rng.normal(0, 0.05, 768)
        emb2 = emb2 / np.linalg.norm(emb2) * np.sqrt(768) * 0.10

        # Chunk 3: low similarity (~0.3) - poorly aligned
        emb3 = rng.normal(0, 1, 768)
        emb3 = emb3 / np.linalg.norm(emb3) * np.sqrt(768) * 0.05

        # Mock vector search results with varying similarity
        vector_results = [
            DBDocumentChunk(id=1, content=sample_chunks[1].content, embedding=emb1.tolist(),
                           source=sample_chunks[1].source, article=sample_chunks[1].article, page=1),
            DBDocumentChunk(id=2, content=sample_chunks[0].content, embedding=emb2.tolist(),
                           source=sample_chunks[0].source, article=sample_chunks[0].article, page=1),
            DBDocumentChunk(id=3, content=sample_chunks[3].content, embedding=emb3.tolist(),
                           source=sample_chunks[3].source, article=sample_chunks[3].article, page=1),
        ]
        repo = AsyncMock(spec=DocumentRepository)
        repo.similarity_search = AsyncMock(return_value=vector_results)

        # Mock get_all_chunks for BM25 corpus
        all_chunks = [
            DBDocumentChunk(id=i, content=c.content, embedding=emb1.tolist(),
                           source=c.source, article=c.article, page=c.page)
            for i, c in enumerate(sample_chunks, 1)
        ]
        repo.get_all_chunks = AsyncMock(return_value=all_chunks)

        return repo

    def test_hybrid_search_initialization(self):
        """Test HybridSearch can be initialized."""
        search = HybridSearch()
        assert search is not None
        assert hasattr(search, 'rrf_k')
        assert search.rrf_k == 60  # Default RRF parameter

    @pytest.mark.asyncio
    async def test_vector_search_returns_results(self, mock_repository):
        """Test vector similarity search returns relevant chunks."""
        search = HybridSearch()
        # Manually set repository
        search.repository = mock_repository

        query_embedding = [0.15] * 768
        results = await search._vector_search(query_embedding, k=3)

        assert len(results) == 3
        assert all(isinstance(r, RetrievalResult) for r in results)
        assert results[0].score > results[1].score  # Ordered by similarity

    @pytest.mark.asyncio
    async def test_bm25_search_returns_results(self, mock_repository, sample_chunks):
        """Test BM25 keyword search returns relevant chunks."""
        search = HybridSearch()
        search.repository = mock_repository

        query = "alíquota IBS"
        results = await search._bm25_search(query, k=3)

        assert len(results) <= 3
        assert all(isinstance(r, RetrievalResult) for r in results)
        # BM25 should find "alíquota do IBS 17,7%" chunk
        assert any("alíquota" in r.chunk.content.lower() for r in results)

    @pytest.mark.asyncio
    async def test_rrf_merges_vector_and_bm25(self, mock_repository, sample_chunks):
        """Test Reciprocal Rank Fusion merges vector and BM25 results."""
        search = HybridSearch(rrf_k=60)
        search.repository = mock_repository

        query = "qual a alíquota do IBS?"
        query_embedding = [0.15] * 768

        results = await search.search(query, query_embedding, k=5)

        assert len(results) <= 5
        assert all(isinstance(r, RetrievalResult) for r in results)
        # Results should have RRF scores
        assert all(r.score >= 0 for r in results)

    @pytest.mark.asyncio
    async def test_search_returns_top_k(self, mock_repository, sample_chunks):
        """Test search respects k parameter."""
        search = HybridSearch()
        search.repository = mock_repository

        query = "IBS"
        query_embedding = [0.1] * 768

        results = await search.search(query, query_embedding, k=2)
        assert len(results) <= 2

        results = await search.search(query, query_embedding, k=10)
        assert len(results) <= 10


class TestCrossEncoderReranker:
    """Tests for CrossEncoderReranker using BAAI/bge-reranker-v2-m3."""

    @pytest.fixture
    def sample_chunks(self):
        return [
            DocumentChunk(
                content="Art. 1º Institui o IBS.",
                source="Lei 14.934/2024",
                article="Art. 1º",
                page=1,
            ),
            DocumentChunk(
                content="Art. 2º A alíquota de referência do IBS será de 17,7%.",
                source="Lei 14.934/2024",
                article="Art. 2º",
                page=1,
            ),
            DocumentChunk(
                content="Art. 3º Base de cálculo é o faturamento bruto.",
                source="Lei 14.934/2024",
                article="Art. 3º",
                page=2,
            ),
        ]

    def test_reranker_initialization(self):
        """Test CrossEncoderReranker can be initialized."""
        reranker = CrossEncoderReranker(model_name="BAAI/bge-reranker-v2-m3")
        assert reranker is not None
        assert reranker.model_name == "BAAI/bge-reranker-v2-m3"

    def test_rerank_improves_order(self, sample_chunks):
        """Test reranker improves relevance order vs raw scores."""
        reranker = CrossEncoderReranker()
        # Mock the model to return controlled scores
        with patch.object(reranker, '_model') as mock_model:
            # Return scores that clearly rank Art. 2º highest for "alíquota IBS"
            mock_model.predict.return_value = [0.3, 0.9, 0.2]

            query = "qual a alíquota do IBS?"
            results = reranker.rerank(query, sample_chunks, top_k=2)

            assert len(results) == 2
            # Art. 2º should be first (highest rerank score)
            assert "alíquota" in results[0].content.lower()
            assert results[0].score > results[1].score

    def test_rerank_respects_top_k(self, sample_chunks):
        """Test reranker respects top_k parameter."""
        reranker = CrossEncoderReranker()
        with patch.object(reranker, '_model') as mock_model:
            mock_model.predict.return_value = [0.5, 0.7, 0.3]

            results = reranker.rerank("IBS", sample_chunks, top_k=1)
            assert len(results) == 1

            results = reranker.rerank("IBS", sample_chunks, top_k=5)
            assert len(results) <= 3  # Only 3 chunks available


class TestRetrievalService:
    """Tests for RetrievalService orchestrating search + rerank."""

    @pytest.fixture
    def mock_hybrid_search(self):
        """Create mock hybrid search."""
        search = AsyncMock(spec=HybridSearch)
        return search

    @pytest.fixture
    def mock_reranker(self):
        """Create mock reranker."""
        reranker = MagicMock(spec=CrossEncoderReranker)
        return reranker

    @pytest.fixture
    def sample_chunks(self):
        return [
            DocumentChunk(
                content="Art. 2º A alíquota de referência do IBS será de 17,7%.",
                source="Lei 14.934/2024",
                article="Art. 2º",
                page=1,
            ),
            DocumentChunk(
                content="Art. 3º Base de cálculo é o faturamento bruto.",
                source="Lei 14.934/2024",
                article="Art. 3º",
                page=2,
            ),
        ]

    @pytest.mark.asyncio
    async def test_service_search_rerank_flow(self, mock_hybrid_search, mock_reranker, sample_chunks):
        """Test service orchestrates: embed → hybrid search → rerank."""

        # Mock embedder
        with patch("tira_duvidas.retrieval.service.Embedder") as mock_embedder_class:
            mock_embedder = MagicMock()
            mock_embedder.embed.return_value = [0.15] * 768
            mock_embedder_class.return_value = mock_embedder

            # Mock hybrid search results
            from tira_duvidas.retrieval.hybrid_search import RetrievalResult
            search_results = [
                RetrievalResult(chunk=sample_chunks[0], score=0.8),
                RetrievalResult(chunk=sample_chunks[1], score=0.6),
            ]
            mock_hybrid_search.search = AsyncMock(return_value=search_results)

            # Mock reranker results
            mock_reranker.rerank.return_value = sample_chunks[:1]  # Top 1

            service = RetrievalService()
            service.hybrid_search = mock_hybrid_search
            service.reranker = mock_reranker

            results = await service.search("qual a alíquota do IBS?", top_k=5, rerank_top_k=1)

            # Verify flow: embed → search → rerank
            mock_embedder.embed.assert_called_once_with("qual a alíquota do IBS?")
            mock_hybrid_search.search.assert_called_once()
            mock_reranker.rerank.assert_called_once()

            assert len(results) == 1
            assert "alíquota" in results[0].content.lower()

    @pytest.mark.asyncio
    async def test_service_without_reranker(self, mock_hybrid_search, sample_chunks):
        """Test service works without reranker (fallback)."""
        from tira_duvidas.retrieval.hybrid_search import RetrievalResult

        with patch("tira_duvidas.retrieval.service.Embedder") as mock_embedder_class:
            mock_embedder = MagicMock()
            mock_embedder.embed.return_value = [0.15] * 768
            mock_embedder_class.return_value = mock_embedder

            search_results = [
                RetrievalResult(chunk=sample_chunks[0], score=0.8),
                RetrievalResult(chunk=sample_chunks[1], score=0.6),
            ]
            mock_hybrid_search.search = AsyncMock(return_value=search_results)

            service = RetrievalService()
            service.hybrid_search = mock_hybrid_search
            service.reranker = None  # No reranker

            results = await service.search("IBS", top_k=2, rerank_top_k=5)

            assert len(results) == 2
            # Should return hybrid search results directly
            mock_hybrid_search.search.assert_called_once()


class TestRetrievalIntegration:
    """Integration tests for retrieval system (require database)."""

    @pytest.mark.integration
    @pytest.mark.asyncio
    async def test_full_retrieval_pipeline(self):
        """Test full retrieval: vector + BM25 → RRF → rerank."""
        # This test requires a running database with ingested documents
        # Skipped unless integration tests are enabled
        pytest.skip("Requires PostgreSQL with pgvector and ingested documents")

    @pytest.mark.integration
    @pytest.mark.asyncio
    async def test_reranker_improves_faithfulness(self):
        """Test that reranked top-5 improves faithfulness vs vector-only top-10."""
        pytest.skip("Requires evaluation dataset")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
