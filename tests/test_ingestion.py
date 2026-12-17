"""Tests for document ingestion pipeline."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from tira_duvidas.db.models import DocumentChunk as DBDocumentChunk
from tira_duvidas.db.repository import DocumentRepository
from tira_duvidas.ingestion.chunker import DocumentChunk, SemanticChunker
from tira_duvidas.ingestion.embedder import Embedder
from tira_duvidas.ingestion.parser import ParsedDocument, PDFParser
from tira_duvidas.ingestion.pipeline import IngestionPipeline


class TestPDFParser:
    """Tests for PDFParser."""

    @pytest.fixture
    def sample_pdf_path(self, tmp_path):
        """Create a sample PDF for testing."""
        pdf_path = tmp_path / "sample.pdf"
        # Create a minimal PDF with pymupdf
        import fitz
        doc = fitz.open()
        page = doc.new_page()
        page.insert_text(
            (50, 50),
            "Lei 14.934/2024\n\nArt. 1º Esta Lei institui o IBS.\n\nArt. 2º O IBS terá alíquota de 17,7%.\n\nSeção I Das Disposições Gerais\n\nArt. 3º A base de cálculo é o faturamento.",
        )
        doc.save(str(pdf_path))
        doc.close()
        return pdf_path

    def test_parse_pdf_returns_parsed_document(self, sample_pdf_path):
        """Test that PDF parsing returns a ParsedDocument with content and metadata."""
        parser = PDFParser()
        result = parser.parse(sample_pdf_path)

        assert isinstance(result, ParsedDocument)
        assert result.source == "Lei 14.934/2024"
        assert "Art. 1º" in result.content
        assert "Art. 2º" in result.content
        assert len(result.pages) > 0

    def test_parse_extracts_articles_and_sections(self, sample_pdf_path):
        """Test that parser extracts article and section metadata."""
        parser = PDFParser()
        result = parser.parse(sample_pdf_path)

        # Should detect articles
        assert any("Art. 1º" in page.text for page in result.pages)
        assert any("Art. 2º" in page.text for page in result.pages)
        # Should detect sections
        assert any("Seção I" in page.text for page in result.pages)


class TestSemanticChunker:
    """Tests for SemanticChunker."""

    @pytest.fixture
    def parsed_document(self):
        """Create a sample parsed document."""
        from tira_duvidas.ingestion.parser import ParsedPage
        return ParsedDocument(
            source="Lei 14.934/2024",
            content=(
                "Art. 1º Esta Lei institui o Imposto sobre Bens e Serviços (IBS).\n\n"
                "Art. 2º O IBS terá alíquota de referência de 17,7% (dezessete vírgula sete por cento).\n\n"
                "Seção I Das Disposições Gerais\n\n"
                "Art. 3º A base de cálculo do IBS é o faturamento bruto da pessoa jurídica.\n\n"
                "Art. 4º O IBS substituirá o ICMS e o ISS.\n\n"
                "Art. 5º A transição ocorrerá em 50 anos a partir de 2029."
            ),
            pages=[
                ParsedPage(page_number=1, text="Art. 1º Esta Lei institui o IBS.\n\nArt. 2º O IBS terá alíquota de 17,7%."),
                ParsedPage(page_number=2, text="Seção I Das Disposições Gerais\n\nArt. 3º A base de cálculo é o faturamento."),
                ParsedPage(page_number=3, text="Art. 4º O IBS substituirá o ICMS e o ISS.\n\nArt. 5º A transição ocorrerá em 50 anos."),
            ],
        )

    def test_chunk_preserves_article_boundaries(self, parsed_document):
        """Test that chunking preserves article boundaries."""
        chunker = SemanticChunker(chunk_size=512, chunk_overlap=50)
        chunks = chunker.chunk(parsed_document)

        assert len(chunks) > 0
        # Each chunk should have metadata
        for chunk in chunks:
            assert isinstance(chunk, DocumentChunk)
            assert chunk.source == "Lei 14.934/2024"
            assert chunk.article is not None
            assert chunk.content

    def test_chunk_size_respected(self, parsed_document):
        """Test that chunk size is approximately respected."""
        chunker = SemanticChunker(chunk_size=100, chunk_overlap=20)  # Small for testing
        chunks = chunker.chunk(parsed_document)

        for chunk in chunks:
            # Rough token count (words * 1.3 approx)
            token_estimate = len(chunk.content.split()) * 1.3
            assert token_estimate <= 150  # Some flexibility for overlap


class TestEmbedder:
    """Tests for Embedder."""

    @pytest.fixture
    def embedder(self):
        """Create embedder instance."""
        return Embedder(model_name="sentence-transformers/paraphrase-multilingual-mpnet-base-v2")

    def test_embed_single_text(self, embedder):
        """Test embedding a single text."""
        text = "O IBS terá alíquota de 17,7%."
        embedding = embedder.embed(text)

        assert isinstance(embedding, list)
        assert len(embedding) == 768  # Model dimension
        assert all(isinstance(x, float) for x in embedding)

    def test_embed_batch(self, embedder):
        """Test batch embedding."""
        texts = [
            "Art. 1º Institui o IBS.",
            "Art. 2º Alíquota de 17,7%.",
            "Art. 3º Base de cálculo é faturamento.",
        ]
        embeddings = embedder.embed_batch(texts)

        assert len(embeddings) == 3
        for emb in embeddings:
            assert len(emb) == 768
            assert all(isinstance(x, float) for x in emb)


class TestIngestionPipeline:
    """Integration tests for the full ingestion pipeline."""

    @pytest.fixture
    def mock_repository(self):
        """Create a mock repository."""
        repo = AsyncMock(spec=DocumentRepository)
        repo.upsert_chunks = AsyncMock(return_value=5)  # 5 chunks inserted
        repo.count_chunks = AsyncMock(return_value=5)
        return repo

    @pytest.fixture
    def sample_pdf_path(self, tmp_path):
        """Create a sample PDF for testing."""
        pdf_path = tmp_path / "sample.pdf"
        import fitz
        doc = fitz.open()
        page = doc.new_page()
        page.insert_text(
            (50, 50),
            "Lei 14.934/2024\n\nArt. 1º Esta Lei institui o IBS.\n\nArt. 2º Alíquota 17,7%.\n\nArt. 3º Base cálculo faturamento.",
        )
        doc.save(str(pdf_path))
        doc.close()
        return pdf_path

    @pytest.mark.asyncio
    async def test_pipeline_processes_pdf_to_chunks_with_embeddings(
        self, mock_repository, sample_pdf_path
    ):
        """Test full pipeline: parse → chunk → embed → store."""
        with patch("tira_duvidas.ingestion.pipeline.DocumentRepository", return_value=mock_repository):
            with patch("tira_duvidas.ingestion.pipeline.Embedder") as mock_embedder_class:
                mock_embedder = MagicMock()
                mock_embedder.embed_batch.return_value = [[0.1] * 768] * 3
                mock_embedder_class.return_value = mock_embedder

                pipeline = IngestionPipeline()
                result = await pipeline.run([sample_pdf_path])

                assert result.chunks_processed == 3
                assert result.documents_processed == 1
                mock_repository.upsert_chunks.assert_called_once()

    @pytest.mark.asyncio
    async def test_similarity_search_returns_relevant_chunks(self, mock_repository):
        """Test that after ingestion, similarity search returns relevant chunks."""
        # Setup mock to return relevant chunks for a query
        mock_chunks = [
            DBDocumentChunk(
                id=1,
                content="Art. 2º O IBS terá alíquota de referência de 17,7%.",
                embedding=[0.1] * 768,
                source="Lei 14.934/2024",
                article="Art. 2º",
                section=None,
                page=1,
            ),
            DBDocumentChunk(
                id=2,
                content="Art. 3º A base de cálculo do IBS é o faturamento bruto.",
                embedding=[0.2] * 768,
                source="Lei 14.934/2024",
                article="Art. 3º",
                section=None,
                page=1,
            ),
        ]
        mock_repository.similarity_search = AsyncMock(return_value=mock_chunks)

        with patch("tira_duvidas.ingestion.pipeline.DocumentRepository", return_value=mock_repository):
            pipeline = IngestionPipeline()
            results = await pipeline.search_similar("qual a alíquota do IBS?", k=5)

            assert len(results) == 2
            assert "17,7%" in results[0].content
            assert "alíquota" in results[0].content.lower()


class TestDocumentRepository:
    """Tests for DocumentRepository."""

    @pytest.mark.asyncio
    async def test_upsert_chunks(self):
        """Test upserting chunks to database."""
        # This will be implemented when we have a real database
        pass

    @pytest.mark.asyncio
    async def test_similarity_search(self):
        """Test similarity search using pgvector."""
        # This will be implemented when we have a real database
        pass


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
