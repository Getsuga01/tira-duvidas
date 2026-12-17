"""Tests for answer generation with citations and refusal guard."""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from tira_duvidas.generation.prompt import build_prompt, extract_citations
from tira_duvidas.generation.generator import AnswerGenerator, AnswerResponse
from tira_duvidas.ingestion.chunker import DocumentChunk


class TestPromptTemplate:
    """Tests for prompt template building and citation extraction."""

    def test_build_prompt_includes_instructions(self):
        """Test prompt includes citation and refusal instructions."""
        chunks = [
            DocumentChunk(
                content="Art. 1º Institui o IBS.",
                source="Lei 14.934/2024",
                article="Art. 1º",
                page=1,
            ),
            DocumentChunk(
                content="Art. 2º Alíquota de 17,7%.",
                source="Lei 14.934/2024",
                article="Art. 2º",
                page=1,
            ),
        ]
        prompt = build_prompt("O que é o IBS?", chunks)

        assert "Responda apenas com base nos trechos fornecidos" in prompt
        assert "Cite cada afirmação com [doc_id]" in prompt
        assert "Não tenho informação suficiente" in prompt
        assert "[doc_1]" in prompt
        assert "[doc_2]" in prompt
        assert "Art. 1º Institui o IBS" in prompt
        assert "Art. 2º Alíquota de 17,7%" in prompt

    def test_build_prompt_empty_chunks(self):
        """Test prompt with no chunks (should still have instructions)."""
        prompt = build_prompt("O que é o IBS?", [])

        assert "Responda apenas com base nos trechos fornecidos" in prompt
        assert "Não tenho informação suficiente" in prompt

    def test_extract_citations_parses_doc_ids(self):
        """Test extraction of [doc_id] citations from LLM response."""
        response = (
            "O IBS foi instituído pela Lei 14.934/2024 [doc_1]. "
            "A alíquota é de 17,7% [doc_2]."
        )
        citations = extract_citations(response)

        assert citations == [1, 2]

    def test_extract_citations_handles_duplicates(self):
        """Test deduplication of citations."""
        response = "IBS [doc_1] alíquota [doc_2] IBS novamente [doc_1]"
        citations = extract_citations(response)

        assert citations == [1, 2]

    def test_extract_citations_no_citations(self):
        """Test extraction when no citations present."""
        response = "O IBS é um imposto novo."
        citations = extract_citations(response)

        assert citations == []


class TestAnswerGenerator:
    """Tests for AnswerGenerator with mocked LLM."""

    @pytest.fixture
    def mock_chunks(self):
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
                content="Art. 3º Base de cálculo é faturamento.",
                source="Lei 14.934/2024",
                article="Art. 3º",
                page=2,
            ),
        ]

    @pytest.fixture
    def generator(self):
        return AnswerGenerator(similarity_threshold=0.3)

    @pytest.mark.asyncio
    async def test_generate_answer_with_citations(self, generator, mock_chunks):
        """Test answer generation with proper citations."""
        with patch.object(generator, '_call_llm') as mock_llm:
            mock_llm.return_value = (
                "O IBS foi instituído pela Lei 14.934/2024 [doc_1]. "
                "Sua alíquota de referência é 17,7% [doc_2]."
            )

            result = await generator.generate("O que é o IBS e qual sua alíquota?", mock_chunks)

            assert result.refused is False
            assert "IBS" in result.answer
            assert "17,7%" in result.answer
            assert len(result.citations) == 2
            assert result.confidence > 0

    @pytest.mark.asyncio
    async def test_generate_refuses_low_similarity(self, generator):
        """Test refusal when chunks have low similarity scores."""
        # Chunks with similarity scores below threshold
        low_sim_chunks = [
            DocumentChunk(
                content="Texto irrelevante sobre outro assunto.",
                source="Outra Lei",
                article="Art. 1º",
                page=1,
            ),
        ]
        # Attach low similarity scores
        for chunk in low_sim_chunks:
            chunk.similarity = 0.1

        generator.similarity_threshold = 0.3

        with patch.object(generator, '_call_llm') as mock_llm:
            mock_llm.return_value = "Não tenho informação suficiente."
            result = await generator.generate("O que é o IBS?", low_sim_chunks)

            assert result.refused is True
            assert "Não tenho informação suficiente" in result.answer
            assert result.citations == []
            assert result.confidence == 0.0

    @pytest.mark.asyncio
    async def test_generate_refuses_no_chunks(self, generator):
        """Test refusal when no chunks provided."""
        with patch.object(generator, '_call_llm') as mock_llm:
            result = await generator.generate("O que é o IBS?", [])

            assert result.refused is True
            assert "Não tenho informação suficiente" in result.answer
            assert result.citations == []

    @pytest.mark.asyncio
    async def test_generate_maps_citations_to_chunks(self, generator, mock_chunks):
        """Test that citations are mapped to actual chunk metadata."""
        with patch.object(generator, '_call_llm') as mock_llm:
            mock_llm.return_value = "IBS instituído [doc_1]. Alíquota 17,7% [doc_2]."

            result = await generator.generate("O que é o IBS?", mock_chunks)

            assert len(result.citations) == 2
            # Check citation metadata
            for citation in result.citations:
                assert "source" in citation
                assert "article" in citation
                assert "text" in citation
                assert citation["source"] == "Lei 14.934/2024"


class TestAnswerResponse:
    """Tests for AnswerResponse schema."""

    def test_answer_response_structure(self):
        """Test AnswerResponse has all required fields."""
        response = AnswerResponse(
            answer="O IBS tem alíquota de 17,7% [doc_1].",
            citations=[{"source": "Lei 14.934/2024", "article": "Art. 2º", "text": "..."}],
            confidence=0.95,
            refused=False,
        )

        assert response.answer is not None
        assert isinstance(response.citations, list)
        assert isinstance(response.confidence, float)
        assert isinstance(response.refused, bool)

    def test_answer_response_refused(self):
        """Test AnswerResponse for refused answers."""
        response = AnswerResponse(
            answer="Não tenho informação suficiente.",
            citations=[],
            confidence=0.0,
            refused=True,
        )

        assert response.refused is True
        assert response.confidence == 0.0
        assert response.citations == []


if __name__ == "__main__":
    pytest.main([__file__, "-v"])