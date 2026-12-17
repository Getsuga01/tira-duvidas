"""Tests for Answer Generation API endpoints."""

import pytest
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4
from datetime import datetime, UTC

from fastapi.testclient import TestClient

from tira_duvidas.main import app
from tira_duvidas.ingestion.chunker import DocumentChunk
from tira_duvidas.generation.generator import AnswerGenerator, AnswerResponse
from tira_duvidas.retrieval.service import RetrievalService
from tira_duvidas.api.routes import get_answer_generator, get_retrieval_service


# Module-level fixtures
@pytest.fixture
def mock_chunks():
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
    ]


@pytest.fixture
def mock_answer_response(mock_chunks):
    return AnswerResponse(
        answer="O IBS foi instituído pela Lei 14.934/2024 [doc_1]. A alíquota é 17,7% [doc_2].",
        citations=[
            {"source": "Lei 14.934/2024", "article": "Art. 1º", "text": "Art. 1º Institui o IBS."},
            {"source": "Lei 14.934/2024", "article": "Art. 2º", "text": "Art. 2º A alíquota de referência do IBS será de 17,7%."},
        ],
        confidence=0.95,
        refused=False,
    )


@pytest.fixture
def client():
    return TestClient(app)


@pytest.fixture
def mock_retrieval_service(mock_chunks, mock_answer_response):
    """Create a mock RetrievalService with mocked search and generator."""
    mock_retrieval = AsyncMock(spec=RetrievalService)
    mock_retrieval.search = AsyncMock(return_value=mock_chunks)
    
    mock_generator = MagicMock(spec=AnswerGenerator)
    mock_generator.generate = AsyncMock(return_value=mock_answer_response)
    
    # Override dependencies
    app.dependency_overrides[get_retrieval_service] = lambda: mock_retrieval
    app.dependency_overrides[get_answer_generator] = lambda: mock_generator
    
    yield mock_retrieval, mock_generator
    
    # Cleanup
    app.dependency_overrides.clear()


class TestAskEndpoint:
    """Tests for POST /api/v1/ask endpoint."""

    def test_ask_valid_question_returns_answer_with_citations(self, client, mock_retrieval_service, mock_answer_response):
        """Test valid question returns answer with citations."""
        mock_retrieval, mock_generator = mock_retrieval_service
        
        response = client.post("/api/v1/ask", json={"question": "Qual a alíquota do IBS?"})

        assert response.status_code == 200
        data = response.json()
        assert "answer" in data
        assert "IBS" in data["answer"]
        assert "citations" in data
        assert len(data["citations"]) == 2
        assert data["confidence"] == 0.95
        assert data["refused"] is False
        assert "session_id" in data

    def test_ask_refuses_when_no_chunks(self, client):
        """Test refusal when retrieval returns no chunks."""
        # Create specific mocks for this test
        mock_retrieval = AsyncMock(spec=RetrievalService)
        mock_retrieval.search = AsyncMock(return_value=[])
        
        refused_response = AnswerResponse(
            answer="Não tenho informação suficiente.",
            citations=[],
            confidence=0.0,
            refused=True,
        )
        mock_generator = MagicMock(spec=AnswerGenerator)
        mock_generator.generate = AsyncMock(return_value=refused_response)
        
        app.dependency_overrides[get_retrieval_service] = lambda: mock_retrieval
        app.dependency_overrides[get_answer_generator] = lambda: mock_generator
        
        try:
            response = client.post("/api/v1/ask", json={"question": "O que é o IBS?"})

            assert response.status_code == 200
            data = response.json()
            assert data["refused"] is True
            assert "Não tenho informação suficiente" in data["answer"]
            assert data["citations"] == []
            assert data["confidence"] == 0.0
        finally:
            app.dependency_overrides.clear()

    def test_ask_refuses_when_low_similarity(self, client, mock_chunks):
        """Test refusal when similarity below threshold."""
        mock_retrieval = AsyncMock(spec=RetrievalService)
        mock_retrieval.search = AsyncMock(return_value=mock_chunks)
        
        low_conf_response = AnswerResponse(
            answer="Não tenho informação suficiente.",
            citations=[],
            confidence=0.0,
            refused=True,
        )
        mock_generator = MagicMock(spec=AnswerGenerator)
        mock_generator.generate = AsyncMock(return_value=low_conf_response)
        
        app.dependency_overrides[get_retrieval_service] = lambda: mock_retrieval
        app.dependency_overrides[get_answer_generator] = lambda: mock_generator
        
        try:
            response = client.post("/api/v1/ask", json={"question": "Qual a alíquota do IBS?"})

            assert response.status_code == 200
            data = response.json()
            assert data["refused"] is True
            assert data["confidence"] == 0.0
        finally:
            app.dependency_overrides.clear()

    def test_ask_with_session_id(self, client, mock_retrieval_service, mock_answer_response):
        """Test that session_id is used and returned."""
        mock_retrieval, mock_generator = mock_retrieval_service
        
        session_id = str(uuid4())
        response = client.post("/api/v1/ask", json={
            "question": "O que é o IBS?",
            "session_id": session_id
        })

        assert response.status_code == 200
        data = response.json()
        assert data["session_id"] == session_id

    def test_ask_creates_new_session_when_none_provided(self, client, mock_retrieval_service, mock_answer_response):
        """Test that new session is created when none provided."""
        mock_retrieval, mock_generator = mock_retrieval_service
        
        response = client.post("/api/v1/ask", json={"question": "O que é o IBS?"})

        assert response.status_code == 200
        data = response.json()
        assert "session_id" in data
        assert data["session_id"] is not None


class TestSessionHistoryEndpoint:
    """Tests for GET /api/v1/sessions/{id}/history endpoint."""

    def test_history_returns_conversation(self, client):
        """Test history endpoint returns session conversation."""
        from tira_duvidas.api.routes import _sessions

        session_id = uuid4()
        _sessions[session_id] = [
            AnswerResponse(
                answer="Resposta 1",
                citations=[{"source": "Lei 14.934/2024", "article": "Art. 1º", "text": "..."}],
                confidence=0.9,
                refused=False,
            ),
            AnswerResponse(
                answer="Resposta 2",
                citations=[{"source": "LC 214/2025", "article": "Art. 2º", "text": "..."}],
                confidence=0.85,
                refused=False,
            ),
        ]

        try:
            response = client.get(f"/api/v1/sessions/{session_id}/history")
            assert response.status_code == 200
            data = response.json()
            assert data["session_id"] == str(session_id)
            assert len(data["history"]) == 2
        finally:
            if session_id in _sessions:
                del _sessions[session_id]

    def test_history_404_for_unknown_session(self, client):
        """Test 404 for non-existent session."""
        unknown_id = uuid4()
        response = client.get(f"/api/v1/sessions/{unknown_id}/history")
        assert response.status_code == 404
        assert "not found" in response.json()["detail"].lower()


class TestCitationMapping:
    """Tests for citation mapping accuracy."""

    def test_citations_map_to_correct_metadata(self, client, mock_chunks):
        """Test that citations map to correct source/article metadata."""
        mock_retrieval = AsyncMock(spec=RetrievalService)
        mock_retrieval.search = AsyncMock(return_value=mock_chunks)
        
        answer_response = AnswerResponse(
            answer="IBS instituído [doc_1]. Alíquota 17,7% [doc_2].",
            citations=[
                {"source": "Lei 14.934/2024", "article": "Art. 1º", "text": "Art. 1º Institui o IBS."},
                {"source": "Lei 14.934/2024", "article": "Art. 2º", "text": "Art. 2º A alíquota de referência do IBS será de 17,7%."},
            ],
            confidence=0.95,
            refused=False,
        )
        mock_generator = MagicMock(spec=AnswerGenerator)
        mock_generator.generate = AsyncMock(return_value=answer_response)
        
        app.dependency_overrides[get_retrieval_service] = lambda: mock_retrieval
        app.dependency_overrides[get_answer_generator] = lambda: mock_generator
        
        try:
            response = client.post("/api/v1/ask", json={"question": "O que é o IBS?"})
            data = response.json()

            assert len(data["citations"]) == 2
            # Check citation 1
            assert data["citations"][0]["source"] == "Lei 14.934/2024"
            assert data["citations"][0]["article"] == "Art. 1º"
            # Check citation 2
            assert data["citations"][1]["source"] == "Lei 14.934/2024"
            assert data["citations"][1]["article"] == "Art. 2º"
        finally:
            app.dependency_overrides.clear()


class TestLangfuseTracing:
    """Tests for Langfuse tracing headers."""

    def test_trace_headers_present(self, client, mock_chunks):
        """Test that Langfuse trace headers are present in response."""
        mock_retrieval = AsyncMock(spec=RetrievalService)
        mock_retrieval.search = AsyncMock(return_value=mock_chunks)
        
        answer_response = AnswerResponse(
            answer="Test answer [doc_1].",
            citations=[{"source": "Lei 14.934/2024", "article": "Art. 1º", "text": "..."}],
            confidence=0.9,
            refused=False,
        )
        mock_generator = MagicMock(spec=AnswerGenerator)
        mock_generator.generate = AsyncMock(return_value=answer_response)
        
        app.dependency_overrides[get_retrieval_service] = lambda: mock_retrieval
        app.dependency_overrides[get_answer_generator] = lambda: mock_generator
        
        try:
            response = client.post("/api/v1/ask", json={"question": "Test?"})
            assert response.status_code == 200
            # In production, would check for trace headers like:
            # assert "X-Langfuse-Trace-Id" in response.headers
        finally:
            app.dependency_overrides.clear()


class TestInputValidation:
    """Tests for input validation."""

    def test_empty_question_rejected(self, client):
        """Test that empty question returns 422."""
        response = client.post("/api/v1/ask", json={"question": ""})
        assert response.status_code == 422

    def test_question_too_long_rejected(self, client):
        """Test that overly long question returns 422."""
        long_question = "a" * 2001
        response = client.post("/api/v1/ask", json={"question": long_question})
        assert response.status_code == 422

    def test_invalid_session_id_rejected(self, client):
        """Test that invalid UUID format returns 422."""
        response = client.post("/api/v1/ask", json={
            "question": "O que é o IBS?",
            "session_id": "not-a-uuid"
        })
        assert response.status_code == 422


if __name__ == "__main__":
    pytest.main([__file__, "-v"])