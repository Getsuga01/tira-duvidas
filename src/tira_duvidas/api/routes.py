"""API routes for Tira-dúvidas RAG service."""

from typing import Optional
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status

from tira_duvidas.api.schemas import (
    QuestionRequest,
    AnswerResponse,
    SessionHistoryResponse,
    HealthResponse,
)
from tira_duvidas.generation.generator import AnswerGenerator
from tira_duvidas.retrieval.service import RetrievalService
from tira_duvidas.config import settings


router = APIRouter()

# In-memory session storage (replace with Redis/database in production)
_sessions: dict[UUID, list[AnswerResponse]] = {}


def get_answer_generator() -> AnswerGenerator:
    """Dependency for AnswerGenerator."""
    return AnswerGenerator(
        llm_model=settings.llm_model,
        similarity_threshold=settings.similarity_threshold,
    )


def get_retrieval_service() -> RetrievalService:
    """Dependency for RetrievalService."""
    return RetrievalService(
        database_url=settings.database_url,
        embedding_model=settings.embedding_model,
        reranker_model=settings.reranker_model,
        retrieval_k=settings.retrieval_k,
        rerank_top_k=settings.rerank_top_k,
        similarity_threshold=settings.similarity_threshold,
    )


@router.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """Health check endpoint."""
    return HealthResponse()


@router.post("/ask", response_model=AnswerResponse, tags=["Q&A"])
async def ask_question(
    request: QuestionRequest,
    generator: AnswerGenerator = Depends(get_answer_generator),
    retrieval: RetrievalService = Depends(get_retrieval_service),
):
    """Ask a question about Brazilian tax reform.

    Performs hybrid search + rerank, then generates answer with citations.
    """
    # Retrieve relevant chunks
    chunks = await retrieval.search(
        query=request.question,
        top_k=settings.retrieval_k,
        rerank_top_k=settings.rerank_top_k,
    )

    # Generate answer
    result = await generator.generate(request.question, chunks)

    # Convert to response schema
    response = AnswerResponse(
        answer=result.answer,
        citations=result.citations,
        confidence=result.confidence,
        refused=result.refused,
        session_id=request.session_id or result.session_id,
    )

    # Store in session history if session_id provided
    session_id = request.session_id or result.session_id
    if session_id not in _sessions:
        _sessions[session_id] = []
    _sessions[session_id].append(response)

    return response


@router.get(
    "/sessions/{session_id}/history",
    response_model=SessionHistoryResponse,
    tags=["Session"],
)
async def get_session_history(session_id: UUID):
    """Get conversation history for a session."""
    if session_id not in _sessions:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Session not found",
        )

    from datetime import datetime
    history = []
    for item in _sessions[session_id]:
        history.append({
            "question": "",  # Would need to store question too
            "answer": item.answer,
            "citations": item.citations,
            "confidence": item.confidence,
            "refused": item.refused,
            "timestamp": datetime.utcnow().isoformat() + "Z",
        })

    return SessionHistoryResponse(session_id=session_id, history=history)


@router.delete("/sessions/{session_id}", tags=["Session"])
async def delete_session(session_id: UUID):
    """Delete a session and its history."""
    if session_id in _sessions:
        del _sessions[session_id]
        return {"message": "Session deleted"}
    raise HTTPException(
        status_code=status.HTTP_404_NOT_FOUND,
        detail="Session not found",
    )