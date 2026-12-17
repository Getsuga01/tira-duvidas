"""API schemas for Tira-dúvidas RAG service."""

from typing import Optional
from pydantic import BaseModel, Field
from uuid import UUID, uuid4


class QuestionRequest(BaseModel):
    """Request model for asking a question."""
    question: str = Field(..., min_length=1, max_length=2000, description="User's question about tax reform")
    session_id: Optional[UUID] = Field(None, description="Optional session ID for conversation history")

    class Config:
        json_schema_extra = {
            "example": {
                "question": "Qual a alíquota do IBS?",
                "session_id": "550e8400-e29b-41d4-a716-446655440000"
            }
        }


class Citation(BaseModel):
    """Citation model for answer references."""
    source: str = Field(..., description="Source document (e.g., Lei 14.934/2024)")
    article: Optional[str] = Field(None, description="Article/section reference")
    text: str = Field(..., description="Relevant text excerpt")


class AnswerResponse(BaseModel):
    """Response model for answer generation."""
    answer: str = Field(..., description="Generated answer")
    citations: list[Citation] = Field(default_factory=list, description="Source citations")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence score (0-1)")
    refused: bool = Field(..., description="Whether answer was refused due to insufficient info")
    session_id: UUID = Field(default_factory=uuid4, description="Session ID")

    class Config:
        json_schema_extra = {
            "example": {
                "answer": "O IBS foi instituído pela Lei 14.934/2024. Sua alíquota de referência é 17,7%.",
                "citations": [
                    {
                        "source": "Lei 14.934/2024",
                        "article": "Art. 1º",
                        "text": "Art. 1º Fica instituído o Imposto sobre Bens e Serviços (IBS)..."
                    },
                    {
                        "source": "Lei 14.934/2024",
                        "article": "Art. 2º",
                        "text": "Art. 2º A alíquota de referência do IBS será de 17,7%..."
                    }
                ],
                "confidence": 0.95,
                "refused": False,
                "session_id": "550e8400-e29b-41d4-a716-446655440000"
            }
        }


class HistoryItem(BaseModel):
    """Single history item for session history."""
    question: str
    answer: str
    citations: list[Citation]
    confidence: float
    refused: bool
    timestamp: str


class SessionHistoryResponse(BaseModel):
    """Response model for session history."""
    session_id: UUID
    history: list[HistoryItem]

    class Config:
        json_schema_extra = {
            "example": {
                "session_id": "550e8400-e29b-41d4-a716-446655440000",
                "history": [
                    {
                        "question": "Qual a alíquota do IBS?",
                        "answer": "A alíquota de referência do IBS é 17,7%...",
                        "citations": [{"source": "Lei 14.934/2024", "article": "Art. 2º", "text": "..."}],
                        "confidence": 0.95,
                        "refused": False,
                        "timestamp": "2026-12-16T10:30:00Z"
                    }
                ]
            }
        }


class HealthResponse(BaseModel):
    """Health check response."""
    status: str = "ok"