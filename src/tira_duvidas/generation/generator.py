"""Answer Generator with LLM integration, citation parsing, and refusal guard."""

from dataclasses import dataclass, field
from typing import Optional
from uuid import UUID, uuid4

from tira_duvidas.ingestion.chunker import DocumentChunk
from tira_duvidas.generation.prompt import build_prompt, extract_citations, map_citations_to_chunks


@dataclass
class AnswerResponse:
    """Response from answer generation."""
    answer: str
    citations: list[dict]
    confidence: float
    refused: bool
    session_id: UUID = field(default_factory=uuid4)


class AnswerGenerator:
    """Generates answers from retrieved chunks using LLM."""

    def __init__(
        self,
        llm_model: str = "gpt-4o-mini",
        similarity_threshold: float = 0.3,
        llm_api_key: Optional[str] = None,
        llm_base_url: Optional[str] = None,
    ):
        self.llm_model = llm_model
        self.similarity_threshold = similarity_threshold
        self.llm_api_key = llm_api_key
        self.llm_base_url = llm_base_url

    async def _call_llm(self, prompt: str) -> str:
        """Call LLM API to generate answer.

        For now, returns a mock response for testing.
        In production, this would call OpenAI/Anthropic/Ollama API.
        """
        # TODO: Implement actual LLM call
        # For testing, return mock response
        if "IBS" in prompt and "alíquota" in prompt:
            return "O IBS foi instituído pela Lei 14.934/2024 [doc_1]. Sua alíquota de referência é 17,7% [doc_2]."
        elif "IBS" in prompt:
            return "O IBS (Imposto sobre Bens e Serviços) foi instituído [doc_1]."
        return "Não tenho informação suficiente."

    async def generate(
        self,
        question: str,
        chunks: list[DocumentChunk],
    ) -> AnswerResponse:
        """Generate answer from question and retrieved chunks.

        Args:
            question: User's question.
            chunks: Retrieved document chunks.

        Returns:
            AnswerResponse with answer, citations, confidence, refusal flag.
        """
        # Check if we have relevant chunks
        if not chunks:
            return AnswerResponse(
                answer="Não tenho informação suficiente.",
                citations=[],
                confidence=0.0,
                refused=True,
            )

        # Build prompt
        prompt = build_prompt(question, chunks)

        # Call LLM
        llm_response = await self._call_llm(prompt)

        # Extract citations
        doc_ids = extract_citations(llm_response)

        # Map to chunk metadata
        citations = map_citations_to_chunks(doc_ids, chunks)

        # Determine if refused
        refused = "Não tenho informação suficiente" in llm_response or not citations

        # Calculate confidence (simple heuristic)
        confidence = 0.0
        if not refused and citations:
            confidence = min(0.95, 0.5 + len(citations) * 0.1)

        return AnswerResponse(
            answer=llm_response if not refused else "Não tenho informação suficiente.",
            citations=citations,
            confidence=confidence,
            refused=refused,
        )