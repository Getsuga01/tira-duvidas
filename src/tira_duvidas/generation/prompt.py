"""Prompt template and citation extraction for answer generation."""

import re
from typing import Optional

from tira_duvidas.ingestion.chunker import DocumentChunk


SYSTEM_PROMPT = """Responda apenas com base nos trechos fornecidos. Cite cada afirmação com [doc_id]. Se não houver informação suficiente, diga 'Não tenho informação suficiente'."""


def build_prompt(question: str, chunks: list[DocumentChunk]) -> str:
    """Build the prompt for the LLM with context chunks.

    Args:
        question: User's question.
        chunks: Retrieved document chunks with metadata.

    Returns:
        Formatted prompt string.
    """
    if not chunks:
        context = "Nenhum trecho relevante encontrado."
    else:
        context_parts = []
        for i, chunk in enumerate(chunks, 1):
            meta_parts = []
            if chunk.source:
                meta_parts.append(f"Fonte: {chunk.source}")
            if chunk.article:
                meta_parts.append(f"Artigo: {chunk.article}")
            if chunk.page:
                meta_parts.append(f"Página: {chunk.page}")
            meta = " | ".join(meta_parts) if meta_parts else "Sem metadados"
            context_parts.append(f"[doc_{i}] {meta}\n{chunk.content}")
        context = "\n\n".join(context_parts)

    prompt = f"""{SYSTEM_PROMPT}

Contexto:
{context}

Pergunta: {question}

Resposta:"""
    return prompt


def extract_citations(text: str) -> list[int]:
    """Extract doc_id citations from LLM response.

    Args:
        text: LLM response text containing [doc_id] citations.

    Returns:
        Sorted list of unique doc_ids (1-indexed).
    """
    # Match [doc_1], [doc_2], etc.
    pattern = r"\[doc_(\d+)\]"
    matches = re.findall(pattern, text)
    # Convert to int, deduplicate, sort
    doc_ids = sorted({int(m) for m in matches})
    return doc_ids


def map_citations_to_chunks(
    doc_ids: list[int],
    chunks: list[DocumentChunk],
) -> list[dict]:
    """Map extracted citation IDs to chunk metadata.

    Args:
        doc_ids: List of doc_ids from extract_citations (1-indexed).
        chunks: Original chunks list (0-indexed, same order as prompt).

    Returns:
        List of citation dicts with source, article, text.
    """
    citations = []
    for doc_id in doc_ids:
        idx = doc_id - 1  # Convert to 0-indexed
        if 0 <= idx < len(chunks):
            chunk = chunks[idx]
            citations.append({
                "source": chunk.source,
                "article": chunk.article,
                "text": chunk.content[:500],  # Truncate for response
            })
    return citations