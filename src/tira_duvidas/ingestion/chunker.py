"""Semantic Chunker for splitting documents into chunks preserving article boundaries."""

import re
from dataclasses import dataclass
from typing import Optional

from tira_duvidas.ingestion.parser import ParsedDocument, ParsedPage


@dataclass
class DocumentChunk:
    """Represents a chunk of a document with metadata."""
    content: str
    source: str
    article: Optional[str] = None
    section: Optional[str] = None
    page: Optional[int] = None
    embedding: Optional[list[float]] = None


class SemanticChunker:
    """Chunks documents semantically preserving article boundaries.

    Uses token-based chunking with overlap, but ensures articles are not split
    across chunks when possible.
    """

    # Pattern to detect article headers (e.g., "Art. 1º", "Art. 2º")
    ARTICLE_PATTERN = re.compile(r"(Art\.\s*\d+[º°]?)", re.IGNORECASE)
    # Pattern to detect section headers
    SECTION_PATTERN = re.compile(r"(Seção\s+[IVXLC\d]+[\.\s]*)", re.IGNORECASE)

    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 50):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk(self, parsed_document: ParsedDocument) -> list[DocumentChunk]:
        """Chunk a parsed document preserving article boundaries.

        Args:
            parsed_document: The parsed document to chunk.

        Returns:
            List of DocumentChunk objects with metadata.
        """
        if not parsed_document.pages:
            return []

        chunks = []
        current_chunk_parts = []
        current_token_count = 0
        current_article = None
        current_section = None
        current_page = None

        for page in parsed_document.pages:
            # Split page text into paragraphs
            paragraphs = [p.strip() for p in page.text.split("\n\n") if p.strip()]

            for para in paragraphs:
                para_tokens = self._estimate_tokens(para)

                # Check if this paragraph starts a new article
                article_match = self.ARTICLE_PATTERN.search(para)
                section_match = self.SECTION_PATTERN.search(para)

                new_article = article_match.group(1) if article_match else None
                new_section = section_match.group(1) if section_match else None

                # If adding this paragraph would exceed chunk size AND we have content,
                # finalize current chunk (but keep article together if possible)
                if (current_token_count + para_tokens > self.chunk_size
                        and current_chunk_parts
                        and not (new_article and current_article != new_article)):
                    # Finalize current chunk
                    chunk = self._create_chunk(
                        current_chunk_parts,
                        parsed_document.source,
                        current_article,
                        current_section,
                        current_page,
                    )
                    chunks.append(chunk)

                    # Start new chunk with overlap
                    overlap_text = self._get_overlap_text(current_chunk_parts)
                    current_chunk_parts = [overlap_text] if overlap_text else []
                    current_token_count = self._estimate_tokens(overlap_text) if overlap_text else 0

                # Update current article/section if new one found
                if new_article:
                    current_article = new_article
                if new_section:
                    current_section = new_section
                current_page = page.page_number

                # Add paragraph to current chunk
                current_chunk_parts.append(para)
                current_token_count += para_tokens

        # Don't forget the last chunk
        if current_chunk_parts:
            chunk = self._create_chunk(
                current_chunk_parts,
                parsed_document.source,
                current_article,
                current_section,
                current_page,
            )
            chunks.append(chunk)

        return chunks

    def _estimate_tokens(self, text: str) -> int:
        """Estimate token count (roughly words * 1.3 for Portuguese)."""
        return int(len(text.split()) * 1.3)

    def _get_overlap_text(self, parts: list[str]) -> str:
        """Get overlap text from the end of current chunk parts."""
        if not parts:
            return ""

        # Take the last part or combine last few to get overlap tokens
        overlap_text = ""
        overlap_tokens = 0

        for part in reversed(parts):
            part_tokens = self._estimate_tokens(part)
            if overlap_tokens + part_tokens <= self.chunk_overlap:
                overlap_text = part + "\n\n" + overlap_text
                overlap_tokens += part_tokens
            else:
                # Take partial from this part
                words = part.split()
                target_words = int(self.chunk_overlap / 1.3)
                if len(words) > target_words:
                    partial = " ".join(words[-target_words:])
                    overlap_text = partial + "\n\n" + overlap_text
                break

        return overlap_text.strip()

    def _create_chunk(
        self,
        parts: list[str],
        source: str,
        article: Optional[str],
        section: Optional[str],
        page: Optional[int],
    ) -> DocumentChunk:
        """Create a DocumentChunk from parts."""
        content = "\n\n".join(parts).strip()
        return DocumentChunk(
            content=content,
            source=source,
            article=article,
            section=section,
            page=page,
        )