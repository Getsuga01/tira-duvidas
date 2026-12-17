"""PDF Parser for extracting text and structure from legal documents."""

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import pymupdf


@dataclass
class ParsedPage:
    """Represents a parsed page from a PDF document."""
    page_number: int
    text: str
    article: Optional[str] = None
    section: Optional[str] = None


@dataclass
class ParsedDocument:
    """Represents a fully parsed PDF document with metadata."""
    source: str
    content: str
    pages: list[ParsedPage] = field(default_factory=list)

    def __post_init__(self):
        if not self.content and self.pages:
            self.content = "\n\n".join(page.text for page in self.pages)


class PDFParser:
    """Parses PDF documents extracting text, articles, and sections."""

    # Regex patterns for Brazilian legal documents
    ARTICLE_PATTERN = re.compile(r"(Art\.\s*\d+[º°]?)", re.IGNORECASE)
    SECTION_PATTERN = re.compile(r"(Seção\s+[IVXLC\d]+[\.\s]*)", re.IGNORECASE)
    LAW_PATTERN = re.compile(
        r"(LEI\s+(?:N[º°]\s*)?\d+[.,/\s]+\d{4}|LEI\s+COMPLEMENTAR\s+(?:N[º°]\s*)?\d+[.,/\s]+\d{4}|ATO\s+CONJUNTO\s+[^\n]+|NOTA\s+T[ÉE]CNICA\s+[^\n]+)",
        re.IGNORECASE,
    )

    def __init__(self):
        pass

    def parse(self, pdf_path: Path | str) -> ParsedDocument:
        """Parse a PDF file and extract structured content.

        Args:
            pdf_path: Path to the PDF file.

        Returns:
            ParsedDocument with source, content, and pages with metadata.
        """
        pdf_path = Path(pdf_path)
        doc = pymupdf.open(str(pdf_path))

        try:
            pages = []
            full_text_parts = []

            for page_num in range(len(doc)):
                page = doc[page_num]
                text = page.get_text("text")
                text = self._clean_text(text)

                if not text.strip():
                    continue

                # Extract article and section for this page
                article = self._extract_first_match(text, self.ARTICLE_PATTERN)
                section = self._extract_first_match(text, self.SECTION_PATTERN)

                parsed_page = ParsedPage(
                    page_number=page_num + 1,
                    text=text,
                    article=article,
                    section=section,
                )
                pages.append(parsed_page)
                full_text_parts.append(text)

            # Determine source from filename or content
            source = self._extract_source(pdf_path, full_text_parts)

            return ParsedDocument(
                source=source,
                content="\n\n".join(full_text_parts),
                pages=pages,
            )
        finally:
            doc.close()

    def _clean_text(self, text: str) -> str:
        """Clean extracted text."""
        # Remove excessive whitespace
        text = re.sub(r"\n{3,}", "\n\n", text)
        text = re.sub(r"[ \t]+", " ", text)
        return text.strip()

    def _extract_first_match(self, text: str, pattern: re.Pattern) -> Optional[str]:
        """Extract first match of pattern from text."""
        match = pattern.search(text)
        return match.group(1).strip() if match else None

    def _extract_source(self, pdf_path: Path, text_parts: list[str]) -> str:
        """Extract source document name from filename or content."""
        # Try filename first
        filename = pdf_path.stem.lower()

        if "14934" in filename or "lei_14934" in filename:
            return "Lei 14.934/2024"
        elif "214" in filename or "lc_214" in filename:
            return "LC 214/2025"
        elif "ato_conjunto" in filename or "ato_conjunto_7" in filename:
            return "Ato Conjunto RFB/CGIBS 7/2026"
        elif "nt_2025" in filename or "nota_tecnica" in filename:
            return "NT 2025.002 v1.60"

        # Fallback: try to extract from content
        full_text = " ".join(text_parts[:3])  # Check first 3 pages

        # Look for specific law patterns in content
        if "Lei 14.934" in full_text or "LEI Nº 14.934" in full_text.upper():
            return "Lei 14.934/2024"
        elif "Lei Complementar 214" in full_text or "LEI COMPLEMENTAR Nº 214" in full_text.upper():
            return "LC 214/2025"
        elif "Ato Conjunto" in full_text and "RFB" in full_text and "CGIBS" in full_text:
            return "Ato Conjunto RFB/CGIBS 7/2026"
        elif "Nota Técnica" in full_text and "2025.002" in full_text:
            return "NT 2025.002 v1.60"

        # Generic pattern match
        match = self.LAW_PATTERN.search(full_text)
        if match:
            return match.group(1).strip()

        return pdf_path.stem

    def parse_multiple(self, pdf_paths: list[Path | str]) -> list[ParsedDocument]:
        """Parse multiple PDF files."""
        return [self.parse(path) for path in pdf_paths]