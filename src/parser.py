"""PDF parser — extracts text and tables from financial reports.

Uses PyMuPDF (fitz) for text extraction and table detection.
Splits documents into sections suitable for embedding.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import fitz  # PyMuPDF

logger = logging.getLogger(__name__)

# Typical section headers in financial reports
_SECTION_PATTERNS = [
    r"(?i)^(chairman|director|ceo|cfo).*(?:letter|message|report|review)",
    r"(?i)^management\s+discussion",
    r"(?i)^(financial|consolidated)\s+(highlights|summary|statements|results)",
    r"(?i)^risk\s+(factors|management)",
    r"(?i)^corporate\s+governance",
    r"(?i)^(revenue|profit|income|balance\s+sheet|cash\s+flow)",
    r"(?i)^(notes?\s+to|significant\s+accounting)",
    r"(?i)^auditor",
    r"(?i)^board\s+of\s+directors",
    r"(?i)^business\s+(overview|review|segment)",
    r"(?i)^(outlook|guidance|forecast|future)",
    r"(?i)^(sustainability|esg|corporate\s+social)",
]

# Max characters per section chunk
_MAX_CHUNK_SIZE = 3000
_OVERLAP_CHARS = 200


@dataclass
class Section:
    """A parsed section from a financial report."""

    doc_id: str
    company: str
    fiscal_year: str
    page_start: int
    page_end: int
    section_title: str
    content: str
    has_table: bool = False
    table_data: list[list[str]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_text(self) -> str:
        """Convert section to embeddable text."""
        parts = [
            f"Company: {self.company}",
            f"Fiscal Year: {self.fiscal_year}",
            f"Section: {self.section_title}",
            f"Pages: {self.page_start}-{self.page_end}",
            "",
            self.content,
        ]
        if self.table_data:
            parts.append("\nTable Data:")
            for row in self.table_data[:20]:  # Limit table rows
                parts.append(" | ".join(str(c) for c in row))
        return "\n".join(parts)

    def to_dict(self) -> dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "company": self.company,
            "fiscal_year": self.fiscal_year,
            "page_start": self.page_start,
            "page_end": self.page_end,
            "section_title": self.section_title,
            "content": self.content[:500],  # Truncated for storage
            "has_table": self.has_table,
        }


def _is_section_header(text: str) -> bool:
    """Check if a line looks like a section header."""
    text = text.strip()
    if len(text) < 3 or len(text) > 120:
        return False
    for pattern in _SECTION_PATTERNS:
        if re.search(pattern, text):
            return True
    # Heuristic: short uppercase lines are likely headers
    return bool(text.isupper() and len(text) < 80)


def _extract_tables(page: fitz.Page) -> list[list[list[str]]]:
    """Extract tables from a page using PyMuPDF's table finder."""
    tables = []
    try:
        tab_finder = page.find_tables()
        for table in tab_finder:
            rows = table.extract()
            if rows and len(rows) > 1:
                # Clean up cells
                cleaned = []
                for row in rows:
                    cleaned.append([str(cell).strip() if cell else "" for cell in row])
                tables.append(cleaned)
    except Exception as e:
        logger.debug("Table extraction failed on page %d: %s", page.number, e)
    return tables


def _chunk_text(
    text: str, max_size: int = _MAX_CHUNK_SIZE, overlap: int = _OVERLAP_CHARS,
) -> list[str]:
    """Split long text into overlapping chunks."""
    if len(text) <= max_size:
        return [text]

    chunks = []
    start = 0
    while start < len(text):
        end = start + max_size
        # Try to break at paragraph boundary
        if end < len(text):
            para_break = text.rfind("\n\n", start, end)
            if para_break > start + max_size // 2:
                end = para_break
            else:
                sent_break = text.rfind(". ", start, end)
                if sent_break > start + max_size // 2:
                    end = sent_break + 1
        chunks.append(text[start:end].strip())
        start = end - overlap
    return [c for c in chunks if c]


def parse_pdf(
    pdf_path: str | Path,
    company: str,
    fiscal_year: str,
    doc_id: str | None = None,
) -> list[Section]:
    """Parse a financial report PDF into sections.

    Args:
        pdf_path: Path to the PDF file.
        company: Company name (e.g., "Reliance Industries").
        fiscal_year: Fiscal year (e.g., "FY2024").
        doc_id: Optional document ID. Auto-generated if not provided.

    Returns:
        List of Section objects ready for embedding.
    """
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    doc_id = doc_id or f"{company.lower().replace(' ', '_')}_{fiscal_year}"
    doc = fitz.open(str(pdf_path))
    logger.info("Parsing %s (%d pages) for %s %s", pdf_path.name, len(doc), company, fiscal_year)

    # Extract all pages
    pages: list[dict[str, Any]] = []
    for page_num in range(len(doc)):
        page = doc[page_num]
        text = page.get_text("text").strip()
        tables = _extract_tables(page)
        pages.append({
            "page_num": page_num + 1,  # 1-indexed
            "text": text,
            "tables": tables,
        })

    doc.close()

    # Group pages into sections by detecting headers
    sections: list[Section] = []
    current_title = "Introduction"
    current_text_parts: list[str] = []
    current_tables: list[list[str]] = []
    current_page_start = 1

    for p in pages:
        lines = p["text"].split("\n")
        for line in lines:
            if _is_section_header(line) and current_text_parts:
                # Save current section
                content = "\n".join(current_text_parts).strip()
                if content:
                    for chunk in _chunk_text(content):
                        sections.append(Section(
                            doc_id=doc_id,
                            company=company,
                            fiscal_year=fiscal_year,
                            page_start=current_page_start,
                            page_end=p["page_num"],
                            section_title=current_title,
                            content=chunk,
                            has_table=len(current_tables) > 0,
                            table_data=current_tables[:5],
                        ))
                # Start new section
                current_title = line.strip()
                current_text_parts = []
                current_tables = []
                current_page_start = p["page_num"]
            else:
                current_text_parts.append(line)

        # Collect tables for this page
        for table in p["tables"]:
            current_tables.extend(table)

    # Don't forget the last section
    content = "\n".join(current_text_parts).strip()
    if content:
        for chunk in _chunk_text(content):
            sections.append(Section(
                doc_id=doc_id,
                company=company,
                fiscal_year=fiscal_year,
                page_start=current_page_start,
                page_end=pages[-1]["page_num"] if pages else 1,
                section_title=current_title,
                content=chunk,
                has_table=len(current_tables) > 0,
                table_data=current_tables[:5],
            ))

    logger.info("Extracted %d sections from %s", len(sections), pdf_path.name)
    return sections


def section_to_text(section: Section) -> str:
    """Convert a section to text for embedding."""
    return section.to_text()
