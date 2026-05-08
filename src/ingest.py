"""Ingestion orchestrator — PDF → parse → extract → embed → store."""

from __future__ import annotations

import logging
from pathlib import Path

from .config import Config
from .embedder import Embedder
from .extractor import Extractor
from .parser import parse_pdf, section_to_text
from .vector_store import VectorStore

logger = logging.getLogger(__name__)


def ingest_report(
    pdf_path: str | Path,
    company: str,
    fiscal_year: str,
    cfg: Config | None = None,
    extract_insights: bool = True,
) -> dict:
    """Ingest a financial report PDF into the vector store.

    Pipeline: PDF → parse → (optional) Gemini extract → embed → BigQuery.

    Args:
        pdf_path: Path to the PDF file.
        company: Company name.
        fiscal_year: Fiscal year label (e.g., "FY2024").
        cfg: Optional config override.
        extract_insights: If True, use Gemini to extract structured insights.

    Returns:
        Dict with ingestion stats.
    """
    cfg = cfg or Config.load()

    # Step 1: Parse PDF into sections
    print(f"[1/4] Parsing {pdf_path}...")
    sections = parse_pdf(pdf_path, company, fiscal_year)
    print(f"  → {len(sections)} sections extracted")

    if not sections:
        return {"error": "No sections extracted", "sections": 0}

    # Step 2: Extract structured insights with Gemini (optional)
    insights = [{}] * len(sections)
    if extract_insights:
        print("[2/4] Extracting insights with Gemini...")
        extractor = Extractor(cfg)
        section_dicts = [
            {
                "company": s.company,
                "fiscal_year": s.fiscal_year,
                "section_title": s.section_title,
                "page_start": s.page_start,
                "page_end": s.page_end,
                "content": s.content,
            }
            for s in sections
        ]
        insights = extractor.extract_batch(section_dicts)
        print(f"  → {len(insights)} insights extracted")
    else:
        print("[2/4] Skipping Gemini extraction (--no-extract)")

    # Step 3: Embed sections
    print("[3/4] Embedding sections...")
    embedder = Embedder(cfg)
    texts = [section_to_text(s) for s in sections]
    embeddings = embedder.embed(texts)
    print(f"  → {len(embeddings)} embeddings generated ({cfg.embedding_dim}-dim)")

    # Step 4: Store in BigQuery
    print("[4/4] Storing in BigQuery...")
    store = VectorStore(cfg)
    store.ensure_table()
    section_dicts_for_store = [
        {
            "doc_id": s.doc_id,
            "company": s.company,
            "fiscal_year": s.fiscal_year,
            "section_title": s.section_title,
            "page_start": s.page_start,
            "page_end": s.page_end,
            "content": s.content,
        }
        for s in sections
    ]
    ids = store.upsert(section_dicts_for_store, embeddings, insights)
    print(f"  → {len(ids)} sections stored in {cfg.bq_dataset}.{cfg.bq_table}")

    return {
        "company": company,
        "fiscal_year": fiscal_year,
        "sections": len(sections),
        "embeddings": len(embeddings),
        "stored": len(ids),
        "insights_extracted": extract_insights,
    }
