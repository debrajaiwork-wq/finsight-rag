"""LangChain tools for the FinSight RAG agent."""

from __future__ import annotations

import logging
from typing import Any

from langchain_core.tools import tool

from ..config import Config
from ..embedder import Embedder
from ..market import fetch_market_signals
from ..vector_store import VectorStore

logger = logging.getLogger(__name__)

_cfg: Config | None = None
_embedder: Embedder | None = None
_store: VectorStore | None = None


def _ensure_loaded() -> None:
    global _cfg, _embedder, _store
    if _cfg is None:
        _cfg = Config.load()
    if _embedder is None:
        _embedder = Embedder(_cfg)
    if _store is None:
        _store = VectorStore(_cfg)


@tool
def retrieve_sections(
    query: str,
    top_k: int = 5,
    company: str = "",
    fiscal_year: str = "",
) -> dict[str, Any]:
    """Search financial reports for sections matching a query.

    Args:
        query: Natural language question about financial reports.
        top_k: Number of results to return (1-20).
        company: If set, restrict search to this company.
        fiscal_year: If set, restrict to this fiscal year (e.g., "FY2024").

    Returns:
        Dict with key "sections", each having: section_id, company,
        fiscal_year, section_title, page_start, page_end, content,
        insight, distance.
    """
    _ensure_loaded()
    assert _embedder is not None and _store is not None
    top_k = max(1, min(int(top_k), 20))
    vec = _embedder.embed_query(query)
    hits = _store.query(
        query_vector=vec,
        top_k=top_k,
        company=company or None,
        fiscal_year=fiscal_year or None,
    )
    out: list[dict[str, Any]] = []
    for h in hits:
        out.append({
            "section_id": h.get("section_id"),
            "company": h.get("company"),
            "fiscal_year": h.get("fiscal_year"),
            "section_title": h.get("section_title"),
            "page_start": h.get("page_start"),
            "page_end": h.get("page_end"),
            "content": h.get("content", "")[:1000],
            "insight": h.get("insight", {}),
            "distance": h.get("distance"),
        })
    return {"sections": out}


@tool
def extract_financials(
    company: str,
    metric: str = "",
) -> dict[str, Any]:
    """Extract financial metrics (revenue, profit, EBITDA, etc.) from stored reports.

    Args:
        company: Company name to search for.
        metric: Specific metric to look for (e.g., "revenue", "ebitda", "net profit").
                If empty, returns all available metrics.

    Returns:
        Dict with financial metrics organized by year.
    """
    _ensure_loaded()
    assert _embedder is not None and _store is not None

    if metric:
        query = f"{company} {metric} financial results figures numbers"
    else:
        query = f"{company} financial results revenue profit"
    vec = _embedder.embed_query(query)
    hits = _store.query(query_vector=vec, top_k=10, company=company or None)

    metrics_by_year: dict[str, list[dict]] = {}
    for h in hits:
        insight = h.get("insight", {})
        fy = h.get("fiscal_year", "unknown")
        for fm in insight.get("financial_metrics", []):
            if metric and metric.lower() not in fm.get("metric_name", "").lower():
                continue
            if fy not in metrics_by_year:
                metrics_by_year[fy] = []
            metrics_by_year[fy].append(fm)

    return {
        "company": company,
        "metric_filter": metric,
        "financials_by_year": metrics_by_year,
    }


@tool
def trend_analysis(
    company: str,
    metric: str,
) -> dict[str, Any]:
    """Analyze the trend of a financial metric across years.

    Searches stored reports for the specified metric across all available
    fiscal years and provides a comparison.

    Args:
        company: Company name.
        metric: Metric to track (e.g., "revenue", "net profit", "ebitda").

    Returns:
        Dict with year-over-year trend data.
    """
    _ensure_loaded()
    assert _embedder is not None and _store is not None

    query = f"{company} {metric} year over year growth trend"
    vec = _embedder.embed_query(query)
    hits = _store.query(query_vector=vec, top_k=15, company=company or None)

    # Collect metrics across years
    data_points: list[dict] = []
    seen_years: set = set()
    for h in hits:
        insight = h.get("insight", {})
        fy = h.get("fiscal_year", "")
        if fy in seen_years:
            continue
        for fm in insight.get("financial_metrics", []):
            if metric.lower() in fm.get("metric_name", "").lower():
                data_points.append({
                    "fiscal_year": fy,
                    "metric_name": fm.get("metric_name"),
                    "value": fm.get("value"),
                    "period": fm.get("period", fy),
                    "source_page": h.get("page_start"),
                })
                seen_years.add(fy)

    # Sort by fiscal year
    data_points.sort(key=lambda x: x.get("fiscal_year", ""))

    return {
        "company": company,
        "metric": metric,
        "data_points": data_points,
        "years_found": len(data_points),
    }


@tool
def risk_assessment(
    company: str,
    fiscal_year: str = "",
) -> dict[str, Any]:
    """Extract risk factors from financial reports.

    Args:
        company: Company name.
        fiscal_year: If set, restrict to this year. Otherwise searches all years.

    Returns:
        Dict with categorized risk factors.
    """
    _ensure_loaded()
    assert _embedder is not None and _store is not None

    query = f"{company} risk factors challenges concerns threats"
    vec = _embedder.embed_query(query)
    hits = _store.query(
        query_vector=vec,
        top_k=10,
        company=company or None,
        fiscal_year=fiscal_year or None,
    )

    risks: list[dict] = []
    for h in hits:
        insight = h.get("insight", {})
        for risk in insight.get("risks", []):
            risks.append({
                "risk": risk,
                "fiscal_year": h.get("fiscal_year"),
                "section": h.get("section_title"),
                "page": h.get("page_start"),
            })
        # Also check key_points for risk-related content
        for kp in insight.get("key_points", []):
            kp_lower = kp.lower()
            risk_words = ["risk", "challenge", "concern", "threat", "decline", "loss"]
            if any(w in kp_lower for w in risk_words):
                risks.append({
                    "risk": kp,
                    "fiscal_year": h.get("fiscal_year"),
                    "section": h.get("section_title"),
                    "page": h.get("page_start"),
                })

    return {
        "company": company,
        "fiscal_year": fiscal_year or "all",
        "risks": risks[:15],
        "total_risks_found": len(risks),
    }


@tool
def get_market_signals(ticker_or_company: str) -> dict[str, Any]:
    """Fetch current market data for a company from Yahoo Finance.

    Args:
        ticker_or_company: Company name (e.g., "Reliance") or ticker (e.g., "RELIANCE.NS").

    Returns:
        Dict with stock price, P/E ratio, market cap, 52-week range, etc.
    """
    return fetch_market_signals(ticker_or_company)


@tool
def generate_report(
    query: str,
    companies: str = "",
) -> dict[str, Any]:
    """Generate a comprehensive analysis report based on stored financial data.

    Use this for broad analysis questions that need data from multiple
    sections and tools. This searches across all reports and compiles
    a structured summary.

    Args:
        query: The analysis question (e.g., "compare TCS vs Infosys profitability").
        companies: Comma-separated company names to focus on. If empty, searches all.

    Returns:
        Dict with relevant sections, key findings, and source citations.
    """
    _ensure_loaded()
    assert _embedder is not None and _store is not None

    vec = _embedder.embed_query(query)
    company_list = [c.strip() for c in companies.split(",") if c.strip()] if companies else []

    all_hits = []
    if company_list:
        for comp in company_list:
            hits = _store.query(query_vector=vec, top_k=5, company=comp)
            all_hits.extend(hits)
    else:
        all_hits = _store.query(query_vector=vec, top_k=10)

    # Compile findings
    findings: list[dict] = []
    for h in all_hits:
        insight = h.get("insight", {})
        findings.append({
            "company": h.get("company"),
            "fiscal_year": h.get("fiscal_year"),
            "section": h.get("section_title"),
            "page": f"{h.get('page_start')}-{h.get('page_end')}",
            "key_points": insight.get("key_points", []),
            "metrics": insight.get("financial_metrics", []),
            "sentiment": insight.get("sentiment", ""),
            "content_preview": h.get("content", "")[:300],
        })

    return {
        "query": query,
        "companies": company_list or ["all"],
        "findings": findings,
        "total_sources": len(findings),
    }
