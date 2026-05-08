"""Tests for src.agent.tools — fully mocked embedder + vector store."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from src.agent import tools


@pytest.fixture
def mocked_tools(monkeypatch: pytest.MonkeyPatch):
    fake_cfg = MagicMock()
    fake_embedder = MagicMock()
    fake_embedder.embed_query.return_value = [0.1] * 8
    fake_store = MagicMock()
    monkeypatch.setattr(tools, "_cfg", fake_cfg)
    monkeypatch.setattr(tools, "_embedder", fake_embedder)
    monkeypatch.setattr(tools, "_store", fake_store)
    return fake_cfg, fake_embedder, fake_store


def test_retrieve_sections_returns_results(mocked_tools) -> None:
    _, fake_embedder, fake_store = mocked_tools
    fake_store.query.return_value = [
        {
            "section_id": "test__p0001_0003__abc123",
            "company": "Test Corp",
            "fiscal_year": "FY2024",
            "section_title": "Revenue Analysis",
            "page_start": 1,
            "page_end": 3,
            "content": "Revenue grew by 20%.",
            "insight": {"topic": "Revenue", "key_points": ["20% growth"]},
            "distance": 0.15,
        }
    ]

    out = tools.retrieve_sections.invoke({
        "query": "revenue growth",
        "top_k": 5,
        "company": "",
        "fiscal_year": "",
    })

    assert "sections" in out
    assert len(out["sections"]) == 1
    assert out["sections"][0]["company"] == "Test Corp"
    assert out["sections"][0]["distance"] == pytest.approx(0.15)
    fake_embedder.embed_query.assert_called_once_with("revenue growth")


def test_retrieve_sections_clamps_top_k(mocked_tools) -> None:
    _, _, fake_store = mocked_tools
    fake_store.query.return_value = []
    tools.retrieve_sections.invoke({"query": "q", "top_k": 999, "company": "", "fiscal_year": ""})
    assert fake_store.query.call_args.kwargs["top_k"] == 20

    fake_store.reset_mock()
    fake_store.query.return_value = []
    tools.retrieve_sections.invoke({"query": "q", "top_k": 0, "company": "", "fiscal_year": ""})
    assert fake_store.query.call_args.kwargs["top_k"] == 1


def test_retrieve_sections_passes_company_filter(mocked_tools) -> None:
    _, _, fake_store = mocked_tools
    fake_store.query.return_value = []
    tools.retrieve_sections.invoke({
        "query": "profit",
        "top_k": 5,
        "company": "Reliance",
        "fiscal_year": "FY2024",
    })
    assert fake_store.query.call_args.kwargs["company"] == "Reliance"
    assert fake_store.query.call_args.kwargs["fiscal_year"] == "FY2024"


def test_extract_financials_filters_by_metric(mocked_tools) -> None:
    _, _, fake_store = mocked_tools
    fake_store.query.return_value = [
        {
            "fiscal_year": "FY2024",
            "insight": {
                "financial_metrics": [
                    {"metric_name": "Revenue", "value": "1000Cr"},
                    {"metric_name": "Net Profit", "value": "200Cr"},
                ]
            },
        }
    ]

    out = tools.extract_financials.invoke({"company": "Test Corp", "metric": "revenue"})
    assert "FY2024" in out["financials_by_year"]
    metrics = out["financials_by_year"]["FY2024"]
    assert any("Revenue" in m["metric_name"] for m in metrics)


def test_risk_assessment_collects_risks(mocked_tools) -> None:
    _, _, fake_store = mocked_tools
    fake_store.query.return_value = [
        {
            "fiscal_year": "FY2024",
            "section_title": "Risk Factors",
            "page_start": 47,
            "insight": {
                "risks": ["Currency fluctuation", "Regulatory changes"],
                "key_points": ["Revenue decline in Q3"],
            },
        }
    ]

    out = tools.risk_assessment.invoke({"company": "Test Corp", "fiscal_year": ""})
    assert out["total_risks_found"] >= 2
    risk_texts = [r["risk"] for r in out["risks"]]
    assert "Currency fluctuation" in risk_texts


@patch("src.agent.tools.fetch_market_signals")
def test_get_market_signals_calls_api(mock_fetch: MagicMock, mocked_tools) -> None:
    mock_fetch.return_value = {
        "ticker": "RELIANCE.NS",
        "available": True,
        "current_price": 2847.5,
    }

    out = tools.get_market_signals.invoke({"ticker_or_company": "reliance"})
    assert out["available"] is True
    assert out["current_price"] == 2847.5
    mock_fetch.assert_called_once_with("reliance")


def test_generate_report_compiles_findings(mocked_tools) -> None:
    _, _, fake_store = mocked_tools
    fake_store.query.return_value = [
        {
            "company": "Corp A",
            "fiscal_year": "FY2024",
            "section_title": "Overview",
            "page_start": 1,
            "page_end": 3,
            "content": "Strong year for Corp A.",
            "insight": {
                "key_points": ["Revenue up 15%"],
                "financial_metrics": [],
                "sentiment": "positive",
            },
        }
    ]

    out = tools.generate_report.invoke({"query": "company performance", "companies": "Corp A"})
    assert out["total_sources"] >= 1
    assert out["findings"][0]["company"] == "Corp A"
