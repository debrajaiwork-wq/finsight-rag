"""Tests for src.parser — PDF parsing and section extraction."""

from __future__ import annotations

from src.parser import Section, _chunk_text, _is_section_header, section_to_text


def test_is_section_header_financial_results() -> None:
    assert _is_section_header("FINANCIAL HIGHLIGHTS") is True


def test_is_section_header_risk_factors() -> None:
    assert _is_section_header("Risk Factors and Challenges") is True


def test_is_section_header_management() -> None:
    assert _is_section_header("Management Discussion and Analysis") is True


def test_is_section_header_short_uppercase() -> None:
    assert _is_section_header("REVENUE FROM OPERATIONS") is True


def test_is_section_header_regular_text() -> None:
    assert _is_section_header("The company reported strong growth in Q3.") is False


def test_is_section_header_too_short() -> None:
    assert _is_section_header("Hi") is False


def test_is_section_header_empty() -> None:
    assert _is_section_header("") is False


def test_chunk_text_short_text() -> None:
    text = "Short text that fits in one chunk."
    chunks = _chunk_text(text, max_size=100)
    assert len(chunks) == 1
    assert chunks[0] == text


def test_chunk_text_splits_long_text() -> None:
    text = "A" * 5000
    chunks = _chunk_text(text, max_size=2000, overlap=100)
    assert len(chunks) >= 3
    # All content should be covered
    assert all(len(c) <= 2000 for c in chunks)


def test_chunk_text_preserves_paragraph_breaks() -> None:
    text = "First paragraph. " * 50 + "\n\n" + "Second paragraph. " * 50
    chunks = _chunk_text(text, max_size=500, overlap=50)
    assert len(chunks) >= 2


def test_section_to_text_includes_metadata() -> None:
    section = Section(
        doc_id="test_doc",
        company="Test Corp",
        fiscal_year="FY2024",
        page_start=1,
        page_end=3,
        section_title="Revenue Analysis",
        content="Revenue grew by 20% year-over-year.",
    )
    text = section_to_text(section)
    assert "Test Corp" in text
    assert "FY2024" in text
    assert "Revenue Analysis" in text
    assert "Revenue grew" in text


def test_section_to_text_includes_table_data() -> None:
    section = Section(
        doc_id="test_doc",
        company="Test Corp",
        fiscal_year="FY2024",
        page_start=5,
        page_end=5,
        section_title="Financial Summary",
        content="Summary of results.",
        has_table=True,
        table_data=[["Metric", "Value"], ["Revenue", "1000Cr"]],
    )
    text = section_to_text(section)
    assert "Table Data" in text
    assert "Revenue" in text
    assert "1000Cr" in text


def test_section_to_dict() -> None:
    section = Section(
        doc_id="test_doc",
        company="Test Corp",
        fiscal_year="FY2024",
        page_start=1,
        page_end=2,
        section_title="Overview",
        content="Company overview content.",
    )
    d = section.to_dict()
    assert d["company"] == "Test Corp"
    assert d["fiscal_year"] == "FY2024"
    assert d["has_table"] is False
