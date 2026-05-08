"""Tests for src.market — market signal fetching."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from src.market import _format_large_number, _resolve_ticker, fetch_market_signals


def test_resolve_ticker_known_company() -> None:
    assert _resolve_ticker("reliance") == "RELIANCE.NS"
    assert _resolve_ticker("tcs") == "TCS.NS"
    assert _resolve_ticker("apple") == "AAPL"


def test_resolve_ticker_already_ticker() -> None:
    assert _resolve_ticker("AAPL") == "AAPL"
    assert _resolve_ticker("RELIANCE.NS") == "RELIANCE.NS"


def test_resolve_ticker_unknown() -> None:
    assert _resolve_ticker("some company") == "SOME COMPANY"


def test_format_large_number_trillion() -> None:
    assert _format_large_number(1.5e12) == "1.50T"


def test_format_large_number_billion() -> None:
    assert _format_large_number(2.3e9) == "2.30B"


def test_format_large_number_crore() -> None:
    assert _format_large_number(5e7) == "5.00Cr"


def test_format_large_number_million() -> None:
    assert _format_large_number(3.5e6) == "3.50M"


def test_format_large_number_none() -> None:
    assert _format_large_number(None) == "N/A"


def test_fetch_market_signals_success() -> None:
    mock_ticker = MagicMock()
    mock_ticker.info = {
        "longName": "Reliance Industries",
        "regularMarketPrice": 2847.5,
        "currency": "INR",
        "marketCap": 19200000000000,
        "trailingPE": 28.3,
        "forwardPE": 25.1,
        "trailingEps": 100.6,
        "fiftyTwoWeekHigh": 3000.0,
        "fiftyTwoWeekLow": 2200.0,
        "totalRevenue": 966382000000,
        "profitMargins": 0.08,
        "sector": "Energy",
        "industry": "Oil & Gas",
        "recommendationKey": "buy",
    }
    mock_ticker.history.return_value = MagicMock(empty=True)

    mock_yf = MagicMock()
    mock_yf.Ticker.return_value = mock_ticker

    with patch.dict("sys.modules", {"yfinance": mock_yf}):
        result = fetch_market_signals("reliance")

    assert result["available"] is True
    assert result["current_price"] == 2847.5
    assert result["currency"] == "INR"


def test_fetch_market_signals_not_found() -> None:
    mock_ticker = MagicMock()
    mock_ticker.info = {"regularMarketPrice": None}

    mock_yf = MagicMock()
    mock_yf.Ticker.return_value = mock_ticker

    with patch.dict("sys.modules", {"yfinance": mock_yf}):
        result = fetch_market_signals("INVALIDTICKER123")

    assert result["available"] is False


def test_fetch_market_signals_no_yfinance() -> None:
    with patch.dict("sys.modules", {"yfinance": None}):
        result = fetch_market_signals("reliance")

    assert result.get("available") is False or "error" in result
