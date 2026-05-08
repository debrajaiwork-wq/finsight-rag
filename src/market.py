"""Market data client — fetches stock signals from Yahoo Finance.

Uses yfinance for free, no-API-key market data.
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)

# Common ticker mappings for Indian + US companies
_TICKER_MAP = {
    "reliance": "RELIANCE.NS",
    "reliance industries": "RELIANCE.NS",
    "tcs": "TCS.NS",
    "infosys": "INFY.NS",
    "hdfc bank": "HDFCBANK.NS",
    "hdfc": "HDFCBANK.NS",
    "wipro": "WIPRO.NS",
    "hcl tech": "HCLTECH.NS",
    "icici bank": "ICICIBANK.NS",
    "sbi": "SBIN.NS",
    "apple": "AAPL",
    "google": "GOOGL",
    "alphabet": "GOOGL",
    "microsoft": "MSFT",
    "tesla": "TSLA",
    "amazon": "AMZN",
    "meta": "META",
    "nvidia": "NVDA",
}


def _resolve_ticker(company_or_ticker: str) -> str:
    """Resolve company name to Yahoo Finance ticker."""
    key = company_or_ticker.strip().lower()
    if key in _TICKER_MAP:
        return _TICKER_MAP[key]
    # If it looks like a ticker already (e.g., "AAPL", "RELIANCE.NS")
    if company_or_ticker.isupper() or "." in company_or_ticker:
        return company_or_ticker
    return company_or_ticker.upper()


def fetch_market_signals(company_or_ticker: str) -> dict[str, Any]:
    """Fetch market data for a company using Yahoo Finance.

    Args:
        company_or_ticker: Company name or ticker symbol.

    Returns:
        Dict with stock price, P/E, market cap, 52-week range, etc.
    """
    try:
        import yfinance as yf
    except ImportError:
        logger.warning("yfinance not installed — market signals unavailable.")
        return {"error": "yfinance not installed", "available": False}

    ticker = _resolve_ticker(company_or_ticker)
    try:
        stock = yf.Ticker(ticker)
        info = stock.info

        if not info or info.get("regularMarketPrice") is None:
            return {
                "ticker": ticker,
                "available": False,
                "error": f"No data found for ticker '{ticker}'",
            }

        result = {
            "ticker": ticker,
            "available": True,
            "company_name": info.get("longName", info.get("shortName", "")),
            "current_price": info.get("regularMarketPrice") or info.get("currentPrice"),
            "currency": info.get("currency", ""),
            "market_cap": info.get("marketCap"),
            "market_cap_formatted": _format_large_number(info.get("marketCap")),
            "pe_ratio": info.get("trailingPE"),
            "forward_pe": info.get("forwardPE"),
            "eps": info.get("trailingEps"),
            "dividend_yield": info.get("dividendYield"),
            "fifty_two_week_high": info.get("fiftyTwoWeekHigh"),
            "fifty_two_week_low": info.get("fiftyTwoWeekLow"),
            "revenue": info.get("totalRevenue"),
            "revenue_formatted": _format_large_number(info.get("totalRevenue")),
            "profit_margin": info.get("profitMargins"),
            "sector": info.get("sector", ""),
            "industry": info.get("industry", ""),
            "recommendation": info.get("recommendationKey", ""),
            "target_price": info.get("targetMeanPrice"),
        }

        # Get recent price history (5 days)
        try:
            hist = stock.history(period="5d")
            if not hist.empty:
                result["recent_prices"] = [
                    {"date": str(d.date()), "close": round(float(c), 2)}
                    for d, c in zip(hist.index, hist["Close"], strict=False)
                ]
        except Exception:
            pass

        return result

    except Exception as e:
        logger.warning("Yahoo Finance error for '%s': %s", ticker, e)
        return {
            "ticker": ticker,
            "available": False,
            "error": str(e),
        }


def _format_large_number(n: int | float | None) -> str:
    """Format large numbers for readability."""
    if n is None:
        return "N/A"
    n = float(n)
    if n >= 1e12:
        return f"{n / 1e12:.2f}T"
    if n >= 1e9:
        return f"{n / 1e9:.2f}B"
    if n >= 1e7:
        return f"{n / 1e7:.2f}Cr"
    if n >= 1e6:
        return f"{n / 1e6:.2f}M"
    return f"{n:,.0f}"
