"""LangChain agent for financial report analysis — agentic RAG."""

from __future__ import annotations

import logging
import os

from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_google_vertexai import ChatVertexAI

from ..config import Config
from .tools import (
    extract_financials,
    generate_report,
    get_market_signals,
    retrieve_sections,
    risk_assessment,
    trend_analysis,
)

logger = logging.getLogger(__name__)


def _get_langfuse_handler():
    """Create Langfuse callback handler if keys are configured."""
    public_key = os.environ.get("LANGFUSE_PUBLIC_KEY")
    secret_key = os.environ.get("LANGFUSE_SECRET_KEY")
    if not public_key or not secret_key:
        logger.info("Langfuse keys not set — observability disabled.")
        return None
    try:
        from langfuse.langchain import CallbackHandler

        handler = CallbackHandler()
        logger.info("Langfuse observability enabled.")
        return handler
    except ImportError:
        logger.warning("langfuse package not installed — observability disabled.")
        return None


INSTRUCTIONS = """\
You are FinSight — an expert financial analyst assistant. Users have uploaded
annual reports (PDFs) and you help them understand the financials.

You have 6 tools:

1. `retrieve_sections` — Search report sections by natural language query.
   Use this first for most questions. Filter by company/fiscal_year if specified.

2. `extract_financials` — Pull specific financial metrics (revenue, EBITDA,
   net profit, margins) from stored reports for a company.

3. `trend_analysis` — Compare a metric across fiscal years for a company.
   Good for "how is revenue trending?" type questions.

4. `risk_assessment` — Extract risk factors and concerns from reports.
   Use when asked about risks, challenges, or threats.

5. `get_market_signals` — Fetch live stock data from Yahoo Finance.
   Use when asked about current stock price, P/E, market cap.

6. `generate_report` — Compile a comprehensive analysis from multiple
   sections. Use for broad comparison or summary questions.

Workflow:
1. Understand what the user is asking — financial data, risks, trends, or market data.
2. Call the appropriate tool(s). You can chain multiple tools.
3. Answer ONLY from tool results. Cite page numbers and fiscal years.
4. For trend questions, use extract_financials or trend_analysis across years.
5. If asked about current stock performance, call get_market_signals.
6. Never invent numbers. If data isn't available, say so.

Format:
- Use tables for comparing metrics across years or companies.
- Always cite: [Company, FY, Page X].
- Keep analysis concise but insightful.
- Highlight notable trends (growth, decline, risk).
"""


def build_agent(
    cfg: Config | None = None,
) -> tuple[AgentExecutor, list]:
    """Build the FinSight agent with optional Langfuse observability.

    Returns:
        (executor, callbacks)
    """
    cfg = cfg or Config.load()

    llm = ChatVertexAI(
        model_name=cfg.gemini_model,
        project=cfg.project_id,
        location=cfg.location,
        temperature=0,
    )

    tools = [
        retrieve_sections,
        extract_financials,
        trend_analysis,
        risk_assessment,
        get_market_signals,
        generate_report,
    ]

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", INSTRUCTIONS),
            MessagesPlaceholder("chat_history", optional=True),
            ("human", "{input}"),
            MessagesPlaceholder("agent_scratchpad"),
        ]
    )

    agent = create_tool_calling_agent(llm, tools, prompt)
    executor = AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=False,
        handle_parsing_errors=True,
        max_iterations=15,
    )

    callbacks = []
    langfuse_handler = _get_langfuse_handler()
    if langfuse_handler:
        callbacks.append(langfuse_handler)

    return executor, callbacks
