"""Gemini-powered structured insight extraction from report sections.

Takes raw parsed sections and extracts structured financial insights
using Gemini's structured output capability.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from google import genai
from google.genai import types

from .config import Config

logger = logging.getLogger(__name__)

_INSIGHT_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "topic": {
            "type": "STRING",
            "description": "Main topic of this section (e.g., 'Revenue Analysis', 'Risk Factors')",
        },
        "key_points": {
            "type": "ARRAY",
            "items": {"type": "STRING"},
            "description": "3-5 key takeaways from this section",
        },
        "entities": {
            "type": "ARRAY",
            "items": {"type": "STRING"},
            "description": "Named entities: people, companies, products, regulations mentioned",
        },
        "financial_metrics": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "metric_name": {"type": "STRING"},
                    "value": {"type": "STRING"},
                    "period": {"type": "STRING"},
                    "currency": {"type": "STRING"},
                },
                "required": ["metric_name", "value"],
            },
            "description": "Financial figures found (revenue, profit, EBITDA, margins, etc.)",
        },
        "risks": {
            "type": "ARRAY",
            "items": {"type": "STRING"},
            "description": "Risk factors or concerns mentioned",
        },
        "sentiment": {
            "type": "STRING",
            "enum": ["positive", "negative", "neutral", "mixed"],
            "description": "Overall tone of the section",
        },
        "section_type": {
            "type": "STRING",
            "enum": [
                "financial_results",
                "management_discussion",
                "risk_factors",
                "business_overview",
                "governance",
                "outlook",
                "notes",
                "other",
            ],
        },
    },
    "required": ["topic", "key_points", "section_type", "sentiment"],
}

_PROMPT = """\
You are a financial analyst. Extract structured insights from this section
of a corporate annual report.

Company: {company}
Fiscal Year: {fiscal_year}
Section Title: {section_title}
Page: {page_start}-{page_end}

Content:
{content}

Extract the topic, key points, entities, financial metrics (with values and
periods), risk factors, sentiment, and section type. Be precise with numbers.
"""


class Extractor:
    """Extract structured insights from report sections using Gemini."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.client = genai.Client(
            vertexai=True,
            project=cfg.project_id,
            location=cfg.location,
        )

    def extract_insight(self, section: dict[str, Any]) -> dict[str, Any]:
        """Extract structured insight from a single section.

        Args:
            section: Dict with company, fiscal_year, section_title,
                     page_start, page_end, content.

        Returns:
            Structured insight dict matching _INSIGHT_SCHEMA.
        """
        prompt = _PROMPT.format(
            company=section.get("company", "Unknown"),
            fiscal_year=section.get("fiscal_year", "Unknown"),
            section_title=section.get("section_title", "Unknown"),
            page_start=section.get("page_start", "?"),
            page_end=section.get("page_end", "?"),
            content=section.get("content", "")[:4000],
        )

        try:
            response = self.client.models.generate_content(
                model=self.cfg.gemini_model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=_INSIGHT_SCHEMA,
                    temperature=0,
                ),
            )
            return json.loads(response.text)
        except Exception as e:
            logger.warning("Extraction failed for section '%s': %s",
                           section.get("section_title"), e)
            return {
                "topic": section.get("section_title", "Unknown"),
                "key_points": [],
                "section_type": "other",
                "sentiment": "neutral",
            }

    def extract_batch(self, sections: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Extract insights from multiple sections."""
        results = []
        for i, section in enumerate(sections):
            logger.info("Extracting insight %d/%d: %s",
                        i + 1, len(sections), section.get("section_title", "?"))
            insight = self.extract_insight(section)
            results.append(insight)
        return results
