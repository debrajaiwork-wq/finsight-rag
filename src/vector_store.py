"""BigQuery-backed vector store for financial report sections.

Uses VECTOR_SEARCH for cosine similarity — serverless, pay-per-query.
"""

from __future__ import annotations

import contextlib
import json
import uuid
from typing import Any

from google.api_core import exceptions as gax_exceptions
from google.cloud import bigquery

from .config import Config

_SCHEMA = [
    bigquery.SchemaField("section_id", "STRING", mode="REQUIRED"),
    bigquery.SchemaField("doc_id", "STRING", mode="REQUIRED"),
    bigquery.SchemaField("company", "STRING", mode="REQUIRED"),
    bigquery.SchemaField("fiscal_year", "STRING", mode="REQUIRED"),
    bigquery.SchemaField("section_title", "STRING", mode="REQUIRED"),
    bigquery.SchemaField("page_start", "INT64", mode="REQUIRED"),
    bigquery.SchemaField("page_end", "INT64", mode="REQUIRED"),
    bigquery.SchemaField("content", "STRING", mode="REQUIRED"),
    bigquery.SchemaField("insight_json", "STRING", mode="NULLABLE"),
    bigquery.SchemaField("embedding", "FLOAT64", mode="REPEATED"),
]


def make_section_id(doc_id: str, page_start: int, page_end: int) -> str:
    short = uuid.uuid4().hex[:6]
    return f"{doc_id}__p{page_start:04d}_{page_end:04d}__{short}"


class VectorStore:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.client = bigquery.Client(project=cfg.project_id, location=cfg.location)
        self.dataset_ref = bigquery.DatasetReference(cfg.project_id, cfg.bq_dataset)
        self.table_ref = self.dataset_ref.table(cfg.bq_table)
        self.full_table_id = f"{cfg.project_id}.{cfg.bq_dataset}.{cfg.bq_table}"

    def ensure_table(self) -> None:
        try:
            self.client.get_dataset(self.dataset_ref)
        except gax_exceptions.NotFound:
            ds = bigquery.Dataset(self.dataset_ref)
            ds.location = self.cfg.location
            self.client.create_dataset(ds)
            print(f"  created dataset {self.cfg.bq_dataset}")
        try:
            self.client.get_table(self.table_ref)
            print(f"  table exists: {self.full_table_id}")
        except gax_exceptions.NotFound:
            table = bigquery.Table(self.table_ref, schema=_SCHEMA)
            self.client.create_table(table)
            print(f"  created table {self.full_table_id}")

    def upsert(
        self,
        sections: list[dict[str, Any]],
        embeddings: list[list[float]],
        insights: list[dict[str, Any]] | None = None,
    ) -> list[str]:
        """Store sections with embeddings in BigQuery."""
        if len(sections) != len(embeddings):
            raise ValueError("sections / embeddings length mismatch")
        insights = insights or [{}] * len(sections)

        rows: list[dict[str, Any]] = []
        ids: list[str] = []
        for sec, vec, insight in zip(sections, embeddings, insights, strict=True):
            sid = make_section_id(
                sec.get("doc_id", "unknown"),
                sec.get("page_start", 0),
                sec.get("page_end", 0),
            )
            ids.append(sid)
            rows.append({
                "section_id": sid,
                "doc_id": sec.get("doc_id", ""),
                "company": sec.get("company", ""),
                "fiscal_year": sec.get("fiscal_year", ""),
                "section_title": sec.get("section_title", ""),
                "page_start": sec.get("page_start", 0),
                "page_end": sec.get("page_end", 0),
                "content": sec.get("content", "")[:5000],
                "insight_json": json.dumps(insight, ensure_ascii=False),
                "embedding": [float(x) for x in vec],
            })

        job_config = bigquery.LoadJobConfig(
            schema=_SCHEMA,
            write_disposition=bigquery.WriteDisposition.WRITE_APPEND,
            source_format=bigquery.SourceFormat.NEWLINE_DELIMITED_JSON,
        )
        load_job = self.client.load_table_from_json(rows, self.table_ref, job_config=job_config)
        load_job.result()
        return ids

    def query(
        self,
        query_vector: list[float],
        top_k: int = 5,
        company: str | None = None,
        fiscal_year: str | None = None,
    ) -> list[dict[str, Any]]:
        """Search for similar sections using VECTOR_SEARCH."""
        filters = []
        if company:
            filters.append("company = @company")
        if fiscal_year:
            filters.append("fiscal_year = @fiscal_year")

        if filters:
            where = " AND ".join(filters)
            base_clause = f"(SELECT * FROM `{self.full_table_id}` WHERE {where})"
        else:
            base_clause = f"TABLE `{self.full_table_id}`"

        sql = f"""
        SELECT
          base.section_id,
          base.doc_id,
          base.company,
          base.fiscal_year,
          base.section_title,
          base.page_start,
          base.page_end,
          base.content,
          base.insight_json,
          distance
        FROM VECTOR_SEARCH(
          {base_clause},
          'embedding',
          (SELECT @q AS embedding),
          top_k => @top_k,
          distance_type => 'COSINE'
        )
        ORDER BY distance ASC
        """
        params: list = [
            bigquery.ArrayQueryParameter("q", "FLOAT64", [float(x) for x in query_vector]),
            bigquery.ScalarQueryParameter("top_k", "INT64", int(top_k)),
        ]
        if company:
            params.append(bigquery.ScalarQueryParameter("company", "STRING", company))
        if fiscal_year:
            params.append(bigquery.ScalarQueryParameter("fiscal_year", "STRING", fiscal_year))

        job = self.client.query(sql, job_config=bigquery.QueryJobConfig(query_parameters=params))
        results: list[dict[str, Any]] = []
        for row in job.result():
            insight = {}
            if row["insight_json"]:
                with contextlib.suppress(json.JSONDecodeError):
                    insight = json.loads(row["insight_json"])
            results.append({
                "section_id": row["section_id"],
                "doc_id": row["doc_id"],
                "company": row["company"],
                "fiscal_year": row["fiscal_year"],
                "section_title": row["section_title"],
                "page_start": row["page_start"],
                "page_end": row["page_end"],
                "content": row["content"],
                "insight": insight,
                "distance": float(row["distance"]),
            })
        return results
