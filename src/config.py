"""Central configuration loaded from environment / .env."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


def _required(name: str) -> str:
    val = os.environ.get(name)
    if not val:
        raise RuntimeError(f"Missing required env var: {name}")
    return val


@dataclass(frozen=True)
class Config:
    project_id: str
    location: str
    gemini_model: str
    embedding_model: str
    embedding_dim: int
    bq_dataset: str
    bq_table: str
    data_dir: Path
    output_dir: Path
    project_root: Path

    @classmethod
    def load(cls) -> Config:
        return cls(
            project_id=_required("GCP_PROJECT_ID"),
            location=os.environ.get("GCP_LOCATION", "us-central1"),
            gemini_model=os.environ.get("GEMINI_MODEL", "gemini-2.5-flash"),
            embedding_model=os.environ.get("EMBEDDING_MODEL", "text-embedding-005"),
            embedding_dim=int(os.environ.get("EMBEDDING_DIM", "768")),
            bq_dataset=os.environ.get("BQ_DATASET", "finsight"),
            bq_table=os.environ.get("BQ_TABLE", "report_sections"),
            data_dir=PROJECT_ROOT / os.environ.get("DATA_DIR", "data"),
            output_dir=PROJECT_ROOT / os.environ.get("OUTPUT_DIR", "output"),
            project_root=PROJECT_ROOT,
        )
