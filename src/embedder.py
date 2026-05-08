"""Embedding wrapper using Vertex AI text-embedding-005."""

from __future__ import annotations

from langchain_google_vertexai import VertexAIEmbeddings

from .config import Config


class Embedder:
    """Embed text for storage and query using Vertex AI."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.model = VertexAIEmbeddings(
            model_name=cfg.embedding_model,
            project=cfg.project_id,
            location=cfg.location,
        )

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of texts for document storage."""
        if not texts:
            return []
        return self.model.embed_documents(texts)

    def embed_query(self, query: str) -> list[float]:
        """Embed a single query for retrieval."""
        return self.model.embed_query(query)
