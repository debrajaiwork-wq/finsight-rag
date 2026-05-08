"""Tests for src.embedder — embedding wrapper."""

from __future__ import annotations

from unittest.mock import MagicMock, patch


def test_embed_empty_list() -> None:
    from src.embedder import Embedder

    cfg = MagicMock()
    with patch("src.embedder.VertexAIEmbeddings"):
        embedder = Embedder(cfg)
    result = embedder.embed([])
    assert result == []


def test_embed_calls_model() -> None:
    from src.embedder import Embedder

    cfg = MagicMock()
    with patch("src.embedder.VertexAIEmbeddings") as mock_cls:
        mock_model = MagicMock()
        mock_model.embed_documents.return_value = [[0.1] * 768, [0.2] * 768]
        mock_cls.return_value = mock_model
        embedder = Embedder(cfg)

    result = embedder.embed(["text 1", "text 2"])
    assert len(result) == 2
    mock_model.embed_documents.assert_called_once_with(["text 1", "text 2"])


def test_embed_query_calls_model() -> None:
    from src.embedder import Embedder

    cfg = MagicMock()
    with patch("src.embedder.VertexAIEmbeddings") as mock_cls:
        mock_model = MagicMock()
        mock_model.embed_query.return_value = [0.5] * 768
        mock_cls.return_value = mock_model
        embedder = Embedder(cfg)

    result = embedder.embed_query("test query")
    assert len(result) == 768
    mock_model.embed_query.assert_called_once_with("test query")
