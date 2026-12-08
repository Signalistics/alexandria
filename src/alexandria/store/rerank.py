"""Pluggable cross-encoder Reranker protocol: noop default, HTTP `/rerank` API, and local FastEmbed."""

from __future__ import annotations

import os
from collections.abc import Sequence
from typing import Any, Protocol

import httpx

from ..config import RerankerConfig
from ..errors import ConfigError, StoreError


class Reranker(Protocol):
    enabled: bool

    def rerank(self, query: str, documents: Sequence[str], *, top_n: int | None = None) -> list[tuple[int, float]]:
        """Return `(doc_index, relevance_score)` pairs sorted descending by relevance."""
        ...


class NoopReranker:
    """Zero-cost passthrough when reranking is disabled (`reranker.provider: none`)."""

    enabled: bool = False

    def rerank(self, query: str, documents: Sequence[str], *, top_n: int | None = None) -> list[tuple[int, float]]:
        limit = top_n if top_n is not None else len(documents)
        return [(i, 0.0) for i in range(min(limit, len(documents)))]


class ApiReranker:
    """HTTP `/rerank` client supporting Cohere/Jina/vLLM/LiteLLM (`cohere`) and TEI (`tei`) schemas."""

    enabled: bool = True

    def __init__(
        self,
        cfg: RerankerConfig,
        *,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.cfg = cfg
        headers = {"Content-Type": "application/json"}
        key = cfg.api_key()
        if key:
            headers["Authorization"] = f"Bearer {key}"
        self.client = httpx.Client(
            base_url=cfg.base_url.rstrip("/"),
            headers=headers,
            timeout=cfg.timeout_s,
            transport=transport,
        )

    def rerank(self, query: str, documents: Sequence[str], *, top_n: int | None = None) -> list[tuple[int, float]]:
        if not documents:
            return []
        limit = top_n if top_n is not None else self.cfg.top_n
        if self.cfg.flavor == "tei":
            payload: dict[str, Any] = {"query": query, "texts": list(documents)}
        else:
            payload = {
                "model": self.cfg.model,
                "query": query,
                "documents": list(documents),
                "top_n": min(limit, len(documents)),
            }
        try:
            resp = self.client.post("/rerank", json=payload)
            resp.raise_for_status()
            data: Any = resp.json()
            rows = data.get("results", data) if isinstance(data, dict) else data
            if not isinstance(rows, list):
                raise StoreError("reranker API returned unexpected payload")
            best_by_idx: dict[int, float] = {}
            for row in rows:
                if not isinstance(row, dict):
                    continue
                idx = int(row.get("index", -1))
                score = float(row.get("relevance_score", row.get("score", 0.0)))
                if 0 <= idx < len(documents) and (idx not in best_by_idx or score > best_by_idx[idx]):
                    best_by_idx[idx] = score
        except StoreError:
            raise
        except Exception as e:
            raise StoreError(f"reranker API request failed: {e}") from e

        parsed = sorted(best_by_idx.items(), key=lambda pair: (-pair[1], pair[0]))
        return parsed[:limit]

    def close(self) -> None:
        self.client.close()


class FastEmbedReranker:
    """Optional local ONNX cross-encoder via `fastembed.rerank.cross_encoder.TextCrossEncoder`."""

    enabled: bool = True

    def __init__(self, cfg: RerankerConfig) -> None:
        os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
        os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
        os.environ.setdefault("DO_NOT_TRACK", "1")
        try:
            from fastembed.rerank.cross_encoder import TextCrossEncoder  # type: ignore[import-not-found]
        except ImportError as e:
            raise ConfigError(
                "fastembed is not installed; install with `pip install 'alexandria-engine[embed]'`"
            ) from e
        self.cfg = cfg
        kwargs: dict[str, Any] = {"model_name": cfg.model}
        if cfg.threads and cfg.threads > 0:
            kwargs["threads"] = int(cfg.threads)
        try:
            self._model = TextCrossEncoder(**kwargs)
        except TypeError:
            self._model = TextCrossEncoder(model_name=cfg.model)

    def rerank(self, query: str, documents: Sequence[str], *, top_n: int | None = None) -> list[tuple[int, float]]:
        if not documents:
            return []
        limit = top_n if top_n is not None else self.cfg.top_n
        try:
            scores = [float(s) for s in self._model.rerank(query, list(documents))]
        except Exception as e:
            raise StoreError(f"fastembed reranker failed: {e}") from e
        ranked = sorted(enumerate(scores), key=lambda pair: (-pair[1], pair[0]))
        return ranked[:limit]


def build_reranker(cfg: RerankerConfig, *, transport: httpx.BaseTransport | None = None) -> Reranker:
    if cfg.provider == "none":
        return NoopReranker()
    if cfg.provider == "api":
        return ApiReranker(cfg, transport=transport)
    if cfg.provider == "fastembed":
        return FastEmbedReranker(cfg)
    raise ConfigError(f"unknown reranker provider: {cfg.provider!r}")
