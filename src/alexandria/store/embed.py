"""Pluggable embeddings: deterministic hash fallback, OpenAI-compatible API (TEI/Ollama/vLLM), and FastEmbed."""

from __future__ import annotations

import hashlib
import os
import re
from collections.abc import Sequence
from typing import Any, Protocol

import httpx
import numpy as np
import numpy.typing as npt

from ..config import EmbeddingConfig
from ..errors import ConfigError, StoreError

Vector = npt.NDArray[np.float32]
_TOKEN = re.compile(r"[a-z0-9]{2,}", re.UNICODE)


class Embedder(Protocol):
    dimensions: int

    def embed(self, texts: Sequence[str]) -> list[Vector]: ...

    def embed_query(self, query: str) -> Vector: ...


def _l2_normalize(vec: Vector) -> Vector:
    norm = float(np.linalg.norm(vec))
    if norm > 0.0:
        return (vec / norm).astype(np.float32)
    return vec.astype(np.float32)


class HashEmbedder:
    """Deterministic local feature-hashing embedder (zero external dependencies)."""

    is_semantic: bool = False

    def __init__(self, dimensions: int = 384) -> None:
        self.dimensions = dimensions

    def _encode_one(self, text: str) -> Vector:
        vec = np.zeros(self.dimensions, dtype=np.float32)
        tokens = _TOKEN.findall(text.lower())
        if not tokens:
            return vec
        # Unigrams + bigrams for strong lexical similarity in deterministic/offline mode.
        grams = list(tokens) + [f"{tokens[i]}_{tokens[i + 1]}" for i in range(len(tokens) - 1)]
        for g in grams:
            digest = hashlib.blake2b(g.encode("utf-8"), digest_size=8).digest()
            val = int.from_bytes(digest, "little")
            idx = val % self.dimensions
            sign = 1.0 if ((val >> 32) & 1) else -1.0
            vec[idx] += sign
        return _l2_normalize(vec)

    def embed(self, texts: Sequence[str]) -> list[Vector]:
        return [self._encode_one(t) for t in texts]

    def embed_query(self, query: str) -> Vector:
        return self._encode_one(query)


class ApiEmbedder:
    """OpenAI-compatible `/embeddings` client (TEI, Ollama, vLLM, LiteLLM, hosted APIs)."""

    is_semantic: bool = True

    def __init__(
        self,
        cfg: EmbeddingConfig,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.cfg = cfg
        self.dimensions = cfg.dimensions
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

    def _post(self, inputs: list[str]) -> list[Vector]:
        if not inputs:
            return []
        try:
            resp = self.client.post("/embeddings", json={"model": self.cfg.model, "input": inputs})
            resp.raise_for_status()
            data: Any = resp.json()
        except Exception as e:
            raise StoreError(f"embedding API request failed: {e}") from e
        rows = sorted(data.get("data", []), key=lambda item: item.get("index", 0))
        vecs = [_l2_normalize(np.asarray(r["embedding"], dtype=np.float32)) for r in rows]
        if vecs:
            self.dimensions = int(vecs[0].shape[0])
        return vecs

    def embed(self, texts: Sequence[str], *, batch_size: int = 128) -> list[Vector]:
        prefix = self.cfg.document_prefix
        prefixed = [f"{prefix}{t}" for t in texts]
        if len(prefixed) <= batch_size:
            return self._post(prefixed)
        out: list[Vector] = []
        for i in range(0, len(prefixed), batch_size):
            out.extend(self._post(prefixed[i : i + batch_size]))
        return out

    def embed_query(self, query: str) -> Vector:
        prefix = self.cfg.query_prefix
        res = self._post([f"{prefix}{query}"])
        if not res:
            return np.zeros(self.dimensions, dtype=np.float32)
        return res[0]

    def close(self) -> None:
        self.client.close()


class FastEmbedder:
    """Local ONNX sentence embeddings via optional `fastembed`."""

    is_semantic: bool = True

    def __init__(self, cfg: EmbeddingConfig) -> None:
        os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
        os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
        os.environ.setdefault("DO_NOT_TRACK", "1")
        try:
            from fastembed import TextEmbedding  # type: ignore[import-not-found]
        except ImportError as e:
            raise ConfigError(
                "fastembed is not installed; install with `pip install 'alexandria-engine[embed]'`"
            ) from e
        self.cfg = cfg
        kwargs: dict[str, Any] = {"model_name": cfg.model}
        if cfg.threads and cfg.threads > 0:
            kwargs["threads"] = int(cfg.threads)
        try:
            self._model = TextEmbedding(**kwargs)
        except TypeError:
            self._model = TextEmbedding(model_name=cfg.model)
        self.dimensions = cfg.dimensions

    def embed(self, texts: Sequence[str]) -> list[Vector]:
        if not texts:
            return []
        prefix = self.cfg.document_prefix
        out = [
            _l2_normalize(np.asarray(v, dtype=np.float32)) for v in self._model.embed([f"{prefix}{t}" for t in texts])
        ]
        if out:
            self.dimensions = int(out[0].shape[0])
        return out

    def embed_query(self, query: str) -> Vector:
        prefix = self.cfg.query_prefix
        res = list(self._model.embed([f"{prefix}{query}"]))
        vec = _l2_normalize(np.asarray(res[0], dtype=np.float32))
        self.dimensions = int(vec.shape[0])
        return vec


def build_embedder(
    cfg: EmbeddingConfig,
    *,
    transport: httpx.BaseTransport | None = None,
) -> Embedder:
    if cfg.provider == "hash":
        return HashEmbedder(dimensions=cfg.dimensions)
    if cfg.provider == "api":
        return ApiEmbedder(cfg, transport=transport)
    if cfg.provider == "fastembed":
        return FastEmbedder(cfg)
    raise ConfigError(f"unsupported embedding provider: {cfg.provider!r}")
