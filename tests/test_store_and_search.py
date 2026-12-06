"""Tests for Task 3: embedders, SQLite/Qdrant vector stores, and lifecycle hybrid search."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from alexandria.config import EmbeddingConfig, VectorStoreConfig
from alexandria.model import (
    Chunk,
    KnowledgeUnit,
    SourceRef,
    UnitKind,
    UnitStatus,
)
from alexandria.store.embed import ApiEmbedder, HashEmbedder
from alexandria.store.index import Index
from alexandria.store.search import SearchFilters, hybrid_search
from alexandria.store.vectors import QdrantVectorStore, SqliteVectorStore, VectorPoint


def test_hash_embedder_normalized_and_api_prefixes() -> None:
    emb = HashEmbedder(dimensions=128)
    v1, v2 = emb.embed(["billing deploy policy", "billing deploy policy"])
    assert np.allclose(v1, v2)
    assert abs(float(np.linalg.norm(v1)) - 1.0) < 1e-5

    seen_inputs: list[list[str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen_inputs.append(body["input"])
        data = [{"index": i, "embedding": [1.0, 0.0, 0.0, 0.0]} for i in range(len(body["input"]))]
        return httpx.Response(200, json={"data": data})

    api = ApiEmbedder(
        EmbeddingConfig(
            provider="api",
            base_url="http://embed.local/v1",
            model="qwen3-embed",
            query_prefix="Instruct: query\nQuery: ",
            document_prefix="Passage: ",
        ),
        transport=httpx.MockTransport(handler),
    )
    api.embed(["hello world"])
    api.embed_query("hello?")
    assert seen_inputs == [["Passage: hello world"], ["Instruct: query\nQuery: hello?"]]


def test_search_filters_acl_before_truncation(tmp_path: Path) -> None:
    idx = Index(tmp_path / "index.db")
    emb = HashEmbedder(dimensions=128)
    vecs = SqliteVectorStore(idx)

    # 10 restricted docs matching the exact query + 3 everyone-visible docs
    for i in range(10):
        txt = f"Project Falcon acquisition valuation details {i}"
        ch = Chunk(
            id=f"ch_priv_{i}",
            doc_id=f"doc_priv_{i}",
            ord=0,
            text=txt,
            acl=["leadership"],
            subject="finance",
            bucket="reference",
            doc_title=f"Secret {i}",
            doc_uri=f"finance/secret_{i}.md",
            source="vault",
            connector="vault",
        )
        idx.replace_doc_chunks(ch.doc_id, [ch], emb.embed([txt]))

    for i in range(3):
        txt = f"Project Falcon public roadmap milestone {i}"
        ch = Chunk(
            id=f"ch_pub_{i}",
            doc_id=f"doc_pub_{i}",
            ord=0,
            text=txt,
            acl=["everyone"],
            subject="product",
            bucket="reference",
            doc_title=f"Public {i}",
            doc_uri=f"product/pub_{i}.md",
            source="vault",
            connector="vault",
        )
        idx.replace_doc_chunks(ch.doc_id, [ch], emb.embed([txt]))

    hits = hybrid_search(idx, vecs, emb, "Project Falcon", ["everyone"], k=3)
    assert len(hits) == 3
    assert all(h.id.startswith("ch_pub_") for h in hits)


def test_lifecycle_ranking_history_and_trace_exclusion(tmp_path: Path) -> None:
    idx = Index(tmp_path / "index.db")
    emb = HashEmbedder(dimensions=128)
    vecs = SqliteVectorStore(idx)
    text = "Database backups run nightly to cold storage."

    for cid, bucket, status, sup, conn in [
        ("ch_ref", "reference", "active", None, "vault"),
        ("ch_rec", "records", "shipped", None, "vault"),
        ("ch_sup", "reference", "superseded", "new_backup.md", "vault"),
        ("ch_trace", "other", "active", None, "traces"),
    ]:
        ch = Chunk(
            id=cid,
            doc_id=f"doc_{cid}",
            ord=0,
            text=text,
            acl=["everyone"],
            subject="homelab",
            bucket=bucket,
            doc_title=cid,
            doc_uri=f"homelab/{cid}.md",
            source="vault",
            connector=conn,
            doc_status=status,
            superseded_by=sup,
        )
        idx.replace_doc_chunks(ch.doc_id, [ch], emb.embed([text]))

    hits = hybrid_search(idx, vecs, emb, "database backups cold storage", ["everyone"], k=5)
    ids = [h.id for h in hits]
    assert "ch_trace" not in ids
    assert "ch_sup" not in ids
    assert ids[0] == "ch_ref"
    assert ids.index("ch_ref") < ids.index("ch_rec")

    with_hist = hybrid_search(
        idx,
        vecs,
        emb,
        "database backups cold storage",
        ["everyone"],
        k=5,
        filters=SearchFilters(include_history=True),
    )
    sup_hit = next(h for h in with_hist if h.id == "ch_sup")
    assert sup_hit.superseded_by == "new_backup.md"


def test_dirty_unit_demoted_below_fresh_canonical_doc(tmp_path: Path) -> None:
    idx = Index(tmp_path / "index.db")
    emb = HashEmbedder(dimensions=128)
    vecs = SqliteVectorStore(idx)
    text = "Billing service deploys require two approvals on Fridays."

    ch = Chunk(
        id="ch_doc",
        doc_id="doc_1",
        ord=0,
        text=text,
        acl=["everyone"],
        subject="eng",
        bucket="reference",
        doc_title="Deploy Policy",
        doc_uri="eng/reference/deploy.md",
        source="vault",
        connector="vault",
    )
    idx.replace_doc_chunks("doc_1", [ch], emb.embed([text]))

    unit = KnowledgeUnit(
        id="ku_deploy",
        kind=UnitKind.PROCEDURE,
        title="Deploy Policy",
        body=text,
        subject="eng",
        sources=[SourceRef(doc_id="doc_1", doc_hash="hash_v1", uri="eng/reference/deploy.md")],
        status=UnitStatus.ACTIVE,
    )
    idx.upsert_unit(unit, emb.embed([unit.embed_text()])[0])

    # Clean distilled unit ranks first.
    clean_hits = hybrid_search(idx, vecs, emb, "billing deploy approvals Fridays", ["everyone"], k=2)
    assert clean_hits[0].id == "ku_deploy"

    # Once source doc changes, dirty unit is immediately demoted below fresh Layer 1 doc.
    dirty_ids = idx.mark_units_dirty_for_doc("doc_1", new_hash="hash_v2")
    assert dirty_ids == ["ku_deploy"]
    after_hits = hybrid_search(idx, vecs, emb, "billing deploy approvals Fridays", ["everyone"], k=2)
    assert after_hits[0].id == "ch_doc"
    assert after_hits[1].id == "ku_deploy"
    assert after_hits[1].dirty is True


class _FakeQdrantClient:
    def __init__(self) -> None:
        self.collections: dict[str, dict[str, dict[str, Any]]] = {}

    def collection_exists(self, name: str) -> bool:
        return name in self.collections

    def create_collection(self, collection_name: str, vectors_config: Any) -> None:
        self.collections[collection_name] = {}

    def upsert(self, collection_name: str, points: list[dict[str, Any]]) -> None:
        for p in points:
            self.collections[collection_name][p["id"]] = p

    def delete(self, collection_name: str, points_selector: list[str]) -> None:
        for pid in points_selector:
            self.collections.get(collection_name, {}).pop(pid, None)

    def query_points(
        self,
        collection_name: str,
        query: list[float],
        query_filter: dict[str, Any],
        limit: int,
        with_payload: bool = True,
    ) -> list[dict[str, Any]]:
        qv = np.asarray(query, dtype=np.float32)
        results: list[dict[str, Any]] = []
        for pt in self.collections.get(collection_name, {}).values():
            payload = pt["payload"]
            ok = True
            for cond in query_filter.get("must", []):
                val = payload.get(cond["key"])
                match = cond["match"]
                if "value" in match and val != match["value"]:
                    ok = False
                if "any" in match:
                    vals = val if isinstance(val, list) else [val]
                    if not (set(vals) & set(match["any"])):
                        ok = False
            for cond in query_filter.get("must_not", []):
                if payload.get(cond["key"]) == cond["match"]["value"]:
                    ok = False
            if not ok:
                continue
            score = float(np.asarray(pt["vector"], dtype=np.float32) @ qv)
            results.append({"id": pt["id"], "score": score, "payload": payload})
        results.sort(key=lambda r: -r["score"])
        return results[:limit]


def test_qdrant_vector_store_adapter_contract() -> None:
    fake = _FakeQdrantClient()
    store = QdrantVectorStore(VectorStoreConfig(backend="qdrant", collection="test"), client=fake)
    emb = HashEmbedder(dimensions=64)
    v_pub = emb.embed(["public backup guide"])[0]
    v_priv = emb.embed(["public backup guide secret"])[0]

    store.upsert(
        [
            VectorPoint(
                id="c1",
                layer="chunk",
                vector=v_pub,
                payload={"acl": ["everyone"], "connector": "vault"},
            ),
            VectorPoint(
                id="c2",
                layer="chunk",
                vector=v_priv,
                payload={"acl": ["leadership"], "connector": "vault"},
            ),
        ]
    )
    hits = store.search("chunk", emb.embed_query("public backup guide"), ["everyone"], limit=5)
    assert [h.id for h in hits] == ["c1"]
    store.delete("chunk", ["c1"])
    assert store.search("chunk", emb.embed_query("public backup guide"), ["everyone"], limit=5) == []
