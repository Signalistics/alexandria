"""Regression tests pinning every finding from the Phase 1 whole-branch seam review."""

from __future__ import annotations

import datetime
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from alexandria.app import App
from alexandria.config import AuthConfig, Config, ProxyAuthConfig, SourceConfig, VectorStoreConfig
from alexandria.errors import AuthError, LLMError
from alexandria.ingest.library import scan_library
from alexandria.ingest.lint import lint_vault, place_in_vault
from alexandria.ingest.vault import _as_datetime
from alexandria.ingest.wake import run_wake
from alexandria.model import (
    ADMIN,
    Chunk,
    KnowledgeUnit,
    RawDocument,
    Role,
    SourceRef,
    TrustLevel,
    UnitKind,
    UnitStatus,
    new_id,
)
from alexandria.security.auth import AuthResolver, generate_key, hash_key
from alexandria.security.scrub import is_secret_file, scrub
from alexandria.serve.api import create_app
from alexandria.serve.mcp_server import build_context
from alexandria.store.embed import HashEmbedder
from alexandria.store.index import Index
from alexandria.store.search import SearchFilters, hybrid_search
from alexandria.store.vectors import QdrantVectorStore, SqliteVectorStore, VectorPoint


@dataclass
class _RealScoredPoint:
    """Non-subscriptable object matching qdrant_client.models.ScoredPoint."""

    id: str
    score: float
    payload: dict[str, Any]


class _ObjectQdrantClient:
    def __init__(self) -> None:
        self.collections: dict[str, tuple[int, dict[str, dict[str, Any]]]] = {}

    def collection_exists(self, name: str) -> bool:
        return name in self.collections

    def create_collection(self, collection_name: str, vectors_config: Any) -> None:
        size = vectors_config["size"] if isinstance(vectors_config, dict) else vectors_config.size
        self.collections[collection_name] = (int(size), {})

    def delete_collection(self, collection_name: str) -> None:
        self.collections.pop(collection_name, None)

    def upsert(self, collection_name: str, points: list[dict[str, Any]]) -> None:
        dim, store = self.collections[collection_name]
        for p in points:
            assert len(p["vector"]) == dim
            store[p["id"]] = p

    def set_payload(self, collection_name: str, payload: dict[str, Any], points: list[str]) -> None:
        _, store = self.collections[collection_name]
        for pid in points:
            if pid in store:
                store[pid]["payload"].update(payload)

    def delete(self, collection_name: str, points_selector: list[str]) -> None:
        _, store = self.collections[collection_name]
        for pid in points_selector:
            store.pop(pid, None)

    def query_points(
        self,
        collection_name: str,
        query: list[float],
        query_filter: dict[str, Any],
        limit: int,
        with_payload: bool = True,
    ) -> list[_RealScoredPoint]:
        qv = np.asarray(query, dtype=np.float32)
        _, store = self.collections[collection_name]
        out: list[_RealScoredPoint] = []
        for p in store.values():
            score = float(np.asarray(p["vector"], dtype=np.float32) @ qv)
            out.append(_RealScoredPoint(id=p["id"], score=score, payload=p["payload"]))
        out.sort(key=lambda r: -r.score)
        return out[:limit]


def test_qdrant_scored_point_objects_reset_and_dirty_sync() -> None:
    fake = _ObjectQdrantClient()
    store = QdrantVectorStore(VectorStoreConfig(backend="qdrant", collection="test"), client=fake)
    emb64 = HashEmbedder(dimensions=64)
    v = emb64.embed(["backup schedule"])[0]
    store.upsert([VectorPoint(id="ku_1", layer="unit", vector=v, payload={"acl": ["everyone"], "dirty": False})])

    hits = store.search("unit", emb64.embed_query("backup schedule"), ["everyone"], limit=5)
    assert [h.id for h in hits] == ["ku_1"]

    store.set_units_dirty(["ku_1"], dirty=True)
    _, points = fake.collections["test"]
    assert next(iter(points.values()))["payload"]["dirty"] is True

    # Reset allows switching embedder dimension cleanly without crashing.
    store.reset()
    emb128 = HashEmbedder(dimensions=128)
    v2 = emb128.embed(["backup schedule"])[0]
    store.upsert([VectorPoint(id="ku_1", layer="unit", vector=v2, payload={"acl": ["everyone"], "dirty": False})])
    assert fake.collections["test"][0] == 128


def test_http_mcp_stateless_auth_acl_and_no_double_mount(tmp_path: Path) -> None:
    pub_vault = tmp_path / "pub"
    priv_vault = tmp_path / "priv"
    (pub_vault / "public" / "reference").mkdir(parents=True)
    (priv_vault / "secret" / "reference").mkdir(parents=True)
    (pub_vault / "public" / "reference" / "guide.md").write_text("# Guide\n\nPublic info.\n", encoding="utf-8")
    (priv_vault / "secret" / "reference" / "plan.md").write_text(
        "# Secret\n\nLeadership info [[broken-secret-link]].\n",
        encoding="utf-8",
    )

    cfg = Config(
        name="TestMCP",
        data_dir=str(tmp_path / "data"),
        sources=[
            SourceConfig(name="pub", type="vault", path=str(pub_vault), acl=["everyone"], lint_profile="obsidian"),
            SourceConfig(name="priv", type="vault", path=str(priv_vault), acl=["leadership"], lint_profile="obsidian"),
        ],
        auth=AuthConfig(mode="api_keys"),
    )
    cfg.config_dir = tmp_path
    app = App(cfg)
    run_wake(app)

    reader_key = generate_key()
    admin_key = generate_key()
    app.index.add_api_key(new_id("key"), "reader", hash_key(reader_key), ["everyone"], Role.READER)
    app.index.add_api_key(new_id("key"), "admin", hash_key(admin_key), ["everyone"], Role.ADMIN)

    # Admin DB key must receive ADMIN wildcard group automatically.
    admin_caller = app.index.lookup_api_key(hash_key(admin_key))
    assert admin_caller is not None and ADMIN in admin_caller.groups

    # build_context must NOT leak private vault_health to reader.
    reader_caller = app.index.lookup_api_key(hash_key(reader_key))
    assert reader_caller is not None
    assert "Vault health" not in build_context(app, reader_caller)
    assert "Vault health" in build_context(app, admin_caller)

    mcp_headers = {
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
    }
    init_payload = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2025-03-26",
            "capabilities": {},
            "clientInfo": {"name": "pytest", "version": "1.0"},
        },
    }

    with TestClient(create_app(app)) as client:
        # Unauthenticated /mcp returns 401
        r_unauth = client.post("/mcp", json=init_payload, headers=mcp_headers)
        assert r_unauth.status_code == 401

        # Authenticated reader initialize works at /mcp (not /mcp/mcp)
        r_init = client.post(
            "/mcp",
            json=init_payload,
            headers={**mcp_headers, "Authorization": f"Bearer {reader_key}"},
        )
        assert r_init.status_code == 200, r_init.text
        init_json = r_init.json()
        assert "result" in init_json
        assert "Vault health" not in init_json["result"].get("instructions", "")

        # Reader calling vault_health sees 0 issues (private vault lint hidden)
        r_vh_reader = client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "vault_health", "arguments": {}},
            },
            headers={**mcp_headers, "Authorization": f"Bearer {reader_key}"},
        )
        assert r_vh_reader.status_code == 200
        assert '"total": 0' in r_vh_reader.text or '"total":0' in r_vh_reader.text

        # Admin calling vault_health sees the private vault's broken link
        r_vh_admin = client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "vault_health", "arguments": {}},
            },
            headers={**mcp_headers, "Authorization": f"Bearer {admin_key}"},
        )
        assert r_vh_admin.status_code == 200
        assert "broken-secret-link" in r_vh_admin.text

        # /api/status is gated to reviewer/admin (403 for reader, 200 for admin)
        assert client.get("/api/status", headers={"Authorization": f"Bearer {reader_key}"}).status_code == 403
        assert client.get("/api/status", headers={"Authorization": f"Bearer {admin_key}"}).status_code == 200
    app.close()


def test_fts5_and_vector_preranking_filters_never_crowd_out_visible_hits(tmp_path: Path) -> None:
    idx = Index(tmp_path / "index.db")
    emb = HashEmbedder(dimensions=128)
    vecs = SqliteVectorStore(idx)

    # 130 restricted chunks matching "aurora" (more than pool=60 or pool*2=120) + 2 public chunks
    for i in range(130):
        txt = f"Aurora confidential specification item {i}"
        ch = Chunk(
            id=f"ch_priv_{i}",
            doc_id=f"doc_priv_{i}",
            ord=0,
            text=txt,
            acl=["leadership"],
            subject="ops",
            bucket="reference",
            doc_title=f"Secret {i}",
            doc_uri=f"ops/s_{i}.md",
            source="vault",
            connector="vault",
        )
        idx.replace_doc_chunks(ch.doc_id, [ch], emb.embed([txt]))

    for i in range(2):
        txt = f"Aurora public deployment checklist {i}"
        ch = Chunk(
            id=f"ch_pub_{i}",
            doc_id=f"doc_pub_{i}",
            ord=0,
            text=txt,
            acl=["everyone"],
            subject="eng",
            bucket="reference",
            doc_title=f"Pub {i}",
            doc_uri=f"eng/p_{i}.md",
            source="vault",
            connector="vault",
        )
        idx.replace_doc_chunks(ch.doc_id, [ch], emb.embed([txt]))

    hits = hybrid_search(idx, vecs, emb, "aurora", ["everyone"], k=5)
    assert {h.id for h in hits} == {"ch_pub_0", "ch_pub_1"}

    # Subject filter must exclude high-scoring other-subject docs BEFORE computing 0.6*best floor.
    eng_hits = hybrid_search(
        idx, vecs, emb, "aurora confidential", ["*"], k=5, filters=SearchFilters(subject="eng")
    )
    assert len(eng_hits) == 2
    assert all(h.subject == "eng" for h in eng_hits)
    idx.close()


def test_secret_files_lint_front_matter_title_and_json_scrub(tmp_path: Path) -> None:
    assert is_secret_file("aws_credentials.md") is True
    cleaned_json, n = scrub('{"api_key": "X9kLm2Pq8Rt5Vz1Wb7Yc4Nf0"}')
    assert n == 1
    assert "[REDACTED:secret]" in cleaned_json

    vault = tmp_path / "vault"
    (vault / "ops" / "reference").mkdir(parents=True)
    (vault / "ops" / "reference" / "aws_credentials.md").write_text("See [[missing-secret]].\n", encoding="utf-8")
    (vault / "ops" / "reference" / "normal.md").write_text(
        "---\ntitle: Token ghp_ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789\n"
        "source_url: https://admin:s3cr3tp@db.internal/app\n---\n\nSafe body.\n",
        encoding="utf-8",
    )
    assert lint_vault(vault, profile="obsidian") == []

    cfg = Config(
        data_dir=str(tmp_path / "data"),
        sources=[SourceConfig(name="vault", type="vault", path=str(vault))],
    )
    cfg.config_dir = tmp_path
    app = App(cfg)
    rep = run_wake(app)
    assert rep.secrets_redacted >= 2
    doc = app.index.list_documents()[0]
    assert "ghp_" not in doc.title
    assert "s3cr3tp" not in str(doc.front_matter)
    app.close()


def test_auth_fail_closed_and_proxy_wildcard_stripped() -> None:
    none_auth = AuthResolver(AuthConfig(mode="none"))
    with pytest.raises(AuthError):
        none_auth.resolve_headers({}, client_ip=None)

    proxy_auth = AuthResolver(
        AuthConfig(mode="proxy", proxy=ProxyAuthConfig(trusted_proxies=["127.0.0.1"]))
    )
    caller = proxy_auth.resolve_headers(
        {"Remote-User": "mallory", "Remote-Groups": "*, eng"},
        client_ip="127.0.0.1",
    )
    assert ADMIN not in caller.groups
    assert caller.is_admin is False


def test_timezone_parsing_single_subject_vault_and_library_dates(tmp_path: Path) -> None:
    dt = _as_datetime("2026-12-06T10:00:00-06:00")
    assert dt == datetime.datetime(2026, 12, 6, 16, 0, 0, tzinfo=datetime.UTC)
    assert place_in_vault("reference/arch.md") == ("reference", ["arch.md"])

    lib = tmp_path / "lib"
    lib.mkdir()
    (lib / "note.md").write_text("---\ndate: 2023-05-04\n---\n\n# Old Note\n\nBody.\n", encoding="utf-8")
    docs = scan_library(SourceConfig(name="lib", type="library", path=str(lib)), lib)
    assert len(docs) == 1
    assert docs[0].effective_date == datetime.datetime(2023, 5, 4, tzinfo=datetime.UTC)


def test_draft_units_traces_hidden_and_domain_error_returns_400(tmp_path: Path) -> None:
    class _FailingLLM:
        def json(self, *args: Any, **kwargs: Any) -> Any:
            raise LLMError("boom")

        def text(self, *args: Any, **kwargs: Any) -> Any:
            raise LLMError("model server unavailable")

        def model_id(self, role: str, purpose: str) -> str:
            return "fail"

    vault = tmp_path / "vault"
    (vault / "ops" / "reference").mkdir(parents=True)
    (vault / "ops" / "reference" / "doc.md").write_text("# Doc\n\nHello world.\n", encoding="utf-8")

    cfg = Config(
        data_dir=str(tmp_path / "data"),
        sources=[SourceConfig(name="vault", type="vault", path=str(vault))],
        auth=AuthConfig(mode="api_keys"),
    )
    cfg.config_dir = tmp_path
    app = App(cfg, llm=_FailingLLM())
    run_wake(app)

    doc = app.index.list_documents()[0]
    # Insert a DRAFT unit and a raw trace document
    draft = KnowledgeUnit(
        id="ku_draft",
        kind=UnitKind.FACT,
        title="Unreviewed Draft",
        body="Draft claim.",
        subject="ops",
        status=UnitStatus.DRAFT,
        sources=[SourceRef(doc_id=doc.id, doc_hash=doc.content_hash, uri=doc.uri)],
    )
    app.index.upsert_unit(draft, app.embedder.embed([draft.embed_text()])[0])
    trace_doc = RawDocument(
        source="traces",
        connector="traces",
        uri="trace:agent/1",
        title="Session 1",
        text="Secret transcript",
        trust=TrustLevel.TRACE,
    )
    app.index.upsert_document(trace_doc)

    reader_key = generate_key()
    reviewer_key = generate_key()
    app.index.add_api_key(new_id("key"), "r", hash_key(reader_key), ["everyone"], Role.READER)
    app.index.add_api_key(new_id("key"), "rev", hash_key(reviewer_key), ["everyone"], Role.REVIEWER)

    client = TestClient(create_app(app))
    r_hdr = {"Authorization": f"Bearer {reader_key}"}
    rev_hdr = {"Authorization": f"Bearer {reviewer_key}"}

    # Reader cannot see DRAFT unit or trace doc; reviewer can see DRAFT unit, never trace doc.
    assert client.get("/api/units/ku_draft", headers=r_hdr).status_code == 404
    assert client.get("/api/units/ku_draft", headers=rev_hdr).status_code == 200
    assert client.get(f"/api/documents/{doc.id}", headers=r_hdr).json()["distilled_units"] == []
    assert client.get(f"/api/documents/{trace_doc.id}", headers=rev_hdr).status_code == 404
    assert all(d["id"] != trace_doc.id for d in client.get("/api/documents", headers=rev_hdr).json())

    # LLMError inside /api/ask returns HTTP 400 (not 500).
    ask_err = client.post("/api/ask", json={"question": "Hello world"}, headers=r_hdr)
    assert ask_err.status_code == 400
    assert "unavailable" in ask_err.json()["detail"]
    app.close()
