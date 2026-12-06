"""Tests for Phase 2.5 polish upgrades and live test-drive fixes."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
from fastapi.testclient import TestClient

from alexandria.app import App
from alexandria.config import AuthConfig, Config, LLMConfig, RerankerConfig, SourceConfig
from alexandria.ingest.vault import scan_vault
from alexandria.ingest.wake import run_wake
from alexandria.llm.router import LLMRouter
from alexandria.model import (
    ADMIN,
    EVERYONE,
    Candidate,
    DistillMode,
    KnowledgeUnit,
    Op,
    Role,
    SourceRef,
    UnitKind,
    sha256,
)
from alexandria.security.auth import generate_key, hash_key
from alexandria.serve.answer import ask
from alexandria.serve.api import create_app
from alexandria.serve.context import build_query_context, estimate_tokens
from alexandria.sleep.consolidate import Consolidator
from alexandria.sleep.corroboration import check_independent_corroboration, shares_ancestry
from alexandria.sleep.prompts import ConsolidationOutBase
from alexandria.sleep.rehearse import reconcile_dirty_and_prune
from alexandria.sleep.review import needs_review, retire_unit
from alexandria.store.bisect import bisect_retrieval
from alexandria.store.rerank import ApiReranker
from alexandria.store.search import (
    SearchFilters,
    hybrid_search,
    hybrid_search_with_diagnostics,
    osa_distance_is_one,
)


class _StubLLM:
    def __init__(self, json_resp: Any = None) -> None:
        self.json_resp = json_resp
        self.calls = 0

    def model_id(self, role: str, purpose: str) -> str:
        return "stub"

    def json(self, role: str, system: str, user: str, schema: Any, **kw: Any) -> Any:
        self.calls += 1
        return schema.model_validate(self.json_resp)

    def text(self, role: str, system: str, user: str, **kw: Any) -> Any:
        self.calls += 1
        raise AssertionError("LLM text should not be called when retrieval abstains")


def _mk_app(tmp_path: Path, *, auth_mode: str = "none", llm: Any = None, reranker: Any = None) -> App:
    cfg = Config(
        name="PolishTest",
        data_dir=str(tmp_path / "data"),
        auth=AuthConfig(mode=auth_mode),  # type: ignore[arg-type]
    )
    cfg.config_dir = tmp_path
    return App(cfg, llm=llm, reranker=reranker)


def test_transitive_dependency_dirty_cascade_cycle_safe_and_reconcile(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    ref = vault / "ops" / "reference" / "ports.md"
    ref.parent.mkdir(parents=True)
    ref.write_text("# Ports\n\nService runs on port 8780.\n", encoding="utf-8")

    cfg = Config(
        name="Cascade",
        data_dir=str(tmp_path / "data"),
        sources=[SourceConfig(name="v", type="vault", path=str(vault))],
    )
    cfg.config_dir = tmp_path
    app = App(cfg)
    try:
        run_wake(app)
        doc = app.index.list_documents()[0]

        # Premise A cites doc; Procedure B depends on A; Decision C depends on B; A also cycles to C!
        unit_a = KnowledgeUnit(
            id="ku_premise_a",
            kind=UnitKind.FACT,
            title="Service port is 8780",
            body="Service runs on port 8780.",
            subject="ops",
            depends_on=["ku_decision_c"],  # intentional cycle to test cycle-safe BFS
            sources=[
                SourceRef(doc_id=doc.id, doc_hash=doc.content_hash, uri=doc.uri, quote="Service runs on port 8780.")
            ],
        )
        unit_b = KnowledgeUnit(
            id="ku_proc_b",
            kind=UnitKind.PROCEDURE,
            title="Firewall open procedure",
            body="Open TCP port 8780 in firewall.",
            subject="ops",
            depends_on=[unit_a.id],
            sources=[
                SourceRef(doc_id=doc.id, doc_hash=doc.content_hash, uri=doc.uri, quote="Service runs on port 8780.")
            ],
        )
        unit_c = KnowledgeUnit(
            id="ku_decision_c",
            kind=UnitKind.DECISION,
            title="Proxy upstream decision",
            body="Point reverse proxy at port 8780.",
            subject="ops",
            depends_on=[unit_b.id],
            sources=[
                SourceRef(doc_id=doc.id, doc_hash=doc.content_hash, uri=doc.uri, quote="Service runs on port 8780.")
            ],
        )
        brief = KnowledgeUnit(
            id="ku_brief_ops",
            kind=UnitKind.BRIEF,
            title="Ops brief",
            body="Summary of ops.",
            subject="ops",
            sources=[SourceRef(doc_id=f"unit:{unit_c.id}", uri="distilled/ops")],
        )
        for u in (unit_a, unit_b, unit_c, brief):
            app.save_unit(u)

        # Edit canonical Layer 1 doc -> A, B, C, and Brief ALL cascade dirty without infinite looping!
        ref.write_text("# Ports\n\nService runs on port 8780. Added healthcheck.\n", encoding="utf-8")
        run_wake(app)

        for uid in (unit_a.id, unit_b.id, unit_c.id, brief.id):
            fetched = app.index.get_unit(uid)
            assert fetched is not None and fetched.dirty is True, f"{uid} should be dirty"

        # Retiring premise A leaves B dirty even if B's doc quote still matches!
        retire_unit(app, unit_a.id, by="tester")
        b_after_retire = app.index.get_unit(unit_b.id)
        assert b_after_retire is not None and b_after_retire.dirty is True
        assert b_after_retire.dirty_reason and unit_a.id in b_after_retire.dirty_reason

        reconcile_dirty_and_prune(app, "run_reconcile")
        b_after_rec = app.index.get_unit(unit_b.id)
        assert b_after_rec is not None and b_after_rec.dirty is True
        assert "archived" in (b_after_rec.dirty_reason or "")
    finally:
        app.close()


def test_ancestry_disjoint_corroboration_and_sha256_echo_chamber_block(tmp_path: Path) -> None:
    llm = _StubLLM(
        json_resp=ConsolidationOutBase(
            op="MERGE",
            target_ids=["ku_existing"],
            rationale="corroborates existing claim",
            confidence=0.95,
        ).model_dump()
    )
    app = _mk_app(tmp_path, llm=llm)
    try:
        copied_sha = sha256("exact verbatim pasted text about battery life")
        u_existing = KnowledgeUnit(
            id="ku_existing",
            kind=UnitKind.FACT,
            title="Battery lasts 12 hours",
            body="The device battery lasts 12 hours under normal load.",
            subject="hw",
            confidence=0.7,
            sources=[
                SourceRef(
                    doc_id="doc_1",
                    content_sha256=copied_sha,
                    uri="https://blog-a.example/review",
                    author="alice",
                    quote="battery lasts 12 hours",
                )
            ],
        )
        u_indep_1 = KnowledgeUnit(
            id="ku_indep_1",
            kind=UnitKind.FACT,
            title="Lab test 1",
            body="Battery measured at 12 hours.",
            subject="hw",
            sources=[
                SourceRef(
                    doc_id="doc_2",
                    content_sha256=sha256("independent lab report one"),
                    uri="https://lab-one.example/test",
                    author="bob",
                )
            ],
        )
        u_indep_2 = KnowledgeUnit(
            id="ku_indep_2",
            kind=UnitKind.FACT,
            title="Lab test 2",
            body="Battery confirmed at 12 hours.",
            subject="hw",
            sources=[
                SourceRef(
                    doc_id="doc_3",
                    content_sha256=sha256("independent lab report two"),
                    uri="https://lab-two.example/test",
                    author="carol",
                )
            ],
        )
        for u in (u_existing, u_indep_1, u_indep_2):
            app.save_unit(u)

        # Different URL, different doc_id, different author — SAME verbatim content_sha256!
        copy_cand = Candidate(
            kind=UnitKind.FACT,
            title="Battery lasts 12 hours",
            body="The device battery lasts 12 hours under normal load.",
            subject="hw",
            confidence=0.95,
            distill_mode=DistillMode.AUTO,
            sources=[
                SourceRef(
                    doc_id="doc_mirror",
                    content_sha256=copied_sha,
                    uri="https://mirror-b.example/repost",
                    author="dave",
                )
            ],
        )
        shared, overflow = shares_ancestry(app, copy_cand, u_existing)
        assert not overflow
        assert f"sha256:{copied_sha}" in shared

        # Consolidator MERGE detects shared ancestry -> holds for human review & does not boost confidence!
        cons = Consolidator(app, "run_corrob")
        chg = cons.decide(copy_cand)
        assert chg.op == Op.MERGE
        assert chg.shared_ancestry is True
        assert "non-independent corroboration" in chg.rationale
        assert needs_review(app, chg, regression_open=False) is True
        assert chg.unit is not None and chg.unit.confidence == u_existing.confidence

        # Genuinely independent candidate corroborated by 2 disjoint units passes!
        fresh_cand = Candidate(
            kind=UnitKind.FACT,
            title="Battery lasts 12 hours",
            body="Battery lasts 12 hours.",
            subject="hw",
            sources=[
                SourceRef(
                    doc_id="doc_fresh",
                    content_sha256=sha256("brand new original measurement"),
                    uri="https://fresh.example/bench",
                    author="erin",
                )
            ],
        )
        res_ok = check_independent_corroboration(app, fresh_cand, [u_indep_1, u_indep_2], min_independent=2)
        assert res_ok.ok is True
        assert res_ok.independent_count == 2

        # Fail-closed on ancestry overflow.
        res_over = check_independent_corroboration(app, fresh_cand, [u_indep_1, u_indep_2], max_nodes=1)
        assert res_over.ok is False and res_over.overflow is True
    finally:
        app.close()


def test_guarded_fuzzy_lexical_fallback_and_reranker(tmp_path: Path) -> None:
    assert osa_distance_is_one("deploymnet", "deployment") is True
    assert osa_distance_is_one("deploymnt", "deployment") is True
    assert osa_distance_is_one("v1", "v2") is False
    assert osa_distance_is_one("port8080", "port8081") is False
    assert osa_distance_is_one("cat", "car") is False
    assert osa_distance_is_one("xeployment", "deployment") is False

    # Reranker that deliberately boosts the second candidate to #1.
    def _rerank_handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        docs = body["documents"]
        results = [{"index": i, "relevance_score": 0.99 if "Target Second" in d else 0.10} for i, d in enumerate(docs)]
        return httpx.Response(200, json={"results": results})

    reranker = ApiReranker(
        RerankerConfig(provider="api", base_url="http://rerank.test"),
        transport=httpx.MockTransport(_rerank_handler),
    )
    app = _mk_app(tmp_path, reranker=reranker)
    try:
        u1 = KnowledgeUnit(
            id="ku_first",
            kind=UnitKind.FACT,
            title="Cluster Alpha Rollback",
            body="Standard cluster rollback procedure for alpha servers.",
            subject="ops",
        )
        u2 = KnowledgeUnit(
            id="ku_second",
            kind=UnitKind.FACT,
            title="Target Second Cluster",
            body="Canary cluster rollback checklist for production.",
            subject="ops",
        )
        app.save_unit(u1)
        app.save_unit(u2)

        # Typo queries on BOTH unstemmed ("rollbcak") and Porter-stemmed ("deploymnet") words match cleanly!
        u3 = KnowledgeUnit(
            id="ku_deploy",
            kind=UnitKind.FACT,
            title="Production deployment policy",
            body="Follow the blue-green deployment policy for zero downtime.",
            subject="ops",
        )
        app.save_unit(u3)

        typo_hits = hybrid_search(
            app.index,
            app.vectors,
            app.embedder,
            "rollbcak",
            [EVERYONE],
            k=5,
            reranker=app.reranker,
        )
        assert len(typo_hits) == 2, "1-edit typo should match via guarded fuzzy fallback"
        assert typo_hits[0].id == "ku_second"

        stemmed_typo_hits = hybrid_search(
            app.index,
            app.vectors,
            app.embedder,
            "deploymnet",
            [EVERYONE],
            k=5,
        )
        assert any(h.id == "ku_deploy" for h in stemmed_typo_hits), (
            "unstemmed raw vocab must match Porter-stemmed words"
        )
    finally:
        app.close()


def test_abstention_reasons_whole_envelope_context_and_bisect(tmp_path: Path) -> None:
    stub = _StubLLM()
    app = _mk_app(tmp_path, auth_mode="api_keys", llm=stub)
    try:
        # Seed a restricted unit + a public unit.
        secret_u = KnowledgeUnit(
            id="ku_secret",
            kind=UnitKind.FACT,
            title="Vault nuclear launch codes",
            body="The restricted cobalt protocol rotates every Tuesday.",
            subject="sec",
            acl=["security-team"],
        )
        public_u = KnowledgeUnit(
            id="ku_public",
            kind=UnitKind.PROCEDURE,
            title="Database backup guide",
            body=(
                "Run pg_dump nightly at 02:00 UTC and verify checksums on the cold mirror. "
                "Keep 30 daily snapshots and test restore monthly."
            ),
            subject="ops",
            acl=[EVERYONE],
        )
        app.save_unit(secret_u)
        app.save_unit(public_u)

        # 1. Native abstention: reader never gets cross-ACL oracle; admin diagnostic distinguishes ACL vs missing.
        hits_reader, reason_reader = hybrid_search_with_diagnostics(
            app.index, app.vectors, app.embedder, "cobalt protocol", [EVERYONE]
        )
        assert hits_reader == [] and reason_reader == "no_candidates"

        hits_acl, reason_acl = hybrid_search_with_diagnostics(
            app.index, app.vectors, app.embedder, "cobalt protocol", [EVERYONE], expose_acl_abstention=True
        )
        assert hits_acl == [] and reason_acl == "all_blocked_by_acl"

        # Stopword-only overlap in a restricted subject must NOT trigger false all_blocked_by_acl.
        _, reason_stop = hybrid_search_with_diagnostics(
            app.index,
            app.vectors,
            app.embedder,
            "what is the capital of mars",
            [EVERYONE],
            filters=SearchFilters(subject="sec"),
            expose_acl_abstention=True,
        )
        assert reason_stop == "no_candidates"

        hits_none, reason_none = hybrid_search_with_diagnostics(
            app.index, app.vectors, app.embedder, "quantum xylophone nebula", [EVERYONE], expose_acl_abstention=True
        )
        assert hits_none == [] and reason_none == "no_candidates"

        # ask() abstains without calling LLM and never leaks cross-ACL existence to unprivileged readers!
        ans = ask(app, "cobalt protocol", [EVERYONE], log=False)
        assert ans.answered is False
        assert ans.abstention_reason == "no_candidates"
        assert stub.calls == 0

        # 2. Whole-envelope get_context never exceeds max_tokens (even on 300-char queries) and never cuts units.
        env = build_query_context(app, "database backup pg_dump", [EVERYONE], max_tokens=200)
        assert env.abstention_reason is None
        assert env.tokens_used <= 200
        assert estimate_tokens(env.text) <= 200
        assert env.handles and env.handles[0].id == "ku_public"
        assert "test restore monthly." in env.text  # complete body, never sliced mid-sentence

        tight = build_query_context(app, "database backup pg_dump", [EVERYONE], max_tokens=64)
        assert tight.handles == [] and tight.omitted >= 1
        assert tight.abstention_reason == "budget_exceeded"
        assert tight.tokens_used <= 64

        long_q = "quantum xylophone " * 25
        long_env = build_query_context(app, long_q, [EVERYONE], max_tokens=64)
        assert long_env.tokens_used <= 64 and estimate_tokens(long_env.text) <= 64

        # 3. Bisect: scoped non-admin gets opaque not_found (no title/ACL leak); admin gets acl_filtered.
        b_opaque = bisect_retrieval(app, "cobalt protocol", "ku_secret", [EVERYONE], allow_acl_diagnostics=False)
        assert b_opaque.stage == "not_found" and b_opaque.target_title is None and b_opaque.target_layer is None
        b_acl = bisect_retrieval(app, "cobalt protocol", "ku_secret", [EVERYONE], allow_acl_diagnostics=True)
        assert b_acl.stage == "acl_filtered"
        b_ok = bisect_retrieval(app, "database backup", "ku_public", [EVERYONE])
        assert b_ok.stage == "in_top_k" and b_ok.target_rank == 1
        b_missing = bisect_retrieval(app, "anything", "ku_nonexistent", [EVERYONE])
        assert b_missing.stage == "not_found"

        # 4. REST endpoints: /api/context open to reader, /api/bisect reviewer-only (scoped reviewer gets opaque).
        r_key = generate_key()
        scoped_rev_key = generate_key()
        admin_key = generate_key()
        app.index.add_api_key("k_r", "reader", hash_key(r_key), [EVERYONE], Role.READER)
        app.index.add_api_key("k_srev", "scoped-rev", hash_key(scoped_rev_key), [EVERYONE], Role.REVIEWER)
        app.index.add_api_key("k_adm", "admin", hash_key(admin_key), [ADMIN], Role.ADMIN)
        client = TestClient(create_app(app))

        ctx_resp = client.get(
            "/api/context",
            params={"q": "database backup", "max_tokens": 200},
            headers={"Authorization": f"Bearer {r_key}"},
        )
        assert ctx_resp.status_code == 200
        assert ctx_resp.json()["tokens_used"] <= 200

        assert (
            client.get(
                "/api/bisect",
                params={"q": "database backup", "target": "ku_public"},
                headers={"Authorization": f"Bearer {r_key}"},
            ).status_code
            == 403
        )
        # Scoped reviewer cannot learn title or ACL of restricted unit via /api/bisect!
        scoped_bis = client.get(
            "/api/bisect",
            params={"q": "cobalt protocol", "target": "ku_secret"},
            headers={"Authorization": f"Bearer {scoped_rev_key}"},
        )
        assert scoped_bis.status_code == 200
        assert scoped_bis.json()["stage"] == "not_found"
        assert scoped_bis.json()["target_title"] is None

        bis_resp = client.get(
            "/api/bisect",
            params={"q": "database backup", "target": "ku_public"},
            headers={"Authorization": f"Bearer {admin_key}"},
        )
        assert bis_resp.status_code == 200
        assert bis_resp.json()["stage"] == "in_top_k"
    finally:
        app.close()


def test_live_testdrive_polish_author_extra_body_and_triage_priority(tmp_path: Path) -> None:
    # 1. LLMConfig.extra_body forwarded to default OpenAI provider request.
    llm_cfg = LLMConfig(
        base_url="http://127.0.0.1:4000/v1",
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )
    router = LLMRouter(llm_cfg)
    _path, body = router.endpoint("default").build_request("m", [{"role": "user", "content": "hi"}], None, None)
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert body["max_tokens"] == 4096

    # 2. Obsidian list author normalized cleanly + reference/ bucket triaged ahead of inbox/.
    vault = tmp_path / "vault"
    (vault / "alpha" / "inbox").mkdir(parents=True)
    (vault / "alpha" / "reference").mkdir(parents=True)
    (vault / "alpha" / "inbox" / "clip.md").write_text(
        "---\nauthor:\n  - '[[@kevingu]]'\n---\n# Clip\n\nSome unsorted inbox clipping text that is long enough.\n",
        encoding="utf-8",
    )
    (vault / "alpha" / "reference" / "runbook.md").write_text(
        "---\nkind: reference\n---\n# Runbook\n\nCanonical reference procedure that should be distilled first.\n",
        encoding="utf-8",
    )
    src = SourceConfig(name="v", type="vault", path=str(vault))
    docs, _, _ = scan_vault(src, vault)
    by_uri = {d.uri: d for d in docs}
    assert by_uri["alpha/inbox/clip.md"].author == "@kevingu"

    cfg = Config(name="Prio", data_dir=str(tmp_path / "data"), sources=[src])
    cfg.config_dir = tmp_path
    app = App(cfg)
    try:
        run_wake(app)
        ordered = app.index.unconsolidated_chunks(limit=10)
        assert ordered[0].bucket == "reference"
    finally:
        app.close()


def test_phase25_seam_review_regressions(tmp_path: Path) -> None:
    from alexandria.ingest.drops import save_drop
    from alexandria.ingest.vault import _normalize_author

    # Finding #10: YAML null list items never become literal "None".
    assert _normalize_author([None, "  "]) is None
    assert _normalize_author([None, "[[@alice]]"]) == "@alice"

    # Finding #4: source_url in drop front_matter + Phase-2 content_sha256="" fallback + multi-author + min_independent.
    llm = _StubLLM(
        json_resp=ConsolidationOutBase(
            op="UPDATE",
            target_ids=["ku_old"],
            body="Updated body with 12 hours.",
            rationale="reworded",
            confidence=0.95,
        ).model_dump()
    )
    app = _mk_app(tmp_path, llm=llm)
    try:
        d1 = save_drop(
            app, text="Original text about 12 hours battery.", source_url="https://example.org/p/1", title="P1"
        )
        # Simulate a pre-Phase-2.5 unit with empty content_sha256 pointing at drop d1.
        u_old = KnowledgeUnit(
            id="ku_old",
            kind=UnitKind.FACT,
            title="Battery 12h",
            body="Battery lasts 12 hours.",
            subject="hw",
            confidence=0.65,
            sources=[SourceRef(doc_id=d1.doc_id, content_sha256="", uri=d1.uri, author="alice, bob")],
        )
        app.save_unit(u_old)

        # Op.UPDATE from same author / same URL / same text must trigger shared_ancestry!
        upd_cand = Candidate(
            kind=UnitKind.FACT,
            title="Battery 12h",
            body="Battery lasts 12 hours.",
            subject="hw",
            confidence=0.95,
            sources=[
                SourceRef(
                    doc_id="doc_other",
                    content_sha256=sha256("original text about 12 hours battery."),
                    uri="https://other.example/mirror",
                    author="bob",
                )
            ],
        )
        chg = Consolidator(app, "r_upd").decide(upd_cand)
        assert chg.op == Op.UPDATE
        assert chg.shared_ancestry is True
        assert chg.unit is not None and chg.unit.confidence == u_old.confidence

        # CorroborationResult.ok respects custom min_independent!
        res_min3 = check_independent_corroboration(app, upd_cand, [], min_independent=3)
        assert res_min3.min_independent == 3 and res_min3.ok is False

        # Finding #6: bisecting a Layer 1 doc does NOT falsely match a Layer 2 unit citing that doc.
        u_citing = KnowledgeUnit(
            id="ku_citing_drop",
            kind=UnitKind.FACT,
            title="Unique quasar keyword",
            body="Quasar keyword appears only in this distilled unit.",
            subject="hw",
            sources=[SourceRef(doc_id=d1.doc_id, uri=d1.uri)],
        )
        app.save_unit(u_citing)
        bis = bisect_retrieval(app, "quasar keyword", d1.doc_id, [EVERYONE])
        assert bis.stage != "in_top_k"

        # Finding #7: reindex() marks dependents dirty when a premise is deleted from git!
        u_prem = KnowledgeUnit(id="ku_prem_del", kind=UnitKind.FACT, title="Prem", body="Premise.", subject="hw")
        u_dep = KnowledgeUnit(
            id="ku_dep_del",
            kind=UnitKind.PROCEDURE,
            title="Dep",
            body="Depends on deleted premise.",
            subject="hw",
            depends_on=[u_prem.id],
        )
        prem_path = app.save_unit(u_prem)
        app.save_unit(u_dep)
        prem_path.unlink()
        app.reindex()
        re_dep = app.index.get_unit(u_dep.id)
        assert re_dep is not None and re_dep.dirty is True
    finally:
        app.close()
