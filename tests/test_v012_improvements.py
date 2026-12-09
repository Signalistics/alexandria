"""Regression tests for v0.1.2 improvements: catchup briefs, hierarchical briefs, trace sniffing,
Model Deck 404 outage detection, same-doc UPDATE auto-apply, filtered bulk review & stale sweep,
depends_on extraction, subject-scoped consolidation, paginated /api/units, bucket_overrides, and prune.
"""

from __future__ import annotations

import datetime
import json
import time
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from alexandria.app import App
from alexandria.config import Config, ReviewConfig, SleepConfig, SourceConfig, TracesConfig
from alexandria.errors import LLMError
from alexandria.ingest.traces import parse_transcript, scan_traces
from alexandria.ingest.vault import scan_vault
from alexandria.ingest.wake import run_wake
from alexandria.llm.router import TextResult, is_outage
from alexandria.model import (
    ADMIN,
    EVERYONE,
    Candidate,
    Change,
    ChangeStatus,
    DistillMode,
    KnowledgeUnit,
    Op,
    SourceRef,
    TrustLevel,
    UnitKind,
    UnitStatus,
)
from alexandria.serve.api import create_app
from alexandria.sleep.anticipate import _BRIEF_MAX_CHARS, _BRIEF_MAX_SOURCES, refresh_briefs
from alexandria.sleep.consolidate import Consolidator
from alexandria.sleep.prompts import BriefOut, CandidateOut, EvidenceOut, ExtractionOut, JudgeOut, ProbeOut
from alexandria.sleep.review import approve_ready_changes, needs_review, reject_pending_changes, sweep_stale_changes


class _StubLLM:
    def __init__(self, handlers: dict[str, Any]) -> None:
        self.handlers = handlers
        self.calls: list[tuple[str, str]] = []

    def model_id(self, role: str, purpose: str) -> str:
        return f"stub:{role}"

    def text(self, role: str, system: str, user: str, *, purpose: str, **kwargs: Any) -> TextResult:
        self.calls.append((purpose, user))
        fn = self.handlers.get(purpose)
        return TextResult(text=fn(user) if callable(fn) else "ok")

    def json(self, role: str, system: str, user: str, schema: Any, *, purpose: str, **kwargs: Any) -> Any:
        self.calls.append((purpose, user))
        fn = self.handlers[purpose]
        val = fn(user, schema)
        return val if isinstance(val, schema) else schema.model_validate(val)


def test_parse_transcript_sniffs_claude_code_and_omp_metadata_headers(tmp_path: Path) -> None:
    claude_jsonl = "\n".join(
        [
            json.dumps({"type": "last-prompt", "leafUuid": "abc", "sessionId": "s1"}),
            json.dumps({"type": "session-owner", "sessionId": "s1"}),
            json.dumps(
                {
                    "type": "user",
                    "timestamp": "2026-12-06T10:00:00Z",
                    "message": {"role": "user", "content": "Always run ruff before committing."},
                }
            ),
            json.dumps(
                {
                    "type": "assistant",
                    "timestamp": "2026-12-06T10:00:05Z",
                    "message": {"role": "assistant", "content": [{"type": "text", "text": "Got it, will do."}]},
                }
            ),
        ]
    )
    c_turns, c_ts = parse_transcript(claude_jsonl, "auto")
    assert any(t.startswith("USER: Always run ruff") for t in c_turns)
    assert any(t.startswith("AGENT: Got it") for t in c_turns)
    assert c_ts is not None

    omp_jsonl = "\n".join(
        [
            json.dumps({"type": "title", "title": "Fix deploy"}),
            json.dumps({"type": "session", "id": "sess-1", "timestamp": "2026-12-06T11:00:00Z"}),
            json.dumps({"type": "model_change", "model": "qwen4"}),
            json.dumps(
                {
                    "type": "message",
                    "timestamp": "2026-12-06T11:00:10Z",
                    "message": {
                        "role": "user",
                        "content": [{"type": "text", "text": "Never rsync without excluding .env."}],
                    },
                }
            ),
            json.dumps(
                {
                    "type": "message",
                    "message": {
                        "role": "assistant",
                        "content": [{"type": "toolCall", "id": "tc1", "name": "bash", "arguments": {"cmd": "ls"}}],
                    },
                }
            ),
            json.dumps(
                {
                    "type": "message",
                    "message": {
                        "role": "toolResult",
                        "isError": True,
                        "content": "permission denied",
                    },
                }
            ),
        ]
    )
    o_turns, o_ts = parse_transcript(omp_jsonl, "auto")
    assert any("Never rsync without excluding .env." in t for t in o_turns)
    assert any("AGENT used bash" in t for t in o_turns)
    assert any("TOOL ERROR" in t for t in o_turns)
    assert o_ts is not None

    # End-to-end scan_traces with subject_map
    trace_root = tmp_path / "traces"
    (trace_root / "-projects-folio").mkdir(parents=True)
    (trace_root / "-projects-folio" / "sess1.jsonl").write_text(claude_jsonl, encoding="utf-8")
    (trace_root / "-projects-folio" / "sess2.jsonl").write_text(omp_jsonl, encoding="utf-8")
    src = SourceConfig(name="traces", type="traces", path=str(trace_root))
    docs, _ = scan_traces(src, trace_root, TracesConfig(idle_minutes=0, subject_map={"*folio*": "folio"}))
    assert len(docs) == 2
    assert {d.subject for d in docs} == {"folio"}


def test_is_outage_treats_model_deck_404_not_loaded_as_outage() -> None:
    err_unloaded = LLMError(
        "LLM provider 'default' returned HTTP 404: "
        '{"error":{"message":"\'model not currently loaded: qwen4-35b\'","type":"model_not_found"}}'
    )
    err_other_404 = LLMError("LLM provider 'default' returned HTTP 404: endpoint /v1/unknown not found")
    assert is_outage(err_unloaded) is True
    assert is_outage(err_other_404) is False


def test_catchup_final_pass_builds_briefs_and_probes_across_waves(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    for subj in ("alpha", "beta"):
        (vault / subj / "reference").mkdir(parents=True)
        for i in range(2):
            (vault / subj / "reference" / f"doc_{i}.md").write_text(
                f"# {subj} doc {i}\n\nThe {subj} service uses port 80{i}0 and retries 3 times.\n",
                encoding="utf-8",
            )

    def handle_extract(user: str, schema: Any) -> ExtractionOut:
        cands = []
        for subj in ("alpha", "beta"):
            for i in range(2):
                phrase = f"The {subj} service uses port 80{i}0 and retries 3 times."
                if phrase in user:
                    cands.append(
                        CandidateOut(
                            kind="fact",
                            title=f"{subj} port {i}",
                            body=phrase,
                            subject=subj,
                            topics=["networking"],
                            evidence=[EvidenceOut(chunk="C1", quote=phrase)],
                            confidence=0.95,
                        )
                    )
        return ExtractionOut(candidates=cands)

    llm = _StubLLM(
        {
            "extract": handle_extract,
            "consolidate": lambda u, s: {"op": "ADD", "target_ids": [], "rationale": "new", "confidence": 0.95},
            "brief": lambda u, s: BriefOut(title="Brief", summary="Concise brief summary.", faq=[]),
            "probe": lambda u, s: ProbeOut(question="What port?", answer="8000"),
            "judge": lambda u, s: JudgeOut(correct=True, reason="ok"),
            "answer": lambda u: "Port 8000 [1].",
        }
    )

    cfg = Config(
        name="TestKB",
        data_dir=str(tmp_path / "data"),
        sources=[SourceConfig(name="vault", type="vault", path=str(vault))],
        sleep=SleepConfig(batch_chunks=1, catchup_wave_size=2, brief_min_units=2, probe_sample=2),
    )
    cfg.config_dir = tmp_path
    app = App(cfg, llm=llm)
    try:
        run_wake(app)
        app.jobs.start_or_resume("catchup", wave_size=2, briefs_at_end=True, rehearsal_at_end=True)
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline:
            snap = app.jobs.snapshot()
            if snap["state"] == "idle":
                break
            time.sleep(0.05)
        snap = app.jobs.snapshot()
        assert snap["last_status"] == "ok", snap
        briefs = app.index.list_units(kinds=[UnitKind.BRIEF.value], statuses=[UnitStatus.ACTIVE.value])
        brief_subjects = {b.subject for b in briefs}
        assert {"alpha", "beta"}.issubset(brief_subjects)
        assert len(app.index.active_probes()) >= 4
    finally:
        app.close()


def test_hierarchical_briefs_bound_prompt_size_and_skip_unchanged(tmp_path: Path) -> None:
    cfg = Config(name="TestKB", data_dir=str(tmp_path / "data"), sleep=SleepConfig(brief_min_units=2))
    cfg.config_dir = tmp_path
    brief_prompts: list[str] = []

    def handle_brief(user: str, schema: Any) -> BriefOut:
        brief_prompts.append(user)
        return BriefOut(title="Summary", summary="Rolled up summary.", faq=[])

    llm = _StubLLM({"brief": handle_brief})
    app = App(cfg, llm=llm)
    try:
        # Insert 70 units (~700 chars each = ~50k chars > _BRIEF_MAX_CHARS) across two topics.
        for i in range(70):
            u = KnowledgeUnit(
                kind=UnitKind.FACT,
                title=f"Large unit {i}",
                body=(f"Detailed fact #{i} about subsystem mechanics. " * 15).strip(),
                subject="mega",
                topics=[f"topic-{i % 2}"],
                acl=[EVERYONE],
                confidence=0.9,
            )
            app.save_unit(u)

        written, archived = refresh_briefs(app, {"mega"}, max_briefs=20)
        assert archived == 0
        assert len(written) == 3  # topic-0, topic-1, and subject overview
        assert all(len(p) <= _BRIEF_MAX_CHARS + 500 for p in brief_prompts)
        overview = next(b for b in written if not b.topics)
        assert len(overview.sources) <= _BRIEF_MAX_SOURCES

        # Running refresh_briefs again with no unit changes skips regenerating clean briefs.
        before_calls = len(brief_prompts)
        written2, _ = refresh_briefs(app, {"mega"}, max_briefs=20)
        assert written2 == []
        assert len(brief_prompts) == before_calls
    finally:
        app.close()


def test_same_doc_update_auto_apply_depends_on_and_bulk_review_endpoints(tmp_path: Path) -> None:
    cfg = Config(
        name="TestKB",
        data_dir=str(tmp_path / "data"),
        review=ReviewConfig(auto_apply_ops=[Op.ADD, Op.MERGE], auto_apply_same_doc_updates=True, min_confidence=0.75),
    )
    cfg.config_dir = tmp_path

    # Premise unit in subject `ops`, unrelated unit in `other`.
    premise = KnowledgeUnit(
        id="ku_premise001",
        kind=UnitKind.DECISION,
        title="Postgres primary port is 5432",
        body="All production services connect to Postgres on port 5432.",
        subject="ops",
        sources=[SourceRef(doc_id="doc_same", uri="ops/reference/db.md", quote="port 5432", trust=TrustLevel.INTERNAL)],
        confidence=0.9,
        acl=[EVERYONE],
    )
    other_subj = KnowledgeUnit(
        id="ku_other001",
        kind=UnitKind.FACT,
        title="Postgres notes in marketing",
        body="Marketing mentions Postgres occasionally.",
        subject="marketing",
        sources=[SourceRef(doc_id="doc_mkt", uri="mkt/a.md", quote="Postgres", trust=TrustLevel.INTERNAL)],
        confidence=0.9,
        acl=[EVERYONE],
    )

    def handle_consolidate(user: str, schema: Any) -> dict[str, Any]:
        payload = json.loads(user)
        title = payload["candidate"]["title"]
        if "Replica" in title:
            return {
                "op": "ADD",
                "target_ids": [],
                "depends_on": [premise.id],
                "rationale": "depends on primary port",
                "confidence": 0.9,
            }
        return {
            "op": "UPDATE",
            "target_ids": [premise.id],
            "depends_on": [premise.id],  # self-dep on target must be stripped
            "title": "Postgres primary port is 5432 with TLS",
            "body": "All production services connect to Postgres on port 5432 with TLS required.",
            "rationale": "same-doc expansion",
            "confidence": 0.9,
        }

    llm = _StubLLM({"consolidate": handle_consolidate})
    app = App(cfg, llm=llm)
    try:
        app.save_unit(premise)
        app.save_unit(other_subj)

        cons = Consolidator(app, "run_test")
        # 1. Same-doc internal AUTO UPDATE sets same_doc_refinement=True and passes needs_review -> False
        cand_same_doc = Candidate(
            kind=UnitKind.DECISION,
            title="Postgres TLS requirement",
            body="Postgres on port 5432 requires TLS.",
            subject="ops",
            sources=[SourceRef(doc_id="doc_same", chunk_id="ch_2", uri="ops/reference/db.md", quote="requires TLS")],
            confidence=0.9,
            distill_mode=DistillMode.AUTO,
            target_hint=premise.id,
        )
        chg_same = cons.decide(cand_same_doc)
        assert chg_same.op == Op.UPDATE
        assert chg_same.same_doc_refinement is True
        assert chg_same.unit is not None and premise.id not in chg_same.unit.depends_on
        assert needs_review(app, chg_same, regression_open=False) is False

        # 2. Cross-doc UPDATE still waits for human review (same_doc_refinement=False)
        cand_other_doc = Candidate(
            kind=UnitKind.DECISION,
            title="Postgres TLS from another doc",
            body="Postgres on port 5432 requires TLS everywhere.",
            subject="ops",
            sources=[SourceRef(doc_id="doc_other", chunk_id="ch_9", uri="ops/reference/sec.md", quote="TLS")],
            confidence=0.9,
            distill_mode=DistillMode.AUTO,
            target_hint=premise.id,
        )
        chg_cross = cons.decide(cand_other_doc)
        assert chg_cross.op == Op.UPDATE
        assert chg_cross.same_doc_refinement is False
        assert needs_review(app, chg_cross, regression_open=False) is True

        # 3. ADD with depends_on persists premise edge
        cand_dep = Candidate(
            kind=UnitKind.PROCEDURE,
            title="Replica sync",
            body="Read replicas connect on port 5432.",
            subject="ops",
            sources=[SourceRef(doc_id="doc_rep", chunk_id="ch_3", uri="ops/reference/rep.md", quote="5432")],
            confidence=0.9,
            distill_mode=DistillMode.AUTO,
            target_hint=premise.id,
        )
        chg_dep = cons.decide(cand_dep)
        assert chg_dep.op == Op.ADD
        assert chg_dep.unit is not None
        assert chg_dep.unit.depends_on == [premise.id]
        app.save_unit(chg_dep.unit)

        # Transitive dirty cascade fires from premise -> dependent unit!
        cascaded = app.index.mark_units_dirty_cascade([premise.id], include_seeds=False)
        assert chg_dep.unit.id in cascaded

        # 4. Filtered bulk-approve, bulk-reject, sweep-stale, and paginated /api/units
        chg_p1 = Change(
            run_id="r1",
            op=Op.ADD,
            needs_review=True,
            unit=KnowledgeUnit(kind=UnitKind.FACT, title="Ops fact", body="Body 1", subject="ops", acl=[EVERYONE]),
            confidence=0.85,
        )
        chg_p2 = Change(
            run_id="r1",
            op=Op.UPDATE,
            needs_review=True,
            unit=KnowledgeUnit(
                kind=UnitKind.FACT, title="Mkt fact", body="Body 2", subject="marketing", acl=[EVERYONE]
            ),
            target_ids=[other_subj.id],
            target_versions={other_subj.id: 999},  # intentionally stale version
            confidence=0.6,
        )
        chg_p3 = Change(
            run_id="r1",
            op=Op.ADD,
            needs_review=True,
            unit=KnowledgeUnit(
                kind=UnitKind.FACT, title="Mkt reject me", body="Body 3", subject="marketing", acl=[EVERYONE]
            ),
            confidence=0.5,
        )
        for c in (chg_p1, chg_p2, chg_p3):
            app.index.save_change(c)

        # Sweep stale catches chg_p2 (version mismatch) without touching chg_p1/chg_p3
        swept = sweep_stale_changes(app, caller_groups=[ADMIN])
        assert chg_p2.id in swept["stale"]
        assert app.index.get_change(chg_p2.id).status == ChangeStatus.STALE  # type: ignore[union-attr]

        # Filtered bulk-reject removes only marketing ADD
        rej = reject_pending_changes(app, "reviewer", caller_groups=[ADMIN], subject="marketing", op=Op.ADD)
        assert rej["rejected"] == [chg_p3.id]

        # Filtered bulk-approve approves ops ADD
        appr = approve_ready_changes(app, "reviewer", caller_groups=[ADMIN], subject="ops", op=Op.ADD)
        assert appr["approved"] == [chg_p1.id]

        # Paginated /api/units with X-Total-Count + dirty_only + q
        client = TestClient(create_app(app))
        r_page = client.get("/api/units?limit=2&offset=0")
        assert r_page.status_code == 200
        assert len(r_page.json()) == 2
        assert int(r_page.headers["X-Total-Count"]) >= 4

        r_dirty = client.get("/api/units?dirty_only=true")
        assert r_dirty.status_code == 200
        assert all(u["dirty"] for u in r_dirty.json())
        assert any(u["id"] == chg_dep.unit.id for u in r_dirty.json())

        r_q = client.get("/api/units?q=Replica")
        assert r_q.status_code == 200
        assert [u["id"] for u in r_q.json()] == [chg_dep.unit.id]
    finally:
        app.close()


def test_bucket_overrides_and_db_prune_maintenance(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    (vault / "notes" / "reports").mkdir(parents=True)
    (vault / "notes" / "reports" / "2026-12-08.md").write_text("# Daily Report\n\nShipped v0.1.2.\n", encoding="utf-8")

    src = SourceConfig(
        name="vault",
        type="vault",
        path=str(vault),
        bucket_overrides={"notes/reports/*": "records"},
    )
    docs, _links, _lint = scan_vault(src, vault)
    assert len(docs) == 1
    assert docs[0].bucket == "records"

    cfg = Config(name="TestKB", data_dir=str(tmp_path / "data"))
    cfg.config_dir = tmp_path
    app = App(cfg)
    try:
        old_ts = (datetime.datetime.now(datetime.UTC) - datetime.timedelta(days=60)).isoformat()
        with app.index.tx() as conn:
            for i in range(10):
                conn.execute(
                    "INSERT INTO llm_cache(key, model, response, created_at) VALUES (?,?,?,?)",
                    (f"old_{i}", "m", "{}", old_ts),
                )
            for i in range(6):
                conn.execute(
                    "INSERT INTO llm_cache(key, model, response, created_at) VALUES (?,?,?,?)",
                    (f"new_{i}", "m", "{}", datetime.datetime.now(datetime.UTC).isoformat()),
                )
            for i in range(8):
                conn.execute(
                    "INSERT INTO sleep_runs(id, started_at, finished_at, status, stats) VALUES (?,?,?,?,?)",
                    (f"run_{i}", f"2026-12-0{i + 1}T00:00:00+00:00", f"2026-12-0{i + 1}T00:01:00+00:00", "ok", "{}"),
                )
            conn.execute("INSERT INTO call_log(ts, caller, action) VALUES (?,?,?)", (old_ts, "c", "search"))
        removed = app.index.prune_maintenance(
            llm_cache_days=30, llm_cache_max_rows=4, keep_sleep_runs=3, log_days=30, vacuum=True
        )
        assert removed["llm_cache"] == 12  # 10 old + 2 over max_rows=4
        assert removed["sleep_runs"] == 5  # 8 - 3 kept
        assert removed["call_log"] == 1
    finally:
        app.close()


def test_consolidation_schema_is_static_across_valid_id_sets() -> None:
    from alexandria.sleep.prompts import ConsolidationOutBase, consolidation_schema

    s1 = consolidation_schema(["ku_a", "ku_b"])
    s2 = consolidation_schema(["ku_c", "ku_d", "ku_e"])
    assert s1 is ConsolidationOutBase
    assert s2 is ConsolidationOutBase
    assert s1.model_json_schema() == s2.model_json_schema()


def test_parallel_wave_consolidation_runs_independent_same_subject_candidates_concurrently(tmp_path: Path) -> None:
    """Disjoint same-subject candidates execute concurrently in one wave while conflicting ones serialize."""
    import threading
    import time

    from alexandria.ingest.wake import run_wake
    from alexandria.sleep.cycle import run_sleep
    from alexandria.sleep.prompts import CandidateOut, ConsolidationOutBase, EvidenceOut, ExtractionOut

    vault = tmp_path / "vault"
    (vault / "general" / "reference").mkdir(parents=True)
    (vault / "general" / "reference" / "mix.md").write_text(
        "# Mixed facts\n\n"
        "Photovoltaic inverters achieve ninety eight percent DC efficiency. "
        "Artisan bread dough ferments best at twenty four celsius hydration. "
        "Hydrophones detect underwater acoustic reflections across deep trenches. "
        "Japanese maple saplings thrive with careful autumn branch trimming.\n",
        encoding="utf-8",
    )

    cfg = Config(
        name="TestKB",
        data_dir=str(tmp_path / "data"),
        sources=[SourceConfig(name="vault", type="vault", path=str(vault))],
    )
    cfg.config_dir = tmp_path
    cfg.sleep.concurrency = 4
    cfg.sleep.batch_chunks = 6

    # Distinct seed units so each independent candidate has its own top-1 match (triggers LLM consolidate).
    seeds = [
        ("seed_alpha", "Solar panel inverter voltage", "Photovoltaic inverters regulate rooftop DC voltage."),
        ("seed_beta", "Sourdough starter hydration", "Artisan bread dough ferments at seventy percent hydration."),
        ("seed_gamma", "Submarine sonar acoustics", "Hydrophones measure underwater acoustic reflections accurately."),
        ("seed_delta", "Bonsai maple pruning", "Japanese maple saplings require autumn branch trimming."),
    ]

    lock = threading.Lock()
    in_flight = 0
    max_in_flight = 0
    seen_existing_ids: dict[str, list[str]] = {}
    barrier = threading.Barrier(4, timeout=3.0)

    class ConcurrentFakeLLM:
        def model_id(self, role: str, purpose: str) -> str:
            return f"fake-{role}"

        def text(self, role: str, system: str, user: str, **kw: Any) -> Any:
            raise AssertionError("unexpected text call")

        def json(self, role: str, system: str, user: str, schema: type[Any], **kw: Any) -> Any:
            nonlocal in_flight, max_in_flight
            purpose = kw.get("purpose", "")
            if purpose == "extract":
                return ExtractionOut(
                    candidates=[
                        CandidateOut(
                            kind="fact",
                            title="Solar inverter efficiency",
                            body="Photovoltaic inverters achieve ninety eight percent DC efficiency.",
                            subject="general",
                            evidence=[EvidenceOut(chunk="C1", quote="Photovoltaic inverters achieve ninety eight percent")],
                            confidence=0.9,
                        ),
                        CandidateOut(
                            kind="fact",
                            title="Sourdough fermentation temperature",
                            body="Artisan bread dough ferments best at twenty four celsius hydration.",
                            subject="general",
                            evidence=[EvidenceOut(chunk="C1", quote="Artisan bread dough ferments best")],
                            confidence=0.9,
                        ),
                        CandidateOut(
                            kind="fact",
                            title="Submarine hydrophone array",
                            body="Hydrophones detect underwater acoustic reflections across deep trenches.",
                            subject="general",
                            evidence=[EvidenceOut(chunk="C1", quote="Hydrophones detect underwater acoustic reflections")],
                            confidence=0.9,
                        ),
                        CandidateOut(
                            kind="fact",
                            title="Bonsai autumn pruning",
                            body="Japanese maple saplings thrive with careful autumn branch trimming.",
                            subject="general",
                            evidence=[EvidenceOut(chunk="C1", quote="Japanese maple saplings thrive")],
                            confidence=0.9,
                        ),
                        # 5th candidate conflicts directly with #1 (same solar inverter topic) -> must run in wave 2!
                        CandidateOut(
                            kind="fact",
                            title="Solar inverter efficiency followup",
                            body="Photovoltaic inverters achieve ninety eight percent DC efficiency in winter.",
                            subject="general",
                            evidence=[EvidenceOut(chunk="C1", quote="Photovoltaic inverters achieve ninety eight percent")],
                            confidence=0.9,
                        ),
                    ]
                )
            if purpose == "consolidate":
                import json as _json

                payload = _json.loads(user)
                title = payload["candidate"]["title"]
                seen_existing_ids[title] = [e["title"] for e in payload["existing"]]
                if title != "Solar inverter efficiency followup":
                    with lock:
                        in_flight += 1
                        max_in_flight = max(max_in_flight, in_flight)
                    try:
                        # Barrier proves all 4 independent same-subject calls truly overlap in flight!
                        barrier.wait()
                        time.sleep(0.02)
                    finally:
                        with lock:
                            in_flight -= 1
                return ConsolidationOutBase(op="ADD", rationale="distinct new detail", confidence=0.9)
            raise AssertionError(f"unexpected purpose: {purpose}")

    app = App(cfg, llm=ConcurrentFakeLLM())  # type: ignore[arg-type]
    try:
        for uid, title, body in seeds:
            app.save_unit(
                KnowledgeUnit(id=uid, kind=UnitKind.FACT, title=title, body=body, subject="general", acl=[EVERYONE])
            )
        run_wake(app)

        rep = run_sleep(app, briefs=False, rehearsal=False)
        assert rep.errors == []
        assert rep.applied == 5
        assert max_in_flight == 4
        # Candidate 5 was deferred to wave 2 and therefore saw candidate 1's committed unit!
        assert "Solar inverter efficiency" in seen_existing_ids["Solar inverter efficiency followup"]
    finally:
        app.close()


