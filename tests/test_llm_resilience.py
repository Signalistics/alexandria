"""Regression tests for LLM retry/backoff, timeout batch-splitting, and catchup outage recovery."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import BaseModel

from alexandria.app import App
from alexandria.config import Config, LLMConfig, SleepConfig, SourceConfig
from alexandria.errors import LLMCancelled, LLMError, LLMTimeout, LLMTruncated
from alexandria.ingest.wake import run_wake
from alexandria.jobs import JobManager
from alexandria.llm.router import LLMRouter, TextResult, is_outage
from alexandria.sleep.extract import extract_adaptive


class _SimpleOut(BaseModel):
    ok: bool


def test_router_retries_transient_timeout_connect_and_503() -> None:
    attempts = 0

    def handler(_req: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise httpx.ReadTimeout("slow batch")
        if attempts == 2:
            raise httpx.ConnectError("transient blip")
        if attempts == 3:
            return httpx.Response(503, text="reloading")
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": '{"ok": true}'}, "finish_reason": "stop"}]},
        )

    cfg = LLMConfig(
        base_url="http://127.0.0.1:4000/v1",
        models={"fast": "test-model"},
        max_retries=3,
        retry_backoff_s=0.0,
    )
    router = LLMRouter(cfg, transport=httpx.MockTransport(handler))
    res = router.json("fast", "sys", "user", _SimpleOut, purpose="extract", cache=False)
    assert res.ok is True
    assert attempts == 4


def test_router_distinguishes_timeout_from_hard_outage() -> None:
    def timeout_handler(_req: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("too slow")

    def connect_handler(_req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    cfg = LLMConfig(
        base_url="http://127.0.0.1:4000/v1",
        models={"fast": "test-model"},
        max_retries=1,
        retry_backoff_s=0.0,
    )
    r_to = LLMRouter(cfg, transport=httpx.MockTransport(timeout_handler))
    with pytest.raises(LLMTimeout) as exc_to:
        r_to.text("fast", "sys", "u", purpose="extract")
    assert is_outage(exc_to.value) is False

    r_co = LLMRouter(cfg, transport=httpx.MockTransport(connect_handler))
    with pytest.raises(LLMError) as exc_co:
        r_co.text("fast", "sys", "u", purpose="extract")
    assert is_outage(exc_co.value) is True


def test_extract_adaptive_splits_batch_on_timeout(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    (vault / "ops" / "reference").mkdir(parents=True)
    (vault / "ops" / "reference" / "a.md").write_text(
        "# Alpha\n\nAlpha service listens on port 9101 in production.\n", encoding="utf-8"
    )
    (vault / "ops" / "reference" / "b.md").write_text(
        "# Beta\n\nBeta service listens on port 9202 in production.\n", encoding="utf-8"
    )

    seen_counts: list[int] = []

    class _TimeoutBigBatchLLM:
        def json(self, role: str, system: str, user: str, schema: type[Any], *, purpose: str, **kwargs: Any) -> Any:
            chunk_count = user.count("[C")
            seen_counts.append(chunk_count)
            if chunk_count > 1:
                raise LLMTimeout("batch too heavy")
            return schema.model_validate({"candidates": []})

        def text(self, *args: Any, **kwargs: Any) -> TextResult:
            return TextResult(text="ok")

        def model_id(self, role: str, purpose: str) -> str:
            return "stub"

    cfg = Config(
        name="TestAlexandria",
        data_dir=str(tmp_path / "data"),
        sources=[SourceConfig(name="vault", type="vault", path=str(vault))],
    )
    cfg.config_dir = tmp_path
    app = App(cfg, llm=_TimeoutBigBatchLLM())
    try:
        run_wake(app)
        chunks = app.index.unconsolidated_chunks(limit=10)
        assert len(chunks) == 2
        cands, dropped = extract_adaptive(app, chunks)
        assert cands == [] and dropped == 0
        # Tried 2-chunk batch, timed out, split into 1 + 1 and succeeded!
        assert seen_counts == [2, 1, 1]
    finally:
        app.close()


def test_catchup_recovers_from_transient_outage_and_completes(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    (vault / "ops" / "reference").mkdir(parents=True)
    for idx in range(3):
        (vault / "ops" / "reference" / f"doc{idx}.md").write_text(
            f"# Doc {idx}\n\nService {idx} runs nightly maintenance at 0{idx}:00 UTC.\n",
            encoding="utf-8",
        )

    calls = 0

    class _FlakyOutageLLM:
        def json(self, role: str, system: str, user: str, schema: type[Any], *, purpose: str, **kwargs: Any) -> Any:
            nonlocal calls
            calls += 1
            if calls <= 2:
                err = LLMError("cannot reach LLM provider 'default': connection refused")
                err.__cause__ = httpx.ConnectError("connection refused")
                raise err
            return schema.model_validate({"candidates": []})

        def text(self, *args: Any, **kwargs: Any) -> TextResult:
            return TextResult(text="ok")

        def model_id(self, role: str, purpose: str) -> str:
            return "stub"

    cfg = Config(
        name="TestAlexandria",
        data_dir=str(tmp_path / "data"),
        sources=[SourceConfig(name="vault", type="vault", path=str(vault))],
        sleep=SleepConfig(
            batch_chunks=1,
            catchup_wave_size=2,
            catchup_briefs_at_end=False,
            catchup_rehearsal_at_end=False,
            catchup_outage_retries=4,
            catchup_outage_backoff_s=0.05,
        ),
    )
    cfg.config_dir = tmp_path
    app = App(cfg, llm=_FlakyOutageLLM())
    mgr = JobManager(app)
    try:
        run_wake(app)
        mgr.start_or_resume("catchup")
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            snap = mgr.snapshot()
            if snap["state"] == "idle":
                break
            time.sleep(0.05)
        snap = mgr.snapshot()
        assert snap["state"] == "idle"
        assert snap["last_status"] == "ok"
        assert snap["remaining_unconsolidated"] == 0
        assert calls >= 5
    finally:
        mgr.shutdown()
        app.close()


def test_catchup_abandon_interrupts_outage_wait_immediately(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    (vault / "ops" / "reference").mkdir(parents=True)
    (vault / "ops" / "reference" / "a.md").write_text(
        "# Alpha\n\nAlpha service listens on port 9101 in production.\n", encoding="utf-8"
    )

    class _AlwaysDownLLM:
        def json(self, *args: Any, **kwargs: Any) -> Any:
            err = LLMError("cannot reach LLM provider 'default': down")
            err.__cause__ = httpx.ConnectError("down")
            raise err

        def text(self, *args: Any, **kwargs: Any) -> TextResult:
            return TextResult(text="ok")

        def model_id(self, role: str, purpose: str) -> str:
            return "stub"

    cfg = Config(
        name="TestAlexandria",
        data_dir=str(tmp_path / "data"),
        sources=[SourceConfig(name="vault", type="vault", path=str(vault))],
        sleep=SleepConfig(
            catchup_briefs_at_end=False,
            catchup_rehearsal_at_end=False,
            catchup_outage_retries=5,
            catchup_outage_backoff_s=30.0,
        ),
    )
    cfg.config_dir = tmp_path
    app = App(cfg, llm=_AlwaysDownLLM())
    mgr = JobManager(app)
    try:
        run_wake(app)
        mgr.start_or_resume("catchup")
        # Wait until worker enters waiting_llm backoff state
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if mgr.snapshot()["stage"] == "waiting_llm":
                break
            time.sleep(0.05)
        assert mgr.snapshot()["stage"] == "waiting_llm"

        t0 = time.monotonic()
        mgr.abandon()
        while time.monotonic() < t0 + 3.0:
            if mgr.snapshot()["state"] == "idle":
                break
            time.sleep(0.05)
        assert mgr.snapshot()["state"] == "idle"
        assert mgr.snapshot()["last_status"] == "abandoned"
        assert (time.monotonic() - t0) < 2.0
    finally:
        mgr.shutdown()
        app.close()


def test_router_fails_fast_on_read_timeout_and_504_when_retry_disabled() -> None:
    read_calls = 0

    def read_to_handler(_req: httpx.Request) -> httpx.Response:
        nonlocal read_calls
        read_calls += 1
        raise httpx.ReadTimeout("slow batch")

    gw_calls = 0

    def gw_504_handler(_req: httpx.Request) -> httpx.Response:
        nonlocal gw_calls
        gw_calls += 1
        return httpx.Response(504, text="gateway timeout")

    conn_calls = 0

    def conn_to_handler(_req: httpx.Request) -> httpx.Response:
        nonlocal conn_calls
        conn_calls += 1
        raise httpx.ConnectTimeout("connect timeout")

    cfg = LLMConfig(
        base_url="http://127.0.0.1:4000/v1",
        models={"fast": "test-model"},
        max_retries=3,
        retry_backoff_s=0.0,
    )
    r_read = LLMRouter(cfg, transport=httpx.MockTransport(read_to_handler))
    with pytest.raises(LLMTimeout) as exc_read:
        r_read.text("fast", "sys", "u", purpose="extract", retry_on_read_timeout=False)
    assert read_calls == 1
    assert is_outage(exc_read.value) is False

    r_504 = LLMRouter(cfg, transport=httpx.MockTransport(gw_504_handler))
    with pytest.raises(LLMTimeout) as exc_504:
        r_504.text("fast", "sys", "u", purpose="extract", retry_on_read_timeout=False)
    assert gw_calls == 1
    assert is_outage(exc_504.value) is False

    r_conn = LLMRouter(cfg, transport=httpx.MockTransport(conn_to_handler))
    with pytest.raises(LLMError) as exc_conn:
        r_conn.text("fast", "sys", "u", purpose="extract", retry_on_read_timeout=False)
    assert conn_calls == 4
    assert is_outage(exc_conn.value) is True


def test_router_streams_sse_and_detects_truncation() -> None:
    seen_bodies: list[dict[str, Any]] = []

    def sse_handler(req: httpx.Request) -> httpx.Response:
        seen_bodies.append(json.loads(req.content))
        if len(seen_bodies) == 1:
            body = (
                'data: {"choices":[{"delta":{"content":"{\\"ok\\": "},"finish_reason":null}]}\n\n'
                'data: {"choices":[{"delta":{"content":"true}"},"finish_reason":"stop"}],'
                '"usage":{"prompt_tokens":12,"completion_tokens":5}}\n\n'
                "data: [DONE]\n\n"
            )
        else:
            body = (
                'data: {"choices":[{"delta":{"content":"{\\"ok\\": tru"},"finish_reason":"length"}]}\n\n'
                "data: [DONE]\n\n"
            )
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body.encode("utf-8"))

    cfg = LLMConfig(base_url="http://127.0.0.1:4000/v1", models={"fast": "test-model"}, stream=True)
    router = LLMRouter(cfg, transport=httpx.MockTransport(sse_handler))
    res = router.json("fast", "sys", "u", _SimpleOut, purpose="extract", cache=False)
    assert res.ok is True
    assert seen_bodies[0]["stream"] is True

    with pytest.raises(LLMTruncated):
        router.json("fast", "sys", "u", _SimpleOut, purpose="extract", cache=False)


def test_router_cancel_event_interrupts_retry_backoff() -> None:
    cancel = threading.Event()

    def handler(_req: httpx.Request) -> httpx.Response:
        threading.Timer(0.05, cancel.set).start()
        return httpx.Response(503, text="busy")

    cfg = LLMConfig(
        base_url="http://127.0.0.1:4000/v1",
        models={"fast": "test-model"},
        max_retries=3,
        retry_backoff_s=30.0,
    )
    router = LLMRouter(cfg, transport=httpx.MockTransport(handler))
    t0 = time.monotonic()
    with pytest.raises(LLMCancelled):
        router.text("fast", "sys", "u", purpose="extract", cancel_event=cancel)
    assert (time.monotonic() - t0) < 2.0


def test_extract_adaptive_splits_immediately_on_router_read_timeout(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    (vault / "ops" / "reference").mkdir(parents=True)
    (vault / "ops" / "reference" / "a.md").write_text(
        "# Alpha\n\nAlpha service listens on port 9101 in production.\n", encoding="utf-8"
    )
    (vault / "ops" / "reference" / "b.md").write_text(
        "# Beta\n\nBeta service listens on port 9202 in production.\n", encoding="utf-8"
    )

    seen_counts: list[int] = []

    def handler(req: httpx.Request) -> httpx.Response:
        payload = json.loads(req.content)
        user_msg = payload["messages"][-1]["content"]
        chunk_count = user_msg.count("[C")
        seen_counts.append(chunk_count)
        if chunk_count > 1:
            raise httpx.ReadTimeout("too slow for multi-chunk")
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": '{"candidates": []}'}, "finish_reason": "stop"}]},
        )

    cfg = Config(
        name="TestAlexandria",
        data_dir=str(tmp_path / "data"),
        sources=[SourceConfig(name="vault", type="vault", path=str(vault))],
        llm=LLMConfig(
            base_url="http://127.0.0.1:4000/v1",
            models={"fast": "test-model"},
            max_retries=3,
            retry_backoff_s=0.0,
        ),
    )
    cfg.config_dir = tmp_path
    router = LLMRouter(cfg.llm, transport=httpx.MockTransport(handler))
    app = App(cfg, llm=router)
    try:
        run_wake(app)
        chunks = app.index.unconsolidated_chunks(limit=10)
        assert len(chunks) == 2
        cands, dropped = extract_adaptive(app, chunks)
        assert cands == [] and dropped == 0
        # Multi-chunk batch failed fast on attempt 1 (no 4x retries!), then split into 1 + 1.
        assert seen_counts == [2, 1, 1]
    finally:
        app.close()


def test_catchup_defers_poison_chunk_and_drains_rest(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    (vault / "ops" / "reference").mkdir(parents=True)
    (vault / "ops" / "reference" / "a_poison.md").write_text(
        "# Poison\n\nPOISON_MARKER triggers a persistent single-chunk LLM timeout every time.\n",
        encoding="utf-8",
    )
    for idx in range(3):
        (vault / "ops" / "reference" / f"doc{idx}.md").write_text(
            f"# Doc {idx}\n\nHealthy service {idx} runs nightly maintenance at 0{idx}:00 UTC.\n",
            encoding="utf-8",
        )

    poison_calls = 0

    class _PoisonChunkLLM:
        def json(self, role: str, system: str, user: str, schema: type[Any], *, purpose: str, **kwargs: Any) -> Any:
            nonlocal poison_calls
            if "POISON_MARKER" in user:
                poison_calls += 1
                raise LLMTimeout("poison chunk timed out")
            return schema.model_validate({"candidates": []})

        def text(self, *args: Any, **kwargs: Any) -> TextResult:
            return TextResult(text="ok")

        def model_id(self, role: str, purpose: str) -> str:
            return "stub"

    cfg = Config(
        name="TestAlexandria",
        data_dir=str(tmp_path / "data"),
        sources=[SourceConfig(name="vault", type="vault", path=str(vault))],
        sleep=SleepConfig(
            batch_chunks=1,
            catchup_wave_size=2,
            catchup_briefs_at_end=False,
            catchup_rehearsal_at_end=False,
        ),
    )
    cfg.config_dir = tmp_path
    app = App(cfg, llm=_PoisonChunkLLM())
    mgr = JobManager(app)
    try:
        run_wake(app)
        mgr.start_or_resume("catchup")
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            snap = mgr.snapshot()
            if snap["state"] == "idle":
                break
            time.sleep(0.05)
        snap = mgr.snapshot()
        assert snap["state"] == "idle"
        assert snap["last_status"] == "ok"
        # Healthy 3 chunks drained; poison chunk tried once and deferred instead of looping!
        assert snap["remaining_unconsolidated"] == 1
        assert snap["last_summary"]["deferred_chunks"] == 1
        assert poison_calls == 1
    finally:
        mgr.shutdown()
        app.close()


def test_approve_and_reject_do_not_block_on_active_sleep_llm_call(tmp_path: Path) -> None:
    from alexandria.model import Change, ChangeStatus, KnowledgeUnit, Op, UnitKind
    from alexandria.sleep.cycle import run_sleep
    from alexandria.sleep.review import approve, reject

    vault = tmp_path / "vault"
    (vault / "ops" / "reference").mkdir(parents=True)
    (vault / "ops" / "reference" / "a.md").write_text(
        "# Alpha\n\nAlpha service listens on port 9101 in production.\n", encoding="utf-8"
    )

    in_llm = threading.Event()
    release_llm = threading.Event()

    class _SlowExtractLLM:
        def json(self, role: str, system: str, user: str, schema: type[Any], *, purpose: str, **kwargs: Any) -> Any:
            in_llm.set()
            release_llm.wait(timeout=5.0)
            return schema.model_validate({"candidates": []})

        def text(self, *args: Any, **kwargs: Any) -> TextResult:
            return TextResult(text="ok")

        def model_id(self, role: str, purpose: str) -> str:
            return "stub"

    cfg = Config(
        name="TestAlexandria",
        data_dir=str(tmp_path / "data"),
        sources=[SourceConfig(name="vault", type="vault", path=str(vault))],
    )
    cfg.config_dir = tmp_path
    app = App(cfg, llm=_SlowExtractLLM())
    try:
        run_wake(app)
        u1 = KnowledgeUnit(
            id="ku_live_approve",
            kind=UnitKind.FACT,
            title="Live approve fact",
            body="Approval queue works during sleep.",
            subject="ops",
            acl=["everyone"],
        )
        c1 = Change(
            id="chg_live_approve",
            run_id="run_test",
            op=Op.ADD,
            title=u1.title,
            unit=u1,
            rationale="test",
            needs_review=True,
            status=ChangeStatus.PENDING,
        )
        c2 = Change(
            id="chg_live_reject",
            run_id="run_test",
            op=Op.ADD,
            title="Live reject fact",
            unit=u1.model_copy(update={"id": "ku_live_reject", "title": "Live reject fact"}),
            rationale="test",
            needs_review=True,
            status=ChangeStatus.PENDING,
        )
        app.index.save_change(c1)
        app.index.save_change(c2)

        sleep_err: list[BaseException] = []

        def _run() -> None:
            try:
                run_sleep(app, briefs=False, rehearsal=False)
            except BaseException as exc:
                sleep_err.append(exc)

        t = threading.Thread(target=_run, daemon=True)
        t.start()
        assert in_llm.wait(timeout=3.0), "sleep never reached LLM call"

        t0 = time.monotonic()
        res_app = approve(app, "chg_live_approve", by="reviewer")
        res_rej = reject(app, "chg_live_reject", by="reviewer", note="nope")
        elapsed = time.monotonic() - t0

        assert res_app.status == ChangeStatus.APPLIED
        assert res_rej.status == ChangeStatus.REJECTED
        assert elapsed < 2.0, f"approve/reject blocked on sleep LLM call ({elapsed:.2f}s)"

        release_llm.set()
        t.join(timeout=5.0)
        assert not sleep_err
    finally:
        release_llm.set()
        app.close()
