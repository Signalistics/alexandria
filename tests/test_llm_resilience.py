"""Regression tests for LLM retry/backoff, timeout batch-splitting, and catchup outage recovery."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import BaseModel

from alexandria.app import App
from alexandria.config import Config, LLMConfig, SleepConfig, SourceConfig
from alexandria.errors import LLMError, LLMTimeout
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
