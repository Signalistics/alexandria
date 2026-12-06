"""Tests for Task 5: model-agnostic LLM router and cited Ask engine."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel

from alexandria.app import App
from alexandria.config import Config, LLMConfig, ProviderConfig, SourceConfig
from alexandria.ingest.wake import run_wake
from alexandria.llm.router import LLMRouter, TextResult
from alexandria.model import (
    KnowledgeUnit,
    SignalKind,
    SourceRef,
    TrustLevel,
    UnitKind,
    UnitStatus,
)
from alexandria.serve.answer import ask, gather_context
from alexandria.store.index import Index


class _CheckOut(BaseModel):
    ok: bool
    note: str


def test_router_openai_and_ollama_request_shapes_and_cache(tmp_path: Path) -> None:
    calls: list[tuple[str, dict[str, Any]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        calls.append((request.url.path, body))
        if request.url.path == "/api/chat":
            return httpx.Response(
                200,
                json={
                    "message": {"content": '{"ok": true, "note": "from-ollama"}'},
                    "done_reason": "stop",
                    "prompt_eval_count": 20,
                    "eval_count": 10,
                },
            )
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "Answer [1]."}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 30, "completion_tokens": 5},
            },
        )

    idx = Index(tmp_path / "index.db")
    cfg = LLMConfig(
        base_url="http://127.0.0.1:11434/v1",
        providers={"vllm": ProviderConfig(base_url="http://127.0.0.1:8000/v1")},
        models={"fast": "qwen3:4b", "answer": "llama@vllm"},
        routes={"extract": "fast", "answer": "answer"},
    )
    router = LLMRouter(cfg, index=idx, transport=httpx.MockTransport(handler))

    out1 = router.json("fast", "sys", "user", _CheckOut, purpose="extract")
    out2 = router.json("fast", "sys", "user", _CheckOut, purpose="extract")
    assert out1.ok is True and out1.note == "from-ollama"
    assert out2 == out1
    # Second call served from SQLite cache -> only 1 HTTP call to Ollama
    assert len(calls) == 1
    assert calls[0][0] == "/api/chat"
    assert calls[0][1]["think"] is False
    assert calls[0][1]["options"]["num_ctx"] == 8192

    res = router.text("answer", "sys", "question", purpose="answer")
    assert res.text == "Answer [1]."
    assert calls[1][0] == "/v1/chat/completions" or calls[1][0] == "/chat/completions"
    idx.close()


def test_router_steps_down_and_strips_think_tags(tmp_path: Path) -> None:
    seen_formats: list[Any] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        rf = body.get("response_format")
        seen_formats.append(rf)
        if rf and rf.get("type") == "json_schema":
            return httpx.Response(400, text="json_schema unsupported")
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": '<think>let me check</think>\n```json\n{"ok": true, "note": "stepped"}\n```'
                        },
                        "finish_reason": "stop",
                    }
                ]
            },
        )

    cfg = LLMConfig(base_url="http://127.0.0.1:8000/v1", models={"fast": "local-small"})
    router = LLMRouter(cfg, transport=httpx.MockTransport(handler))

    out = router.json("fast", "sys", "u1", _CheckOut, purpose="extract", cache=False)
    assert out.ok is True and out.note == "stepped"
    assert router.endpoint("default").structured == "json_object"

    # Next call remembers the stepped-down mode and skips json_schema.
    router.json("fast", "sys", "u2", _CheckOut, purpose="extract", cache=False)
    assert len(seen_formats) == 3
    assert seen_formats[0]["type"] == "json_schema"
    assert seen_formats[1]["type"] == "json_object"
    assert seen_formats[2]["type"] == "json_object"


class _StubLLM:
    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.last_user_prompt = ""

    def json(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError

    def text(self, role: str, system: str, user: str, *, purpose: str, **kwargs: Any) -> TextResult:
        self.last_user_prompt = user
        return TextResult(text=self.reply, prompt_tokens=50, completion_tokens=12, latency_ms=5)

    def model_id(self, role: str, purpose: str) -> str:
        return "stub-model"


def test_ask_cites_sources_labels_external_and_logs_gaps(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    (vault / "ops" / "reference").mkdir(parents=True)
    (vault / "ops" / "reference" / "backup.md").write_text(
        "# Backups\n\nNightly backups copy to cold storage at 03:00.\n",
        encoding="utf-8",
    )
    drops = tmp_path / "drops"
    drops.mkdir()
    (drops / "article.md").write_text("# Article\n\nExternal note about backups.\n", encoding="utf-8")

    cfg = Config(
        name="TestAlexandria",
        data_dir=str(tmp_path / "data"),
        sources=[
            SourceConfig(name="vault", type="vault", path=str(vault)),
            SourceConfig(name="ext", type="library", path=str(drops), trust=TrustLevel.EXTERNAL),
        ],
    )
    cfg.config_dir = tmp_path
    stub = _StubLLM("Backups run nightly at 03:00 [1].")
    app = App(cfg, llm=stub)
    run_wake(app)

    # Also add a dirty unit to verify clean canonical doc appears ahead of dirty unit.
    doc = app.index.list_documents(source="vault")[0]
    dirty_u = KnowledgeUnit(
        id="ku_old",
        kind=UnitKind.FACT,
        title="Old Backup Time",
        body="Backups ran at 01:00.",
        subject="ops",
        dirty=True,
        sources=[SourceRef(doc_id=doc.id, doc_hash="stale", uri=doc.uri)],
        status=UnitStatus.ACTIVE,
    )
    app.index.upsert_unit(dirty_u, app.embedder.embed([dirty_u.embed_text()])[0])

    cites, blocks = gather_context(app, "nightly backups 03:00", ["everyone"])
    assert cites[0].kind == "document"
    assert cites[-1].id == "ku_old" and cites[-1].dirty is True
    assert any("EXTERNAL EVIDENCE" in b for b in blocks)

    ans = ask(app, "When do nightly backups run?", ["everyone"], caller="agent-1")
    assert ans.answered is True
    assert len(ans.citations) == 1
    assert ans.citations[0].n == 1

    # Unanswered question logs an UNANSWERED signal.
    gap = ask(app, "quantum flux capacitor calibration schedule", ["everyone"], caller="agent-1")
    assert gap.answered is False
    sigs = app.index.list_signals(kind=SignalKind.UNANSWERED)
    assert len(sigs) == 1
    assert sigs[0].reporter == "agent-1"
    app.close()
