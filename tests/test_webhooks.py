"""Tests for Alexandria Standard Webhooks dispatcher, SSRF/DNS guards, and DELETE /api/drops."""

from __future__ import annotations

import datetime
import json
from pathlib import Path

import httpx
import pytest

from alexandria.app import App
from alexandria.config import Config, WebhookEndpointConfig, WebhooksConfig
from alexandria.ingest.drops import delete_drop, save_drop
from alexandria.model import Caller, Role
from alexandria.serve.service import create_flag
from alexandria.webhooks import (
    WebhookDispatcher,
    assert_delivery_host_allowed,
    generate_webhook_secret,
    sign_webhook,
    validate_webhook_url,
    verify_webhook_signature,
)


def _make_app(tmp_path: Path, *, allow_local: bool = False, endpoints: list[WebhookEndpointConfig] | None = None) -> App:
    cfg = Config(
        data_dir=str(tmp_path / "data"),
        webhooks=WebhooksConfig(allow_local=allow_local, endpoints=endpoints or []),
    )
    return App(cfg)


def test_signing_and_verify() -> None:
    secret = generate_webhook_secret()
    assert secret.startswith("whsec_")
    body = b'{"id":"evt_1","source":"alexandria"}'
    sig = sign_webhook(secret, "evt_1", 1700000000, body)
    assert verify_webhook_signature(secret, "evt_1", 1700000000, body, sig)
    assert verify_webhook_signature(secret, "evt_1", 1700000000, body, f"v1,other {sig}")
    assert not verify_webhook_signature(secret, "evt_2", 1700000000, body, sig)
    assert not verify_webhook_signature(secret, "evt_1", 1700000001, body, sig)
    assert not verify_webhook_signature(generate_webhook_secret(), "evt_1", 1700000000, body, sig)


def test_url_and_dns_ssrf_guards() -> None:
    blocked = [
        "http://127.0.0.1:8799/hook",
        "http://localhost:8799/hook",
        "http://[::1]:8799/hook",
        "http://10.0.0.5/hook",
        "http://192.168.1.6/hook",
        "http://169.254.169.254/latest",
        "http://100.64.0.1/hook",
        "http://0.0.0.0/hook",
        "https://box.local/hook",
        "ftp://hooks.example.com/in",
        "https://user:pass@hooks.example.com/in",
    ]
    for bad in blocked:
        with pytest.raises(ValueError):
            validate_webhook_url(bad, allow_local=False)

    assert validate_webhook_url("https://hooks.example.com/in", allow_local=False) == "https://hooks.example.com/in"
    assert (
        validate_webhook_url("http://127.0.0.1:8799/hooks/alexandria", allow_local=True)
        == "http://127.0.0.1:8799/hooks/alexandria"
    )
    with pytest.raises(ValueError):
        assert_delivery_host_allowed(
            "https://rebind.example.com/hook", allow_local=False, lookup=lambda _h: ["127.0.0.1"]
        )
    assert_delivery_host_allowed(
        "https://rebind.example.com/hook", allow_local=False, lookup=lambda _h: ["93.184.216.34"]
    )


def test_dispatcher_retries_preserves_id_and_refuses_redirects(tmp_path: Path) -> None:
    secret = generate_webhook_secret()
    ep_ok = WebhookEndpointConfig(name="router", url="https://hooks.example.com/in", events=["signal.created"], secret=secret)
    ep_redir = WebhookEndpointConfig(
        name="redir", url="https://hooks.example.com/redir", events=["*"], secret=secret, enabled=False
    )
    app = _make_app(tmp_path, allow_local=False, endpoints=[ep_ok, ep_redir])

    calls = 0
    seen_ids: list[str] = []
    verified: list[bool] = []

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if req.url.path == "/redir":
            return httpx.Response(302, headers={"Location": "http://127.0.0.1/"})
        wid = req.headers["webhook-id"]
        ts = int(req.headers["webhook-timestamp"])
        sig = req.headers["webhook-signature"]
        seen_ids.append(wid)
        verified.append(verify_webhook_signature(secret, wid, ts, req.content, sig))
        env = json.loads(req.content)
        assert env["source"] == "alexandria"
        assert req.headers["x-webhook-event"] == "signal.created"
        if calls == 1:
            return httpx.Response(503)
        return httpx.Response(202)

    clock = [datetime.datetime(2026, 12, 9, 16, 0, 0, tzinfo=datetime.UTC)]
    client = httpx.Client(transport=httpx.MockTransport(handler), follow_redirects=False)
    dispatcher = WebhookDispatcher(
        app,
        client=client,
        lookup=lambda _h: ["93.184.216.34"],
        backoff_s=(5.0, 10.0),
        now_fn=lambda: clock[0],
    )
    app.webhooks.close()
    app.webhooks = dispatcher
    try:
        create_flag(app, Caller(name="alice", groups=["everyone"], role=Role.READER), "stale doc")
        dispatcher.drain_once()
        assert calls == 1
        d = dispatcher.list_deliveries("router")[0]
        assert d["status"] == "pending" and d["attempts"] == 1 and d["last_status"] == 503

        clock[0] += datetime.timedelta(seconds=6)
        dispatcher.drain_once()
        assert calls == 2
        assert seen_ids[0] == seen_ids[1]
        assert verified == [True, True]
        d = dispatcher.list_deliveries("router")[0]
        assert d["status"] == "delivered" and d["attempts"] == 2 and d["last_status"] == 202

        dispatcher.send_test("redir", sent_by="alice")
        dispatcher.drain_once()
        rd = dispatcher.list_deliveries("redir")[0]
        assert rd["status"] == "failed" and rd["attempts"] == 1 and "redirect" in (rd["last_error"] or "")
    finally:
        client.close()
        app.close()


def test_delete_drop_removes_document_and_file(tmp_path: Path) -> None:
    app = _make_app(tmp_path)
    try:
        url = "https://folio.example.com/a/abc123"
        res = save_drop(app, text="# Hello\n\nArtifact body.", title="Hello", source_url=url, subject="folio")
        assert res.status == "created"
        assert app.index.get_document(res.doc_id) is not None

        removed = delete_drop(app, source_url=url)
        assert removed["deleted"] is True
        assert removed["doc_id"] == res.doc_id
        assert app.index.get_document(res.doc_id) is None

        again = delete_drop(app, source_url=url)
        assert again["deleted"] is False
    finally:
        app.close()
