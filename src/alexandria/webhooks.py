"""Outbound Standard Webhooks dispatcher for Alexandria (SQLite outbox + HMAC-SHA256 v1 + SSRF guard)."""

from __future__ import annotations

import base64
import datetime
import hashlib
import hmac
import ipaddress
import json
import logging
import os
import secrets
import socket
import sqlite3
import threading
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any
from urllib.parse import urlparse

import httpx

if TYPE_CHECKING:
    from .app import App
    from .config import WebhookEndpointConfig

log = logging.getLogger(__name__)

SUBSCRIBABLE_EVENTS: tuple[str, ...] = (
    "change.pending_review",
    "unit.approved",
    "unit.retired",
    "signal.created",
    "sleep.completed",
)

SECRET_PREFIX = "whsec_"  # noqa: S105
DEFAULT_BACKOFF_S: tuple[float, ...] = (10.0, 60.0, 300.0, 1800.0)
DEFAULT_TIMEOUT_S = 10.0
DEFAULT_POLL_S = 15.0
DEFAULT_RETAIN = 100
MAX_ERROR_LEN = 500
_LOCAL_SUFFIXES = (".local", ".internal", ".lan", ".home.arpa")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS webhook_deliveries (
  id TEXT PRIMARY KEY,
  webhook_name TEXT NOT NULL,
  event_id TEXT NOT NULL,
  event_type TEXT NOT NULL,
  payload TEXT NOT NULL,
  status TEXT NOT NULL CHECK (status IN ('pending','delivered','failed')),
  attempts INTEGER NOT NULL DEFAULT 0,
  next_attempt_at TEXT NOT NULL,
  last_status INTEGER,
  last_error TEXT,
  last_latency_ms INTEGER,
  created_at TEXT NOT NULL,
  delivered_at TEXT
);
CREATE INDEX IF NOT EXISTS webhook_deliveries_due ON webhook_deliveries (status, next_attempt_at);
CREATE INDEX IF NOT EXISTS webhook_deliveries_name ON webhook_deliveries (webhook_name, created_at DESC);
"""


def _utcnow() -> datetime.datetime:
    return datetime.datetime.now(datetime.UTC)


def generate_webhook_secret() -> str:
    return SECRET_PREFIX + base64.b64encode(secrets.token_bytes(32)).decode("ascii")


def _secret_bytes(secret: str) -> bytes:
    raw = secret[len(SECRET_PREFIX) :] if secret.startswith(SECRET_PREFIX) else secret
    try:
        return base64.b64decode(raw, validate=True)
    except Exception:
        return raw.encode("utf-8")


def sign_webhook(secret: str, webhook_id: str, timestamp_sec: int, raw_body: bytes) -> str:
    msg = f"{webhook_id}.{timestamp_sec}.".encode() + raw_body
    digest = hmac.new(_secret_bytes(secret), msg, hashlib.sha256).digest()
    return "v1," + base64.b64encode(digest).decode("ascii")


def verify_webhook_signature(
    secret: str, webhook_id: str, timestamp_sec: int, raw_body: bytes, signature_header: str
) -> bool:
    expected = sign_webhook(secret, webhook_id, timestamp_sec, raw_body)
    return any(hmac.compare_digest(part, expected) for part in signature_header.split())


def is_disallowed_public_ip(ip_text: str) -> bool:
    try:
        ip = ipaddress.ip_address(ip_text.strip("[]"))
    except ValueError:
        return True
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    if (
        ip.is_loopback
        or ip.is_private
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    ):
        return True
    if isinstance(ip, ipaddress.IPv4Address):
        first, second = ip.packed[0], ip.packed[1]
        if first == 0 or (first == 100 and 64 <= second <= 127) or first >= 224:
            return True
    return False


def is_disallowed_public_host(host: str) -> bool:
    clean = host.strip().lower().rstrip(".")
    if not clean or clean == "localhost":
        return True
    if any(clean.endswith(suf) for suf in _LOCAL_SUFFIXES):
        return True
    bare = clean.strip("[]")
    try:
        ipaddress.ip_address(bare)
        return is_disallowed_public_ip(bare)
    except ValueError:
        return False


def validate_webhook_url(raw_url: str, *, allow_local: bool) -> str:
    trimmed = raw_url.strip()
    if not trimmed or len(trimmed) > 2048:
        raise ValueError("webhook URL must be 1 to 2048 bytes")
    parsed = urlparse(trimmed)
    if parsed.scheme not in ("http", "https"):
        raise ValueError("webhook URL must use http:// or https://")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("webhook URL may not contain embedded credentials")
    if not parsed.hostname:
        raise ValueError("webhook URL must include a host name")
    if not allow_local and is_disallowed_public_host(parsed.hostname):
        raise ValueError(
            "loopback and private-network webhook URLs are disabled (set webhooks.allow_local: true to allow them)"
        )
    return trimmed


HostLookup = Callable[[str], list[str]]


def _default_lookup(hostname: str) -> list[str]:
    infos = socket.getaddrinfo(hostname, None, type=socket.SOCK_STREAM)
    return list({str(info[4][0]) for info in infos})


def assert_delivery_host_allowed(url_text: str, *, allow_local: bool, lookup: HostLookup = _default_lookup) -> None:
    validate_webhook_url(url_text, allow_local=allow_local)
    if allow_local:
        return
    host = (urlparse(url_text).hostname or "").strip("[]")
    try:
        ipaddress.ip_address(host)
        return
    except ValueError:
        pass
    addrs = lookup(host)
    if not addrs:
        raise ValueError("webhook host did not resolve")
    for addr in addrs:
        if is_disallowed_public_ip(addr):
            raise ValueError(f"webhook host resolved to a disallowed local or private address ({addr})")


def _trim_error(msg: str) -> str:
    clean = " ".join(msg.split())
    return clean if len(clean) <= MAX_ERROR_LEN else clean[: MAX_ERROR_LEN - 1] + "…"


class WebhookDispatcher:
    """Durable SQLite outbox + background delivery thread for config-defined Standard Webhooks."""

    def __init__(
        self,
        app: App,
        *,
        client: httpx.Client | None = None,
        lookup: HostLookup = _default_lookup,
        backoff_s: tuple[float, ...] = DEFAULT_BACKOFF_S,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        poll_s: float = DEFAULT_POLL_S,
        retain: int = DEFAULT_RETAIN,
        now_fn: Callable[[], datetime.datetime] = _utcnow,
    ) -> None:
        self.app = app
        self._db_path = app.data_dir / "webhooks.db"
        self._lock = threading.Lock()
        self._conn = self._open_db()
        self._owns_client = client is None
        self._client = client or httpx.Client(timeout=timeout_s, follow_redirects=False)
        self._lookup = lookup
        self._backoff_s = backoff_s
        self._timeout_s = timeout_s
        self._poll_s = poll_s
        self._retain = retain
        self._now = now_fn
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._thread: threading.Thread | None = None

    def _open_db(self) -> sqlite3.Connection:
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        if not self._db_path.exists():
            fd = os.open(str(self._db_path), os.O_CREAT | os.O_RDWR, 0o600)
            os.close(fd)
        conn = sqlite3.connect(str(self._db_path), check_same_thread=False, timeout=5.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.executescript(_SCHEMA)
        conn.commit()
        return conn

    def _instance_origin(self) -> str:
        if self.app.cfg.serve.public_url:
            return self.app.cfg.serve.public_url.rstrip("/")
        return f"http://{self.app.cfg.serve.host}:{self.app.cfg.serve.port}"

    def _endpoints_by_name(self) -> dict[str, WebhookEndpointConfig]:
        return {ep.name: ep for ep in self.app.cfg.webhooks.endpoints}

    def list_endpoints(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for ep in self.app.cfg.webhooks.endpoints:
            out.append(
                {
                    "name": ep.name,
                    "url": ep.url,
                    "events": list(ep.events),
                    "enabled": ep.enabled,
                    "has_secret": bool(ep.resolved_secret()),
                }
            )
        return out

    def list_deliveries(self, name: str, *, limit: int = 50) -> list[dict[str, Any]]:
        if name not in self._endpoints_by_name():
            raise LookupError(f"no webhook named {name!r}")
        cap = max(1, min(100, limit))
        with self._lock:
            rows = self._conn.execute(
                """SELECT id, webhook_name, event_id, event_type, status, attempts, next_attempt_at,
                          last_status, last_error, last_latency_ms, created_at, delivered_at
                   FROM webhook_deliveries WHERE webhook_name = ?
                   ORDER BY created_at DESC, rowid DESC LIMIT ?""",
                (name, cap),
            ).fetchall()
        return [dict(r) for r in rows]

    def enqueue(self, event_type: str, data: dict[str, Any]) -> int:
        targets = [
            ep
            for ep in self.app.cfg.webhooks.endpoints
            if ep.enabled and ("*" in ep.events or event_type in ep.events)
        ]
        if not targets:
            return 0
        now_iso = self._now().isoformat()
        event_id = f"evt_{secrets.token_hex(12)}"
        envelope = {
            "id": event_id,
            "source": "alexandria",
            "type": event_type,
            "timestamp": now_iso,
            "instance": self._instance_origin(),
            "data": data,
        }
        payload = json.dumps(envelope, separators=(",", ":"), ensure_ascii=False)
        with self._lock:
            for ep in targets:
                self._conn.execute(
                    """INSERT INTO webhook_deliveries
                       (id, webhook_name, event_id, event_type, payload, status, attempts, next_attempt_at, created_at)
                       VALUES (?, ?, ?, ?, ?, 'pending', 0, ?, ?)""",
                    (f"del_{secrets.token_hex(10)}", ep.name, event_id, event_type, payload, now_iso, now_iso),
                )
            self._conn.commit()
        self._wake.set()
        return len(targets)

    def send_test(self, name: str, *, sent_by: str) -> dict[str, Any]:
        ep = self._endpoints_by_name().get(name)
        if ep is None:
            raise LookupError(f"no webhook named {name!r}")
        now_iso = self._now().isoformat()
        event_id = f"evt_{secrets.token_hex(12)}"
        did = f"del_{secrets.token_hex(10)}"
        envelope = {
            "id": event_id,
            "source": "alexandria",
            "type": "webhook.test",
            "timestamp": now_iso,
            "instance": self._instance_origin(),
            "data": {"webhook_name": ep.name, "sent_by": sent_by},
        }
        payload = json.dumps(envelope, separators=(",", ":"), ensure_ascii=False)
        with self._lock:
            self._conn.execute(
                """INSERT INTO webhook_deliveries
                   (id, webhook_name, event_id, event_type, payload, status, attempts, next_attempt_at, created_at)
                   VALUES (?, ?, ?, 'webhook.test', ?, 'pending', 0, ?, ?)""",
                (did, ep.name, event_id, payload, now_iso, now_iso),
            )
            self._conn.commit()
        self._wake.set()
        return {
            "id": did,
            "webhook_name": ep.name,
            "event_id": event_id,
            "event_type": "webhook.test",
            "status": "pending",
            "attempts": 0,
            "next_attempt_at": now_iso,
            "created_at": now_iso,
        }

    def drain_once(self) -> int:
        delivered_or_processed = 0
        endpoints = self._endpoints_by_name()
        allow_local = self.app.cfg.webhooks.allow_local
        while not self._stop.is_set():
            now_iso = self._now().isoformat()
            with self._lock:
                rows = self._conn.execute(
                    """SELECT * FROM webhook_deliveries
                       WHERE status = 'pending' AND next_attempt_at <= ?
                       ORDER BY next_attempt_at ASC, rowid ASC LIMIT 20""",
                    (now_iso,),
                ).fetchall()
            if not rows:
                break
            for row in rows:
                if self._stop.is_set():
                    break
                self._deliver_one(dict(row), endpoints.get(row["webhook_name"]), allow_local=allow_local)
                delivered_or_processed += 1
            if len(rows) < 20:
                break
        return delivered_or_processed

    def _deliver_one(
        self, row: dict[str, Any], ep: WebhookEndpointConfig | None, *, allow_local: bool
    ) -> None:
        did = str(row["id"])
        wh_name = str(row["webhook_name"])
        attempt = int(row["attempts"]) + 1
        if ep is None:
            self._mark_failed(did, wh_name, attempt, None, "webhook endpoint removed from config", None)
            return
        if not ep.enabled and row["event_type"] != "webhook.test":
            self._mark_failed(did, wh_name, int(row["attempts"]), None, "webhook disabled", None)
            return
        secret = ep.resolved_secret()
        if not secret:
            self._mark_failed(did, wh_name, attempt, None, "webhook signing secret is not configured", None)
            return
        try:
            assert_delivery_host_allowed(ep.url, allow_local=allow_local, lookup=self._lookup)
        except Exception as e:
            self._mark_failed(did, wh_name, attempt, None, _trim_error(str(e)), None)
            return

        started = time.monotonic()
        ts = int(self._now().timestamp())
        raw_body = str(row["payload"]).encode("utf-8")
        sig = sign_webhook(secret, str(row["event_id"]), ts, raw_body)
        headers = {
            "Content-Type": "application/json; charset=utf-8",
            "User-Agent": "Alexandria/0.2.0",
            "webhook-id": str(row["event_id"]),
            "webhook-timestamp": str(ts),
            "webhook-signature": sig,
            "X-Webhook-Event": str(row["event_type"]),
        }
        status_code: int | None = None
        err_msg: str | None = None
        retryable = False
        try:
            resp = self._client.post(ep.url, content=raw_body, headers=headers, timeout=self._timeout_s)
            status_code = resp.status_code
            latency = int((time.monotonic() - started) * 1000)
            if 200 <= status_code < 300:
                self._mark_delivered(did, wh_name, attempt, status_code, latency, self._now().isoformat())
                return
            if 300 <= status_code < 400:
                err_msg = f"HTTP {status_code} redirect refused"
                retryable = False
            else:
                err_msg = f"HTTP {status_code}"
                retryable = status_code in (408, 429) or status_code >= 500
        except Exception as e:
            latency = int((time.monotonic() - started) * 1000)
            err_msg = _trim_error(str(e))
            retryable = True

        max_attempts = len(self._backoff_s) + 1
        if retryable and attempt < max_attempts:
            delay = self._backoff_s[attempt - 1]
            next_at = (self._now() + datetime.timedelta(seconds=delay)).isoformat()
            with self._lock:
                self._conn.execute(
                    """UPDATE webhook_deliveries
                       SET status='pending', attempts=?, next_attempt_at=?,
                           last_status=?, last_error=?, last_latency_ms=?
                       WHERE id=?""",
                    (attempt, next_at, status_code, err_msg, latency, did),
                )
                self._conn.commit()
        else:
            self._mark_failed(did, wh_name, attempt, status_code, err_msg or "delivery failed", latency)

    def _mark_delivered(
        self, did: str, wh_name: str, attempts: int, status: int, latency_ms: int, delivered_at: str
    ) -> None:
        with self._lock:
            self._conn.execute(
                """UPDATE webhook_deliveries
                   SET status='delivered', attempts=?, last_status=?, last_error=NULL, last_latency_ms=?, delivered_at=?
                   WHERE id=?""",
                (attempts, status, latency_ms, delivered_at, did),
            )
            self._prune_locked(wh_name)
            self._conn.commit()

    def _mark_failed(
        self, did: str, wh_name: str, attempts: int, status: int | None, error: str, latency_ms: int | None
    ) -> None:
        with self._lock:
            self._conn.execute(
                """UPDATE webhook_deliveries
                   SET status='failed', attempts=?, last_status=?, last_error=?, last_latency_ms=?
                   WHERE id=?""",
                (attempts, status, error, latency_ms, did),
            )
            self._prune_locked(wh_name)
            self._conn.commit()

    def _prune_locked(self, wh_name: str) -> None:
        self._conn.execute(
            """DELETE FROM webhook_deliveries
               WHERE webhook_name = ? AND status != 'pending' AND rowid NOT IN (
                 SELECT rowid FROM webhook_deliveries
                 WHERE webhook_name = ? AND status != 'pending'
                 ORDER BY created_at DESC, rowid DESC LIMIT ?
               )""",
            (wh_name, wh_name, self._retain),
        )

    def start(self) -> None:
        if self._thread is not None:
            return
        self._stop.clear()

        def _loop() -> None:
            while not self._stop.is_set():
                try:
                    self.drain_once()
                except Exception as exc:
                    log.warning("Webhook dispatcher pass failed: %s", exc)
                self._wake.wait(self._poll_s)
                self._wake.clear()

        self._thread = threading.Thread(target=_loop, name="alexandria-webhooks", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None

    def close(self) -> None:
        self.stop()
        if self._owns_client:
            self._client.close()
        with self._lock:
            self._conn.close()
