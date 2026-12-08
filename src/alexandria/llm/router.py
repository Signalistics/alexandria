"""Model-agnostic LLM router: OpenAI `/chat/completions` + Ollama `/api/chat`, zero vendor SDKs.

Adapted from Santhosraj/distill (MIT): per-step role routing, graceful structured-output step-down
(`json_schema` -> `json_object` -> `prompt` + 1 repair round), `<think>` stripping, and SQLite cache.
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from typing import Any, Protocol, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from ..config import LLMConfig, ModelRef, ProviderConfig
from ..errors import LLMCancelled, LLMError, LLMTimeout, LLMTruncated
from ..model import sha256
from ..store.index import Index

log = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

_THINK = re.compile(r"<think>.*?</think>", re.S)
_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.M)
_STRUCTURED_LEVELS = ["json_schema", "json_object", "prompt"]
_RETRYABLE_STATUS = frozenset({408, 429, 500, 502, 503, 504})


class TextResult(BaseModel):
    text: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    latency_ms: int = 0


class LLM(Protocol):
    def json(
        self,
        role: str,
        system: str,
        user: str,
        schema: type[T],
        *,
        purpose: str,
        cache: bool = True,
        max_tokens: int | None = None,
        retry_on_read_timeout: bool = True,
        cancel_event: threading.Event | None = None,
    ) -> T: ...

    def text(
        self,
        role: str,
        system: str,
        user: str,
        *,
        purpose: str,
        cache: bool = False,
        max_tokens: int | None = None,
        retry_on_read_timeout: bool = True,
        cancel_event: threading.Event | None = None,
    ) -> TextResult: ...

    def model_id(self, role: str, purpose: str) -> str: ...


_MODEL_UNAVAILABLE_MARKERS = (
    "model not currently loaded",
    "model_not_found",
    "model is loading",
    "no model loaded",
)


def is_outage(err: LLMError) -> bool:
    """True when the LLM provider is unreachable/down or its model is unloaded (not an isolated timeout)."""
    if isinstance(err, LLMTimeout):
        return False
    if isinstance(err.__cause__, httpx.ReadTimeout):
        return False
    if isinstance(err.__cause__, httpx.TransportError):
        return True
    msg = str(err)
    low = msg.lower()
    if any(needle in msg for needle in ("cannot reach", "returned HTTP 502", "returned HTTP 503")):
        return True
    return "returned http 404" in low and any(m in low for m in _MODEL_UNAVAILABLE_MARKERS)


def _sleep_cancelable(delay: float, cancel_event: threading.Event | None) -> None:
    if delay <= 0:
        if cancel_event is not None and cancel_event.is_set():
            raise LLMCancelled("LLM request cancelled")
        return
    if cancel_event is None:
        time.sleep(delay)
        return
    if cancel_event.wait(timeout=delay):
        raise LLMCancelled("LLM request cancelled")


def list_available_models(cfg: LLMConfig, *, timeout_s: float = 2.5) -> list[str]:
    """Query the default LLM provider's model listing best-effort (never raises on offline providers)."""
    prov = cfg.provider("default")
    headers: dict[str, str] = {}
    key = prov.api_key()
    if key:
        headers["Authorization"] = f"Bearer {key}"
    base = prov.base_url.rstrip("/")
    api = prov.resolved_api()
    try:
        with httpx.Client(base_url=base, headers=headers, timeout=timeout_s) as client:
            if api == "ollama":
                r = client.get("/api/tags")
                r.raise_for_status()
                return sorted({str(m.get("name", "")) for m in r.json().get("models", []) if m.get("name")})
            r = client.get("/models")
            r.raise_for_status()
            return sorted({str(m.get("id", "")) for m in r.json().get("data", []) if m.get("id")})
    except Exception:
        return []


def clean_output(content: str) -> str:
    content = _THINK.sub("", content)
    if "</think>" in content:
        content = content.rsplit("</think>", 1)[1]
    return _FENCE.sub("", content.strip()).strip()


def extract_json(content: str) -> str:
    cleaned = clean_output(content)
    if cleaned.startswith(("{", "[")):
        return cleaned
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        return cleaned[start : end + 1]
    return cleaned


class Endpoint:
    def __init__(
        self,
        name: str,
        cfg: ProviderConfig,
        defaults: LLMConfig,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.name = name
        self.cfg = cfg
        self.defaults = defaults
        self.api = cfg.resolved_api()
        self.structured = cfg.structured
        self._step_lock = threading.Lock()
        headers = {"Content-Type": "application/json"}
        key = cfg.api_key()
        if key:
            headers["Authorization"] = f"Bearer {key}"
        base = cfg.base_url.rstrip("/")
        if self.api == "ollama":
            base = base.removesuffix("/v1")
        self.use_stream = self.api != "ollama" and bool(cfg.stream)
        read_timeout = min(cfg.read_timeout_s, cfg.timeout_s) if self.use_stream else cfg.timeout_s
        timeout = httpx.Timeout(
            connect=min(10.0, cfg.timeout_s),
            read=read_timeout,
            write=min(30.0, cfg.timeout_s),
            pool=min(10.0, cfg.timeout_s),
        )
        self.client = httpx.Client(
            base_url=base,
            headers=headers,
            timeout=timeout,
            limits=httpx.Limits(max_connections=32, max_keepalive_connections=16),
            transport=transport,
        )

    def build_request(
        self,
        model: str,
        messages: list[dict[str, str]],
        schema: dict[str, Any] | None,
        max_tokens: int | None,
    ) -> tuple[str, dict[str, Any]]:
        limit = max_tokens or self.defaults.max_tokens
        mode = self.structured if schema is not None else None
        if self.api == "ollama":
            body: dict[str, Any] = {
                "model": model,
                "messages": messages,
                "stream": False,
                "think": self.cfg.think,
                "options": {
                    "temperature": self.defaults.temperature,
                    "num_predict": limit,
                    "num_ctx": self.cfg.num_ctx,
                },
                **self.cfg.extra_body,
            }
            if mode == "json_schema":
                body["format"] = schema
            elif mode == "json_object":
                body["format"] = "json"
            return "/api/chat", body

        body = {
            "model": model,
            "messages": messages,
            "temperature": self.defaults.temperature,
            "max_tokens": limit,
            **self.cfg.extra_body,
        }
        if self.use_stream:
            body["stream"] = True
        if mode == "json_schema":
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "output", "schema": schema},
            }
        elif mode == "json_object":
            body["response_format"] = {"type": "json_object"}
        return "/chat/completions", body

    def parse_response(self, data: Any) -> tuple[str, str | None, dict[str, Any]]:
        if self.api == "ollama":
            finish = "length" if data.get("done_reason") == "length" else "stop"
            return (
                str((data.get("message") or {}).get("content") or ""),
                finish,
                {
                    "prompt_tokens": data.get("prompt_eval_count"),
                    "completion_tokens": data.get("eval_count"),
                },
            )
        choice = data["choices"][0]
        return (
            str((choice.get("message") or {}).get("content") or ""),
            choice.get("finish_reason"),
            data.get("usage") or {},
        )

    @staticmethod
    def parse_sse(
        resp: httpx.Response,
        *,
        deadline: float,
        cancel_event: threading.Event | None = None,
    ) -> tuple[str, str | None, dict[str, Any]]:
        parts: list[str] = []
        finish: str | None = None
        usage: dict[str, Any] = {}
        for raw_line in resp.iter_lines():
            if cancel_event is not None and cancel_event.is_set():
                raise LLMCancelled("LLM stream cancelled")
            if time.monotonic() > deadline:
                raise httpx.ReadTimeout("stream exceeded overall timeout")
            line = raw_line.strip()
            if not line or line.startswith(":") or not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                chunk = json.loads(payload)
            except json.JSONDecodeError:
                continue
            if not isinstance(chunk, dict):
                continue
            if isinstance(chunk.get("usage"), dict) and chunk["usage"]:
                usage = chunk["usage"]
            choices = chunk.get("choices") or []
            if choices and isinstance(choices[0], dict):
                c0 = choices[0]
                delta = c0.get("delta") or {}
                if isinstance(delta, dict) and delta.get("content"):
                    parts.append(str(delta["content"]))
                if c0.get("finish_reason"):
                    finish = str(c0["finish_reason"])
        return "".join(parts), finish, usage

    def step_down(self) -> bool:
        with self._step_lock:
            idx = _STRUCTURED_LEVELS.index(self.structured)
            if idx + 1 >= len(_STRUCTURED_LEVELS):
                return False
            self.structured = _STRUCTURED_LEVELS[idx + 1]  # type: ignore[assignment]
            return True


class LLMRouter:
    def __init__(
        self,
        cfg: LLMConfig,
        *,
        index: Index | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.cfg = cfg
        self.index = index
        self.transport = transport
        self._endpoints: dict[str, Endpoint] = {}
        self._ep_lock = threading.Lock()
        self._active_calls = 0
        self._close_pending = False

    def _close_endpoints_unlocked(self) -> None:
        for ep in self._endpoints.values():
            ep.client.close()
        self._endpoints.clear()

    def close(self) -> None:
        with self._ep_lock:
            self._close_pending = True
            self._close_endpoints_unlocked()

    def retire(self) -> None:
        """Close HTTP clients once all in-flight requests drain (safe during live config reload)."""
        with self._ep_lock:
            self._close_pending = True
            if self._active_calls == 0:
                self._close_endpoints_unlocked()

    def ref(self, role: str, purpose: str) -> ModelRef:
        return self.cfg.resolve_model(role, purpose)

    def model_id(self, role: str, purpose: str) -> str:
        return self.ref(role, purpose).id

    def endpoint(self, provider: str) -> Endpoint:
        with self._ep_lock:
            if provider not in self._endpoints:
                self._endpoints[provider] = Endpoint(
                    provider,
                    self.cfg.provider(provider),
                    self.cfg,
                    transport=self.transport,
                )
            return self._endpoints[provider]

    def _retry_delay(self, ep: Endpoint, attempt: int, retry_after: str | None = None) -> float:
        if retry_after:
            try:
                val = float(retry_after.strip())
                if val >= 0:
                    return min(30.0, val)
            except ValueError:
                pass
        base = max(0.0, float(ep.cfg.retry_backoff_s))
        return min(30.0, base * (2**attempt))

    def _chat(
        self,
        ep: Endpoint,
        model: str,
        messages: list[dict[str, str]],
        schema: dict[str, Any] | None,
        max_tokens: int | None,
        *,
        retry_on_read_timeout: bool = True,
        cancel_event: threading.Event | None = None,
    ) -> tuple[str, dict[str, Any], int]:
        with self._ep_lock:
            self._active_calls += 1
        try:
            return self._chat_loop(
                ep,
                model,
                messages,
                schema,
                max_tokens,
                retry_on_read_timeout=retry_on_read_timeout,
                cancel_event=cancel_event,
            )
        finally:
            with self._ep_lock:
                self._active_calls = max(0, self._active_calls - 1)
                if self._close_pending and self._active_calls == 0:
                    self._close_endpoints_unlocked()

    def _chat_loop(
        self,
        ep: Endpoint,
        model: str,
        messages: list[dict[str, str]],
        schema: dict[str, Any] | None,
        max_tokens: int | None,
        *,
        retry_on_read_timeout: bool = True,
        cancel_event: threading.Event | None = None,
    ) -> tuple[str, dict[str, Any], int]:
        max_retries = max(0, int(ep.cfg.max_retries))
        attempt = 0
        while True:
            if cancel_event is not None and cancel_event.is_set():
                raise LLMCancelled("LLM request cancelled")
            path, body = ep.build_request(model, messages, schema, max_tokens)
            t0 = time.perf_counter()
            deadline = time.monotonic() + max(1.0, float(ep.cfg.timeout_s))
            status_code = 0
            retry_after: str | None = None
            err_body = ""
            content = ""
            finish: str | None = None
            usage: dict[str, Any] = {}
            try:
                if ep.use_stream:
                    with ep.client.stream("POST", path, json=body) as resp:
                        status_code = resp.status_code
                        retry_after = resp.headers.get("retry-after")
                        if status_code >= 400:
                            err_body = resp.read().decode("utf-8", errors="replace")[:300]
                        else:
                            ctype = (resp.headers.get("content-type") or "").lower()
                            if "text/event-stream" in ctype:
                                content, finish, usage = ep.parse_sse(
                                    resp, deadline=deadline, cancel_event=cancel_event
                                )
                            else:
                                raw_bytes = resp.read()
                                try:
                                    data = json.loads(raw_bytes)
                                except Exception as e:
                                    raise LLMError(f"LLM provider {ep.name!r} returned invalid JSON: {e}") from e
                                content, finish, usage = ep.parse_response(data)
                else:
                    resp = ep.client.post(path, json=body)
                    status_code = resp.status_code
                    retry_after = resp.headers.get("retry-after")
                    if status_code >= 400:
                        err_body = resp.text[:300]
                    else:
                        try:
                            data = resp.json()
                        except Exception as e:
                            raise LLMError(f"LLM provider {ep.name!r} returned invalid JSON: {e}") from e
                        content, finish, usage = ep.parse_response(data)
            except LLMCancelled:
                raise
            except httpx.ReadTimeout as e:
                if retry_on_read_timeout and attempt < max_retries:
                    delay = self._retry_delay(ep, attempt)
                    log.warning(
                        "LLM provider %r read timed out (attempt %d/%d); retrying in %.1fs",
                        ep.name,
                        attempt + 1,
                        max_retries + 1,
                        delay,
                    )
                    _sleep_cancelable(delay, cancel_event)
                    attempt += 1
                    continue
                raise LLMTimeout(f"LLM provider {ep.name!r} timed out after {attempt + 1} attempts: {e}") from e
            except httpx.TimeoutException as e:
                if attempt < max_retries:
                    delay = self._retry_delay(ep, attempt)
                    log.warning(
                        "LLM provider %r timed out (%s, attempt %d/%d); retrying in %.1fs",
                        ep.name,
                        type(e).__name__,
                        attempt + 1,
                        max_retries + 1,
                        delay,
                    )
                    _sleep_cancelable(delay, cancel_event)
                    attempt += 1
                    continue
                if isinstance(e, httpx.ConnectTimeout):
                    raise LLMError(f"cannot reach LLM provider {ep.name!r}: {e}") from e
                raise LLMTimeout(f"LLM provider {ep.name!r} timed out after {attempt + 1} attempts: {e}") from e
            except httpx.TransportError as e:
                if attempt < max_retries:
                    delay = self._retry_delay(ep, attempt)
                    log.warning(
                        "LLM provider %r transport error (%s, attempt %d/%d); retrying in %.1fs",
                        ep.name,
                        e,
                        attempt + 1,
                        max_retries + 1,
                        delay,
                    )
                    _sleep_cancelable(delay, cancel_event)
                    attempt += 1
                    continue
                raise LLMError(f"cannot reach LLM provider {ep.name!r}: {e}") from e
            latency_ms = int((time.perf_counter() - t0) * 1000)

            if status_code in (400, 422) and schema is not None and ep.step_down():
                continue
            if status_code == 504:
                if retry_on_read_timeout and attempt < max_retries:
                    delay = self._retry_delay(ep, attempt, retry_after)
                    log.warning(
                        "LLM provider %r returned HTTP 504 (attempt %d/%d); retrying in %.1fs",
                        ep.name,
                        attempt + 1,
                        max_retries + 1,
                        delay,
                    )
                    _sleep_cancelable(delay, cancel_event)
                    attempt += 1
                    continue
                raise LLMTimeout(f"LLM provider {ep.name!r} returned HTTP 504: {err_body}")
            if status_code in _RETRYABLE_STATUS and attempt < max_retries:
                delay = self._retry_delay(ep, attempt, retry_after)
                log.warning(
                    "LLM provider %r returned HTTP %d (attempt %d/%d); retrying in %.1fs",
                    ep.name,
                    status_code,
                    attempt + 1,
                    max_retries + 1,
                    delay,
                )
                _sleep_cancelable(delay, cancel_event)
                attempt += 1
                continue
            if status_code >= 400:
                raise LLMError(f"LLM provider {ep.name!r} returned HTTP {status_code}: {err_body}")
            if finish == "length":
                raise LLMTruncated(f"model {model!r} truncated output at token limit")
            return content, usage, latency_ms

    def text(
        self,
        role: str,
        system: str,
        user: str,
        *,
        purpose: str,
        cache: bool = False,
        max_tokens: int | None = None,
        retry_on_read_timeout: bool = True,
        cancel_event: threading.Event | None = None,
    ) -> TextResult:
        ref = self.ref(role, purpose)
        ep = self.endpoint(ref.provider)
        cache_key = sha256(f"text\0{ref.id}\0{system}\0{user}") if cache else None
        if cache_key and self.index is not None:
            hit = self.index.get_llm_cache(cache_key)
            if hit is not None:
                self.index.log_llm_usage(ref.id, purpose, None, None, 0, True)
                return TextResult(text=hit)

        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        content, usage, latency = self._chat(
            ep,
            ref.model,
            msgs,
            None,
            max_tokens,
            retry_on_read_timeout=retry_on_read_timeout,
            cancel_event=cancel_event,
        )
        cleaned = clean_output(content)
        if cache_key and self.index is not None:
            self.index.put_llm_cache(cache_key, ref.id, cleaned)
        if self.index is not None:
            self.index.log_llm_usage(
                ref.id,
                purpose,
                usage.get("prompt_tokens"),
                usage.get("completion_tokens"),
                latency,
                False,
            )
        return TextResult(
            text=cleaned,
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
            latency_ms=latency,
        )

    def json(
        self,
        role: str,
        system: str,
        user: str,
        schema: type[T],
        *,
        purpose: str,
        cache: bool = True,
        max_tokens: int | None = None,
        retry_on_read_timeout: bool = True,
        cancel_event: threading.Event | None = None,
    ) -> T:
        ref = self.ref(role, purpose)
        ep = self.endpoint(ref.provider)
        json_schema = schema.model_json_schema()
        cache_key = (
            sha256(f"json\0{ref.id}\0{system}\0{user}\0{json.dumps(json_schema, sort_keys=True)}") if cache else None
        )
        if cache_key and self.index is not None:
            hit = self.index.get_llm_cache(cache_key)
            if hit is not None:
                self.index.log_llm_usage(ref.id, purpose, None, None, 0, True)
                return schema.model_validate_json(hit)

        schema_hint = "\n\nReturn ONLY a JSON object matching this JSON Schema:\n" + json.dumps(
            json_schema, ensure_ascii=False
        )
        msgs = [
            {"role": "system", "content": system + schema_hint},
            {"role": "user", "content": user},
        ]
        content, usage, latency = self._chat(
            ep,
            ref.model,
            msgs,
            json_schema,
            max_tokens,
            retry_on_read_timeout=retry_on_read_timeout,
            cancel_event=cancel_event,
        )
        raw_json = extract_json(content)
        try:
            parsed = schema.model_validate_json(raw_json)
        except ValidationError as first_err:
            # One deterministic repair round.
            repair_msgs = [
                *msgs,
                {"role": "assistant", "content": content},
                {
                    "role": "user",
                    "content": f"Your JSON failed validation: {first_err}. Return ONLY valid JSON matching the schema.",
                },
            ]
            content2, usage2, latency2 = self._chat(
                ep,
                ref.model,
                repair_msgs,
                json_schema,
                max_tokens,
                retry_on_read_timeout=retry_on_read_timeout,
                cancel_event=cancel_event,
            )
            latency += latency2
            usage = usage2 or usage
            try:
                parsed = schema.model_validate_json(extract_json(content2))
            except ValidationError as second_err:
                raise LLMError(f"structured output validation failed after repair: {second_err}") from second_err

        if cache_key and self.index is not None:
            self.index.put_llm_cache(cache_key, ref.id, parsed.model_dump_json())
        if self.index is not None:
            self.index.log_llm_usage(
                ref.id,
                purpose,
                usage.get("prompt_tokens"),
                usage.get("completion_tokens"),
                latency,
                False,
            )
        return parsed
