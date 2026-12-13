"""Pluggable agent trace parsers (Antigravity, Claude Code, OMP, generic JSONL, claude-mem).

Raw transcripts are condensed for the sleep curator only: never returned verbatim in search/ask,
skipped until idle (`traces.idle_minutes`), secret-scrubbed, and every extracted unit waits for
human review.
"""

from __future__ import annotations

import datetime
import fnmatch
import json
import os
import re
import sqlite3
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from ..config import SourceConfig, TracesConfig
from ..model import EVERYONE, DistillMode, RawDocument, TrustLevel, sha256
from ..security.acl import normalize
from ..security.scrub import is_secret_file
from ..text import confusable_skeleton, parse_datetime, safe_resolve_under

USER, AGENT = "USER", "AGENT"

_NOISE = re.compile(
    r"<(system-reminder|command-name|command-message|command-args|local-command-stdout|"
    r"local-command-stderr|local-command-caveat|ide_selection|ide_opened_file|"
    r"user-prompt-submit-hook|ADDITIONAL_METADATA|USER_SETTINGS_CHANGE|SYSTEM_MESSAGE)\b[^>]*>.*?</\1>",
    re.S,
)
_USER_REQ = re.compile(r"<USER_REQUEST>\s*(.*?)\s*</USER_REQUEST>", re.S)
_WS = re.compile(r"[ \t]+")
_BLANKS = re.compile(r"\n{3,}")

TraceParserFn = Callable[[str], tuple[list[str], datetime.datetime | None]]
_PARSERS: dict[str, TraceParserFn] = {}


def register_trace_parser(name: str, fn: TraceParserFn) -> None:
    _PARSERS[name] = fn


def _clean(text: str) -> str:
    text = _NOISE.sub("", text)
    return _BLANKS.sub("\n\n", _WS.sub(" ", text)).strip()


def _short(val: Any, limit: int) -> str:
    s = val if isinstance(val, str) else json.dumps(val, ensure_ascii=False, default=str)
    s = " ".join(s.split())
    return s if len(s) <= limit else s[: limit - 1] + "…"


def _indent_turn(prefix: str, text: str) -> str:
    """Indent embedded newlines so AGENT content can never forge a column-0 `USER:` turn header."""
    return f"{prefix}: " + text.replace("\n", "\n  ")


def _parse_iso(val: Any) -> datetime.datetime | None:
    return parse_datetime(val)


def _blocks(content: Any) -> list[dict[str, Any]]:
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    if isinstance(content, list):
        return [b if isinstance(b, dict) else {"type": "text", "text": str(b)} for b in content]
    return []


def _result_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    return " ".join(str(b.get("text", "")) for b in _blocks(content) if b.get("type") == "text")


def condense_messages(messages: Iterable[Mapping[str, Any]]) -> list[str]:
    turns: list[str] = []
    tool_names: dict[str, str] = {}
    for m in messages:
        role = str(m.get("role", ""))
        if m.get("isMeta") or role == "system":
            continue
        for b in _blocks(m.get("content")):
            kind = b.get("type")
            if kind in ("thinking", "reasoning"):
                continue
            if kind == "text":
                text = _clean(str(b.get("text", "")))
                if text:
                    turns.append(_indent_turn(USER if role == "user" else AGENT, text))
            elif kind in ("tool_use", "toolCall"):
                name = str(b.get("name", "tool"))
                tool_names[str(b.get("id", ""))] = name
                args = b.get("input") if "input" in b else b.get("arguments", {})
                turns.append(f"{AGENT} used {name}: {_short(args, 200)}")
            elif kind in ("tool_result", "toolResult") and (b.get("is_error") or b.get("isError")):
                name = tool_names.get(str(b.get("tool_use_id") or b.get("toolCallId") or ""), "tool")
                turns.append(f"TOOL ERROR ({name}): {_short(_result_text(b.get('content')), 400)}")
        if role in ("tool", "toolResult") and (m.get("is_error") or m.get("isError")):
            turns.append(f"TOOL ERROR: {_short(m.get('content', ''), 400)}")
    return turns


def parse_antigravity(raw: str) -> tuple[list[str], datetime.datetime | None]:
    """Parse Antigravity `transcript.jsonl` (USER_INPUT / PLANNER_RESPONSE / GENERIC errors)."""
    turns: list[str] = []
    started: datetime.datetime | None = None
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(ev, dict):
            continue
        if started is None:
            started = _parse_iso(ev.get("created_at"))
        ev_type = ev.get("type")
        if ev_type == "USER_INPUT":
            content = str(ev.get("content") or "")
            m = _USER_REQ.search(content)
            text = _clean(m.group(1) if m else content)
            if text:
                turns.append(_indent_turn(USER, text))
        elif ev_type == "PLANNER_RESPONSE":
            content = _clean(str(ev.get("content") or ""))
            if content:
                turns.append(_indent_turn(AGENT, content))
            for tc in ev.get("tool_calls") or []:
                if isinstance(tc, dict):
                    turns.append(f"{AGENT} used {tc.get('name', 'tool')}: {_short(tc.get('args', {}), 200)}")
        elif ev_type == "GENERIC":
            content = str(ev.get("content") or "")
            status = str(ev.get("status") or "")
            is_err = status.upper() == "ERROR" or (
                "Command exited with code " in content and "Command exited with code 0" not in content
            )
            if is_err and content.strip():
                turns.append(f"TOOL ERROR: {_short(content, 400)}")
    return turns, started


def parse_claude_code(raw: str) -> tuple[list[str], datetime.datetime | None]:
    """Parse Claude Code session JSONL."""
    messages: list[dict[str, Any]] = []
    started: datetime.datetime | None = None
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(ev, dict) or ev.get("type") not in ("user", "assistant"):
            continue
        if ev.get("isSidechain") or ev.get("isMeta"):
            continue
        msg = ev.get("message") or {}
        if not isinstance(msg, dict):
            continue
        if started is None:
            started = _parse_iso(ev.get("timestamp"))
        messages.append({"role": msg.get("role", ev["type"]), "content": msg.get("content")})
    return condense_messages(messages), started


def parse_omp(raw: str) -> tuple[list[str], datetime.datetime | None]:
    """Parse OMP session JSONL (`type: message` or direct `role`/`content` entries)."""
    messages: list[dict[str, Any]] = []
    started: datetime.datetime | None = None
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(ev, dict):
            continue
        if started is None:
            started = _parse_iso(ev.get("timestamp") or ev.get("created_at"))
        if ev.get("type") == "message" and isinstance(ev.get("message"), dict):
            messages.append(ev["message"])
        elif "role" in ev:
            messages.append(ev)
    return condense_messages(messages), started


def parse_messages(raw: str) -> tuple[list[str], datetime.datetime | None]:
    stripped = raw.strip()
    if stripped.startswith("["):
        try:
            data = json.loads(stripped)
        except json.JSONDecodeError:
            return [], None
        if isinstance(data, list):
            return condense_messages(m for m in data if isinstance(m, dict)), None
        return [], None
    msgs: list[dict[str, Any]] = []
    started: datetime.datetime | None = None
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(ev, dict):
            if started is None:
                started = _parse_iso(ev.get("timestamp") or ev.get("created_at"))
            msgs.append(ev)
    return condense_messages(msgs), started


register_trace_parser("antigravity", parse_antigravity)
register_trace_parser("claude_code", parse_claude_code)
register_trace_parser("omp", parse_omp)
register_trace_parser("messages", parse_messages)


_AGY_TYPES = frozenset({"USER_INPUT", "PLANNER_RESPONSE", "SYSTEM_MESSAGE", "GENERIC"})
_CLAUDE_META_TYPES = frozenset(
    {"last-prompt", "session-owner", "file-history-snapshot", "queue-operation", "permission-mode", "progress"}
)
_OMP_META_TYPES = frozenset({"title", "session", "model_change", "thinking_level_change", "session_info"})


def parse_transcript(raw: str, fmt: str = "auto") -> tuple[list[str], datetime.datetime | None]:
    """Auto-detect or dispatch transcript parsing across registered parsers.

    Scans up to the first 40 non-empty JSONL lines instead of only line 1 so metadata headers
    (e.g. Claude Code `last-prompt`/`session-owner` or OMP `title`/`model_change`) never cause
    real sessions to fall through as unstructured text.
    """
    if fmt != "auto" and fmt in _PARSERS:
        return _PARSERS[fmt](raw)
    stripped = raw.strip()
    if not stripped:
        return [], None
    if stripped.startswith("["):
        return parse_messages(raw)

    saw_json = False
    saw_role = False
    scanned = 0
    for ln in raw.splitlines():
        ln = ln.strip()
        if not ln:
            continue
        try:
            ev = json.loads(ln)
        except json.JSONDecodeError:
            if not saw_json:
                return [_clean(raw)], None
            continue
        saw_json = True
        scanned += 1
        if isinstance(ev, dict):
            ev_type = ev.get("type")
            if "step_index" in ev or ev_type in _AGY_TYPES:
                return parse_antigravity(raw)
            if ev_type in _CLAUDE_META_TYPES or (
                ev_type in ("user", "assistant", "summary") and ("message" in ev or "sessionId" in ev or "uuid" in ev)
            ):
                return parse_claude_code(raw)
            if ev_type in _OMP_META_TYPES or (ev_type == "message" and isinstance(ev.get("message"), dict)):
                return parse_omp(raw)
            if "role" in ev:
                saw_role = True
        if scanned >= 40:
            break

    if saw_role:
        return parse_messages(raw)
    return [_clean(raw)], None


def speaker_of(quote: str, text: str) -> str | None:
    """Identify whether a quote in a condensed transcript was spoken by USER or AGENT.

    Parses column-0 turn boundaries (since embedded newlines inside turns are indented by two spaces)
    so an AGENT message containing `\\nUSER: ...` can never spoof USER attribution.
    """
    needle = confusable_skeleton(quote)
    if len(needle) < 8:
        return None
    cur_speaker: str | None = None
    cur_lines: list[str] = []

    def _check_turn() -> str | None:
        if cur_speaker is None or not cur_lines:
            return None
        turn_skel = confusable_skeleton(" ".join(cur_lines))
        if needle in turn_skel or (len(needle) > 60 and needle[:60] in turn_skel):
            return cur_speaker
        return None

    for line in text.splitlines():
        if line.startswith(f"{USER}:"):
            if (found := _check_turn()) is not None:
                return found
            cur_speaker = USER
            cur_lines = [line[len(USER) + 1 :]]
        elif line.startswith((f"{AGENT}:", f"{AGENT} used", "TOOL ERROR")):
            if (found := _check_turn()) is not None:
                return found
            cur_speaker = AGENT
            cur_lines = [line]
        else:
            cur_lines.append(line)
    return _check_turn()


def _resolve_trace_subject(rel: str, subject_map: dict[str, str], default: str) -> str:
    for pattern, subj in subject_map.items():
        if fnmatch.fnmatch(rel, pattern) or pattern.lower() in rel.lower():
            return subj
    return default


def scan_traces(
    src: SourceConfig,
    root: Path,
    traces_cfg: TracesConfig,
    *,
    now: datetime.datetime | None = None,
    on_progress: Callable[[int, int, str], None] | None = None,
) -> tuple[list[RawDocument], set[str]]:
    """Scan a directory of agent transcripts, skipping active sessions newer than `idle_minutes`.

    Returns `(docs, active_skipped_doc_ids)` so `run_wake` never treats resumed in-flight sessions
    as deleted documents.
    """
    if not root.exists():
        return [], set()
    now = now or datetime.datetime.now(datetime.UTC)
    cutoff = now - datetime.timedelta(minutes=max(0, traces_cfg.idle_minutes))
    fmt = str(src.options.get("format", "auto"))
    agent_name = str(src.options.get("agent", src.name))
    source_acl = normalize(src.acl)
    docs: list[RawDocument] = []
    active_ids: set[str] = set()
    idle_files: list[tuple[Path, str, str, str, datetime.datetime]] = []

    root_resolved = root.resolve()
    for dirpath, dirs, names in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d not in (".git", "__pycache__", "node_modules"))
        for name in sorted(names):
            if name.startswith(".") or is_secret_file(name):
                continue
            if not name.endswith((".jsonl", ".json")) or name.endswith("_full.jsonl"):
                continue
            path = Path(dirpath, name)
            resolved = safe_resolve_under(path, root_resolved)
            if resolved is None or is_secret_file(path) or is_secret_file(resolved):
                continue
            rel = path.relative_to(root).as_posix()
            session_id = sha256(rel)[:12]
            uri = f"trace:{agent_name}/{session_id}"
            doc_id = "doc_" + sha256(f"{src.name}\0{uri}")[:16]
            try:
                mtime = datetime.datetime.fromtimestamp(resolved.stat().st_mtime, tz=datetime.UTC)
            except OSError:
                continue
            if mtime > cutoff:
                active_ids.add(doc_id)
                continue  # Still active: wait for idle finalization without deleting prior ingest.
            idle_files.append((resolved, rel, session_id, uri, mtime))

    total_traces = len(idle_files)
    for idx, (resolved, rel, session_id, uri, mtime) in enumerate(idle_files, 1):
        if on_progress is not None and (idx == 1 or idx == total_traces or idx % 20 == 0):
            on_progress(idx, total_traces, rel)
        try:
            raw = resolved.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        turns, started = parse_transcript(raw, fmt=fmt)
        if not any(t.startswith(f"{USER}:") for t in turns):
            continue
        text = "\n".join(turns)
        if len(text) > traces_cfg.max_chars:
            text = text[: traces_cfg.max_chars] + "\n[transcript truncated]"
        first_user = next(t for t in turns if t.startswith(f"{USER}:"))[len(USER) + 2 :]
        subj = _resolve_trace_subject(rel, traces_cfg.subject_map, src.subject)
        docs.append(
            RawDocument(
                source=src.name,
                connector="traces",
                uri=uri,
                title=f"{agent_name} session: {_short(first_user, 70)}",
                text=text,
                subject=subj,
                bucket="traces",
                author=agent_name,
                effective_date=started or mtime,
                created_at=started or mtime,
                updated_at=mtime,
                acl=list(source_acl),
                trust=TrustLevel.TRACE,
                distill_mode=DistillMode.REVIEW,
                metadata={"trace_path": rel, "agent": agent_name, "session": session_id},
            )
        )
    return docs, active_ids


def import_claude_mem_db(
    db_path: Path,
    *,
    source_name: str = "claude-mem",
    acl: Sequence[str] = (EVERYONE,),
    subject: str = "general",
    limit: int | None = None,
) -> list[RawDocument]:
    """Read-only importer for frozen `claude-mem` SQLite databases (`observations` & `summaries`)."""
    if not db_path.exists():
        return []
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    source_acl = normalize(list(acl))
    docs: list[RawDocument] = []
    try:
        tables = {str(r[0]) for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        if "observations" in tables:
            cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(observations)").fetchall()}
            sql = "SELECT * FROM observations ORDER BY rowid ASC"
            if limit is not None:
                sql += f" LIMIT {int(limit)}"
            for row in conn.execute(sql).fetchall():
                d = dict(row)
                oid = str(d.get("id", d.get("rowid", sha256(str(d))[:10])))
                title = str(d.get("title") or d.get("type") or f"Observation {oid}").strip()
                parts = [
                    str(d.get(k)).strip()
                    for k in ("subtitle", "narrative", "text", "facts", "content")
                    if k in cols and d.get(k)
                ]
                body = "\n\n".join(p for p in parts if p)
                if not body:
                    continue
                proj = str(d.get("project") or subject).strip() or subject
                ts = _parse_iso(d.get("created_at") or d.get("timestamp"))
                docs.append(
                    RawDocument(
                        source=source_name,
                        connector="traces",
                        uri=f"claude-mem:obs/{oid}",
                        title=title[:120],
                        text=f"{USER}: [imported memory] {title}\n{body}",
                        subject=proj,
                        bucket="traces",
                        author="claude-mem",
                        effective_date=ts,
                        created_at=ts,
                        updated_at=ts,
                        acl=list(source_acl),
                        trust=TrustLevel.TRACE,
                        distill_mode=DistillMode.REVIEW,
                        metadata={"imported_from": "claude-mem", "table": "observations", "obs_id": oid},
                    )
                )
    finally:
        conn.close()
    return docs
