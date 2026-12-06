"""Built-in read-only vault upkeep checker (`obsidian`, `alexandria`, or `off` profiles).

Never writes, moves, or deletes any file in a user's vault.
"""

from __future__ import annotations

import collections
import contextlib
import datetime
import fnmatch
import os
import posixpath
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml

from ..model import LintIssue
from ..security.scrub import is_secret_file
from ..text import safe_resolve_under

_SKIP_DIRS = {
    ".git",
    ".obsidian",
    "node_modules",
    "__pycache__",
    ".venv",
    "venv",
    ".pytest_cache",
    ".ruff_cache",
}

KINDS = ("design", "plan", "decision", "changelog", "audit", "journal", "pickup", "research")
STATUSES = ("in-flight", "shipped", "parked", "abandoned")
FRONT_MATTER_KEYS = ("topic", "status", "date", "kind", "summary")
BUCKETS = ("inbox", "plans", "reference", "records", "assets")
FRONT_MATTER_BUCKETS = ("plans", "records")

WIKILINK = re.compile(r"\[\[([^\[\]]+)\]\]")
FENCE = re.compile(r" {0,3}(`{3,}|~{3,})")
INLINE_CODE = re.compile(r"`[^`\n]*`")
NOT_A_LINK = re.compile(r'^[\s:]|[$"=]')
_FM_RE = re.compile(r"^---\s*\n(.*?)\n---\s*(?:\n|$)", re.S)


def split_front_matter(text: str) -> tuple[dict[str, Any], str]:
    """Return `(front_matter_dict, body_without_front_matter)`."""
    if not text.startswith("---"):
        return {}, text
    m = _FM_RE.match(text)
    if not m:
        return {}, text
    try:
        parsed = yaml.safe_load(m.group(1)) or {}
    except yaml.YAMLError:
        return {}, text
    return (parsed if isinstance(parsed, dict) else {}), text[m.end() :]


def strip_code(text: str) -> str:
    """Remove fenced and inline code so code samples aren't parsed as wikilinks."""
    lines: list[str] = []
    fence: str | None = None
    for line in text.splitlines():
        marker = FENCE.match(line)
        if fence is None and marker:
            fence = marker.group(1)
        elif fence is not None:
            if marker and marker.group(1)[0] == fence[0] and len(marker.group(1)) >= len(fence):
                fence = None
        else:
            lines.append(INLINE_CODE.sub("", line))
    return "\n".join(lines)


def link_target(inner: str) -> str:
    """Extract the file target from inside `[[...]]`, before `|alias` or `#heading`."""
    return inner.split("|")[0].split("#")[0].rstrip("\\").strip()


def extract_wikilink_targets(text: str) -> list[str]:
    """Return deduplicated wikilink file targets from non-code Markdown prose."""
    inners = (m.group(1) for m in WIKILINK.finditer(strip_code(text)))
    targets = [link_target(inner) for inner in inners if not NOT_A_LINK.search(inner)]
    return list(dict.fromkeys(t for t in targets if t))


class PathIndex:
    """Obsidian-compatible shortest-path resolver for vault files."""

    def __init__(self, paths: Sequence[str]) -> None:
        self.paths: dict[str, str] = {}
        self.names: dict[str, set[str]] = collections.defaultdict(set)
        for path in paths:
            low = path.lower()
            for key in {low, low.removesuffix(".md")}:
                self.paths[key] = path
                self.names[posixpath.basename(key)].add(path)

    def resolve(self, target: str, source: str) -> set[str]:
        t = target.strip().lower()
        beside = posixpath.normpath(posixpath.join(posixpath.dirname(source.lower()), t))
        for key in (beside, t.lstrip("/")):
            if key in self.paths:
                return {self.paths[key]}
        if "/" not in t:
            return set(self.names.get(t, set()))
        return {path for key, path in self.paths.items() if key.endswith("/" + t)}


def place_in_vault(rel: str, nested_projects: Sequence[str] = ()) -> tuple[str | None, list[str]]:
    parts = rel.split("/")
    if len(parts) > 1 and parts[0] in BUCKETS:
        return parts[0], parts[1:]
    depth = 2 if "/".join(parts[:2]) in nested_projects else 1
    if len(parts) > depth + 1 and parts[depth] in BUCKETS:
        return parts[depth], parts[depth + 1 :]
    return None, []


def subject_of(rel: str, default: str = "general") -> str:
    return rel.split("/")[0] if "/" in rel else default


def _is_frozen(rel: str, frozen: Sequence[str]) -> bool:
    return any(rel == f or rel.startswith(f.rstrip("/") + "/") for f in frozen)


def _needs_front_matter(rel: str, nested_projects: Sequence[str]) -> bool:
    bucket, inside = place_in_vault(rel, nested_projects)
    if bucket not in FRONT_MATTER_BUCKETS or inside[-1] == "README.md":
        return False
    return not (bucket == "records" and len(inside) > 1 and inside[0] == "ledgers")


def _needs_review(rel: str, frozen: Sequence[str], nested_projects: Sequence[str]) -> bool:
    bucket, inside = place_in_vault(rel, nested_projects)
    if bucket != "reference" or inside[-1] == "README.md":
        return False
    return not _is_frozen(rel, frozen)


def _fm_str(fm: dict[str, Any], key: str) -> str:
    val = fm.get(key)
    if val is None:
        return ""
    if isinstance(val, datetime.date):
        return val.isoformat()
    return str(val).strip()


def _named_files(index: PathIndex, value: str, source: str, root: Path | None) -> set[str]:
    m = WIKILINK.fullmatch(value)
    target = link_target(m.group(1)) if m else value
    p = Path(target)
    if target.startswith("~/"):
        p = p.expanduser()
    if p.is_absolute() and root is not None:
        with contextlib.suppress(ValueError):
            target = p.relative_to(root).as_posix()
    return index.resolve(target, source)


def lint_scanned_vault(
    docs: Sequence[tuple[str, str, dict[str, Any]]],
    mtimes: dict[str, float],
    index: PathIndex,
    *,
    root: Path | None = None,
    source_name: str = "vault",
    profile: str = "obsidian",
    review_days: int = 90,
    inbox_days: int = 7,
    frozen: Sequence[str] = (),
    nested_projects: Sequence[str] = (),
    today: datetime.date | None = None,
) -> list[LintIssue]:
    """Run read-only vault upkeep checks on already-scanned vault files (single-pass reuse)."""
    if profile == "off":
        return []
    today = today or datetime.date.today()
    issues: list[LintIssue] = []

    def add(check: str, rel: str, msg: str) -> None:
        issues.append(
            LintIssue(
                source=source_name,
                check=check,
                path=rel,
                message=msg,
                subject=subject_of(rel),
            )
        )

    # 1. Wikilinks (both obsidian and alexandria profiles)
    for rel, text, _ in docs:
        for target in extract_wikilink_targets(text):
            matches = index.resolve(target, rel)
            if not matches:
                add("links", rel, f"[[{target}]] points at no file")
            elif len(matches) > 1:
                add(
                    "links",
                    rel,
                    f"[[{target}]] is ambiguous ({', '.join(sorted(matches))})",
                )

    # 2. Contested flag (both profiles)
    for rel, _, fm in docs:
        if fm.get("contested") is True or str(fm.get("contested", "")).lower() == "true":
            add("contested", rel, "marked contested; needs human resolution")

    # 3. Review clock (explicit review_after in obsidian; + 90-day reference clock in alexandria)
    for rel, _, fm in docs:
        val = _fm_str(fm, "review_after")
        if val:
            try:
                due = datetime.date.fromisoformat(val[:10])
            except ValueError:
                add("review", rel, f"review_after is not a date: {val}")
                continue
            if due < today:
                add("review", rel, f"review was due {due.isoformat()}")
            continue
        if profile == "alexandria" and _needs_review(rel, frozen, nested_projects) and rel in mtimes:
            age = (today - datetime.date.fromtimestamp(mtimes[rel])).days
            if age > review_days:
                add(
                    "review",
                    rel,
                    f"not changed in {age} days; reference pages are reviewed every {review_days}",
                )

    if profile != "alexandria":
        return sorted(issues, key=lambda i: (i.check, i.path))

    # 4. Front matter, status, kind (alexandria profile)
    for rel, _, fm in docs:
        if not _needs_front_matter(rel, nested_projects):
            continue
        if not fm:
            add("front-matter", rel, "no front matter")
            continue
        missing = [k for k in FRONT_MATTER_KEYS if not _fm_str(fm, k)]
        if missing:
            add("front-matter", rel, "front matter is missing " + ", ".join(missing))
        status = _fm_str(fm, "status")
        if status and status not in STATUSES:
            add("status", rel, f"status is {status!r}; use one of {', '.join(STATUSES)}")
        kind = _fm_str(fm, "kind")
        if kind and kind not in KINDS:
            add("kind", rel, f"kind is {kind!r}; use one of {', '.join(KINDS)}")

    # 5. Two-way supersedes / superseded_by (alexandria profile)
    by_path = {rel: fm for rel, _, fm in docs}

    def named(rel: str, key: str) -> set[str] | None:
        val = _fm_str(by_path[rel], key)
        if not val or val.lower() == "none":
            return None
        return _named_files(index, val, rel, root)

    for rel, _, fm in docs:
        for key, inverse in (("supersedes", "superseded_by"), ("superseded_by", "supersedes")):
            files = named(rel, key)
            if files is None:
                continue
            if len(files) != 1:
                detail = (
                    "could be " + " or ".join(sorted(files)) + "; write the path"
                    if files
                    else "names no file in the vault"
                )
                add("supersede", rel, f"{key} {detail}: {_fm_str(fm, key)}")
                continue
            [other] = files
            if other not in by_path or named(other, inverse) == {rel}:
                continue
            if key == "supersedes":
                add(
                    "supersede",
                    other,
                    f"replaced by {rel}; add superseded_by to the front matter",
                )
            else:
                add(
                    "supersede",
                    rel,
                    f"superseded_by {_fm_str(fm, key)}, but that file does not say it supersedes this one",
                )

    # 6. Stuck inbox files (alexandria profile)
    for rel, mtime in mtimes.items():
        bucket, inside = place_in_vault(rel, nested_projects)
        if bucket != "inbox" or not inside or inside[-1] == "README.md":
            continue
        age = (today - datetime.date.fromtimestamp(mtime)).days
        if age > inbox_days:
            add("inbox", rel, f"in the inbox {age} days")

    return sorted(issues, key=lambda i: (i.check, i.path))


def lint_vault(
    root: Path,
    *,
    source_name: str = "vault",
    profile: str = "obsidian",
    review_days: int = 90,
    inbox_days: int = 7,
    frozen: Sequence[str] = (),
    nested_projects: Sequence[str] = (),
    ignore: Sequence[str] = (),
    today: datetime.date | None = None,
) -> list[LintIssue]:
    """Run read-only vault upkeep checks according to `profile` (`obsidian`, `alexandria`, `off`)."""
    if profile == "off" or not root.exists():
        return []
    root_resolved = root.resolve()
    docs: list[tuple[str, str, dict[str, Any]]] = []
    mtimes: dict[str, float] = {}

    for dirpath, dirs, names in os.walk(root):
        dirs[:] = [d for d in dirs if d not in _SKIP_DIRS and not d.startswith(".") and not d.startswith("_")]
        for name in names:
            if name.startswith("."):
                continue
            path = Path(dirpath, name)
            if is_secret_file(path):
                continue
            resolved = safe_resolve_under(path, root_resolved)
            if resolved is None or is_secret_file(resolved):
                continue
            rel = path.relative_to(root).as_posix()
            if any(fnmatch.fnmatch(rel, p) or fnmatch.fnmatch(name, p) for p in ignore):
                continue
            try:
                mtimes[rel] = resolved.stat().st_mtime
            except OSError:
                continue
            if name.endswith(".md"):
                try:
                    text = resolved.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    continue
                fm, _ = split_front_matter(text)
                docs.append((rel, text, fm))

    return lint_scanned_vault(
        docs,
        mtimes,
        PathIndex(list(mtimes.keys())),
        root=root,
        source_name=source_name,
        profile=profile,
        review_days=review_days,
        inbox_days=inbox_days,
        frozen=frozen,
        nested_projects=nested_projects,
        today=today,
    )
