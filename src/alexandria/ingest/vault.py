"""Untouched Markdown vault connector (Alexandria & Obsidian conventions)."""

from __future__ import annotations

import datetime
import fnmatch
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

from ..config import SourceConfig
from ..model import DocLink, LintIssue, RawDocument
from ..security.acl import normalize
from ..security.scrub import is_secret_file
from ..text import parse_datetime, safe_resolve_under
from .lint import (
    PathIndex,
    extract_wikilink_targets,
    lint_scanned_vault,
    place_in_vault,
    split_front_matter,
    strip_code,
    subject_of,
)

# Backward-compatible alias for tests importing `_as_datetime`.
_as_datetime = parse_datetime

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
_H1 = re.compile(r"^#\s+(.+)$", re.M)
_MD_LINK = re.compile(r"(?<!!)\[[^\]]+\]\(([^)#\s]+)")


def _as_datetime(val: Any) -> datetime.datetime | None:
    if isinstance(val, datetime.datetime):
        return val.astimezone(datetime.UTC) if val.tzinfo else val.replace(tzinfo=datetime.UTC)
    if isinstance(val, datetime.date):
        return datetime.datetime(val.year, val.month, val.day, tzinfo=datetime.UTC)
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return None
        try:
            d = datetime.datetime.fromisoformat(s.replace("Z", "+00:00"))
        except ValueError:
            try:
                d0 = datetime.date.fromisoformat(s[:10])
                return datetime.datetime(d0.year, d0.month, d0.day, tzinfo=datetime.UTC)
            except ValueError:
                return None
        return d.astimezone(datetime.UTC) if d.tzinfo else d.replace(tzinfo=datetime.UTC)
    return None


def _git_last_commit_map(root: Path) -> dict[str, datetime.datetime]:
    """Single git log call mapping vault-relative path -> latest commit timestamp (supports subdirs & non-ASCII)."""
    git = shutil.which("git")
    if git is None:
        return {}
    top_proc = subprocess.run(  # noqa: S603
        [git, "rev-parse", "--show-toplevel"],
        cwd=root,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    if top_proc.returncode != 0:
        return {}
    git_root = Path(top_proc.stdout.strip()).resolve()
    root_resolved = root.resolve()
    try:
        prefix = root_resolved.relative_to(git_root).as_posix()
    except ValueError:
        return {}
    prefix_slash = "" if prefix in ("", ".") else prefix + "/"

    proc = subprocess.run(  # noqa: S603
        [git, "-c", "core.quotePath=false", "log", "--format=COMMIT %aI", "--name-only", "--", "."],
        cwd=root,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    if proc.returncode != 0:
        return {}
    out: dict[str, datetime.datetime] = {}
    cur: datetime.datetime | None = None
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("COMMIT "):
            cur = _as_datetime(line[7:])
        elif cur is not None:
            rel = line[len(prefix_slash) :] if prefix_slash and line.startswith(prefix_slash) else line
            if rel not in out:
                out[rel] = cur
    return out


def _title_for(fm: dict[str, Any], body: str, path: Path) -> str:
    if fm.get("title"):
        return str(fm["title"]).strip()
    m = _H1.search(body)
    if m:
        return m.group(1).strip()
    return path.stem.replace("-", " ").replace("_", " ").strip()


def _normalize_author(val: Any) -> str | None:
    if val is None:
        return None
    items = val if isinstance(val, list) else [val]
    cleaned: list[str] = []
    for item in items:
        if item is None:
            continue
        s = str(item).strip()
        if s.startswith("[[") and s.endswith("]]"):
            s = s[2:-2].split("|", 1)[-1].strip()
        if s:
            cleaned.append(s)
    return ", ".join(cleaned) if cleaned else None


def _ignored(rel: str, patterns: list[str]) -> bool:
    return any(fnmatch.fnmatch(rel, p) or fnmatch.fnmatch(Path(rel).name, p) for p in patterns)


def scan_vault(
    src: SourceConfig,
    root: Path,
    *,
    today: datetime.date | None = None,
) -> tuple[list[RawDocument], list[DocLink], list[LintIssue]]:
    """Read a Markdown vault without mutating any file. Returns `(docs, links, lint_issues)`."""
    if not root.exists():
        return [], [], []

    git_dates = _git_last_commit_map(root)
    root_resolved = root.resolve()
    all_rels: list[str] = []
    mtimes: dict[str, float] = {}
    md_files: list[tuple[Path, str]] = []

    for dirpath, dirs, names in os.walk(root):
        dirs[:] = [d for d in sorted(dirs) if d not in _SKIP_DIRS and not d.startswith(".") and not d.startswith("_")]
        for name in sorted(names):
            if name.startswith(".") or is_secret_file(name):
                continue
            path = Path(dirpath, name)
            resolved = safe_resolve_under(path, root_resolved)
            if resolved is None or is_secret_file(path) or is_secret_file(resolved):
                continue
            rel = path.relative_to(root).as_posix()
            if _ignored(rel, src.ignore):
                continue
            try:
                mtimes[rel] = resolved.stat().st_mtime
            except OSError:
                continue
            all_rels.append(rel)
            if path.suffix.lower() in {".md", ".markdown"}:
                md_files.append((resolved, rel))

    path_index = PathIndex(all_rels)
    source_acl = normalize(src.acl)
    docs: list[RawDocument] = []
    lint_docs: list[tuple[str, str, dict[str, Any]]] = []
    uri_to_doc_id: dict[str, str] = {}
    raw_texts: dict[str, tuple[str, str]] = {}  # rel -> (doc_id, body)

    for path, rel in md_files:
        try:
            raw = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        fm, body = split_front_matter(raw)
        lint_docs.append((rel, raw, fm))
        # Deliberately strip any `acl` from front matter: a note may never widen its own access.
        safe_fm = {k: v for k, v in fm.items() if str(k).lower() != "acl"}

        bucket_opt, _ = place_in_vault(rel, src.nested_projects)
        bucket = bucket_opt or "other"
        subj = src.subject if src.subject_mode == "fixed" else subject_of(rel, src.subject)

        mtime = datetime.datetime.fromtimestamp(mtimes[rel], tz=datetime.UTC)
        fm_date = _as_datetime(safe_fm.get("date") or safe_fm.get("updated"))
        git_dt = git_dates.get(rel)

        # Bucket-aware effective date for the Date guard:
        # - records/ and plans/ use front-matter date (fallback mtime)
        # - living reference/ pages use git last-commit date or mtime
        if bucket in ("records", "plans"):
            effective_date = fm_date or mtime
        elif bucket == "reference":
            effective_date = git_dt or mtime
        else:
            effective_date = fm_date or git_dt or mtime

        superseded_by_raw = str(safe_fm.get("superseded_by") or "").strip()
        superseded_by = None if superseded_by_raw.lower() in ("", "none") else superseded_by_raw
        supersedes_raw = str(safe_fm.get("supersedes") or "").strip()
        supersedes = None if supersedes_raw.lower() in ("", "none") else supersedes_raw

        doc_status = str(safe_fm.get("status") or "").strip() or None
        if superseded_by and doc_status != "superseded":
            doc_status = "superseded"

        contested = safe_fm.get("contested") is True or str(safe_fm.get("contested", "")).lower() == "true"
        is_frozen = any(rel == f or rel.startswith(f.rstrip("/") + "/") for f in src.frozen)

        distill_mode = src.resolve_distill_mode(
            bucket=bucket,
            rel_path=rel,
            superseded=bool(superseded_by) or doc_status == "superseded",
            archived=doc_status == "archived",
            contested=contested,
            frozen=is_frozen,
        )

        review_after_val = safe_fm.get("review_after")
        review_after = (
            review_after_val.isoformat()
            if isinstance(review_after_val, datetime.date)
            else (str(review_after_val).strip() or None if review_after_val else None)
        )

        doc = RawDocument(
            source=src.name,
            connector="vault",
            uri=rel,
            title=_title_for(safe_fm, body, path),
            text=body.strip(),
            subject=subj,
            topic=str(safe_fm.get("topic")).strip() if safe_fm.get("topic") else None,
            bucket=bucket,
            doc_kind=str(safe_fm.get("kind")).strip() if safe_fm.get("kind") else None,
            doc_status=doc_status,
            superseded_by=superseded_by,
            supersedes=supersedes,
            review_after=review_after,
            contested=contested,
            author=_normalize_author(safe_fm.get("author")),
            effective_date=effective_date,
            created_at=fm_date or mtime,
            updated_at=mtime,
            acl=list(source_acl),
            trust=src.resolved_trust(),
            distill_mode=distill_mode,
            front_matter=safe_fm,
            metadata={"frozen": is_frozen},
        )
        docs.append(doc)
        uri_to_doc_id[rel] = doc.id
        raw_texts[rel] = (doc.id, body)

    # Extract wikilinks & relative Markdown links
    links: list[DocLink] = []
    for rel, (doc_id, body) in raw_texts.items():
        for target in extract_wikilink_targets(body):
            matches = path_index.resolve(target, rel)
            resolved_uri = next(iter(matches)) if len(matches) == 1 else None
            links.append(
                DocLink(
                    source_doc_id=doc_id,
                    source_uri=rel,
                    target_raw=target,
                    target_doc_id=uri_to_doc_id.get(resolved_uri) if resolved_uri else None,
                    target_uri=resolved_uri,
                    link_type="wikilink",
                )
            )
        prose = strip_code(body)
        seen_md: set[str] = set()
        for m in _MD_LINK.finditer(prose):
            href = m.group(1).strip()
            if not href or href.startswith(("http://", "https://", "mailto:", "#")):
                continue
            if href in seen_md:
                continue
            seen_md.add(href)
            matches = path_index.resolve(href, rel)
            resolved_uri = next(iter(matches)) if len(matches) == 1 else None
            links.append(
                DocLink(
                    source_doc_id=doc_id,
                    source_uri=rel,
                    target_raw=href,
                    target_doc_id=uri_to_doc_id.get(resolved_uri) if resolved_uri else None,
                    target_uri=resolved_uri,
                    link_type="markdown",
                )
            )

    issues = lint_scanned_vault(
        lint_docs,
        mtimes,
        path_index,
        root=root,
        source_name=src.name,
        profile=src.lint_profile,
        review_days=src.review_days,
        inbox_days=src.inbox_days,
        frozen=src.frozen,
        nested_projects=src.nested_projects,
        today=today,
    )
    return docs, links, issues
