"""Untouched general document & intake folder connector (MD, TXT, RST, PDF, DOCX, HTML)."""

from __future__ import annotations

import datetime
import fnmatch
import html
import logging
import os
import re
from pathlib import Path

from ..config import SourceConfig
from ..model import RawDocument
from ..security.acl import normalize
from ..security.scrub import is_secret_file
from .lint import split_front_matter, subject_of
from .vault import _as_datetime

log = logging.getLogger(__name__)

DEFAULT_INCLUDE = [
    "**/*.md",
    "**/*.markdown",
    "**/*.txt",
    "**/*.rst",
    "**/*.pdf",
    "**/*.docx",
    "**/*.html",
    "**/*.htm",
]

_SKIP_DIRS = {
    ".git",
    "node_modules",
    "__pycache__",
    ".venv",
    "venv",
    "dist",
    "build",
    ".next",
    ".cache",
    ".pytest_cache",
    ".ruff_cache",
    "target",
}

_H1 = re.compile(r"^#\s+(.+)$", re.M)
_HTML_TITLE = re.compile(r"(?is)<title[^>]*>(.*?)</title>")


def _matches_any(rel: str, name: str, patterns: list[str]) -> bool:
    for pat in patterns:
        if pat.startswith("**/"):
            rest = pat[3:]
            if fnmatch.fnmatch(name, rest) or fnmatch.fnmatch(rel, rest) or fnmatch.fnmatch(rel, pat):
                return True
        elif fnmatch.fnmatch(rel, pat) or fnmatch.fnmatch(name, pat):
            return True
    return False


def _html_to_text(raw: str) -> tuple[str | None, str]:
    title_match = _HTML_TITLE.search(raw)
    title = html.unescape(title_match.group(1)).strip() if title_match else None
    cleaned = re.sub(r"(?is)<(script|style).*?</\1>", " ", raw)
    cleaned = re.sub(r"(?i)<br\s*/?>|</p>|</div>|</h\d>|</li>|</tr>", "\n", cleaned)
    cleaned = re.sub(r"(?s)<[^>]+>", " ", cleaned)
    return title, html.unescape(cleaned)


def read_document_text(path: Path) -> tuple[str | None, dict[str, object], str, datetime.datetime | None]:
    """Extract `(optional_title, front_matter, plain_text, explicit_date)` from a supported document."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        text = "\n\n".join((page.extract_text() or "") for page in reader.pages)
        meta_title = None
        doc_date: datetime.datetime | None = None
        if reader.metadata:
            if reader.metadata.title:
                meta_title = str(reader.metadata.title).strip() or None
            doc_date = _as_datetime(
                getattr(reader.metadata, "modification_date", None)
                or getattr(reader.metadata, "creation_date", None)
            )
        return meta_title, {}, text.strip(), doc_date

    if suffix == ".docx":
        import docx

        d = docx.Document(str(path))
        parts: list[str] = []
        for p in d.paragraphs:
            style = (p.style.name or "") if p.style is not None else ""
            if style.startswith("Heading") and p.text.strip():
                level = style.removeprefix("Heading").strip()
                parts.append("#" * (int(level) if level.isdigit() else 2) + " " + p.text)
            elif p.text.strip():
                parts.append(p.text)
        for table in d.tables:
            for row in table.rows:
                parts.append(" | ".join(cell.text.strip() for cell in row.cells))
        doc_date = _as_datetime(d.core_properties.modified or d.core_properties.created)
        return None, {}, "\n\n".join(parts).strip(), doc_date

    raw = path.read_text(encoding="utf-8", errors="replace")
    if suffix in {".html", ".htm"}:
        title, text = _html_to_text(raw)
        return title, {}, text.strip(), None

    if suffix in {".md", ".markdown"}:
        fm, body = split_front_matter(raw)
        safe_fm = {k: v for k, v in fm.items() if str(k).lower() != "acl"}
        title = str(safe_fm["title"]).strip() if safe_fm.get("title") else None
        if not title:
            m = _H1.search(body)
            if m:
                title = m.group(1).strip()
        doc_date = _as_datetime(safe_fm.get("date") or safe_fm.get("updated"))
        return title, safe_fm, body.strip(), doc_date

    return None, {}, raw.strip(), None


def scan_library(src: SourceConfig, root: Path) -> list[RawDocument]:
    """Scan a general library or intake folder read-only."""
    if not root.exists():
        return []
    include = src.include or DEFAULT_INCLUDE
    source_acl = normalize(src.acl)
    docs: list[RawDocument] = []

    for dirpath, dirs, names in os.walk(root):
        dirs[:] = [d for d in sorted(dirs) if d not in _SKIP_DIRS and not d.startswith(".")]
        for name in sorted(names):
            if name.startswith(".") or is_secret_file(name):
                continue
            path = Path(dirpath, name)
            rel = path.relative_to(root).as_posix()
            if src.ignore and _matches_any(rel, name, src.ignore):
                continue
            if not _matches_any(rel, name, include):
                continue
            try:
                title, fm, text, explicit_date = read_document_text(path)
            except Exception as exc:
                log.warning("Skipping unreadable document %s: %s", path, exc)
                continue
            if not text:
                continue
            mtime = datetime.datetime.fromtimestamp(path.stat().st_mtime, tz=datetime.UTC)
            effective_date = explicit_date or mtime
            subj = src.subject if src.subject_mode == "fixed" else subject_of(rel, src.subject)
            distill_mode = src.resolve_distill_mode(bucket="library", rel_path=rel)
            docs.append(
                RawDocument(
                    source=src.name,
                    connector="library",
                    uri=rel,
                    title=title or path.stem.replace("-", " ").replace("_", " ").strip(),
                    text=text,
                    subject=subj,
                    topic=str(fm.get("topic")).strip() if fm.get("topic") else None,
                    bucket="library",
                    author=str(fm.get("author")).strip() if fm.get("author") else None,
                    effective_date=effective_date,
                    created_at=explicit_date or mtime,
                    updated_at=mtime,
                    acl=list(source_acl),
                    trust=src.resolved_trust(),
                    distill_mode=distill_mode,
                    front_matter=fm,
                )
            )
    return docs
