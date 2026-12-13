"""Untouched general document & intake folder connector (MD, TXT, RST, PDF, DOCX, HTML).

Hardened against symlink escapes, zip-bombs in `.docx`, heading-level OOM, PDF page-bombs,
and quadratic HTML script/style regex ReDoS.
"""

from __future__ import annotations

import datetime
import fnmatch
import logging
import os
import re
import zipfile
from collections.abc import Callable
from html.parser import HTMLParser
from pathlib import Path

from ..config import SourceConfig
from ..model import RawDocument
from ..security.acl import normalize
from ..security.scrub import is_secret_file
from ..text import parse_datetime, safe_resolve_under
from .lint import split_front_matter, subject_of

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
_MAX_DOCX_MEMBERS = 500
_MAX_DOCX_UNCOMPRESSED = 50 * 1024 * 1024
_MAX_DOCX_RATIO = 100.0
_MAX_PDF_PAGES = 500
_MAX_EXTRACTED_CHARS = 2_000_000


def _matches_any(rel: str, name: str, patterns: list[str]) -> bool:
    for pat in patterns:
        if pat.startswith("**/"):
            rest = pat[3:]
            if fnmatch.fnmatch(name, rest) or fnmatch.fnmatch(rel, rest) or fnmatch.fnmatch(rel, pat):
                return True
        elif fnmatch.fnmatch(rel, pat) or fnmatch.fnmatch(name, pat):
            return True
    return False


class _LinearHTMLTextParser(HTMLParser):
    """Linear O(N) HTML-to-text extractor (immune to quadratic unclosed-tag regex ReDoS)."""

    _BLOCK_TAGS = frozenset({"br", "p", "div", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "section", "article"})

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._in_title = False
        self.title_parts: list[str] = []
        self.body_parts: list[str] = []
        self._chars = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in ("script", "style"):
            self._skip_depth += 1
        elif t == "title":
            self._in_title = True
        elif t in self._BLOCK_TAGS and self._skip_depth == 0:
            self.body_parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in ("script", "style") and self._skip_depth > 0:
            self._skip_depth -= 1
        elif t == "title":
            self._in_title = False
        elif t in self._BLOCK_TAGS and self._skip_depth == 0:
            self.body_parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0 or self._chars >= _MAX_EXTRACTED_CHARS:
            return
        if self._in_title:
            self.title_parts.append(data)
        chunk = data[: _MAX_EXTRACTED_CHARS - self._chars]
        self.body_parts.append(chunk)
        self._chars += len(chunk)


def _html_to_text(raw: str) -> tuple[str | None, str]:
    parser = _LinearHTMLTextParser()
    parser.feed(raw)
    parser.close()
    title = "".join(parser.title_parts).strip() or None
    return title, "".join(parser.body_parts).strip()


def _validate_docx_archive(path: Path) -> None:
    """Reject zip-bombs (excessive members, uncompressed size, or compression ratio) before parsing .docx."""
    with zipfile.ZipFile(path, "r") as zf:
        infos = zf.infolist()
        if len(infos) > _MAX_DOCX_MEMBERS:
            raise ValueError(f"docx archive exceeds {_MAX_DOCX_MEMBERS} members")
        total_uncompressed = 0
        total_compressed = 0
        for info in infos:
            total_uncompressed += info.file_size
            total_compressed += max(1, info.compress_size)
            if total_uncompressed > _MAX_DOCX_UNCOMPRESSED:
                raise ValueError("docx uncompressed size exceeds 50 MiB safety limit")
        if total_uncompressed / max(1, total_compressed) > _MAX_DOCX_RATIO and total_uncompressed > 1024 * 1024:
            raise ValueError("docx compression ratio exceeds safety limit")


def read_document_text(path: Path) -> tuple[str | None, dict[str, object], str, datetime.datetime | None]:
    """Extract `(optional_title, front_matter, plain_text, explicit_date)` from a supported document."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        pages: list[str] = []
        total_chars = 0
        for page in reader.pages[:_MAX_PDF_PAGES]:
            chunk = page.extract_text() or ""
            if total_chars + len(chunk) > _MAX_EXTRACTED_CHARS:
                pages.append(chunk[: max(0, _MAX_EXTRACTED_CHARS - total_chars)])
                break
            pages.append(chunk)
            total_chars += len(chunk)
        text = "\n\n".join(pages)
        meta_title = None
        doc_date: datetime.datetime | None = None
        if reader.metadata:
            if reader.metadata.title:
                meta_title = str(reader.metadata.title).strip() or None
            doc_date = parse_datetime(
                getattr(reader.metadata, "modification_date", None) or getattr(reader.metadata, "creation_date", None)
            )
        return meta_title, {}, text.strip(), doc_date

    if suffix == ".docx":
        _validate_docx_archive(path)
        import docx

        d = docx.Document(str(path))
        parts: list[str] = []
        total_chars = 0
        for p in d.paragraphs:
            if total_chars >= _MAX_EXTRACTED_CHARS:
                break
            style = (p.style.name or "") if p.style is not None else ""
            if style.startswith("Heading") and p.text.strip():
                level_raw = style.removeprefix("Heading").strip()
                level = min(6, max(1, int(level_raw))) if level_raw.isdigit() else 2
                line = "#" * level + " " + p.text
                parts.append(line)
                total_chars += len(line)
            elif p.text.strip():
                parts.append(p.text)
                total_chars += len(p.text)
        for table in d.tables:
            if total_chars >= _MAX_EXTRACTED_CHARS:
                break
            for row in table.rows:
                line = " | ".join(cell.text.strip() for cell in row.cells)
                parts.append(line)
                total_chars += len(line)
                if total_chars >= _MAX_EXTRACTED_CHARS:
                    break
        doc_date = parse_datetime(d.core_properties.modified or d.core_properties.created)
        return None, {}, "\n\n".join(parts)[:_MAX_EXTRACTED_CHARS].strip(), doc_date

    raw = path.read_text(encoding="utf-8", errors="replace")[:_MAX_EXTRACTED_CHARS]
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
        doc_date = parse_datetime(safe_fm.get("date") or safe_fm.get("updated"))
        return title, safe_fm, body.strip(), doc_date

    return None, {}, raw.strip(), None


def scan_library(
    src: SourceConfig,
    root: Path,
    *,
    on_progress: Callable[[int, int, str], None] | None = None,
) -> list[RawDocument]:
    """Scan a general library or intake folder read-only (blocking symlink escapes & secret files)."""
    if not root.exists():
        return []
    root_resolved = root.resolve()
    include = src.include or DEFAULT_INCLUDE
    source_acl = normalize(src.acl)
    candidates: list[tuple[Path, Path, str]] = []

    for dirpath, dirs, names in os.walk(root):
        dirs[:] = [d for d in sorted(dirs) if d not in _SKIP_DIRS and not d.startswith(".")]
        for name in sorted(names):
            if name.startswith(".") or is_secret_file(name):
                continue
            path = Path(dirpath, name)
            resolved = safe_resolve_under(path, root_resolved)
            if resolved is None or is_secret_file(path) or is_secret_file(resolved):
                continue
            rel = path.relative_to(root).as_posix()
            if src.ignore and _matches_any(rel, name, src.ignore):
                continue
            if not _matches_any(rel, name, include):
                continue
            candidates.append((resolved, path, rel))

    docs: list[RawDocument] = []
    total_files = len(candidates)
    for idx, (resolved, path, rel) in enumerate(candidates, 1):
        if on_progress is not None and (
            idx == 1 or idx == total_files or idx % 20 == 0 or path.suffix.lower() in {".pdf", ".docx"}
        ):
            on_progress(idx, total_files, rel)
        try:
            title, fm, text, explicit_date = read_document_text(resolved)
        except Exception as exc:
            log.warning("Skipping unreadable document %s: %s", path, exc)
            continue
        if not text:
            continue
        try:
            mtime = datetime.datetime.fromtimestamp(resolved.stat().st_mtime, tz=datetime.UTC)
        except OSError:
            continue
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
