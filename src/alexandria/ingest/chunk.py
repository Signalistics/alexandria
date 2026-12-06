"""Heading-aware Markdown and prose chunking.

Adapted from Santhosraj/distill (MIT) with full heading-stack context (`H1 > H2 > H3`).
"""

from __future__ import annotations

import re

_PARA = re.compile(r"\n\s*\n")
_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")
_HEADING = re.compile(r"^(#{1,6})\s+(.+)$")
_NBSP = "\u00a0"


def normalize_whitespace(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\t", "    ")
    text = "\n".join(line.rstrip(" " + _NBSP) for line in text.split("\n"))
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _pieces(paragraph: str, size: int, overlap: int) -> list[str]:
    if len(paragraph) <= size:
        return [paragraph]
    out: list[str] = []
    buf = ""
    for sent in _SENT.split(paragraph):
        if len(sent) > size:
            if buf:
                out.append(buf)
                buf = ""
            step = max(1, size - overlap)
            out.extend(sent[i : i + size] for i in range(0, len(sent), step))
            continue
        if buf and len(buf) + 1 + len(sent) > size:
            out.append(buf)
            buf = sent
        else:
            buf = f"{buf} {sent}" if buf else sent
    if buf:
        out.append(buf)
    return out


def chunk_markdown(text: str, size: int = 1200, overlap: int = 150) -> list[tuple[str, str | None]]:
    """Split text into `(chunk_text, section_path)` tuples preserving heading hierarchy."""
    text = normalize_whitespace(text)
    if not text:
        return []
    chunks: list[tuple[str, str | None]] = []
    buf = ""
    stack: list[tuple[int, str]] = []
    buf_section: str | None = None

    def current_section() -> str | None:
        return " > ".join(title for _, title in stack) if stack else None

    def flush() -> None:
        nonlocal buf
        if buf.strip():
            prefix = ""
            if buf_section and not buf.lstrip().startswith("#"):
                prefix = f"[section: {buf_section}]\n"
            chunks.append((prefix + buf.strip(), buf_section))
        buf = ""

    for para in _PARA.split(text):
        para = para.strip()
        if not para:
            continue
        first_line = para.splitlines()[0].strip()
        m = _HEADING.match(first_line)
        if m:
            flush()
            level = len(m.group(1))
            title = m.group(2).strip()
            stack = [(lvl, t) for lvl, t in stack if lvl < level]
            stack.append((level, title))
        for piece in _pieces(para, size, overlap):
            if buf and len(buf) + 2 + len(piece) > size:
                flush()
            if not buf:
                buf_section = current_section()
            buf = f"{buf}\n\n{piece}" if buf else piece
    flush()
    return chunks
