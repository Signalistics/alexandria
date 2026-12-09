"""Push-only external document drops (`<data_dir>/drops/`) with SHA-256 drift detection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import yaml

from ..model import EVERYONE, DistillMode, RawDocument, TrustLevel, new_id, sha256, utcnow
from ..security.acl import normalize
from ..text import normalize_uri, validate_http_url
from .wake import WakeReport, _ingest_document, _scrub_document

if TYPE_CHECKING:
    from ..app import App


@dataclass
class DropResult:
    doc_id: str
    uri: str
    status: str  # "created" | "unchanged" | "updated"
    drift_detected: bool
    dirty_units_marked: int
    secrets_redacted: int


def save_drop(
    app: App,
    *,
    text: str,
    title: str | None = None,
    source_url: str | None = None,
    subject: str = "general",
    acl: list[str] | None = None,
    reporter: str = "anonymous",
) -> DropResult:
    """Store an external capture under `<data_dir>/drops/`, index immediately, and flag drift."""
    drops_dir = app.data_dir / "drops"
    drops_dir.mkdir(parents=True, exist_ok=True)
    now = utcnow()

    norm_acl = normalize(acl or [EVERYONE])
    clean_url = validate_http_url(source_url)
    if clean_url:
        canon_url = normalize_uri(clean_url)
        key = sha256(f"{canon_url}\0{','.join(norm_acl)}")[:16]
    else:
        key = new_id("drop")
    rel_uri = f"drops/{key}.md"
    doc_title = (title or "").strip() or (clean_url if clean_url else f"Drop {key}")
    body_sha = sha256(text.strip())

    fm = {
        "title": doc_title,
        "source_url": clean_url,
        "ingested_at": now.isoformat(),
        "sha256": body_sha,
        "trust": TrustLevel.EXTERNAL.value,
        "reporter": reporter,
        "subject": subject,
    }
    doc = RawDocument(
        source="drops",
        connector="drops",
        uri=rel_uri,
        title=doc_title,
        text=text.strip(),
        subject=subject,
        bucket="drops",
        author=reporter,
        effective_date=now,
        created_at=now,
        updated_at=now,
        acl=norm_acl,
        trust=TrustLevel.EXTERNAL,
        distill_mode=DistillMode.REVIEW,
        front_matter={k: v for k, v in fm.items() if v is not None},
    )

    clean_doc, redacted = _scrub_document(doc)
    with app.lock():
        existing = app.index.get_document(clean_doc.id)
        if existing is not None:
            prev_sha = existing.front_matter.get("sha256")
            if (
                prev_sha == body_sha
                and existing.title == clean_doc.title
                and existing.subject == clean_doc.subject
                and existing.acl == clean_doc.acl
            ):
                return DropResult(
                    doc_id=clean_doc.id,
                    uri=rel_uri,
                    status="unchanged",
                    drift_detected=False,
                    dirty_units_marked=0,
                    secrets_redacted=0,
                )

        front = yaml.safe_dump(clean_doc.front_matter, sort_keys=False, allow_unicode=True)
        (drops_dir / f"{key}.md").write_text(
            f"---\n{front}---\n\n{clean_doc.text}\n",
            encoding="utf-8",
        )
        rep = WakeReport()
        _ingest_document(app, clean_doc, rep)
        dirty = app.index.mark_units_dirty_for_doc(clean_doc.id, new_hash=clean_doc.content_hash)
        if dirty:
            app.vectors.set_units_dirty(dirty, dirty=True)

    return DropResult(
        doc_id=clean_doc.id,
        uri=rel_uri,
        status="updated" if existing is not None else "created",
        drift_detected=existing is not None,
        dirty_units_marked=len(dirty),
        secrets_redacted=redacted,
    )


def delete_drop(
    app: App,
    *,
    source_url: str,
    acl: list[str] | None = None,
) -> dict[str, Any]:
    """Remove a previously dropped document by canonical source_url and dirty any citing Layer 2 units."""
    clean_url = validate_http_url(source_url)
    if not clean_url:
        raise ValueError("source_url is required")
    norm_acl = normalize(acl or [EVERYONE])
    canon_url = normalize_uri(clean_url)
    key = sha256(f"{canon_url}\0{','.join(norm_acl)}")[:16]
    rel_uri = f"drops/{key}.md"
    doc_id = "doc_" + sha256(f"drops\0{rel_uri}")[:16]
    drop_file = app.data_dir / "drops" / f"{key}.md"

    with app.lock():
        existing = app.index.get_document(doc_id)
        if existing is None:
            return {"deleted": False, "doc_id": doc_id, "dirty_units_marked": 0}
        chunk_ids = app.index.mark_document_deleted(doc_id)
        if chunk_ids:
            app.vectors.delete("chunk", chunk_ids)
        dirty = app.index.mark_units_dirty_for_doc(doc_id, new_hash=None)
        if dirty:
            app.vectors.set_units_dirty(dirty, dirty=True)
        if drop_file.exists():
            drop_file.unlink()
    return {"deleted": True, "doc_id": doc_id, "dirty_units_marked": len(dirty)}
