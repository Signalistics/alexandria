"""Portable exports: Open Knowledge Format (OKF v0.3), Agent Skills, and dream Q&A JSONL."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

from .model import EVERYONE, UnitKind, UnitStatus, utcnow
from .security.acl import normalize, visible

if TYPE_CHECKING:
    from .app import App

_SLUG = re.compile(r"[^a-z0-9-]+")


def _slugify(text: str) -> str:
    s = _SLUG.sub("-", text.strip().lower().replace(" ", "-")).strip("-")
    return re.sub(r"-{2,}", "-", s)[:60] or "skill"


def export_okf(
    app: App,
    out_dir: Path,
    *,
    groups: Sequence[str] = (EVERYONE,),
    include_history: bool = False,
) -> dict[str, Any]:
    """Export visible distilled units as an Open Knowledge Format (OKF v0.3) JSON bundle."""
    out_dir.mkdir(parents=True, exist_ok=True)
    statuses = [UnitStatus.ACTIVE.value]
    if include_history:
        statuses.extend([UnitStatus.SUPERSEDED.value, UnitStatus.ARCHIVED.value])
    units = [u for u in app.index.list_units(statuses=statuses) if visible(u.acl, groups)]
    items = []
    for u in units:
        events = []
        if u.verified_by and u.last_verified:
            events.append(
                {
                    "type": "verified",
                    "actor": f"human:{u.verified_by}",
                    "timestamp": u.last_verified.isoformat(),
                }
            )
        items.append(
            {
                "id": u.id,
                "kind": u.kind.value,
                "title": u.title,
                "body": u.body,
                "subject": u.subject,
                "topics": u.topics,
                "status": "deprecated" if u.status != UnitStatus.ACTIVE else "active",
                "superseded_by": u.superseded_by,
                "acl": u.acl,
                "generated_by": u.generated_by,
                "sources": [s.model_dump(mode="json") for s in u.sources],
                "events": events,
                "updated_at": u.updated_at.isoformat(),
            }
        )
    bundle = {
        "okf_version": "0.3",
        "name": app.cfg.name,
        "exported_at": utcnow().isoformat(),
        "count": len(items),
        "units": items,
    }
    target = out_dir / "okf-bundle.json"
    target.write_text(json.dumps(bundle, indent=2, ensure_ascii=False), encoding="utf-8")
    return {"path": str(target), "units": len(items)}


def export_skills(
    app: App,
    out_dir: Path,
    *,
    groups: Sequence[str] = (EVERYONE,),
) -> dict[str, Any]:
    """Export active visible `procedure` units as standard Agent Skills (`<slug>/SKILL.md`)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    procs = [
        u
        for u in app.index.list_units(kinds=[UnitKind.PROCEDURE.value], statuses=[UnitStatus.ACTIVE.value])
        if visible(u.acl, groups)
    ]
    written = 0
    used_slugs: set[str] = set()
    for u in procs:
        base_slug = _slugify(f"{u.subject}-{u.title}")
        slug = base_slug
        n = 2
        while slug in used_slugs:
            slug = f"{base_slug[:55]}-{n}"
            n += 1
        used_slugs.add(slug)
        skill_dir = out_dir / slug
        skill_dir.mkdir(parents=True, exist_ok=True)
        sources_md = "\n".join(f"- {s.title or s.uri} (`{s.uri}`)" for s in u.sources[:5])
        front = yaml.safe_dump({"name": slug, "description": u.title}, sort_keys=False, allow_unicode=True)
        content = f"---\n{front}---\n\n# {u.title}\n\n{u.body.strip()}\n" + (
            f"\n## Sources\n\n{sources_md}\n" if sources_md else ""
        )
        (skill_dir / "SKILL.md").write_text(content, encoding="utf-8")
        written += 1
    return {"path": str(out_dir), "skills": written}


def export_dream(app: App, out_path: Path) -> dict[str, Any]:
    """Export Q&A JSONL for future weight consolidation.

    Strictly `everyone`-visible active units and their probes ONLY, because model weights cannot
    enforce access control.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    active_public = {
        u.id: u
        for u in app.index.list_units(statuses=[UnitStatus.ACTIVE.value])
        if normalize(u.acl) == [EVERYONE] and u.kind != UnitKind.BRIEF
    }
    rows: list[dict[str, Any]] = []
    seen_units: set[str] = set()

    for p in app.index.active_probes():
        u = active_public.get(p.unit_id)
        if u is None:
            continue
        seen_units.add(u.id)
        rows.append(
            {
                "unit_id": u.id,
                "subject": u.subject,
                "messages": [
                    {"role": "user", "content": p.question},
                    {"role": "assistant", "content": p.answer},
                ],
            }
        )

    for uid, u in sorted(active_public.items()):
        if uid in seen_units:
            continue
        rows.append(
            {
                "unit_id": u.id,
                "subject": u.subject,
                "messages": [
                    {"role": "user", "content": f"What is documented about {u.title} ({u.subject})?"},
                    {"role": "assistant", "content": u.body},
                ],
            }
        )

    with out_path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return {"path": str(out_path), "examples": len(rows)}
