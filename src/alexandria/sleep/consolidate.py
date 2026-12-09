"""Sleep stage 3 — consolidation with date, ACL, and number-preservation guards.

Adapted from Santhosraj/distill (MIT).
"""

from __future__ import annotations

import datetime
import json
import threading
from typing import TYPE_CHECKING, Any

from ..model import (
    ADMIN,
    Candidate,
    Change,
    DistillMode,
    KnowledgeUnit,
    Op,
    SourceRef,
    TrustLevel,
    UnitKind,
    UnitStatus,
    utcnow,
)
from ..security import acl as acl_mod
from ..store.embed import Vector
from ..store.vectors import SearchFilters
from ..text import extract_numbers
from .corroboration import shares_ancestry
from .prompts import CONSOLIDATE_SYSTEM, consolidation_schema

if TYPE_CHECKING:
    from ..app import App


def _merge_sources(a: list[SourceRef], b: list[SourceRef]) -> list[SourceRef]:
    out = list(a)
    by_chunk: dict[str, int] = {}
    seen_uri_quote: set[tuple[str, str]] = set()
    for idx, s in enumerate(out):
        if s.chunk_id:
            by_chunk.setdefault(s.chunk_id, idx)
        else:
            seen_uri_quote.add((s.uri, s.quote))
    for s in b:
        if s.chunk_id:
            existing_idx = by_chunk.get(s.chunk_id)
            if existing_idx is not None:
                if len(s.quote) > len(out[existing_idx].quote):
                    out[existing_idx] = s
                continue
            by_chunk[s.chunk_id] = len(out)
            out.append(s)
        else:
            key = (s.uri, s.quote)
            if key not in seen_uri_quote:
                seen_uri_quote.add(key)
                out.append(s)
    return out


def _lost_numbers(candidate: str, merged: str) -> list[str]:
    have = set(extract_numbers(merged))
    return [n for n in extract_numbers(candidate) if n not in have]


def _union(a: list[str], b: list[str]) -> list[str]:
    return list(dict.fromkeys([*a, *b]))


def _fmt_date(d: datetime.datetime | None) -> str | None:
    return d.strftime("%Y-%m-%d") if d is not None else None


class Consolidator:
    def __init__(self, app: App, run_id: str) -> None:
        self.app = app
        self.run_id = run_id
        self._lock = threading.RLock()
        self.working: dict[str, KnowledgeUnit] = {}
        self.vectors: dict[str, Vector] = {}
        self.pending_owner: dict[str, str] = {}

    def current(self, unit_id: str) -> KnowledgeUnit | None:
        with self._lock:
            u = self.working.get(unit_id)
        return u if u is not None else self.app.index.get_unit(unit_id)

    def related(
        self,
        cand: Candidate,
        *,
        qv: Vector | None = None,
    ) -> list[tuple[KnowledgeUnit, float]]:
        cfg = self.app.cfg.sleep
        if qv is None:
            qv = self.app.embedder.embed([f"{cand.title}\n{cand.body}"])[0]
        scored: dict[str, float] = {}
        # Prefer same-subject candidates first to avoid noisy cross-project comparisons & prompt bloat.
        same_hits = self.app.vectors.search(
            "unit",
            qv,
            [ADMIN],
            limit=cfg.similar_k * 3,
            min_similarity=cfg.similarity_floor,
            filters=SearchFilters(layer="units", subject=cand.subject),
        )
        for h in same_hits:
            scored[h.id] = h.similarity
        cross_floor = max(cfg.similarity_floor, cfg.merge_similarity + 0.25, 0.55)
        if len(scored) < cfg.similar_k:
            for h in self.app.vectors.search(
                "unit",
                qv,
                [ADMIN],
                limit=cfg.similar_k * 2,
                min_similarity=cross_floor,
                filters=SearchFilters(layer="units"),
            ):
                scored[h.id] = max(scored.get(h.id, -1.0), h.similarity)
        with self._lock:
            working_snap = dict(self.working)
            vec_snap = dict(self.vectors)
        for uid, vec in vec_snap.items():
            u_work = working_snap.get(uid)
            sim_val = float(vec @ qv)
            min_req = cfg.similarity_floor if (u_work is not None and u_work.subject == cand.subject) else cross_floor
            if sim_val >= min_req:
                scored[uid] = max(scored.get(uid, -1.0), sim_val)
        if cand.target_hint:
            scored[cand.target_hint] = 1.0

        ranked = [
            (uid, sim)
            for uid, sim in sorted(scored.items(), key=lambda kv: -kv[1])
            if sim >= cfg.similarity_floor or uid == cand.target_hint
        ]
        missing = [uid for uid, _ in ranked if uid not in working_snap]
        fetched = self.app.index.units_by_id(missing) if missing else {}

        out: list[tuple[KnowledgeUnit, float]] = []
        for uid, sim in ranked:
            u = working_snap.get(uid) or fetched.get(uid)
            if u is None or u.status != UnitStatus.ACTIVE or u.kind == UnitKind.BRIEF:
                continue
            # Strict cross-ACL isolation: never feed a narrower/disjoint unit into a candidate's LLM prompt.
            if not (acl_mod.covers(u.acl, cand.acl) or acl_mod.same_audience(u.acl, cand.acl)):
                continue
            out.append((u, sim))
            if len(out) >= cfg.similar_k:
                break
        return out

    def record(self, change: Change) -> None:
        u = change.unit
        pending = change.needs_review and change.op != Op.NOOP
        with self._lock:
            if change.op in (Op.ADD, Op.MERGE, Op.UPDATE, Op.SUPERSEDE) and u is not None:
                self._put(u)
                if pending:
                    self.pending_owner[u.id] = change.id
            if change.op == Op.SUPERSEDE and u is not None:
                for tid in change.target_ids:
                    old = self.current(tid)
                    if old is not None:
                        self._put(old.model_copy(update={"status": UnitStatus.SUPERSEDED, "superseded_by": u.id}))
                        if pending:
                            self.pending_owner[tid] = change.id

    def _put(self, u: KnowledgeUnit) -> None:
        vec = self.app.embedder.embed([u.embed_text()])[0]
        with self._lock:
            self.working[u.id] = u
            self.vectors[u.id] = vec

    def _change(
        self,
        op: Op,
        unit: KnowledgeUnit | None,
        cand: Candidate,
        targets: list[KnowledgeUnit],
        rationale: str,
        confidence: float,
    ) -> Change:
        c = Change(
            run_id=self.run_id,
            op=op,
            unit=unit,
            target_ids=[t.id for t in targets],
            target_versions={t.id: t.version for t in targets},
            rationale=rationale,
            confidence=confidence,
            signal_id=cand.from_signal,
            quarantine=cand.quarantine,
            distill_mode=cand.distill_mode,
        )
        if cand.quarantine:
            c.rationale = (
                "QUARANTINED: source contains text addressed to AI systems (possible prompt injection). " + c.rationale
            )
        with self._lock:
            for t in targets:
                owner = self.pending_owner.get(t.id)
                if owner is not None:
                    c.depends_on = owner
                    break
        return c

    def related_cutoff(
        self,
        cand_subject: str,
        other_subject: str,
        related: list[tuple[KnowledgeUnit, float]],
    ) -> float:
        """Minimum cosine similarity needed for a new unit to enter `cand`'s top-k `related` set."""
        cfg = self.app.cfg.sleep
        cross_floor = max(cfg.similarity_floor, cfg.merge_similarity + 0.25, 0.55)
        base_floor = cfg.similarity_floor if cand_subject == other_subject else cross_floor
        if len(related) >= cfg.similar_k:
            return max(base_floor, min(sim for _, sim in related))
        return base_floor

    def snapshot_versions(
        self,
        related: list[tuple[KnowledgeUnit, float]],
    ) -> dict[str, tuple[int, UnitStatus]]:
        return {u.id: (u.version, u.status) for u, _ in related}

    def pick_independent_wave(
        self,
        pending: list[tuple[Candidate, Vector]],
        max_width: int,
    ) -> tuple[
        list[tuple[Candidate, Vector, list[tuple[KnowledgeUnit, float]]]],
        list[tuple[Candidate, Vector]],
    ]:
        """Select up to `max_width` non-conflicting candidates while preserving causal order.

        Two candidates conflict if one could plausibly displace a slot in the other's top-k
        `related` list, share the same top retrieved unit, or share an explicit `target_hint`.
        """
        wave: list[tuple[Candidate, Vector, list[tuple[KnowledgeUnit, float]]]] = []
        wave_top1: list[str | None] = []
        wave_ids: list[set[str]] = []
        deferred: list[tuple[Candidate, Vector]] = []
        deferred_meta: list[tuple[Candidate, Vector, str | None, set[str]]] = []
        llm_slots = 0

        def _conflicts(
            cand_a: Candidate,
            qv_a: Vector,
            top1_a: str | None,
            ids_a: set[str],
            cand_b: Candidate,
            qv_b: Vector,
            rel_b: list[tuple[KnowledgeUnit, float]],
            top1_b: str | None,
            ids_b: set[str],
        ) -> bool:
            if cand_a.target_hint and (cand_a.target_hint == cand_b.target_hint or cand_a.target_hint in ids_b):
                return True
            if cand_b.target_hint and cand_b.target_hint in ids_a:
                return True
            if top1_a is not None and top1_a == top1_b:
                return True
            sim = float(qv_a @ qv_b)
            return sim >= self.related_cutoff(cand_b.subject, cand_a.subject, rel_b)

        for idx, (cand, qv) in enumerate(pending):
            if llm_slots >= max_width:
                deferred.extend(pending[idx:])
                break
            rel = self.related(cand, qv=qv)
            top1 = rel[0][0].id if rel else None
            rel_ids = {u.id for u, _ in rel}

            blocked = any(
                _conflicts(wc, wv, wt1, wids, cand, qv, rel, top1, rel_ids)
                for (wc, wv, _wrel), wt1, wids in zip(wave, wave_top1, wave_ids, strict=True)
            ) or any(
                _conflicts(dc, dv, dt1, dids, cand, qv, rel, top1, rel_ids)
                for dc, dv, dt1, dids in deferred_meta
            )
            if blocked:
                deferred.append((cand, qv))
                deferred_meta.append((cand, qv, top1, rel_ids))
                continue

            wave.append((cand, qv, rel))
            wave_top1.append(top1)
            wave_ids.append(rel_ids)
            if rel:
                llm_slots += 1

        return wave, deferred

    def has_wave_conflict(
        self,
        cand: Candidate,
        qv: Vector,
        related: list[tuple[KnowledgeUnit, float]],
        snap_versions: dict[str, tuple[int, UnitStatus]],
        wave_recorded: list[tuple[KnowledgeUnit, Vector]],
    ) -> bool:
        """Exact commit-time serializability check for a candidate decided concurrently in a wave."""
        for uid, (ver, status) in snap_versions.items():
            cur = self.current(uid)
            if cur is None or cur.version != ver or cur.status != status:
                return True
        for new_u, new_vec in wave_recorded:
            if new_u.status != UnitStatus.ACTIVE or new_u.kind == UnitKind.BRIEF:
                continue
            if not (acl_mod.covers(new_u.acl, cand.acl) or acl_mod.same_audience(new_u.acl, cand.acl)):
                continue
            if float(new_vec @ qv) >= self.related_cutoff(cand.subject, new_u.subject, related):
                return True
        return False

    def decide(
        self,
        cand: Candidate,
        *,
        cancel_event: threading.Event | None = None,
        related: list[tuple[KnowledgeUnit, float]] | None = None,
    ) -> Change:
        if related is None:
            related = self.related(cand)
        if not related:
            return self._change(Op.ADD, cand.to_unit(), cand, [], "nothing similar in distilled store", cand.confidence)

        payload = {
            "candidate": {
                "kind": cand.kind.value,
                "subject": cand.subject,
                "title": cand.title,
                "body": cand.body,
                "evidence_date": _fmt_date(cand.newest_date()),
                "sources": [s.title or s.uri for s in cand.sources],
            },
            "existing": [
                {
                    "id": u.id,
                    "kind": u.kind.value,
                    "subject": u.subject,
                    "title": u.title,
                    "body": u.body,
                    "evidence_date": _fmt_date(u.newest_source_date()),
                    "n_sources": len(u.sources),
                    "similarity": round(sim, 3),
                }
                for u, sim in related
            ],
        }
        by_id = {u.id: u for u, _ in related}
        llm_kw: dict[str, Any] = {}
        if cancel_event is not None:
            llm_kw["cancel_event"] = cancel_event
        out = self.app.llm.json(
            "strong",
            CONSOLIDATE_SYSTEM.format(name=self.app.cfg.name),
            json.dumps(payload, indent=1, ensure_ascii=False),
            consolidation_schema(list(by_id)),
            purpose="consolidate",
            **llm_kw,
        )
        op = Op(out.op)
        targets = [by_id[t] for t in dict.fromkeys(out.target_ids) if t in by_id]
        target_id_set = {t.id for t in targets}
        # Validated premise dependencies: only retrieved visible units, never self-referencing targets.
        inferred_deps = [
            dep_id
            for dep_id in dict.fromkeys(getattr(out, "depends_on", []) or [])
            if dep_id in by_id and dep_id not in target_id_set
        ][:6]
        rationale = out.rationale.strip()
        conf = min(1.0, max(0.0, out.confidence)) * 0.5 + cand.confidence * 0.5
        sim_of = {u.id: s for u, s in related}

        def _cand_unit() -> KnowledgeUnit:
            u = cand.to_unit()
            merged_deps = [d for d in _union(u.depends_on, inferred_deps) if d != u.id]
            return u.model_copy(update={"depends_on": merged_deps}) if merged_deps != u.depends_on else u

        if op in (Op.MERGE, Op.UPDATE) and not targets:
            return self._change(
                Op.ADD,
                _cand_unit(),
                cand,
                [],
                f"model chose {op.value} without naming a target; kept separate. {rationale}",
                conf,
            )
        if op in (Op.SUPERSEDE, Op.CONTRADICT) and not targets:
            targets = [related[0][0]]
            rationale = f"(target inferred: most similar unit) {rationale}"
            conf *= 0.8
        if op in (Op.MERGE, Op.UPDATE):
            floor = self.app.cfg.sleep.merge_similarity
            if sim_of.get(targets[0].id, 0.0) < floor:
                return self._change(
                    Op.ADD,
                    _cand_unit(),
                    cand,
                    [],
                    f"similarity {sim_of.get(targets[0].id, 0.0):.2f} < {floor}; kept separate. {rationale}",
                    conf,
                )
        if op == Op.NOOP:
            draft = cand.to_unit().model_copy(update={"status": UnitStatus.DRAFT})
            return self._change(Op.NOOP, draft, cand, targets, rationale, conf)
        if op == Op.ADD:
            return self._change(Op.ADD, _cand_unit(), cand, [], rationale, conf)

        target = targets[0]

        # 1. Audience / ACL guard FIRST across ALL targets: never leak or widen/narrow visibility.
        if any(not acl_mod.same_audience(t.acl, cand.acl) for t in targets):
            if op == Op.MERGE and acl_mod.covers(target.acl, cand.acl):
                draft = cand.to_unit().model_copy(update={"status": UnitStatus.DRAFT})
                return self._change(
                    Op.NOOP,
                    draft,
                    cand,
                    [target],
                    f"already known to a wider audience via {target.id}",
                    conf,
                )
            if op in (Op.MERGE, Op.UPDATE):
                return self._change(
                    Op.ADD,
                    cand.to_unit(),
                    cand,
                    [],
                    f"related to {target.id} but different audience; kept separate. {rationale}",
                    conf,
                )
            op = Op.CONTRADICT
            rationale = f"audiences differ from target(s); needs human decision. {rationale}"

        # 2. Date guard across ALL targets: older evidence never overwrites or supersedes newer units.
        cand_date = cand.newest_date()
        newer_targets = [
            t
            for t in targets
            if cand_date is not None and (ud := t.newest_source_date()) is not None and cand_date < ud
        ]
        if newer_targets:
            newest = max(newer_targets, key=lambda t: t.newest_source_date() or cand_date)  # type: ignore[arg-type]
            if op in (Op.SUPERSEDE, Op.CONTRADICT, Op.UPDATE) or (op == Op.MERGE and (out.body or "").strip()):
                hist = cand.to_unit().model_copy(update={"status": UnitStatus.SUPERSEDED, "superseded_by": newest.id})
                return self._change(
                    Op.ADD,
                    hist,
                    cand,
                    [],
                    f"historical: evidence ({_fmt_date(cand_date)}) predates current unit {newest.id} "
                    f"({_fmt_date(newest.newest_source_date())}); filed as superseded. {rationale}",
                    conf,
                )

        now = utcnow()
        if op in (Op.MERGE, Op.UPDATE):
            body = (out.body or "").strip() or target.body
            if op == Op.UPDATE and not (out.body or "").strip():
                op = Op.MERGE
            lost_cand = _lost_numbers(cand.body, body)
            lost_target = _lost_numbers(target.body, body)
            if lost_cand or lost_target:
                dropped_list = list(dict.fromkeys([*lost_cand, *lost_target]))
                return self._change(
                    Op.ADD,
                    cand.to_unit(),
                    cand,
                    [],
                    f"merging into {target.id} would drop {', '.join(dropped_list)}; kept separate. {rationale}",
                    conf,
                )
            cand_doc_ids = {s.doc_id for s in cand.sources if s.doc_id}
            target_internal_doc_ids = {s.doc_id for s in target.sources if s.doc_id and s.trust == TrustLevel.INTERNAL}
            is_same_internal_doc = (
                bool(cand_doc_ids)
                and cand.distill_mode == DistillMode.AUTO
                and all(s.trust == TrustLevel.INTERNAL for s in cand.sources)
                and cand_doc_ids.issubset(target_internal_doc_ids)
            )
            with self._lock:
                working_snap = dict(self.working)
            shared_nodes, anc_overflow = shares_ancestry(self.app, cand, target, working=working_snap)
            has_non_author_overlap = anc_overflow or any(not n.startswith("author:") for n in shared_nodes)
            has_untrusted_source = any(s.trust != TrustLevel.INTERNAL for s in cand.sources)
            is_non_independent = has_non_author_overlap or (has_untrusted_source and bool(shared_nodes))
            # Multi-chunk refinement from the same internal AUTO document is not an echo-chamber attack:
            # keep confidence unboosted, but avoid false-positive shared_ancestry review spam.
            flag_shared_ancestry = is_non_independent and (anc_overflow or not is_same_internal_doc)
            merge_rationale = rationale
            if flag_shared_ancestry:
                anc_preview = ", ".join(shared_nodes[:4])
                merge_rationale = (
                    f"non-independent corroboration (shared ancestry: {anc_preview}); held for review. {rationale}"
                )
            merged_deps = [
                d for d in _union(target.depends_on, _union(cand.depends_on, inferred_deps)) if d != target.id
            ]
            unit = target.model_copy(
                update={
                    "title": (out.title or "").strip() or target.title if op == Op.UPDATE else target.title,
                    "body": body,
                    "sources": _merge_sources(target.sources, cand.sources),
                    "topics": _union(target.topics, cand.topics)[:5],
                    "entities": _union(target.entities, cand.entities)[:15],
                    "depends_on": merged_deps,
                    "confidence": (
                        target.confidence if is_non_independent else max(target.confidence, cand.confidence)
                    ),
                    "dirty": False,
                    "dirty_reason": None,
                    "version": target.version + 1,
                    "updated_at": now,
                    "generated_by": (
                        self.app.llm.model_id("strong", "consolidate")
                        if (out.body or "").strip()
                        else target.generated_by
                    ),
                }
            )
            chg = self._change(op, unit, cand, [target], merge_rationale, conf)
            if flag_shared_ancestry:
                chg.shared_ancestry = True
            if is_same_internal_doc and not flag_shared_ancestry:
                chg.same_doc_refinement = True
            return chg

        # SUPERSEDE or CONTRADICT
        challenger = _cand_unit()
        if out.title and out.title.strip():
            challenger.title = out.title.strip()
        if op == Op.SUPERSEDE:
            challenger.supersedes = [t.id for t in targets]
            return self._change(Op.SUPERSEDE, challenger, cand, targets, rationale, conf)
        challenger.status = UnitStatus.DRAFT
        return self._change(Op.CONTRADICT, challenger, cand, [target], rationale, conf)
