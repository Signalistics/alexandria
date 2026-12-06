"""SQLite metadata, FTS5 full-text search, reverse citation dirty-index, signals, keys, and cache."""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from ..model import (
    Caller,
    Change,
    ChangeStatus,
    Chunk,
    DistillMode,
    DocLink,
    KnowledgeUnit,
    LintIssue,
    Probe,
    RawDocument,
    Role,
    Signal,
    SignalKind,
    SignalStatus,
    TrustLevel,
    utcnow,
)
from ..security.acl import visible
from ..security.auth import normalize_caller_groups
from .embed import Vector

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta(
  key TEXT PRIMARY KEY,
  value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS documents(
  id TEXT PRIMARY KEY,
  source TEXT NOT NULL,
  connector TEXT NOT NULL,
  uri TEXT NOT NULL,
  title TEXT NOT NULL,
  subject TEXT NOT NULL,
  topic TEXT,
  bucket TEXT NOT NULL,
  doc_kind TEXT,
  doc_status TEXT,
  superseded_by TEXT,
  supersedes TEXT,
  review_after TEXT,
  contested INTEGER NOT NULL DEFAULT 0,
  author TEXT,
  effective_date TEXT,
  created_at TEXT,
  updated_at TEXT,
  content_hash TEXT NOT NULL,
  acl TEXT NOT NULL,
  trust TEXT NOT NULL,
  distill_mode TEXT NOT NULL,
  text TEXT NOT NULL,
  front_matter TEXT NOT NULL,
  metadata TEXT NOT NULL,
  deleted INTEGER NOT NULL DEFAULT 0,
  ingested_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS documents_source ON documents(source);
CREATE INDEX IF NOT EXISTS documents_subject ON documents(subject);

CREATE TABLE IF NOT EXISTS chunks(
  id TEXT PRIMARY KEY,
  doc_id TEXT NOT NULL,
  ord INTEGER NOT NULL,
  text TEXT NOT NULL,
  section TEXT,
  acl TEXT NOT NULL,
  subject TEXT NOT NULL,
  topic TEXT,
  bucket TEXT NOT NULL,
  doc_title TEXT NOT NULL,
  doc_uri TEXT NOT NULL,
  source TEXT NOT NULL,
  connector TEXT NOT NULL,
  trust TEXT NOT NULL,
  distill_mode TEXT NOT NULL,
  doc_status TEXT,
  superseded_by TEXT,
  review_after TEXT,
  author TEXT,
  effective_date TEXT,
  quarantine INTEGER NOT NULL DEFAULT 0,
  consolidated INTEGER NOT NULL DEFAULT 0,
  embedding BLOB
);
CREATE INDEX IF NOT EXISTS chunks_doc ON chunks(doc_id);
CREATE INDEX IF NOT EXISTS chunks_subject ON chunks(subject);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
  doc_title, section, text, tokenize='porter unicode61'
);

CREATE TABLE IF NOT EXISTS doc_links(
  source_doc_id TEXT NOT NULL,
  source_uri TEXT NOT NULL,
  target_raw TEXT NOT NULL,
  target_doc_id TEXT,
  target_uri TEXT,
  link_type TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS doc_links_src ON doc_links(source_doc_id);
CREATE INDEX IF NOT EXISTS doc_links_dst ON doc_links(target_doc_id);

CREATE TABLE IF NOT EXISTS lint_issues(
  source TEXT NOT NULL,
  check_name TEXT NOT NULL,
  path TEXT NOT NULL,
  message TEXT NOT NULL,
  subject TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS lint_issues_source ON lint_issues(source);

CREATE TABLE IF NOT EXISTS units(
  id TEXT PRIMARY KEY,
  kind TEXT NOT NULL,
  title TEXT NOT NULL,
  subject TEXT NOT NULL,
  topics TEXT NOT NULL,
  status TEXT NOT NULL,
  dirty INTEGER NOT NULL DEFAULT 0,
  acl TEXT NOT NULL,
  version INTEGER NOT NULL,
  updated_at TEXT NOT NULL,
  data TEXT NOT NULL,
  embedding BLOB
);
CREATE INDEX IF NOT EXISTS units_status ON units(status);
CREATE INDEX IF NOT EXISTS units_subject ON units(subject);
CREATE VIRTUAL TABLE IF NOT EXISTS units_fts USING fts5(
  title, body, subject, topics, tokenize='porter unicode61'
);

CREATE TABLE IF NOT EXISTS unit_citations(
  unit_id TEXT NOT NULL,
  doc_id TEXT NOT NULL,
  doc_hash TEXT NOT NULL,
  chunk_id TEXT
);
CREATE INDEX IF NOT EXISTS unit_citations_doc ON unit_citations(doc_id);
CREATE INDEX IF NOT EXISTS unit_citations_unit ON unit_citations(unit_id);

CREATE TABLE IF NOT EXISTS signals(
  id TEXT PRIMARY KEY,
  kind TEXT NOT NULL,
  status TEXT NOT NULL,
  created_at TEXT NOT NULL,
  data TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS signals_status ON signals(status);

CREATE TABLE IF NOT EXISTS api_keys(
  id TEXT PRIMARY KEY,
  name TEXT NOT NULL,
  key_hash TEXT NOT NULL UNIQUE,
  groups TEXT NOT NULL,
  role TEXT NOT NULL,
  created_at TEXT NOT NULL,
  revoked INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS llm_cache(
  key TEXT PRIMARY KEY,
  model TEXT NOT NULL,
  response TEXT NOT NULL,
  created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS llm_usage(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  ts TEXT NOT NULL,
  model TEXT NOT NULL,
  purpose TEXT NOT NULL,
  prompt_tokens INTEGER,
  completion_tokens INTEGER,
  latency_ms INTEGER,
  cached INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS answers(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  ts TEXT NOT NULL,
  caller TEXT NOT NULL,
  question TEXT NOT NULL,
  n_context INTEGER NOT NULL,
  n_citations INTEGER NOT NULL,
  answered INTEGER NOT NULL,
  latency_ms INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS call_log(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  ts TEXT NOT NULL,
  caller TEXT NOT NULL,
  action TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS changes(
  id TEXT PRIMARY KEY,
  run_id TEXT NOT NULL,
  op TEXT NOT NULL,
  status TEXT NOT NULL,
  needs_review INTEGER NOT NULL,
  depends_on TEXT,
  created_at TEXT NOT NULL,
  data TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS changes_status ON changes(status);
CREATE INDEX IF NOT EXISTS changes_run ON changes(run_id);

CREATE TABLE IF NOT EXISTS sleep_runs(
  id TEXT PRIMARY KEY,
  started_at TEXT NOT NULL,
  finished_at TEXT,
  status TEXT NOT NULL,
  stats TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS probes(
  id TEXT PRIMARY KEY,
  unit_id TEXT NOT NULL,
  unit_version INTEGER NOT NULL,
  question TEXT NOT NULL,
  answer TEXT NOT NULL,
  created_at TEXT NOT NULL,
  active INTEGER NOT NULL DEFAULT 1
);
CREATE INDEX IF NOT EXISTS probes_unit ON probes(unit_id);

CREATE TABLE IF NOT EXISTS probe_results(
  run_id TEXT NOT NULL,
  probe_id TEXT NOT NULL,
  passed INTEGER NOT NULL,
  ts TEXT NOT NULL,
  detail TEXT
);
CREATE INDEX IF NOT EXISTS probe_results_probe ON probe_results(probe_id);

CREATE TABLE IF NOT EXISTS unit_usage(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  ts TEXT NOT NULL,
  caller TEXT NOT NULL,
  unit_id TEXT NOT NULL,
  event TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS unit_usage_ts ON unit_usage(ts);
"""


def _vec_to_blob(vec: Vector | None) -> bytes | None:
    if vec is None:
        return None
    return np.asarray(vec, dtype=np.float32).tobytes()


def _blob_to_vec(blob: bytes | None) -> Vector | None:
    if not blob:
        return None
    return np.frombuffer(blob, dtype=np.float32).copy()


def _parse_dt(val: str | None) -> datetime | None:
    return datetime.fromisoformat(val) if val else None


class Index:
    """Thread-safe SQLite store for documents, chunks, links, lint, distilled units, and signals."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._conn.executescript(SCHEMA)
        self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    @contextmanager
    def tx(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            try:
                yield self._conn
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise

    # -- meta ---------------------------------------------------------------------------------

    def get_meta(self, key: str) -> str | None:
        with self._lock:
            row = self._conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
            return str(row["value"]) if row else None

    def set_meta(self, key: str, value: str) -> None:
        with self.tx() as conn:
            conn.execute(
                "INSERT INTO meta(key, value) VALUES(?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (key, value),
            )

    # -- documents & chunks -------------------------------------------------------------------

    def document_hashes(self, source: str) -> dict[str, str]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, content_hash FROM documents WHERE source=? AND deleted=0",
                (source,),
            ).fetchall()
            return {str(r["id"]): str(r["content_hash"]) for r in rows}

    def upsert_document(self, doc: RawDocument) -> None:
        with self.tx() as conn:
            conn.execute(
                """
                INSERT INTO documents(
                  id, source, connector, uri, title, subject, topic, bucket, doc_kind, doc_status,
                  superseded_by, supersedes, review_after, contested, author, effective_date,
                  created_at, updated_at, content_hash, acl, trust, distill_mode, text,
                  front_matter, metadata, deleted, ingested_at
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,0,?)
                ON CONFLICT(id) DO UPDATE SET
                  source=excluded.source, connector=excluded.connector, uri=excluded.uri,
                  title=excluded.title, subject=excluded.subject, topic=excluded.topic,
                  bucket=excluded.bucket, doc_kind=excluded.doc_kind, doc_status=excluded.doc_status,
                  superseded_by=excluded.superseded_by, supersedes=excluded.supersedes,
                  review_after=excluded.review_after, contested=excluded.contested,
                  author=excluded.author, effective_date=excluded.effective_date,
                  created_at=excluded.created_at, updated_at=excluded.updated_at,
                  content_hash=excluded.content_hash, acl=excluded.acl, trust=excluded.trust,
                  distill_mode=excluded.distill_mode, text=excluded.text,
                  front_matter=excluded.front_matter, metadata=excluded.metadata,
                  deleted=0, ingested_at=excluded.ingested_at
                """,
                (
                    doc.id,
                    doc.source,
                    doc.connector,
                    doc.uri,
                    doc.title,
                    doc.subject,
                    doc.topic,
                    doc.bucket,
                    doc.doc_kind,
                    doc.doc_status,
                    doc.superseded_by,
                    doc.supersedes,
                    doc.review_after,
                    int(doc.contested),
                    doc.author,
                    doc.effective_date.isoformat() if doc.effective_date else None,
                    doc.created_at.isoformat() if doc.created_at else None,
                    doc.updated_at.isoformat() if doc.updated_at else None,
                    doc.content_hash,
                    json.dumps(doc.acl),
                    doc.trust.value,
                    doc.distill_mode.value,
                    doc.text,
                    json.dumps(doc.front_matter, default=str),
                    json.dumps(doc.metadata, default=str),
                    utcnow().isoformat(),
                ),
            )

    def mark_document_deleted(self, doc_id: str) -> list[str]:
        """Mark a document deleted, remove its chunks/FTS rows, and return deleted chunk IDs."""
        with self.tx() as conn:
            rows = conn.execute("SELECT rowid, id FROM chunks WHERE doc_id=?", (doc_id,)).fetchall()
            chunk_ids = [str(r["id"]) for r in rows]
            for r in rows:
                conn.execute("DELETE FROM chunks_fts WHERE rowid=?", (r["rowid"],))
            conn.execute("DELETE FROM chunks WHERE doc_id=?", (doc_id,))
            conn.execute("DELETE FROM doc_links WHERE source_doc_id=?", (doc_id,))
            conn.execute("UPDATE documents SET deleted=1 WHERE id=?", (doc_id,))
            return chunk_ids

    def replace_doc_chunks(
        self,
        doc_id: str,
        chunks: Sequence[Chunk],
        embeddings: Sequence[Vector],
    ) -> list[str]:
        """Replace all chunks for `doc_id` atomically and return previously stored chunk IDs."""
        with self.tx() as conn:
            old_rows = conn.execute("SELECT rowid, id FROM chunks WHERE doc_id=?", (doc_id,)).fetchall()
            old_ids = [str(r["id"]) for r in old_rows]
            for r in old_rows:
                conn.execute("DELETE FROM chunks_fts WHERE rowid=?", (r["rowid"],))
            conn.execute("DELETE FROM chunks WHERE doc_id=?", (doc_id,))
            for ch, vec in zip(chunks, embeddings, strict=True):
                cur = conn.execute(
                    """
                    INSERT INTO chunks(
                      id, doc_id, ord, text, section, acl, subject, topic, bucket,
                      doc_title, doc_uri, source, connector, trust, distill_mode,
                      doc_status, superseded_by, review_after, author, effective_date,
                      quarantine, consolidated, embedding
                    ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                    """,
                    (
                        ch.id,
                        ch.doc_id,
                        ch.ord,
                        ch.text,
                        ch.section,
                        json.dumps(ch.acl),
                        ch.subject,
                        ch.topic,
                        ch.bucket,
                        ch.doc_title,
                        ch.doc_uri,
                        ch.source,
                        ch.connector,
                        ch.trust.value,
                        ch.distill_mode.value,
                        ch.doc_status,
                        ch.superseded_by,
                        ch.review_after,
                        ch.author,
                        ch.effective_date.isoformat() if ch.effective_date else None,
                        int(ch.quarantine),
                        int(ch.consolidated),
                        _vec_to_blob(vec),
                    ),
                )
                rowid = cur.lastrowid
                conn.execute(
                    "INSERT INTO chunks_fts(rowid, doc_title, section, text) VALUES(?,?,?,?)",
                    (rowid, ch.doc_title, ch.section or "", ch.text),
                )
            return old_ids

    def update_chunk_embedding(self, chunk_id: str, vec: Vector) -> None:
        with self.tx() as conn:
            conn.execute("UPDATE chunks SET embedding=? WHERE id=?", (_vec_to_blob(vec), chunk_id))

    def get_document(self, doc_id: str, *, include_traces: bool = False) -> RawDocument | None:
        sql = "SELECT * FROM documents WHERE id=? AND deleted=0"
        if not include_traces:
            sql += " AND connector != 'traces'"
        with self._lock:
            row = self._conn.execute(sql, (doc_id,)).fetchone()
            return self._row_to_doc(row) if row else None

    def list_documents(
        self,
        *,
        source: str | None = None,
        subject: str | None = None,
        bucket: str | None = None,
        include_traces: bool = False,
    ) -> list[RawDocument]:
        sql = "SELECT * FROM documents WHERE deleted=0"
        params: list[Any] = []
        if not include_traces:
            sql += " AND connector != 'traces'"
        if source:
            sql += " AND source=?"
            params.append(source)
        if subject:
            sql += " AND subject=?"
            params.append(subject)
        if bucket:
            sql += " AND bucket=?"
            params.append(bucket)
        sql += " ORDER BY subject, uri"
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
            return [self._row_to_doc(r) for r in rows]

    def _row_to_doc(self, r: sqlite3.Row) -> RawDocument:
        return RawDocument(
            source=str(r["source"]),
            connector=str(r["connector"]),
            uri=str(r["uri"]),
            title=str(r["title"]),
            text=str(r["text"]),
            subject=str(r["subject"]),
            topic=r["topic"],
            bucket=str(r["bucket"]),
            doc_kind=r["doc_kind"],
            doc_status=r["doc_status"],
            superseded_by=r["superseded_by"],
            supersedes=r["supersedes"],
            review_after=r["review_after"],
            contested=bool(r["contested"]),
            author=r["author"],
            effective_date=_parse_dt(r["effective_date"]),
            created_at=_parse_dt(r["created_at"]),
            updated_at=_parse_dt(r["updated_at"]),
            acl=json.loads(r["acl"]),
            trust=TrustLevel(r["trust"]),
            distill_mode=DistillMode(r["distill_mode"]),
            front_matter=json.loads(r["front_matter"]),
            metadata=json.loads(r["metadata"]),
        )

    def _row_to_chunk(self, r: sqlite3.Row) -> Chunk:
        return Chunk(
            id=str(r["id"]),
            doc_id=str(r["doc_id"]),
            ord=int(r["ord"]),
            text=str(r["text"]),
            section=r["section"],
            acl=json.loads(r["acl"]),
            subject=str(r["subject"]),
            topic=r["topic"],
            bucket=str(r["bucket"]),
            doc_title=str(r["doc_title"]),
            doc_uri=str(r["doc_uri"]),
            source=str(r["source"]),
            connector=str(r["connector"]),
            trust=TrustLevel(r["trust"]),
            distill_mode=DistillMode(r["distill_mode"]),
            doc_status=r["doc_status"],
            superseded_by=r["superseded_by"],
            review_after=r["review_after"],
            author=r["author"],
            effective_date=_parse_dt(r["effective_date"]),
            quarantine=bool(r["quarantine"]),
            consolidated=bool(r["consolidated"]),
        )

    def all_chunks(self) -> list[Chunk]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM chunks ORDER BY doc_id, ord").fetchall()
            return [self._row_to_chunk(r) for r in rows]

    def chunks_by_id(self, ids: Sequence[str]) -> dict[str, Chunk]:
        if not ids:
            return {}
        placeholders = ",".join("?" for _ in ids)
        with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM chunks WHERE id IN ({placeholders})",  # noqa: S608
                list(ids),
            ).fetchall()
            return {str(r["id"]): self._row_to_chunk(r) for r in rows}

    def chunk_fts_search(
        self,
        match_expr: str,
        limit: int,
        *,
        groups: Sequence[str] | None = None,
        predicate: Any | None = None,
    ) -> list[str]:
        with self._lock:
            cur = self._conn.execute(
                """
                SELECT c.* FROM chunks_fts f
                JOIN chunks c ON c.rowid = f.rowid
                WHERE chunks_fts MATCH ? AND c.connector != 'traces'
                ORDER BY bm25(chunks_fts)
                """,
                (match_expr,),
            )
            out: list[str] = []
            for r in cur:
                ch = self._row_to_chunk(r)
                if groups is not None and not visible(ch.acl, groups):
                    continue
                if predicate is not None and not predicate(ch):
                    continue
                out.append(ch.id)
                if len(out) >= limit:
                    break
            return out

    def chunk_vector_rows(self) -> list[tuple[Chunk, Vector]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM chunks WHERE embedding IS NOT NULL AND connector != 'traces'"
            ).fetchall()
        out: list[tuple[Chunk, Vector]] = []
        for r in rows:
            v = _blob_to_vec(r["embedding"])
            if v is not None:
                out.append((self._row_to_chunk(r), v))
        return out

    # -- links & lint -------------------------------------------------------------------------

    def replace_source_links(self, source: str, links: Sequence[DocLink]) -> None:
        with self.tx() as conn:
            conn.execute(
                "DELETE FROM doc_links WHERE source_doc_id IN (SELECT id FROM documents WHERE source=?)",
                (source,),
            )
            conn.executemany(
                "INSERT INTO doc_links(source_doc_id, source_uri, target_raw, target_doc_id, target_uri, link_type) "
                "VALUES (?,?,?,?,?,?)",
                [
                    (
                        lk.source_doc_id,
                        lk.source_uri,
                        lk.target_raw,
                        lk.target_doc_id,
                        lk.target_uri,
                        lk.link_type,
                    )
                    for lk in links
                ],
            )

    def links_for_document(self, doc_id: str) -> dict[str, list[DocLink]]:
        with self._lock:
            out_rows = self._conn.execute("SELECT * FROM doc_links WHERE source_doc_id=?", (doc_id,)).fetchall()
            in_rows = self._conn.execute("SELECT * FROM doc_links WHERE target_doc_id=?", (doc_id,)).fetchall()
        to_link = lambda r: DocLink(  # noqa: E731
            source_doc_id=str(r["source_doc_id"]),
            source_uri=str(r["source_uri"]),
            target_raw=str(r["target_raw"]),
            target_doc_id=r["target_doc_id"],
            target_uri=r["target_uri"],
            link_type=str(r["link_type"]),
        )
        return {
            "outbound": [to_link(r) for r in out_rows],
            "inbound": [to_link(r) for r in in_rows],
        }

    def replace_lint_issues(self, source: str, issues: Sequence[LintIssue]) -> None:
        with self.tx() as conn:
            conn.execute("DELETE FROM lint_issues WHERE source=?", (source,))
            conn.executemany(
                "INSERT INTO lint_issues(source, check_name, path, message, subject) VALUES (?,?,?,?,?)",
                [(i.source, i.check, i.path, i.message, i.subject) for i in issues],
            )

    def list_lint_issues(
        self,
        *,
        source: str | None = None,
        subject: str | None = None,
        check: str | None = None,
    ) -> list[LintIssue]:
        sql = "SELECT * FROM lint_issues WHERE 1=1"
        params: list[Any] = []
        if source:
            sql += " AND source=?"
            params.append(source)
        if subject:
            sql += " AND subject=?"
            params.append(subject)
        if check:
            sql += " AND check_name=?"
            params.append(check)
        sql += " ORDER BY check_name, path"
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        return [
            LintIssue(
                source=str(r["source"]),
                check=str(r["check_name"]),
                path=str(r["path"]),
                message=str(r["message"]),
                subject=str(r["subject"]),
            )
            for r in rows
        ]

    # -- Layer 2 distilled units & reverse dirty propagation ----------------------------------

    def upsert_unit(self, unit: KnowledgeUnit, embedding: Vector | None = None) -> None:
        with self.tx() as conn:
            old = conn.execute("SELECT rowid FROM units WHERE id=?", (unit.id,)).fetchone()
            if old is not None:
                conn.execute("DELETE FROM units_fts WHERE rowid=?", (old["rowid"],))
                conn.execute("DELETE FROM units WHERE id=?", (unit.id,))
            cur = conn.execute(
                """
                INSERT INTO units(
                  id, kind, title, subject, topics, status, dirty, acl, version, updated_at, data, embedding
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    unit.id,
                    unit.kind.value,
                    unit.title,
                    unit.subject,
                    json.dumps(unit.topics),
                    unit.status.value,
                    int(unit.dirty),
                    json.dumps(unit.acl),
                    unit.version,
                    unit.updated_at.isoformat(),
                    unit.model_dump_json(),
                    _vec_to_blob(embedding),
                ),
            )
            conn.execute(
                "INSERT INTO units_fts(rowid, title, body, subject, topics) VALUES (?,?,?,?,?)",
                (cur.lastrowid, unit.title, unit.body, unit.subject, " ".join(unit.topics)),
            )
            conn.execute("DELETE FROM unit_citations WHERE unit_id=?", (unit.id,))
            conn.executemany(
                "INSERT INTO unit_citations(unit_id, doc_id, doc_hash, chunk_id) VALUES (?,?,?,?)",
                [(unit.id, s.doc_id, s.doc_hash, s.chunk_id) for s in unit.sources],
            )

    def update_unit_embedding(self, unit_id: str, vec: Vector) -> None:
        with self.tx() as conn:
            conn.execute("UPDATE units SET embedding=? WHERE id=?", (_vec_to_blob(vec), unit_id))

    def delete_unit(self, unit_id: str) -> None:
        with self.tx() as conn:
            row = conn.execute("SELECT rowid FROM units WHERE id=?", (unit_id,)).fetchone()
            if row is not None:
                conn.execute("DELETE FROM units_fts WHERE rowid=?", (row["rowid"],))
                conn.execute("DELETE FROM units WHERE id=?", (unit_id,))
            conn.execute("DELETE FROM unit_citations WHERE unit_id=?", (unit_id,))
            conn.execute("UPDATE probes SET active=0 WHERE unit_id=?", (unit_id,))

    def get_unit(self, unit_id: str) -> KnowledgeUnit | None:
        with self._lock:
            row = self._conn.execute("SELECT data, dirty FROM units WHERE id=?", (unit_id,)).fetchone()
            if not row:
                return None
            u = KnowledgeUnit.model_validate_json(row["data"])
            u.dirty = bool(row["dirty"])
            return u

    def units_by_id(self, ids: Sequence[str]) -> dict[str, KnowledgeUnit]:
        if not ids:
            return {}
        placeholders = ",".join("?" for _ in ids)
        with self._lock:
            rows = self._conn.execute(
                f"SELECT id, data, dirty FROM units WHERE id IN ({placeholders})",  # noqa: S608
                list(ids),
            ).fetchall()
        out: dict[str, KnowledgeUnit] = {}
        for r in rows:
            u = KnowledgeUnit.model_validate_json(r["data"])
            u.dirty = bool(r["dirty"])
            out[str(r["id"])] = u
        return out

    def list_units(
        self,
        *,
        subject: str | None = None,
        kinds: Sequence[str] | None = None,
        statuses: Sequence[str] | None = None,
    ) -> list[KnowledgeUnit]:
        sql = "SELECT data, dirty FROM units WHERE 1=1"
        params: list[Any] = []
        if subject:
            sql += " AND subject=?"
            params.append(subject)
        if kinds:
            placeholders = ",".join("?" for _ in kinds)
            sql += f" AND kind IN ({placeholders})"
            params.extend(kinds)
        if statuses:
            placeholders = ",".join("?" for _ in statuses)
            sql += f" AND status IN ({placeholders})"
            params.extend(statuses)
        sql += " ORDER BY updated_at DESC"
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        out: list[KnowledgeUnit] = []
        for r in rows:
            u = KnowledgeUnit.model_validate_json(r["data"])
            u.dirty = bool(r["dirty"])
            out.append(u)
        return out

    def units_citing_document(self, doc_id: str) -> list[KnowledgeUnit]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT DISTINCT unit_id FROM unit_citations WHERE doc_id=?", (doc_id,)
            ).fetchall()
        ids = [str(r["unit_id"]) for r in rows]
        return list(self.units_by_id(ids).values())

    def mark_units_dirty_for_doc(self, doc_id: str, new_hash: str | None = None) -> list[str]:
        """Mark all Layer 2 units citing `doc_id` (and any briefs summarizing them) as dirty."""
        with self.tx() as conn:
            if new_hash is None:
                rows = conn.execute("SELECT DISTINCT unit_id FROM unit_citations WHERE doc_id=?", (doc_id,)).fetchall()
            else:
                rows = conn.execute(
                    "SELECT DISTINCT unit_id FROM unit_citations WHERE doc_id=? AND doc_hash != ?",
                    (doc_id, new_hash),
                ).fetchall()
            affected = {str(r["unit_id"]) for r in rows}
            if not affected:
                return []
            # Also mark any briefs referencing those units via unit_citations (`doc_id == "unit:<id>"`)
            brief_keys = [f"unit:{uid}" for uid in affected]
            placeholders = ",".join("?" for _ in brief_keys)
            brief_rows = conn.execute(
                f"SELECT DISTINCT unit_id FROM unit_citations WHERE doc_id IN ({placeholders})",  # noqa: S608
                brief_keys,
            ).fetchall()
            affected |= {str(r["unit_id"]) for r in brief_rows}

            for uid in affected:
                row = conn.execute("SELECT data FROM units WHERE id=?", (uid,)).fetchone()
                if not row:
                    continue
                u = KnowledgeUnit.model_validate_json(row["data"])
                u.dirty = True
                conn.execute(
                    "UPDATE units SET dirty=1, data=? WHERE id=?",
                    (u.model_dump_json(), uid),
                )
            return sorted(affected)

    def unit_fts_search(
        self,
        match_expr: str,
        limit: int,
        *,
        groups: Sequence[str] | None = None,
        predicate: Any | None = None,
    ) -> list[str]:
        with self._lock:
            cur = self._conn.execute(
                """
                SELECT u.data, u.dirty FROM units_fts f
                JOIN units u ON u.rowid = f.rowid
                WHERE units_fts MATCH ? AND u.status != 'draft'
                ORDER BY bm25(units_fts)
                """,
                (match_expr,),
            )
            out: list[str] = []
            for r in cur:
                u = KnowledgeUnit.model_validate_json(r["data"])
                u.dirty = bool(r["dirty"])
                if groups is not None and not visible(u.acl, groups):
                    continue
                if predicate is not None and not predicate(u):
                    continue
                out.append(u.id)
                if len(out) >= limit:
                    break
            return out

    def unit_vector_rows(self) -> list[tuple[KnowledgeUnit, Vector]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT data, dirty, embedding FROM units WHERE embedding IS NOT NULL AND status != 'draft'"
            ).fetchall()
        out: list[tuple[KnowledgeUnit, Vector]] = []
        for r in rows:
            v = _blob_to_vec(r["embedding"])
            if v is not None:
                u = KnowledgeUnit.model_validate_json(r["data"])
                u.dirty = bool(r["dirty"])
                out.append((u, v))
        return out

    # -- signals, API keys, LLM cache & logs --------------------------------------------------

    def add_signal(self, signal: Signal) -> None:
        with self.tx() as conn:
            conn.execute(
                "INSERT INTO signals(id, kind, status, created_at, data) VALUES (?,?,?,?,?)",
                (
                    signal.id,
                    signal.kind.value,
                    signal.status.value,
                    signal.created_at.isoformat(),
                    signal.model_dump_json(),
                ),
            )

    def list_signals(
        self,
        *,
        kind: SignalKind | None = None,
        status: SignalStatus | None = None,
    ) -> list[Signal]:
        sql = "SELECT data FROM signals WHERE 1=1"
        params: list[Any] = []
        if kind:
            sql += " AND kind=?"
            params.append(kind.value)
        if status:
            sql += " AND status=?"
            params.append(status.value)
        sql += " ORDER BY created_at DESC"
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        return [Signal.model_validate_json(r["data"]) for r in rows]

    def add_api_key(
        self,
        key_id: str,
        name: str,
        key_hash: str,
        groups: list[str],
        role: Role,
    ) -> None:
        with self.tx() as conn:
            conn.execute(
                "INSERT INTO api_keys(id, name, key_hash, groups, role, created_at, revoked) VALUES (?,?,?,?,?,?,0)",
                (key_id, name, key_hash, json.dumps(groups), role.value, utcnow().isoformat()),
            )

    def lookup_api_key(self, key_hash: str) -> Caller | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT name, groups, role FROM api_keys WHERE key_hash=? AND revoked=0",
                (key_hash,),
            ).fetchone()
        if not row:
            return None
        role = Role(row["role"])
        groups = normalize_caller_groups(json.loads(row["groups"]), role)
        return Caller(name=str(row["name"]), groups=groups, role=role)

    def list_api_keys(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, name, groups, role, created_at, revoked FROM api_keys ORDER BY created_at DESC"
            ).fetchall()
        return [
            {
                "id": str(r["id"]),
                "name": str(r["name"]),
                "groups": json.loads(r["groups"]),
                "role": str(r["role"]),
                "created_at": str(r["created_at"]),
                "revoked": bool(r["revoked"]),
            }
            for r in rows
        ]

    def revoke_api_key(self, key_id: str) -> bool:
        with self.tx() as conn:
            cur = conn.execute("UPDATE api_keys SET revoked=1 WHERE id=?", (key_id,))
            return cur.rowcount > 0

    def get_llm_cache(self, key: str) -> str | None:
        with self._lock:
            row = self._conn.execute("SELECT response FROM llm_cache WHERE key=?", (key,)).fetchone()
            return str(row["response"]) if row else None

    def put_llm_cache(self, key: str, model: str, response: str) -> None:
        with self.tx() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO llm_cache(key, model, response, created_at) VALUES (?,?,?,?)",
                (key, model, response, utcnow().isoformat()),
            )

    def log_llm_usage(
        self,
        model: str,
        purpose: str,
        prompt_tokens: int | None,
        completion_tokens: int | None,
        latency_ms: int,
        cached: bool,
    ) -> None:
        with self.tx() as conn:
            conn.execute(
                "INSERT INTO llm_usage(ts, model, purpose, prompt_tokens, completion_tokens, latency_ms, cached) "
                "VALUES (?,?,?,?,?,?,?)",
                (
                    utcnow().isoformat(),
                    model,
                    purpose,
                    prompt_tokens,
                    completion_tokens,
                    latency_ms,
                    int(cached),
                ),
            )

    def log_answer(
        self,
        caller: str,
        question: str,
        n_context: int,
        n_citations: int,
        answered: bool,
        latency_ms: int,
    ) -> None:
        with self.tx() as conn:
            conn.execute(
                "INSERT INTO answers(ts, caller, question, n_context, n_citations, answered, latency_ms) "
                "VALUES (?,?,?,?,?,?,?)",
                (
                    utcnow().isoformat(),
                    caller,
                    question,
                    n_context,
                    n_citations,
                    int(answered),
                    latency_ms,
                ),
            )

    def log_call(self, caller: str, action: str) -> None:
        with self.tx() as conn:
            conn.execute(
                "INSERT INTO call_log(ts, caller, action) VALUES (?,?,?)",
                (utcnow().isoformat(), caller, action),
            )

    # -- Phase 2: sleep buffer, changes, runs, probes, unit usage -----------------------------

    def set_signal_status(self, signal_id: str, status: SignalStatus) -> None:
        with self.tx() as conn:
            row = conn.execute("SELECT data FROM signals WHERE id=?", (signal_id,)).fetchone()
            if not row:
                return
            sig = Signal.model_validate_json(row["data"])
            sig.status = status
            conn.execute(
                "UPDATE signals SET status=?, data=? WHERE id=?",
                (status.value, sig.model_dump_json(), signal_id),
            )

    def unconsolidated_chunks(self, limit: int = 200) -> list[Chunk]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT * FROM chunks
                WHERE consolidated=0 AND distill_mode != 'skip'
                ORDER BY COALESCE(effective_date, ''), rowid ASC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            return [self._row_to_chunk(r) for r in rows]

    def count_unconsolidated_chunks(self) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) FROM chunks WHERE consolidated=0 AND distill_mode != 'skip'"
            ).fetchone()
            return int(row[0])

    def mark_chunks_consolidated(self, chunk_ids: Sequence[str]) -> None:
        if not chunk_ids:
            return
        placeholders = ",".join("?" for _ in chunk_ids)
        with self.tx() as conn:
            conn.execute(
                f"UPDATE chunks SET consolidated=1 WHERE id IN ({placeholders})",  # noqa: S608
                list(chunk_ids),
            )

    def dirty_units(self) -> list[KnowledgeUnit]:
        with self._lock:
            rows = self._conn.execute("SELECT data, dirty FROM units WHERE dirty=1 AND status='active'").fetchall()
        out = []
        for r in rows:
            u = KnowledgeUnit.model_validate_json(r["data"])
            u.dirty = True
            out.append(u)
        return out

    def mark_unit_clean(self, unit_id: str) -> None:
        with self.tx() as conn:
            row = conn.execute("SELECT data FROM units WHERE id=?", (unit_id,)).fetchone()
            if not row:
                return
            u = KnowledgeUnit.model_validate_json(row["data"])
            u.dirty = False
            conn.execute("UPDATE units SET dirty=0, data=? WHERE id=?", (u.model_dump_json(), unit_id))

    def save_change(self, change: Change) -> None:
        with self.tx() as conn:
            conn.execute(
                """
                INSERT INTO changes(id, run_id, op, status, needs_review, depends_on, created_at, data)
                VALUES (?,?,?,?,?,?,?,?)
                ON CONFLICT(id) DO UPDATE SET
                  status=excluded.status, needs_review=excluded.needs_review,
                  depends_on=excluded.depends_on, data=excluded.data
                """,
                (
                    change.id,
                    change.run_id,
                    change.op.value,
                    change.status.value,
                    int(change.needs_review),
                    change.depends_on,
                    change.created_at.isoformat(),
                    change.model_dump_json(),
                ),
            )

    def get_change(self, change_id: str) -> Change | None:
        with self._lock:
            row = self._conn.execute("SELECT data FROM changes WHERE id=?", (change_id,)).fetchone()
            return Change.model_validate_json(row["data"]) if row else None

    def list_changes(
        self,
        *,
        status: ChangeStatus | None = None,
        since: datetime | None = None,
        limit: int = 100,
    ) -> list[Change]:
        sql = "SELECT data FROM changes WHERE 1=1"
        params: list[Any] = []
        if status is not None:
            sql += " AND status=?"
            params.append(status.value)
        if since is not None:
            sql += " AND created_at >= ?"
            params.append(since.isoformat())
        sql += " ORDER BY created_at DESC LIMIT ?"
        params.append(limit)
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
            return [Change.model_validate_json(r["data"]) for r in rows]

    def dependent_changes(self, parent_id: str) -> list[Change]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT data FROM changes WHERE depends_on=? AND status='pending'", (parent_id,)
            ).fetchall()
            return [Change.model_validate_json(r["data"]) for r in rows]

    def start_sleep_run(self, run_id: str) -> None:
        with self.tx() as conn:
            conn.execute(
                "INSERT INTO sleep_runs(id, started_at, finished_at, status, stats) VALUES (?,?,NULL,'running','{}')",
                (run_id, utcnow().isoformat()),
            )

    def finish_sleep_run(self, run_id: str, status: str, stats: dict[str, Any]) -> None:
        with self.tx() as conn:
            conn.execute(
                "UPDATE sleep_runs SET finished_at=?, status=?, stats=? WHERE id=?",
                (utcnow().isoformat(), status, json.dumps(stats, default=str), run_id),
            )

    def last_sleep_run(self) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT id, started_at, finished_at, status, stats FROM sleep_runs ORDER BY started_at DESC LIMIT 1"
            ).fetchone()
        if not row:
            return None
        return {
            "id": str(row["id"]),
            "started_at": str(row["started_at"]),
            "finished_at": row["finished_at"],
            "status": str(row["status"]),
            "stats": json.loads(row["stats"]),
        }

    def add_probe(self, probe: Probe) -> None:
        with self.tx() as conn:
            conn.execute(
                "INSERT INTO probes(id, unit_id, unit_version, question, answer, created_at, active) "
                "VALUES (?,?,?,?,?,?,1)",
                (
                    probe.id,
                    probe.unit_id,
                    probe.unit_version,
                    probe.question,
                    probe.answer,
                    probe.created_at.isoformat(),
                ),
            )

    def probe_for_unit(self, unit_id: str) -> Probe | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM probes WHERE unit_id=? AND active=1 ORDER BY created_at DESC LIMIT 1",
                (unit_id,),
            ).fetchone()
        if not row:
            return None
        return Probe(
            id=str(row["id"]),
            unit_id=str(row["unit_id"]),
            unit_version=int(row["unit_version"]),
            question=str(row["question"]),
            answer=str(row["answer"]),
            active=bool(row["active"]),
            created_at=datetime.fromisoformat(row["created_at"]),
        )

    def active_probes(self) -> list[Probe]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM probes WHERE active=1").fetchall()
        return [
            Probe(
                id=str(r["id"]),
                unit_id=str(r["unit_id"]),
                unit_version=int(r["unit_version"]),
                question=str(r["question"]),
                answer=str(r["answer"]),
                active=True,
                created_at=datetime.fromisoformat(r["created_at"]),
            )
            for r in rows
        ]

    def deactivate_probes(self, unit_id: str) -> None:
        with self.tx() as conn:
            conn.execute("UPDATE probes SET active=0 WHERE unit_id=?", (unit_id,))

    def add_probe_result(self, run_id: str, probe_id: str, passed: bool, detail: str = "") -> None:
        with self.tx() as conn:
            conn.execute(
                "INSERT INTO probe_results(run_id, probe_id, passed, ts, detail) VALUES (?,?,?,?,?)",
                (run_id, probe_id, int(passed), utcnow().isoformat(), detail[:500]),
            )

    def last_probe_result(self, probe_id: str) -> bool | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT passed FROM probe_results WHERE probe_id=? ORDER BY ts DESC LIMIT 1",
                (probe_id,),
            ).fetchone()
            return bool(row["passed"]) if row else None

    def log_unit_usage(self, caller: str, unit_ids: Sequence[str], event: str) -> None:
        if not unit_ids:
            return
        ts = utcnow().isoformat()
        with self.tx() as conn:
            conn.executemany(
                "INSERT INTO unit_usage(ts, caller, unit_id, event) VALUES (?,?,?,?)",
                [(ts, caller, uid, event) for uid in unit_ids],
            )

    def unit_demand(self, since: datetime) -> dict[str, int]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT unit_id, COUNT(*) AS n FROM unit_usage WHERE ts >= ? GROUP BY unit_id",
                (since.isoformat(),),
            ).fetchall()
            return {str(r["unit_id"]): int(r["n"]) for r in rows}

    def all_subjects(self) -> list[str]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT DISTINCT subject FROM documents WHERE deleted=0 "
                "UNION SELECT DISTINCT subject FROM units WHERE status='active' ORDER BY 1"
            ).fetchall()
            return [str(r[0]) for r in rows]

    def topics_by_subject(self) -> dict[str, list[str]]:
        out: dict[str, set[str]] = {}
        with self._lock:
            for r in self._conn.execute(
                "SELECT subject, topic FROM documents WHERE deleted=0 AND topic IS NOT NULL"
            ).fetchall():
                out.setdefault(str(r["subject"]), set()).add(str(r["topic"]))
            for r in self._conn.execute("SELECT subject, topics FROM units WHERE status='active'").fetchall():
                for t in json.loads(r["topics"]):
                    out.setdefault(str(r["subject"]), set()).add(str(t))
        return {k: sorted(v) for k, v in sorted(out.items())}

    def document_exists(self, doc_id: str) -> bool:
        with self._lock:
            row = self._conn.execute("SELECT 1 FROM documents WHERE id=? AND deleted=0", (doc_id,)).fetchone()
            return row is not None

    def stats(self) -> dict[str, Any]:
        with self._lock:
            docs = self._conn.execute("SELECT COUNT(*) FROM documents WHERE deleted=0").fetchone()[0]
            chunks = self._conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
            uncons = self._conn.execute(
                "SELECT COUNT(*) FROM chunks WHERE consolidated=0 AND distill_mode != 'skip'"
            ).fetchone()[0]
            units = self._conn.execute("SELECT COUNT(*) FROM units WHERE status='active'").fetchone()[0]
            dirty_units = self._conn.execute("SELECT COUNT(*) FROM units WHERE dirty=1").fetchone()[0]
            pending_changes = self._conn.execute("SELECT COUNT(*) FROM changes WHERE status='pending'").fetchone()[0]
            links = self._conn.execute("SELECT COUNT(*) FROM doc_links").fetchone()[0]
            lint = self._conn.execute("SELECT COUNT(*) FROM lint_issues").fetchone()[0]
            open_signals = self._conn.execute("SELECT COUNT(*) FROM signals WHERE status='open'").fetchone()[0]
            subjects = self.all_subjects()
        return {
            "documents": int(docs),
            "chunks": int(chunks),
            "unconsolidated_chunks": int(uncons),
            "active_units": int(units),
            "dirty_units": int(dirty_units),
            "pending_changes": int(pending_changes),
            "links": int(links),
            "lint_issues": int(lint),
            "open_signals": int(open_signals),
            "subjects": subjects,
            "last_sleep": self.last_sleep_run(),
        }
