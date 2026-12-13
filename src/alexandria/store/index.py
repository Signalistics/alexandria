"""SQLite metadata, FTS5 full-text search, reverse citation dirty-index, signals, keys, and cache."""

from __future__ import annotations

import collections
import json
import sqlite3
import threading
from collections.abc import Iterable, Iterator, Sequence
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
CREATE INDEX IF NOT EXISTS documents_uri ON documents(uri);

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
CREATE INDEX IF NOT EXISTS chunks_pending ON chunks(consolidated, distill_mode);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
  doc_title, section, text, tokenize='porter unicode61'
);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts_vocab USING fts5vocab(chunks_fts, row);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts_raw USING fts5(
  doc_title, section, text, content=chunks, content_rowid=rowid, tokenize='unicode61'
);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts_raw_vocab USING fts5vocab(chunks_fts_raw, row);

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
CREATE INDEX IF NOT EXISTS units_status_dirty ON units(status, dirty);
CREATE VIRTUAL TABLE IF NOT EXISTS units_fts USING fts5(
  title, body, subject, topics, tokenize='porter unicode61'
);
CREATE VIRTUAL TABLE IF NOT EXISTS units_fts_vocab USING fts5vocab(units_fts, row);
CREATE VIRTUAL TABLE IF NOT EXISTS units_fts_raw USING fts5(
  title, body, subject, topics, tokenize='unicode61'
);
CREATE VIRTUAL TABLE IF NOT EXISTS units_fts_raw_vocab USING fts5vocab(units_fts_raw, row);

CREATE TABLE IF NOT EXISTS unit_citations(
  unit_id TEXT NOT NULL,
  doc_id TEXT NOT NULL,
  doc_hash TEXT NOT NULL,
  chunk_id TEXT
);
CREATE INDEX IF NOT EXISTS unit_citations_doc ON unit_citations(doc_id);
CREATE INDEX IF NOT EXISTS unit_citations_unit ON unit_citations(unit_id);

CREATE TABLE IF NOT EXISTS unit_dependencies(
  unit_id TEXT NOT NULL,
  depends_on_id TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS unit_deps_unit ON unit_dependencies(unit_id);
CREATE INDEX IF NOT EXISTS unit_deps_target ON unit_dependencies(depends_on_id);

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


def _in_chunks(items: Iterable[str], size: int = 500) -> Iterator[list[str]]:
    unique = list(dict.fromkeys(items))
    for i in range(0, len(unique), size):
        yield unique[i : i + size]


def _row_to_doc_link(r: sqlite3.Row) -> DocLink:
    return DocLink(
        source_doc_id=str(r["source_doc_id"]),
        source_uri=str(r["source_uri"]),
        target_raw=str(r["target_raw"]),
        target_doc_id=r["target_doc_id"],
        target_uri=r["target_uri"],
        link_type=str(r["link_type"]),
    )


def _row_to_probe(r: sqlite3.Row) -> Probe:
    return Probe(
        id=str(r["id"]),
        unit_id=str(r["unit_id"]),
        unit_version=int(r["unit_version"]),
        question=str(r["question"]),
        answer=str(r["answer"]),
        active=bool(r["active"]),
        created_at=datetime.fromisoformat(r["created_at"]),
    )


class Index:
    """Thread-safe SQLite store for documents, chunks, links, lint, distilled units, and signals."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._chunk_vec_gen = 0
        self._unit_vec_gen = 0
        self._conn = sqlite3.connect(str(db_path), timeout=30.0, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute("PRAGMA busy_timeout=30000")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._conn.executescript(SCHEMA)
        self._conn.commit()

    @property
    def chunk_vector_generation(self) -> int:
        return self._chunk_vec_gen

    @property
    def unit_vector_generation(self) -> int:
        return self._unit_vec_gen

    def db_data_version(self) -> int:
        """SQLite PRAGMA data_version increments whenever another process commits to the DB."""
        with self._lock:
            row = self._conn.execute("PRAGMA data_version").fetchone()
            return int(row[0]) if row else 0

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

    def all_document_hashes(self) -> dict[str, str]:
        with self._lock:
            rows = self._conn.execute("SELECT id, content_hash FROM documents WHERE deleted=0").fetchall()
            return {str(r["id"]): str(r["content_hash"]) for r in rows}

    def live_document_ids(self, doc_ids: Iterable[str]) -> set[str]:
        found: set[str] = set()
        with self._lock:
            for batch in _in_chunks(doc_ids):
                placeholders = ",".join("?" for _ in batch)
                rows = self._conn.execute(
                    f"SELECT id FROM documents WHERE deleted=0 AND id IN ({placeholders})",  # noqa: S608
                    batch,
                ).fetchall()
                found.update(str(r["id"]) for r in rows)
        return found

    def document_acls(self, doc_ids: Iterable[str]) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {}
        with self._lock:
            for batch in _in_chunks(doc_ids):
                placeholders = ",".join("?" for _ in batch)
                rows = self._conn.execute(
                    "SELECT id, acl FROM documents WHERE deleted=0 AND connector != 'traces' "  # noqa: S608
                    f"AND id IN ({placeholders})",
                    batch,
                ).fetchall()
                for r in rows:
                    out[str(r["id"])] = json.loads(r["acl"])
        return out

    def update_doc_distill_mode_if_text_unchanged(self, doc: RawDocument) -> bool:
        """Fast-path update when only `distill_mode` changed — avoids re-chunking & re-embedding."""
        with self.tx() as conn:
            row = conn.execute(
                """
                SELECT title, text, subject, topic, bucket, doc_kind, doc_status, superseded_by,
                       supersedes, review_after, contested, author, effective_date, acl, trust,
                       front_matter, distill_mode
                FROM documents WHERE id=? AND deleted=0
                """,
                (doc.id,),
            ).fetchone()
            if row is None:
                return False
            if (
                str(row["title"]) != doc.title
                or str(row["text"]) != doc.text
                or str(row["subject"]) != doc.subject
                or row["topic"] != doc.topic
                or str(row["bucket"]) != doc.bucket
                or row["doc_kind"] != doc.doc_kind
                or row["doc_status"] != doc.doc_status
                or row["superseded_by"] != doc.superseded_by
                or row["supersedes"] != doc.supersedes
                or row["review_after"] != doc.review_after
                or bool(row["contested"]) != doc.contested
                or row["author"] != doc.author
                or row["effective_date"] != (doc.effective_date.isoformat() if doc.effective_date else None)
                or sorted(json.loads(row["acl"])) != sorted(doc.acl)
                or str(row["trust"]) != doc.trust.value
                or json.loads(row["front_matter"]) != json.loads(json.dumps(doc.front_matter, default=str))
            ):
                return False
            conn.execute(
                "UPDATE documents SET distill_mode=?, content_hash=?, ingested_at=? WHERE id=?",
                (doc.distill_mode.value, doc.content_hash, utcnow().isoformat(), doc.id),
            )
            conn.execute(
                "UPDATE chunks SET distill_mode=? WHERE doc_id=?",
                (doc.distill_mode.value, doc.id),
            )
            self._chunk_vec_gen += 1
            return True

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

    def _delete_doc_chunks_tx(self, conn: sqlite3.Connection, doc_id: str) -> list[str]:
        rows = conn.execute(
            "SELECT rowid, id, connector, doc_title, section, text FROM chunks WHERE doc_id=?",
            (doc_id,),
        ).fetchall()
        chunk_ids = [str(r["id"]) for r in rows]
        for r in rows:
            conn.execute("DELETE FROM chunks_fts WHERE rowid=?", (r["rowid"],))
            if str(r["connector"]) != "traces":
                conn.execute(
                    "INSERT INTO chunks_fts_raw(chunks_fts_raw, rowid, doc_title, section, text) "
                    "VALUES('delete',?,?,?,?)",
                    (r["rowid"], r["doc_title"], r["section"] or "", r["text"]),
                )
        conn.execute("DELETE FROM chunks WHERE doc_id=?", (doc_id,))
        return chunk_ids

    def mark_document_deleted(self, doc_id: str) -> list[str]:
        """Mark a document deleted, remove its chunks/FTS rows, and return deleted chunk IDs."""
        with self.tx() as conn:
            chunk_ids = self._delete_doc_chunks_tx(conn, doc_id)
            conn.execute("DELETE FROM doc_links WHERE source_doc_id=?", (doc_id,))
            conn.execute("UPDATE documents SET deleted=1 WHERE id=?", (doc_id,))
            self._chunk_vec_gen += 1
            return chunk_ids

    def replace_doc_chunks(
        self,
        doc_id: str,
        chunks: Sequence[Chunk],
        embeddings: Sequence[Vector],
    ) -> list[str]:
        """Replace all chunks for `doc_id` atomically and return previously stored chunk IDs."""
        with self.tx() as conn:
            old_ids = self._delete_doc_chunks_tx(conn, doc_id)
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
                if ch.connector != "traces":
                    conn.execute(
                        "INSERT INTO chunks_fts(rowid, doc_title, section, text) VALUES(?,?,?,?)",
                        (rowid, ch.doc_title, ch.section or "", ch.text),
                    )
                    conn.execute(
                        "INSERT INTO chunks_fts_raw(rowid, doc_title, section, text) VALUES(?,?,?,?)",
                        (rowid, ch.doc_title, ch.section or "", ch.text),
                    )
            self._chunk_vec_gen += 1
            return old_ids

    def update_chunk_embedding(self, chunk_id: str, vec: Vector) -> None:
        with self.tx() as conn:
            conn.execute("UPDATE chunks SET embedding=? WHERE id=?", (_vec_to_blob(vec), chunk_id))
            self._chunk_vec_gen += 1

    def update_chunk_embeddings(self, pairs: Sequence[tuple[str, Vector]]) -> None:
        if not pairs:
            return
        with self.tx() as conn:
            conn.executemany(
                "UPDATE chunks SET embedding=? WHERE id=?",
                [(_vec_to_blob(vec), cid) for cid, vec in pairs],
            )
            self._chunk_vec_gen += 1

    def get_document(self, doc_id: str, *, include_traces: bool = False) -> RawDocument | None:
        sql = "SELECT * FROM documents WHERE id=? AND deleted=0"
        if not include_traces:
            sql += " AND connector != 'traces'"
        with self._lock:
            row = self._conn.execute(sql, (doc_id,)).fetchone()
            return self._row_to_doc(row) if row else None

    def get_document_by_uri(self, uri: str, *, include_traces: bool = False) -> RawDocument | None:
        sql = "SELECT * FROM documents WHERE uri=? AND deleted=0"
        if not include_traces:
            sql += " AND connector != 'traces'"
        sql += " LIMIT 1"
        with self._lock:
            row = self._conn.execute(sql, (uri,)).fetchone()
            return self._row_to_doc(row) if row else None

    def chunks_for_document(self, doc_id: str) -> list[Chunk]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM chunks WHERE doc_id=? ORDER BY ord", (doc_id,)).fetchall()
            return [self._row_to_chunk(r) for r in rows]

    def list_document_summaries(
        self,
        *,
        source: str | None = None,
        subject: str | None = None,
        bucket: str | None = None,
        include_traces: bool = False,
    ) -> list[dict[str, Any]]:
        """Lightweight metadata-only document listing omitting full document text and front_matter."""
        sql = (
            "SELECT id, source, connector, uri, title, subject, topic, bucket, doc_kind, "
            "doc_status, superseded_by, contested, author, effective_date, acl, trust, distill_mode "
            "FROM documents WHERE deleted=0"
        )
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
        return [
            {
                "id": str(r["id"]),
                "source": str(r["source"]),
                "connector": str(r["connector"]),
                "uri": str(r["uri"]),
                "title": str(r["title"]),
                "subject": str(r["subject"]),
                "topic": r["topic"],
                "bucket": str(r["bucket"]),
                "doc_kind": r["doc_kind"],
                "doc_status": r["doc_status"],
                "superseded_by": r["superseded_by"],
                "contested": bool(r["contested"]),
                "author": r["author"],
                "effective_date": r["effective_date"],
                "acl": json.loads(r["acl"]),
                "trust": str(r["trust"]),
                "distill_mode": str(r["distill_mode"]),
            }
            for r in rows
        ]

    def list_unit_summaries(
        self,
        *,
        subject: str | None = None,
        statuses: Sequence[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Lightweight unit metadata rows for subject summaries without parsing full JSON blobs."""
        sql = "SELECT id, kind, title, subject, topics, status, dirty, acl, updated_at FROM units WHERE 1=1"
        params: list[Any] = []
        if subject:
            sql += " AND subject=?"
            params.append(subject)
        if statuses:
            placeholders = ",".join("?" for _ in statuses)
            sql += f" AND status IN ({placeholders})"
            params.extend(statuses)
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        return [
            {
                "id": str(r["id"]),
                "kind": str(r["kind"]),
                "title": str(r["title"]),
                "subject": str(r["subject"]),
                "topics": json.loads(r["topics"]),
                "status": str(r["status"]),
                "dirty": bool(r["dirty"]),
                "acl": json.loads(r["acl"]),
                "updated_at": str(r["updated_at"]),
            }
            for r in rows
        ]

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

    def chunks_by_id(self, ids: Iterable[str]) -> dict[str, Chunk]:
        out: dict[str, Chunk] = {}
        with self._lock:
            for batch in _in_chunks(ids):
                placeholders = ",".join("?" for _ in batch)
                rows = self._conn.execute(
                    f"SELECT * FROM chunks WHERE id IN ({placeholders})",  # noqa: S608
                    batch,
                ).fetchall()
                for r in rows:
                    out[str(r["id"])] = self._row_to_chunk(r)
        return out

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

    def all_chunk_vectors_meta(self) -> list[sqlite3.Row]:
        """Return all non-trace embedded chunk metadata + raw float32 BLOBs for in-memory vector caching."""
        with self._lock:
            return self._conn.execute(
                """
                SELECT id, acl, subject, topic, bucket, doc_status, superseded_by, embedding
                FROM chunks
                WHERE embedding IS NOT NULL AND connector != 'traces'
                """
            ).fetchall()

    def all_unit_vectors_meta(self) -> list[sqlite3.Row]:
        """Return all non-draft embedded unit metadata + raw float32 BLOBs for in-memory vector caching."""
        with self._lock:
            return self._conn.execute(
                """
                SELECT id, acl, subject, topics, kind, status, embedding
                FROM units
                WHERE embedding IS NOT NULL AND status != 'draft'
                """
            ).fetchall()

    def chunk_vector_candidates(
        self,
        groups: Sequence[str],
        *,
        subject: str | None = None,
        topic: str | None = None,
        bucket: str | None = None,
        include_history: bool = False,
    ) -> list[tuple[str, Vector]]:
        """Fast metadata-only vector scan skipping full chunk text deserialization."""
        sql = "SELECT id, acl, embedding FROM chunks WHERE embedding IS NOT NULL AND connector != 'traces'"
        params: list[Any] = []
        if not include_history:
            sql += (
                " AND (superseded_by IS NULL OR superseded_by = '')"
                " AND (doc_status IS NULL OR doc_status NOT IN ('superseded', 'archived'))"
            )
        if subject:
            sql += " AND subject=?"
            params.append(subject)
        if topic:
            sql += " AND topic=?"
            params.append(topic)
        if bucket:
            sql += " AND bucket=?"
            params.append(bucket)
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        acl_vis: dict[str, bool] = {}
        out: list[tuple[str, Vector]] = []
        for r in rows:
            acl_str = str(r["acl"])
            ok = acl_vis.get(acl_str)
            if ok is None:
                ok = visible(json.loads(acl_str), groups)
                acl_vis[acl_str] = ok
            if not ok:
                continue
            v = _blob_to_vec(r["embedding"])
            if v is not None:
                out.append((str(r["id"]), v))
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
        return {
            "outbound": [_row_to_doc_link(r) for r in out_rows],
            "inbound": [_row_to_doc_link(r) for r in in_rows],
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
                conn.execute("DELETE FROM units_fts_raw WHERE rowid=?", (old["rowid"],))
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
            if unit.status.value != "draft":
                conn.execute(
                    "INSERT INTO units_fts(rowid, title, body, subject, topics) VALUES (?,?,?,?,?)",
                    (cur.lastrowid, unit.title, unit.body, unit.subject, " ".join(unit.topics)),
                )
                conn.execute(
                    "INSERT INTO units_fts_raw(rowid, title, body, subject, topics) VALUES (?,?,?,?,?)",
                    (cur.lastrowid, unit.title, unit.body, unit.subject, " ".join(unit.topics)),
                )
            conn.execute("DELETE FROM unit_citations WHERE unit_id=?", (unit.id,))
            conn.executemany(
                "INSERT INTO unit_citations(unit_id, doc_id, doc_hash, chunk_id) VALUES (?,?,?,?)",
                [(unit.id, s.doc_id, s.doc_hash, s.chunk_id) for s in unit.sources],
            )
            conn.execute("DELETE FROM unit_dependencies WHERE unit_id=?", (unit.id,))
            deps = [dep for dep in dict.fromkeys(unit.depends_on) if dep and dep != unit.id]
            if deps:
                conn.executemany(
                    "INSERT INTO unit_dependencies(unit_id, depends_on_id) VALUES (?,?)",
                    [(unit.id, dep) for dep in deps],
                )
            self._unit_vec_gen += 1

    def update_unit_embedding(self, unit_id: str, vec: Vector) -> None:
        with self.tx() as conn:
            conn.execute("UPDATE units SET embedding=? WHERE id=?", (_vec_to_blob(vec), unit_id))
            self._unit_vec_gen += 1

    def update_unit_embeddings(self, pairs: Sequence[tuple[str, Vector]]) -> None:
        if not pairs:
            return
        with self.tx() as conn:
            conn.executemany(
                "UPDATE units SET embedding=? WHERE id=?",
                [(_vec_to_blob(vec), uid) for uid, vec in pairs],
            )
            self._unit_vec_gen += 1

    def delete_unit(self, unit_id: str) -> None:
        with self.tx() as conn:
            row = conn.execute("SELECT rowid FROM units WHERE id=?", (unit_id,)).fetchone()
            if row is not None:
                conn.execute("DELETE FROM units_fts WHERE rowid=?", (row["rowid"],))
                conn.execute("DELETE FROM units_fts_raw WHERE rowid=?", (row["rowid"],))
                conn.execute("DELETE FROM units WHERE id=?", (unit_id,))
            conn.execute("DELETE FROM unit_citations WHERE unit_id=?", (unit_id,))
            conn.execute("DELETE FROM unit_dependencies WHERE unit_id=? OR depends_on_id=?", (unit_id, unit_id))
            conn.execute("UPDATE probes SET active=0 WHERE unit_id=?", (unit_id,))
            self._unit_vec_gen += 1

    def get_unit(self, unit_id: str) -> KnowledgeUnit | None:
        with self._lock:
            row = self._conn.execute("SELECT data, dirty FROM units WHERE id=?", (unit_id,)).fetchone()
            if not row:
                return None
            u = KnowledgeUnit.model_validate_json(row["data"])
            u.dirty = bool(row["dirty"])
            return u

    def units_by_id(self, ids: Iterable[str]) -> dict[str, KnowledgeUnit]:
        out: dict[str, KnowledgeUnit] = {}
        with self._lock:
            for batch in _in_chunks(ids):
                placeholders = ",".join("?" for _ in batch)
                rows = self._conn.execute(
                    f"SELECT id, data, dirty FROM units WHERE id IN ({placeholders})",  # noqa: S608
                    batch,
                ).fetchall()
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
        dirty_only: bool = False,
        query: str | None = None,
        limit: int | None = None,
        offset: int = 0,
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
        if dirty_only:
            sql += " AND dirty=1"
        if query and query.strip():
            like = f"%{query.strip().lower()}%"
            sql += " AND (LOWER(title) LIKE ? OR LOWER(topics) LIKE ? OR LOWER(data) LIKE ?)"
            params.extend([like, like, like])
        sql += " ORDER BY updated_at DESC, id ASC"
        if limit is not None:
            sql += " LIMIT ? OFFSET ?"
            params.extend([max(1, int(limit)), max(0, int(offset))])
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        out: list[KnowledgeUnit] = []
        for r in rows:
            u = KnowledgeUnit.model_validate_json(r["data"])
            u.dirty = bool(r["dirty"])
            out.append(u)
        return out

    def subjects_needing_briefs(self, min_units: int = 2) -> set[str]:
        """Return subjects with >= `min_units` active non-brief units that lack a clean active overview brief."""
        with self._lock:
            eligible = {
                str(r["subject"])
                for r in self._conn.execute(
                    "SELECT subject FROM units WHERE status='active' AND kind != 'brief' "
                    "GROUP BY subject HAVING COUNT(*) >= ?",
                    (max(1, int(min_units)),),
                ).fetchall()
            }
            clean_briefs = {
                str(r["subject"])
                for r in self._conn.execute(
                    "SELECT DISTINCT subject FROM units WHERE status='active' AND kind='brief' "
                    "AND dirty=0 AND topics='[]'"
                ).fetchall()
            }
        return eligible - clean_briefs

    def units_missing_probes(self, limit: int = 100) -> list[str]:
        """Return active non-brief unit IDs that do not yet have an active probe for their current version."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT u.id FROM units u
                LEFT JOIN probes p
                  ON p.unit_id = u.id AND p.unit_version = u.version AND p.active = 1
                WHERE u.status = 'active' AND u.kind != 'brief' AND p.id IS NULL
                ORDER BY u.updated_at DESC
                LIMIT ?
                """,
                (max(1, int(limit)),),
            ).fetchall()
        return [str(r["id"]) for r in rows]

    def units_citing_document(self, doc_id: str) -> list[KnowledgeUnit]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT DISTINCT unit_id FROM unit_citations WHERE doc_id=?", (doc_id,)
            ).fetchall()
        ids = [str(r["unit_id"]) for r in rows]
        return list(self.units_by_id(ids).values())

    def mark_units_dirty_cascade(
        self,
        seed_unit_ids: Sequence[str],
        *,
        reason: str | None = None,
        include_seeds: bool = False,
        max_nodes: int = 10_000,
    ) -> list[str]:
        """Cycle-safe BFS marking active dependent Layer 2 units and citing briefs dirty."""
        if not seed_unit_ids:
            return []
        seed_set = set(seed_unit_ids)
        with self.tx() as conn:
            visited: set[str] = set(seed_unit_ids)
            queue: collections.deque[str] = collections.deque(dict.fromkeys(seed_unit_ids))
            to_mark: dict[str, str | None] = {uid: reason for uid in seed_unit_ids} if include_seeds else {}

            while queue and len(visited) < max_nodes:
                frontier: list[str] = []
                while queue and len(frontier) < 250:
                    frontier.append(queue.popleft())
                placeholders = ",".join("?" for _ in frontier)
                brief_keys = [f"unit:{uid}" for uid in frontier]
                dep_rows = conn.execute(
                    f"SELECT depends_on_id, unit_id FROM unit_dependencies WHERE depends_on_id IN ({placeholders})",  # noqa: S608
                    frontier,
                ).fetchall()
                brief_rows = conn.execute(
                    f"SELECT doc_id, unit_id FROM unit_citations WHERE doc_id IN ({placeholders})",  # noqa: S608
                    brief_keys,
                ).fetchall()
                edges: list[tuple[str, str]] = [(str(r["depends_on_id"]), str(r["unit_id"])) for r in dep_rows] + [
                    (str(r["doc_id"])[5:], str(r["unit_id"])) for r in brief_rows
                ]
                for cur_id, nid in edges:
                    if nid in visited:
                        continue
                    visited.add(nid)
                    dep_reason = (
                        reason if (reason and not include_seeds and cur_id in seed_set) else f"premise {cur_id} changed"
                    )
                    to_mark[nid] = dep_reason
                    queue.append(nid)
                    if len(visited) >= max_nodes:
                        break

            marked: list[str] = []
            for uid, u_reason in sorted(to_mark.items()):
                row = conn.execute("SELECT status, data FROM units WHERE id=?", (uid,)).fetchone()
                if not row or str(row["status"]) != "active":
                    continue
                u = KnowledgeUnit.model_validate_json(row["data"])
                u.dirty = True
                if u_reason:
                    u.dirty_reason = u_reason
                conn.execute(
                    "UPDATE units SET dirty=1, data=? WHERE id=?",
                    (u.model_dump_json(), uid),
                )
                marked.append(uid)
            if marked:
                self._unit_vec_gen += 1
            return marked

    def set_unit_dirty_reason(self, unit_id: str, reason: str | None) -> None:
        """Update only `dirty_reason` in SQLite without rewriting git or re-embedding."""
        with self.tx() as conn:
            row = conn.execute("SELECT dirty, data FROM units WHERE id=?", (unit_id,)).fetchone()
            if not row:
                return
            u = KnowledgeUnit.model_validate_json(row["data"])
            u.dirty = bool(row["dirty"])
            u.dirty_reason = reason
            conn.execute("UPDATE units SET data=? WHERE id=?", (u.model_dump_json(), unit_id))

    def missing_dependency_targets(self) -> list[str]:
        """Return `depends_on_id` values referencing deleted/missing Layer 2 units."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT DISTINCT d.depends_on_id
                FROM unit_dependencies d
                LEFT JOIN units u ON u.id = d.depends_on_id
                WHERE u.id IS NULL
                """
            ).fetchall()
        return [str(r["depends_on_id"]) for r in rows]

    def mark_units_dirty_for_doc(self, doc_id: str, new_hash: str | None = None) -> list[str]:
        """Mark all Layer 2 units citing `doc_id` and transitively cascade to dependents & briefs."""
        with self._lock:
            if new_hash is None:
                rows = self._conn.execute(
                    "SELECT DISTINCT unit_id FROM unit_citations WHERE doc_id=?",
                    (doc_id,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT DISTINCT unit_id FROM unit_citations WHERE doc_id=? AND doc_hash != ?",
                    (doc_id, new_hash),
                ).fetchall()
        direct = [str(r["unit_id"]) for r in rows]
        if not direct:
            return []
        direct_reason = (
            f"source {doc_id} changed" if not doc_id.startswith("unit:") else f"premise {doc_id[5:]} changed"
        )
        marked_direct = self.mark_units_dirty_cascade(direct, reason=direct_reason, include_seeds=True)
        return marked_direct

    def fts_prefix_terms(
        self,
        layer: str,
        prefix2: str,
        *,
        min_len: int = 4,
        limit: int = 256,
    ) -> list[str]:
        """Return unstemmed FTS5 vocabulary terms starting with `prefix2` (for 1-edit OSA fallback)."""
        raw_table = "chunks_fts_raw_vocab" if layer == "chunk" else "units_fts_raw_vocab"
        fallback_table = "chunks_fts_vocab" if layer == "chunk" else "units_fts_vocab"
        low = prefix2.lower()
        if len(low) < 2 or not low.isalpha():
            return []
        with self._lock:
            rows = self._conn.execute(
                f"SELECT term FROM {raw_table} WHERE term LIKE ? AND length(term) >= ? ORDER BY doc DESC LIMIT ?",  # noqa: S608
                (f"{low}%", min_len, limit),
            ).fetchall()
            if not rows:
                # Fallback for pre-Phase-2.5 DBs before a reindex populates `*_fts_raw`.
                has_raw = self._conn.execute(f"SELECT 1 FROM {raw_table} LIMIT 1").fetchone()  # noqa: S608
                if has_raw is None:
                    rows = self._conn.execute(
                        f"SELECT term FROM {fallback_table} WHERE term LIKE ? AND length(term) >= ? "  # noqa: S608
                        "ORDER BY doc DESC LIMIT ?",
                        (f"{low}%", min_len, limit),
                    ).fetchall()
        return [str(r["term"]) for r in rows]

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

    def unit_vector_candidates(
        self,
        groups: Sequence[str],
        *,
        layer: str = "all",
        subject: str | None = None,
        topic: str | None = None,
        kind: str | None = None,
        include_history: bool = False,
    ) -> list[tuple[str, Vector]]:
        """Fast metadata-only vector scan for Layer 2 units."""
        sql = "SELECT id, acl, topics, embedding FROM units WHERE embedding IS NOT NULL AND status != 'draft'"
        params: list[Any] = []
        if not include_history:
            sql += " AND status NOT IN ('superseded', 'archived')"
        if layer == "briefs":
            sql += " AND kind = 'brief'"
        if subject:
            sql += " AND subject=?"
            params.append(subject)
        if kind:
            sql += " AND kind=?"
            params.append(kind)
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        acl_vis: dict[str, bool] = {}
        out: list[tuple[str, Vector]] = []
        for r in rows:
            acl_str = str(r["acl"])
            ok = acl_vis.get(acl_str)
            if ok is None:
                ok = visible(json.loads(acl_str), groups)
                acl_vis[acl_str] = ok
            if not ok:
                continue
            if topic and topic not in json.loads(r["topics"]):
                continue
            v = _blob_to_vec(r["embedding"])
            if v is not None:
                out.append((str(r["id"]), v))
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
        name = str(row["name"])
        groups = normalize_caller_groups(json.loads(row["groups"]), role, name=name, personal_prefix="key")
        return Caller(name=name, groups=groups, role=role)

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

    def get_signal(self, signal_id: str) -> Signal | None:
        with self._lock:
            row = self._conn.execute("SELECT data FROM signals WHERE id=?", (signal_id,)).fetchone()
            return Signal.model_validate_json(row["data"]) if row else None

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
                  AND connector != 'traces' AND trust != 'trace'
                ORDER BY
                  CASE bucket
                    WHEN 'reference' THEN 0
                    WHEN 'records' THEN 1
                    WHEN 'plans' THEN 2
                    WHEN 'library' THEN 3
                    WHEN 'other' THEN 4
                    WHEN 'inbox' THEN 5
                    ELSE 6
                  END ASC,
                  COALESCE(effective_date, ''),
                  rowid ASC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            return [self._row_to_chunk(r) for r in rows]

    def count_unconsolidated_chunks(self) -> int:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT COUNT(*) FROM chunks
                WHERE consolidated=0 AND distill_mode != 'skip'
                  AND connector != 'traces' AND trust != 'trace'
                """
            ).fetchone()
            return int(row[0])

    def mark_chunks_consolidated(self, chunk_ids: Sequence[str]) -> None:
        if not chunk_ids:
            return
        with self.tx() as conn:
            for batch in _in_chunks(chunk_ids):
                placeholders = ",".join("?" for _ in batch)
                conn.execute(
                    f"UPDATE chunks SET consolidated=1 WHERE id IN ({placeholders})",  # noqa: S608
                    batch,
                )

    def has_dirty_units(self) -> bool:
        with self._lock:
            row = self._conn.execute("SELECT 1 FROM units WHERE dirty=1 AND status='active' LIMIT 1").fetchone()
            return row is not None

    def count_actionable_flags(self) -> int:
        with self._lock:
            rows = self._conn.execute("SELECT data FROM signals WHERE kind='flag' AND status='open'").fetchall()
        return sum(1 for r in rows if (json.loads(r["data"]).get("suggested_update") or "").strip())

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
            u.dirty_reason = None
            conn.execute("UPDATE units SET dirty=0, data=? WHERE id=?", (u.model_dump_json(), unit_id))
            self._unit_vec_gen += 1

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
        offset: int = 0,
        order: str = "desc",
    ) -> list[Change]:
        sql = "SELECT data FROM changes WHERE 1=1"
        params: list[Any] = []
        if status is not None:
            sql += " AND status=?"
            params.append(status.value)
        if since is not None:
            sql += " AND created_at >= ?"
            params.append(since.isoformat())
        direction = "ASC" if order.lower() == "asc" else "DESC"
        sql += f" ORDER BY created_at {direction}, rowid {direction} LIMIT ? OFFSET ?"
        params.extend([limit, max(0, offset)])
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
            return [Change.model_validate_json(r["data"]) for r in rows]

    def changes_by_id(self, ids: Iterable[str]) -> dict[str, Change]:
        out: dict[str, Change] = {}
        with self._lock:
            for batch in _in_chunks(ids):
                placeholders = ",".join("?" for _ in batch)
                rows = self._conn.execute(
                    f"SELECT id, data FROM changes WHERE id IN ({placeholders})",  # noqa: S608
                    batch,
                ).fetchall()
                for r in rows:
                    out[str(r["id"])] = Change.model_validate_json(r["data"])
        return out

    def count_changes(self, *, status: ChangeStatus | None = None) -> int:
        with self._lock:
            if status is not None:
                row = self._conn.execute("SELECT COUNT(*) FROM changes WHERE status=?", (status.value,)).fetchone()
            else:
                row = self._conn.execute("SELECT COUNT(*) FROM changes").fetchone()
            return int(row[0])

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

    def mark_orphaned_sleep_runs(self) -> int:
        """Mark any leftover `running` sleep_runs from a prior crash/restart as `interrupted`."""
        with self.tx() as conn:
            cur = conn.execute(
                "UPDATE sleep_runs SET finished_at=?, status='interrupted' WHERE status='running'",
                (utcnow().isoformat(),),
            )
            return int(cur.rowcount)

    def last_sleep_run(self) -> dict[str, Any] | None:
        runs = self.recent_sleep_runs(limit=1)
        return runs[0] if runs else None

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
        return _row_to_probe(row) if row else None

    def active_probes(self) -> list[Probe]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM probes WHERE active=1").fetchall()
        return [_row_to_probe(r) for r in rows]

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

    def all_subjects(self, *, groups: Sequence[str] | None = None) -> list[str]:
        if groups is None:
            with self._lock:
                rows = self._conn.execute(
                    "SELECT DISTINCT subject FROM documents WHERE deleted=0 AND connector != 'traces' "
                    "UNION SELECT DISTINCT subject FROM units WHERE status='active' ORDER BY 1"
                ).fetchall()
                return [str(r[0]) for r in rows]
        seen: set[str] = set()
        acl_vis: dict[str, bool] = {}
        with self._lock:
            doc_rows = self._conn.execute(
                "SELECT DISTINCT subject, acl FROM documents WHERE deleted=0 AND connector != 'traces'"
            ).fetchall()
            unit_rows = self._conn.execute("SELECT DISTINCT subject, acl FROM units WHERE status='active'").fetchall()
        for r in (*doc_rows, *unit_rows):
            acl_str = str(r["acl"])
            ok = acl_vis.get(acl_str)
            if ok is None:
                ok = visible(json.loads(acl_str), groups)
                acl_vis[acl_str] = ok
            if ok:
                seen.add(str(r["subject"]))
        return sorted(seen)

    def topics_by_subject(self, *, groups: Sequence[str] | None = None) -> dict[str, list[str]]:
        out: dict[str, set[str]] = {}
        acl_vis: dict[str, bool] = {}

        def _vis(acl_str: str) -> bool:
            if groups is None:
                return True
            ok = acl_vis.get(acl_str)
            if ok is None:
                ok = visible(json.loads(acl_str), groups)
                acl_vis[acl_str] = ok
            return ok

        with self._lock:
            for r in self._conn.execute(
                "SELECT subject, topic, acl FROM documents "
                "WHERE deleted=0 AND connector != 'traces' AND topic IS NOT NULL"
            ).fetchall():
                if _vis(str(r["acl"])):
                    out.setdefault(str(r["subject"]), set()).add(str(r["topic"]))
            for r in self._conn.execute("SELECT subject, topics, acl FROM units WHERE status='active'").fetchall():
                if _vis(str(r["acl"])):
                    for t in json.loads(r["topics"]):
                        out.setdefault(str(r["subject"]), set()).add(str(t))
        return {k: sorted(v) for k, v in sorted(out.items())}

    def doc_links_between(self, doc_ids: Sequence[str]) -> list[DocLink]:
        """Return all resolved doc_links whose source AND target are both in `doc_ids`."""
        id_set = set(doc_ids)
        if not id_set:
            return []
        links: list[DocLink] = []
        with self._lock:
            for batch in _in_chunks(id_set):
                placeholders = ",".join("?" for _ in batch)
                rows = self._conn.execute(
                    f"SELECT * FROM doc_links WHERE source_doc_id IN ({placeholders}) AND target_doc_id IS NOT NULL",  # noqa: S608
                    batch,
                ).fetchall()
                for r in rows:
                    if r["target_doc_id"] in id_set:
                        links.append(_row_to_doc_link(r))
        return links

    def recent_sleep_runs(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, started_at, finished_at, status, stats FROM sleep_runs ORDER BY started_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            try:
                stats_obj = json.loads(r["stats"]) if r["stats"] else {}
            except Exception:
                stats_obj = {}
            out.append(
                {
                    "id": str(r["id"]),
                    "started_at": str(r["started_at"]),
                    "finished_at": str(r["finished_at"]) if r["finished_at"] else None,
                    "status": str(r["status"]),
                    "stats": stats_obj,
                }
            )
        return out

    def llm_usage_summary(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT model, purpose, COUNT(*) AS calls,
                       SUM(CASE WHEN cached=1 THEN 1 ELSE 0 END) AS cached_calls,
                       COALESCE(SUM(prompt_tokens), 0) AS prompt_tokens,
                       COALESCE(SUM(completion_tokens), 0) AS completion_tokens,
                       CAST(COALESCE(AVG(latency_ms), 0) AS INTEGER) AS avg_latency_ms
                FROM llm_usage
                GROUP BY model, purpose
                ORDER BY calls DESC
                LIMIT 30
                """
            ).fetchall()
        return [
            {
                "model": str(r["model"]),
                "purpose": str(r["purpose"]),
                "calls": int(r["calls"]),
                "cached_calls": int(r["cached_calls"]),
                "prompt_tokens": int(r["prompt_tokens"]),
                "completion_tokens": int(r["completion_tokens"]),
                "avg_latency_ms": int(r["avg_latency_ms"]),
            }
            for r in rows
        ]

    def answer_stats(self) -> dict[str, Any]:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT COUNT(*) AS total,
                       SUM(CASE WHEN answered=1 THEN 1 ELSE 0 END) AS answered,
                       CAST(COALESCE(AVG(latency_ms), 0) AS INTEGER) AS avg_latency_ms
                FROM answers
                """
            ).fetchone()
            callers = self._conn.execute(
                "SELECT caller, COUNT(*) AS calls, MAX(ts) AS last_seen "
                "FROM call_log GROUP BY caller ORDER BY calls DESC LIMIT 15"
            ).fetchall()
        total = int(row["total"] or 0)
        ans = int(row["answered"] or 0)
        return {
            "total": total,
            "answered": ans,
            "answer_rate": round(ans / total, 3) if total else None,
            "avg_latency_ms": int(row["avg_latency_ms"] or 0),
            "callers": [
                {"caller": str(r["caller"]), "calls": int(r["calls"]), "last_seen": str(r["last_seen"])}
                for r in callers
            ],
        }

    def prune_maintenance(
        self,
        *,
        llm_cache_days: int = 30,
        llm_cache_max_rows: int = 5000,
        keep_sleep_runs: int = 50,
        log_days: int = 30,
        vacuum: bool = False,
    ) -> dict[str, int]:
        """Prune stale cache entries, old sleep_run history, and telemetry logs; optionally VACUUM."""
        import datetime as dt

        now = utcnow()
        cache_cutoff = (now - dt.timedelta(days=max(0, llm_cache_days))).isoformat()
        log_cutoff = (now - dt.timedelta(days=max(0, log_days))).isoformat()
        removed = {"llm_cache": 0, "sleep_runs": 0, "call_log": 0, "unit_usage": 0}
        with self.tx() as conn:
            c1 = conn.execute("DELETE FROM llm_cache WHERE created_at < ?", (cache_cutoff,)).rowcount
            removed["llm_cache"] += max(0, int(c1))
            if llm_cache_max_rows >= 0:
                c2 = conn.execute(
                    "DELETE FROM llm_cache WHERE key NOT IN "
                    "(SELECT key FROM llm_cache ORDER BY created_at DESC LIMIT ?)",
                    (int(llm_cache_max_rows),),
                ).rowcount
                removed["llm_cache"] += max(0, int(c2))
            if keep_sleep_runs >= 0:
                c3 = conn.execute(
                    "DELETE FROM sleep_runs WHERE status != 'running' AND id NOT IN "
                    "(SELECT id FROM sleep_runs ORDER BY started_at DESC LIMIT ?)",
                    (int(keep_sleep_runs),),
                ).rowcount
                removed["sleep_runs"] = max(0, int(c3))
            c4 = conn.execute("DELETE FROM call_log WHERE ts < ?", (log_cutoff,)).rowcount
            removed["call_log"] = max(0, int(c4))
            c5 = conn.execute("DELETE FROM unit_usage WHERE ts < ?", (log_cutoff,)).rowcount
            removed["unit_usage"] = max(0, int(c5))
        with self._lock:
            self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            if vacuum:
                self._conn.execute("VACUUM")
        return removed

    def stats(self) -> dict[str, Any]:
        with self._lock:
            docs = self._conn.execute(
                "SELECT COUNT(*) FROM documents WHERE deleted=0 AND connector != 'traces'"
            ).fetchone()[0]
            chunks = self._conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
            uncons = self._conn.execute(
                """
                SELECT COUNT(*) FROM chunks
                WHERE consolidated=0 AND distill_mode != 'skip'
                  AND connector != 'traces' AND trust != 'trace'
                """
            ).fetchone()[0]
            units = self._conn.execute("SELECT COUNT(*) FROM units WHERE status='active'").fetchone()[0]
            dirty_units = self._conn.execute("SELECT COUNT(*) FROM units WHERE dirty=1 AND status='active'").fetchone()[
                0
            ]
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
