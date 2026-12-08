"""Core domain models for Layer 1 documents and Layer 2 distilled knowledge."""

from __future__ import annotations

import hashlib
import re
import secrets
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field, field_validator

EVERYONE = "everyone"
"""Universal open group held implicitly by every authenticated caller."""

ADMIN = "*"
"""Wildcard group granting visibility across all ACLs."""


def utcnow() -> datetime:
    return datetime.now(UTC)


def new_id(prefix: str) -> str:
    return f"{prefix}_{secrets.token_hex(6)}"


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class TrustLevel(StrEnum):
    INTERNAL = "internal"
    EXTERNAL = "external"
    TRACE = "trace"


class Role(StrEnum):
    READER = "reader"
    REVIEWER = "reviewer"
    ADMIN = "admin"


class DistillMode(StrEnum):
    AUTO = "auto"
    REVIEW = "review"
    SKIP = "skip"


class UnitKind(StrEnum):
    FACT = "fact"
    LESSON = "lesson"
    DECISION = "decision"
    PROCEDURE = "procedure"
    GLOSSARY = "glossary"
    BRIEF = "brief"


class UnitStatus(StrEnum):
    DRAFT = "draft"
    ACTIVE = "active"
    SUPERSEDED = "superseded"
    ARCHIVED = "archived"
    CONTESTED = "contested"


class SignalKind(StrEnum):
    FLAG = "flag"
    UNANSWERED = "unanswered"
    FEEDBACK = "feedback"


class SignalStatus(StrEnum):
    OPEN = "open"
    CONSUMED = "consumed"
    DISMISSED = "dismissed"


class Op(StrEnum):
    ADD = "ADD"
    MERGE = "MERGE"
    UPDATE = "UPDATE"
    SUPERSEDE = "SUPERSEDE"
    CONTRADICT = "CONTRADICT"
    NOOP = "NOOP"
    ARCHIVE = "ARCHIVE"


class ChangeStatus(StrEnum):
    PENDING = "pending"
    APPLIED = "applied"
    REJECTED = "rejected"
    STALE = "stale"


class Caller(BaseModel):
    """Authenticated identity attached to an API, MCP, or CLI call."""

    name: str
    groups: list[str] = Field(default_factory=lambda: [EVERYONE])
    role: Role = Role.READER

    @property
    def is_reviewer(self) -> bool:
        return self.role in (Role.REVIEWER, Role.ADMIN)

    @property
    def is_admin(self) -> bool:
        return self.role == Role.ADMIN or ADMIN in self.groups


class RawDocument(BaseModel):
    """Layer 1 canonical document delivered by a source connector."""

    source: str
    connector: str
    uri: str
    title: str
    text: str
    subject: str = "general"
    topic: str | None = None
    bucket: str = "other"
    doc_kind: str | None = None
    doc_status: str | None = None
    superseded_by: str | None = None
    supersedes: str | None = None
    review_after: str | None = None
    contested: bool = False
    author: str | None = None
    effective_date: datetime | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None
    acl: list[str] = Field(default_factory=lambda: [EVERYONE])
    trust: TrustLevel = TrustLevel.INTERNAL
    distill_mode: DistillMode = DistillMode.AUTO
    front_matter: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def id(self) -> str:
        return "doc_" + sha256(f"{self.source}\0{self.uri}")[:16]

    @property
    def content_hash(self) -> str:
        import json

        payload = "\0".join(
            [
                self.title,
                self.text,
                self.subject,
                self.topic or "",
                self.bucket,
                self.doc_kind or "",
                self.doc_status or "",
                self.superseded_by or "",
                self.supersedes or "",
                self.review_after or "",
                str(self.contested),
                self.author or "",
                self.effective_date.isoformat() if self.effective_date else "",
                ",".join(sorted(self.acl)),
                self.trust.value,
                self.distill_mode.value,
                json.dumps(self.front_matter, sort_keys=True, default=str),
            ]
        )
        return sha256(payload)


class Chunk(BaseModel):
    """Indexed slice of a Layer 1 document."""

    id: str
    doc_id: str
    ord: int
    text: str
    section: str | None = None
    acl: list[str] = Field(default_factory=lambda: [EVERYONE])
    subject: str = "general"
    topic: str | None = None
    bucket: str = "other"
    doc_title: str = ""
    doc_uri: str = ""
    source: str = ""
    connector: str = ""
    trust: TrustLevel = TrustLevel.INTERNAL
    distill_mode: DistillMode = DistillMode.AUTO
    doc_status: str | None = None
    superseded_by: str | None = None
    review_after: str | None = None
    author: str | None = None
    effective_date: datetime | None = None
    quarantine: bool = False
    consolidated: bool = False


class DocLink(BaseModel):
    """Directed link between documents extracted from wikilinks or relative Markdown links."""

    source_doc_id: str
    source_uri: str
    target_raw: str
    target_doc_id: str | None = None
    target_uri: str | None = None
    link_type: str = "wikilink"


class LintIssue(BaseModel):
    """Upkeep issue discovered by a source's vault-lint check."""

    source: str
    check: str
    path: str
    message: str
    subject: str = "general"


class SourceRef(BaseModel):
    """Verified citation tying a Layer 2 distilled unit back to a Layer 1 passage."""

    doc_id: str
    doc_hash: str = ""
    content_sha256: str = ""
    chunk_id: str | None = None
    uri: str
    title: str = ""
    section: str | None = None
    quote: str = ""
    timestamp: datetime | None = None
    author: str | None = None
    connector: str = ""
    trust: TrustLevel = TrustLevel.INTERNAL


_UNIT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


class KnowledgeUnit(BaseModel):
    """Layer 2 parallel distilled fact, lesson, decision, procedure, glossary or brief."""

    id: str = Field(default_factory=lambda: new_id("ku"))

    @field_validator("id")
    @classmethod
    def _validate_id(cls, val: str) -> str:
        if ".." in val or not _UNIT_ID_RE.match(val):
            raise ValueError(f"invalid unit id: {val!r}")
        return val

    kind: UnitKind
    title: str
    body: str
    subject: str = "general"
    topics: list[str] = Field(default_factory=list)
    entities: list[str] = Field(default_factory=list)
    sources: list[SourceRef] = Field(default_factory=list)
    status: UnitStatus = UnitStatus.ACTIVE
    dirty: bool = False
    dirty_reason: str | None = None
    depends_on: list[str] = Field(default_factory=list)
    supersedes: list[str] = Field(default_factory=list)
    superseded_by: str | None = None
    valid_from: datetime | None = None
    confidence: float = 0.8
    owner: str | None = None
    acl: list[str] = Field(default_factory=lambda: [EVERYONE])
    version: int = 1
    created_at: datetime = Field(default_factory=utcnow)
    updated_at: datetime = Field(default_factory=utcnow)
    last_verified: datetime | None = None
    verified_by: str | None = None
    generated_by: str | None = None
    review_every_days: int | None = None

    def embed_text(self) -> str:
        topics = ", ".join(self.topics)
        return f"{self.title}\n{topics}\n{self.body}".strip()

    def newest_source_date(self) -> datetime | None:
        dates = [s.timestamp for s in self.sources if s.timestamp is not None]
        if self.valid_from is not None:
            dates.append(self.valid_from)
        return max(dates) if dates else None


class Signal(BaseModel):
    """Feedback signal: agent flag, unanswered question, or user feedback."""

    id: str = Field(default_factory=lambda: new_id("sig"))
    kind: SignalKind
    status: SignalStatus = SignalStatus.OPEN
    text: str
    suggested_update: str | None = None
    unit_id: str | None = None
    doc_id: str | None = None
    reporter: str = "anonymous"
    acl: list[str] = Field(default_factory=lambda: [EVERYONE])
    created_at: datetime = Field(default_factory=utcnow)


class Candidate(BaseModel):
    """Grounded extraction candidate produced during sleep stage 2 before consolidation."""

    kind: UnitKind
    title: str
    body: str
    subject: str = "general"
    topics: list[str] = Field(default_factory=list)
    entities: list[str] = Field(default_factory=list)
    depends_on: list[str] = Field(default_factory=list)
    sources: list[SourceRef] = Field(default_factory=list)
    confidence: float = 0.5
    acl: list[str] = Field(default_factory=lambda: [EVERYONE])
    valid_from: datetime | None = None
    quarantine: bool = False
    distill_mode: DistillMode = DistillMode.AUTO
    from_signal: str | None = None
    target_hint: str | None = None
    generated_by: str | None = None

    def newest_date(self) -> datetime | None:
        dates = [s.timestamp for s in self.sources if s.timestamp is not None]
        if self.valid_from is not None:
            dates.append(self.valid_from)
        return max(dates) if dates else None

    def to_unit(self) -> KnowledgeUnit:
        return KnowledgeUnit(
            kind=self.kind,
            title=self.title,
            body=self.body,
            subject=self.subject,
            topics=list(self.topics),
            entities=list(self.entities),
            depends_on=list(self.depends_on),
            sources=list(self.sources),
            status=UnitStatus.ACTIVE,
            valid_from=self.valid_from,
            confidence=self.confidence,
            acl=list(self.acl),
            generated_by=self.generated_by,
        )


class Change(BaseModel):
    """Proposed or applied mutation to Layer 2 distilled knowledge, pinning target versions."""

    id: str = Field(default_factory=lambda: new_id("chg"))
    run_id: str
    op: Op
    status: ChangeStatus = ChangeStatus.PENDING
    needs_review: bool = True
    unit: KnowledgeUnit | None = None
    target_ids: list[str] = Field(default_factory=list)
    target_versions: dict[str, int] = Field(default_factory=dict)
    depends_on: str | None = None
    rationale: str = ""
    confidence: float = 0.5
    signal_id: str | None = None
    quarantine: bool = False
    shared_ancestry: bool = False
    same_doc_refinement: bool = False
    distill_mode: DistillMode = DistillMode.AUTO
    created_at: datetime = Field(default_factory=utcnow)
    decided_at: datetime | None = None
    decided_by: str | None = None
    note: str | None = None

    @property
    def title(self) -> str:
        return self.unit.title if self.unit is not None else (self.target_ids[0] if self.target_ids else self.id)


class Probe(BaseModel):
    """Retention rehearsal probe generated for an active Layer 2 unit."""

    id: str = Field(default_factory=lambda: new_id("pr"))
    unit_id: str
    unit_version: int
    question: str
    answer: str
    active: bool = True
    created_at: datetime = Field(default_factory=utcnow)
