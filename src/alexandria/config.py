"""YAML + environment configuration for Alexandria."""

from __future__ import annotations

import datetime
import fnmatch
import os
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field

from .errors import ConfigError
from .model import EVERYONE, DistillMode, Op, Role, TrustLevel, UnitKind


def _env_secret(env_name: str | None) -> str | None:
    if not env_name:
        return None
    val = os.environ.get(env_name, "").strip()
    return val or None


DEFAULT_VAULT_DISTILL_POLICY: dict[str, DistillMode] = {
    "reference": DistillMode.AUTO,
    "records": DistillMode.AUTO,
    "plans": DistillMode.REVIEW,
    "inbox": DistillMode.REVIEW,
    "other": DistillMode.REVIEW,
}


class SourceConfig(BaseModel):
    name: str
    type: Literal["vault", "library", "traces", "drops"]
    path: str = ""
    acl: list[str] = Field(default_factory=lambda: [EVERYONE])
    subject_mode: Literal["folder", "fixed"] = "folder"
    subject: str = "general"
    trust: TrustLevel | None = None
    distill: bool = True
    distill_policy: dict[str, DistillMode] = Field(default_factory=dict)
    bucket_overrides: dict[str, str] = Field(default_factory=dict)
    lint_profile: Literal["obsidian", "alexandria", "off"] = "obsidian"
    review_days: int = 90
    inbox_days: int = 7
    frozen: list[str] = Field(default_factory=list)
    nested_projects: list[str] = Field(default_factory=list)
    ignore: list[str] = Field(default_factory=list)
    include: list[str] = Field(default_factory=list)
    options: dict[str, Any] = Field(default_factory=dict)

    def resolved_trust(self) -> TrustLevel:
        if self.trust is not None:
            return self.trust
        if self.type == "traces":
            return TrustLevel.TRACE
        if self.type == "drops":
            return TrustLevel.EXTERNAL
        return TrustLevel.INTERNAL

    def resolve_distill_mode(
        self,
        *,
        bucket: str,
        rel_path: str,
        superseded: bool = False,
        archived: bool = False,
        contested: bool = False,
        frozen: bool = False,
    ) -> DistillMode:
        """Resolve whether a document is eligible for auto-distill, review-only, or skip."""
        if (
            not self.distill
            or self.type == "traces"
            or self.resolved_trust() == TrustLevel.TRACE
            or superseded
            or archived
            or contested
            or frozen
        ):
            return DistillMode.SKIP
        if self.resolved_trust() == TrustLevel.EXTERNAL:
            return DistillMode.REVIEW
        # Explicit path-glob overrides take precedence over bucket rules.
        for pattern, mode in self.distill_policy.items():
            if ("/" in pattern or "*" in pattern) and fnmatch.fnmatch(rel_path, pattern):
                return mode
        if bucket in self.distill_policy:
            return self.distill_policy[bucket]
        if self.type == "vault":
            return DEFAULT_VAULT_DISTILL_POLICY.get(bucket, DistillMode.REVIEW)
        return DistillMode.AUTO


class ProviderConfig(BaseModel):
    base_url: str = "http://127.0.0.1:11434/v1"
    api: Literal["auto", "openai", "ollama"] = "auto"
    api_key_env: str | None = None
    structured: Literal["json_schema", "json_object", "prompt"] = "json_schema"
    stream: bool = True
    timeout_s: float = 180.0
    read_timeout_s: float = 60.0
    max_retries: int = 3
    retry_backoff_s: float = 2.0
    num_ctx: int = 8192
    think: bool = False
    extra_body: dict[str, Any] = Field(default_factory=dict)

    def api_key(self) -> str | None:
        return _env_secret(self.api_key_env)

    def resolved_api(self) -> Literal["openai", "ollama"]:
        if self.api != "auto":
            return self.api
        if ":11434" in self.base_url:
            return "ollama"
        return "openai"


class ModelRef(BaseModel):
    provider: str = "default"
    model: str

    @property
    def id(self) -> str:
        return self.model if self.provider == "default" else f"{self.model}@{self.provider}"


class LLMConfig(BaseModel):
    base_url: str = "http://127.0.0.1:11434/v1"
    api: Literal["auto", "openai", "ollama"] = "auto"
    api_key_env: str | None = None
    structured: Literal["json_schema", "json_object", "prompt"] = "json_schema"
    stream: bool = True
    timeout_s: float = 180.0
    read_timeout_s: float = 60.0
    max_retries: int = 3
    retry_backoff_s: float = 2.0
    num_ctx: int = 8192
    think: bool = False
    temperature: float = 0.1
    max_tokens: int = 4096
    extra_body: dict[str, Any] = Field(default_factory=dict)
    providers: dict[str, ProviderConfig] = Field(default_factory=dict)
    models: dict[str, str | ModelRef] = Field(
        default_factory=lambda: {"fast": "qwen3:4b", "strong": "qwen3:8b", "answer": "qwen3:8b"}
    )
    routes: dict[str, str] = Field(default_factory=dict)

    def provider(self, name: str) -> ProviderConfig:
        if name == "default":
            return ProviderConfig(
                base_url=self.base_url,
                api=self.api,
                api_key_env=self.api_key_env,
                structured=self.structured,
                stream=self.stream,
                timeout_s=self.timeout_s,
                read_timeout_s=self.read_timeout_s,
                max_retries=self.max_retries,
                retry_backoff_s=self.retry_backoff_s,
                num_ctx=self.num_ctx,
                think=self.think,
                extra_body=dict(self.extra_body),
            )
        if name not in self.providers:
            raise ConfigError(f"unknown LLM provider: {name!r}")
        return self.providers[name]

    def role_for(self, default_role: str, purpose: str) -> str:
        return self.routes.get(purpose, default_role)

    def resolve_model(self, role: str, purpose: str) -> ModelRef:
        target_role = self.role_for(role, purpose)
        if target_role not in self.models:
            raise ConfigError(f"unknown LLM role {target_role!r} (for purpose {purpose!r})")
        spec = self.models[target_role]
        if isinstance(spec, ModelRef):
            return spec
        if "@" in spec:
            model_name, prov = spec.rsplit("@", 1)
            return ModelRef(provider=prov, model=model_name)
        return ModelRef(provider="default", model=spec)


class EmbeddingConfig(BaseModel):
    provider: Literal["hash", "api", "fastembed"] = "hash"
    base_url: str = "http://127.0.0.1:11434/v1"
    api_key_env: str | None = None
    model: str = "nomic-embed-text"
    dimensions: int = 384
    query_prefix: str = ""
    document_prefix: str = ""
    timeout_s: float = 60.0
    threads: int | None = 4

    def api_key(self) -> str | None:
        return _env_secret(self.api_key_env)


class RerankerConfig(BaseModel):
    provider: Literal["none", "api", "fastembed"] = "none"
    flavor: Literal["cohere", "tei"] = "cohere"
    base_url: str = "http://127.0.0.1:8081"
    api_key_env: str | None = None
    model: str = "BAAI/bge-reranker-base"
    top_n: int = 20
    timeout_s: float = 30.0
    threads: int | None = 4

    def api_key(self) -> str | None:
        return _env_secret(self.api_key_env)


class VectorStoreConfig(BaseModel):
    backend: Literal["sqlite", "qdrant"] = "sqlite"
    qdrant_url: str = "http://127.0.0.1:6333"
    qdrant_api_key_env: str | None = None
    collection: str = "alexandria"


class ApiKeyEntry(BaseModel):
    name: str
    key_env: str
    groups: list[str] = Field(default_factory=lambda: [EVERYONE])
    role: Role = Role.READER


class ProxyAuthConfig(BaseModel):
    user_header: str = "Remote-User"
    groups_header: str = "Remote-Groups"
    trusted_proxies: list[str] = Field(default_factory=lambda: ["127.0.0.1", "::1"])
    default_role: Role = Role.READER
    reviewer_groups: list[str] = Field(default_factory=lambda: ["reviewers"])
    admin_users: list[str] = Field(default_factory=list)
    admin_groups: list[str] = Field(default_factory=lambda: ["admins"])


class AuthConfig(BaseModel):
    mode: Literal["none", "api_keys", "proxy"] = "none"
    api_keys: list[ApiKeyEntry] = Field(default_factory=list)
    proxy: ProxyAuthConfig = Field(default_factory=ProxyAuthConfig)


class ServeConfig(BaseModel):
    host: str = "127.0.0.1"
    port: int = 8780
    default_groups: list[str] = Field(default_factory=lambda: [EVERYONE])
    public_url: str | None = None


class ChunkingConfig(BaseModel):
    size: int = 1200
    overlap: int = 150


class SleepConfig(BaseModel):
    batch_chunks: int = 4
    max_chunks_per_run: int = 200
    concurrency: int = 1
    catchup_wave_size: int = 400
    catchup_briefs_at_end: bool = True
    catchup_rehearsal_at_end: bool = True
    catchup_outage_retries: int = 12
    catchup_outage_backoff_s: float = 10.0
    min_chunk_chars: int = 40
    similar_k: int = 6
    similarity_floor: float = 0.15
    merge_similarity: float = 0.25
    brief_min_units: int = 2
    max_briefs_per_run: int = 20
    probe_sample: int = 10
    retention_drop_threshold: float = 0.2


class ReviewConfig(BaseModel):
    auto_apply_ops: list[Op] = Field(default_factory=lambda: [Op.ADD, Op.MERGE])
    auto_apply_same_doc_updates: bool = True
    min_confidence: float = 0.75
    review_kinds: list[UnitKind] = Field(default_factory=list)
    traces_need_review: bool = True


class ContextConfig(BaseModel):
    window_days: int = 14
    promote: int = 8
    gaps: int = 5
    max_chars: int = 3500


class TracesConfig(BaseModel):
    idle_minutes: int = 10
    max_chars: int = 60_000
    subject_map: dict[str, str] = Field(default_factory=dict)


class AutoConfig(BaseModel):
    enabled: bool = False
    ingest_every_minutes: int = 10
    sleep_at: str | None = "02:00"
    sleep_when_buffer: int = 150
    sleep_when_flags: int = 3
    min_minutes_between_sleeps: int = 60


class WebhookEndpointConfig(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    url: str = Field(min_length=1, max_length=2048)
    events: list[str] = Field(default_factory=lambda: ["*"])
    secret_env: str | None = None
    secret: str | None = None
    enabled: bool = True

    def resolved_secret(self) -> str | None:
        if self.secret_env:
            val = _env_secret(self.secret_env)
            if val:
                return val
        return (self.secret or "").strip() or None


class WebhooksConfig(BaseModel):
    allow_local: bool = False
    endpoints: list[WebhookEndpointConfig] = Field(default_factory=list)


class Config(BaseModel):
    name: str = "Alexandria"
    data_dir: str = ".alexandria-data"
    sources: list[SourceConfig] = Field(default_factory=list)
    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    sleep: SleepConfig = Field(default_factory=SleepConfig)
    review: ReviewConfig = Field(default_factory=ReviewConfig)
    context: ContextConfig = Field(default_factory=ContextConfig)
    traces: TracesConfig = Field(default_factory=TracesConfig)
    auto: AutoConfig = Field(default_factory=AutoConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    reranker: RerankerConfig = Field(default_factory=RerankerConfig)
    vector_store: VectorStoreConfig = Field(default_factory=VectorStoreConfig)
    auth: AuthConfig = Field(default_factory=AuthConfig)
    serve: ServeConfig = Field(default_factory=ServeConfig)
    webhooks: WebhooksConfig = Field(default_factory=WebhooksConfig)

    # Set at load time so relative paths resolve against the config file directory.
    config_dir: Path = Field(default_factory=Path.cwd, exclude=True)
    config_path: Path | None = Field(default=None, exclude=True)

    def resolve_path(self, raw: str) -> Path:
        p = Path(os.path.expanduser(raw))
        return p if p.is_absolute() else (self.config_dir / p).resolve()

    @property
    def resolved_data_dir(self) -> Path:
        return self.resolve_path(self.data_dir)


def load_config(path: Path) -> Config:
    path = path.resolve()
    if not path.exists():
        raise ConfigError(f"config file not found: {path}")
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as e:
        raise ConfigError(f"invalid YAML in {path}: {e}") from e
    if not isinstance(raw, dict):
        raise ConfigError(f"config root must be a YAML mapping: {path}")
    try:
        cfg = Config.model_validate(raw)
    except Exception as e:
        raise ConfigError(f"invalid configuration in {path}: {e}") from e
    cfg.config_dir = path.parent
    cfg.config_path = path
    return cfg


def save_config(cfg: Config, path: Path | None = None) -> Path:
    """Persist `cfg` to YAML atomically after creating a timestamped backup of the previous file."""
    target = (path or cfg.config_path or (cfg.config_dir / "alexandria.yaml")).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        ts = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        backup = target.with_name(f"{target.name}.bak-{ts}")
        if not backup.exists():
            backup.write_text(target.read_text(encoding="utf-8"), encoding="utf-8")
    data = cfg.model_dump(mode="json", exclude_none=True)
    tmp = target.with_name(f".{target.name}.tmp")
    tmp.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
    os.replace(tmp, target)
    cfg.config_path = target
    cfg.config_dir = target.parent
    return target


def default_config_yaml(name: str = "Alexandria", vault_path: str = "./vault") -> str:
    return (
        f"name: {name}\n"
        f"data_dir: .alexandria-data\n\n"
        f"sources:\n"
        f"  - name: vault\n"
        f"    type: vault\n"
        f"    path: {vault_path}\n"
        f"    acl: [everyone]\n"
        f"    lint_profile: obsidian\n"
        f"    distill: true\n\n"
        f"embedding:\n"
        f"  provider: hash\n"
        f"  dimensions: 384\n\n"
        f"vector_store:\n"
        f"  backend: sqlite\n\n"
        f"llm:\n"
        f"  base_url: http://127.0.0.1:11434/v1\n"
        f"  models:\n"
        f"    fast: qwen3:4b\n"
        f"    strong: qwen3:8b\n"
        f"    answer: qwen3:8b\n\n"
        f"auth:\n"
        f"  mode: none\n\n"
        f"serve:\n"
        f"  host: 127.0.0.1\n"
        f"  port: 8780\n"
    )
