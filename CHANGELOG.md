# Changelog

All notable changes to Alexandria Engine are documented in this file.

## [0.1.1] - 2026-12-06

### Added
- **Pauseable/Abandonable Background Job Runner & Catch-Up (`alexandria.jobs`):**
  - Multi-wave **Catch-Up** mode drains large unconsolidated backlogs with intermediate waves skipping
    brief/probe rebuilds, followed by one final pass for topic briefs and retention probes.
  - Cooperative **Pause / Resume** and **Abandon Run** controls (`GET /api/jobs/current`,
    `POST /api/jobs/{start,pause,abandon}`) that preserve completed batches cleanly.
  - **Parallel Sleep extraction & probe generation** via `sleep.concurrency` (thread-safe `LLMRouter`)
    while preserving deterministic consolidation order.
- **Web UI Job Control Cluster & Admin Settings Page:**
  - Renamed **Graph & Factory** nav tab to **Graph** and added a live Job Control Cluster with a
    dual-mode **Stop** (pause) / **Start** (resume or start) button, **Abandon Run**, job mode
    selector, and live polling progress bar.
  - Added an admin-only **Settings** tab (`GET` / `PATCH /api/settings`) with live `/v1/models`
    discovery, thinking-mode toggle, sleep/catch-up/schedule knobs, per-source `distill_policy`
    editors, timestamped YAML backups, and instant live apply without restarting.
- **Fast Policy Sync:** changing `distill_policy` updates `documents.distill_mode` and
  `chunks.distill_mode` in place without re-chunking or re-embedding unchanged text.

### Fixed
- Disabled Uvicorn's default `proxy_headers=True` (`proxy_headers=False` in `alexandria serve`) so
  `auth.mode: proxy` (`trusted_proxies`) always validates the real TCP peer IP instead of an
  overwritten `X-Forwarded-For` header.

## [0.1.0] - 2026-12-06

Initial public release of **Alexandria Engine** — a standalone, model-agnostic AI knowledge base,
document store, and lifecycle-aware hybrid RAG server that keeps your Markdown vaults and libraries
untouched while maintaining a parallel git-backed distilled knowledge layer.

### Highlights

- **Untouched Layer 1 canonical docstore:**
  - Read-only `vault` connector (YAML front matter, Obsidian `[[wikilinks]]`, `reference/` /
    `records/` / `plans/` / `inbox/` lifecycle buckets, `superseded_by`, `review_after`, built-in
    `vault-lint` with `obsidian` / `alexandria` / `off` profiles).
  - Read-only `library` connector for general document & intake folders (`.md`, `.txt`, `.rst`,
    `.pdf`, `.docx`, `.html`).
  - Pluggable `traces` connector for condensed AI agent transcripts (`claude_code`, `antigravity`,
    `omp`, `messages`) plus incremental `claude-mem` SQLite import — permanently excluded from raw
    search/ask, with distilled lessons strictly held for human review.
  - Push-only `drops` (text notes + file uploads up to 15 MiB) with per-user private buckets
    (`user:<name>` by default) and explicit shared opt-in (`everyone`).
- **Parallel Layer 2 distilled layer & 7-stage wake/sleep curator:**
  - Curator-owned git store (`<data_dir>/distilled/<kind>/<id>.md`) for `fact`, `lesson`,
    `decision`, `procedure`, `glossary`, and precomputed `brief` units.
  - Configurable per-source `distill_policy` (`auto` / `review` / `skip`), verbatim-quote
    verification, unsupported-number and number-loss guards, bucket-aware date guard, strict ACL
    intersection, ancestry-disjoint corroboration (`content_sha256`, `source_url`, multi-author,
    `supersedes`/`depends_on`), and cycle-safe transitive `depends_on` dirty cascades.
  - Version-pinned human Review Inbox (`StaleChange` protection), retention rehearsal probes with
    regression lock, background scheduler, and `okf` / `skills` / `everyone`-only `dream` exports.
- **Lifecycle-aware hybrid RAG & debugging:**
  - SQLite FTS5 (`AND`-first + `OR` fallback + guarded 1-edit unstemmed OSA fuzzy fallback) fused
    with pluggable `VectorStore` (`sqlite` default or `qdrant`) via RRF.
  - Pluggable embeddings (`fastembed`, OpenAI-compatible `/v1/embeddings`, deterministic `hash`),
    optional cross-encoder `Reranker` (`none`, HTTP `/rerank` Cohere/TEI, `fastembed`), native
    abstention diagnostics, whole-envelope token-budgeted `get_context`, and `alexandria bisect`.
- **Model-agnostic serving, security & bundled Web UI:**
  - OpenAI `/chat/completions` and Ollama `/api/chat` router with per-step model routing,
    structured-output fallback, `<think>` stripping, `extra_body`, and SQLite response cache.
  - Zero-Node bundled Web UI at `/` (Ask & Search, Review Inbox with diffs & quotes, Documents,
    Knowledge with git history/Verify/Edit/Retire, SVG Knowledge Graph, admin Factory & Bisect,
    Quick Drop / File Upload modal, API-key login).
  - Stateless Streamable HTTP `/mcp` + read-only-default stdio `alexandria mcp`, REST `/api/*`,
    `none` / `api_keys` / `proxy` auth with isolated `user:`/`key:` personal namespaces, browser
    CSRF + CSP headers, secret scrubbing & filename skipping, UTS #39 confusable/homoglyph &
    invisible-character hardening across injection detection, corroboration, numeric grounding, and
    speaker attribution, zip-bomb/ReDoS/symlink-escape defenses, strict cross-ACL isolation, zero
    telemetry, and a 73-test verification suite including offline poisoning and homoglyph suites.
