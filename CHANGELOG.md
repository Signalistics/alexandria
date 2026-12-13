# Changelog

All notable changes to Alexandria Engine are documented in this file.

## [0.1.3] - 2026-12-13

### Added
- **Controllable `reindex` Background Job & Sliced Unit Embeddings (`alexandria.app`, `alexandria.jobs`, Web UI):**
  added `reindex` as a first-class pauseable/abandonable job mode (`POST /api/jobs/start` with `mode="reindex"` and Web
  UI selector), slicing both chunk and unit embeddings into 64-item batches, skipping trace-chunk embeddings, releasing
  `app.lock()` between embedding slices, and reporting live progress/ETA.
- **Granular Sleep & Catch-Up Stage Progress (`alexandria.sleep`, `alexandria.jobs`):** added stage-level progress
  meters (`stage_done`, `stage_total`, `stage_unit`, stage ETA) across open-signal consolidation, dirty-unit
  reconciliation, topic brief synthesis (including 2-level map-reduce sections), concurrent sliding-window probe
  generation (now pauseable/abandonable with incremental saves), and retention rehearsal.
- **Wake Phase 1 Scan Progress & CLI Progress Bars (`alexandria.ingest`, `alexandria.cli`):** added file-level scan
  progress reporting across vault/library/traces connectors and Rich stderr progress meters for `alexandria ingest`,
  `alexandria reindex`, `alexandria import-claude-mem` (now batched), and `alexandria prune`.
- **Foreground Job Tracking for REST & MCP (`JobManager.track_foreground`):** synchronous `POST /api/ingest`,
  `POST /api/sleep`, and MCP `run_ingest` / `run_sleep` now attach to `JobManager` when idle so live progress appears in
  `/api/jobs/current` and the Web UI.
- **Outbound Standard Webhooks & Drop Deletion (`alexandria.webhooks`, `/api/webhooks/*`, `DELETE /api/drops`).**

### Changed
- **Generic Trace Non-Distillation (`alexandria.config`, `alexandria.ingest.traces`, `alexandria.store.index`,
  `alexandria.sleep.triage`, Settings API/UI):** all trace sources (`type: traces` or `trust: trace`) now resolve
  unconditionally to `distill_mode=skip` and are excluded from `unconsolidated_chunks`, sleep triage, and Layer 2
  distillation regardless of harness, source name, model, or pre-existing SQLite rows.
- **Consolidation Speed & Prefix Caching (`alexandria.sleep`):** kept consolidation JSON schema static for server
  grammar/prefix caches and added parallel conflict-free same-subject consolidation waves.
- **Web UI Theme:** applied unified dark primary theme across the bundled Web UI.

### Fixed
- **Live Wake Progress & Sliced Embedding Batches (`alexandria.ingest.wake`):** `run_wake` now pre-scans doc/chunk
  totals upfront, embeds non-trace chunks in bounded 64-chunk slices with pause/abort checks, and streams live chunk/doc
  progress and ETA to the Web UI.
- Synced `alexandria.__version__` and FastAPI OpenAPI version metadata with `pyproject.toml`.

## [0.1.2] - 2026-12-08

### Added
- **Hierarchical Bounded Topic Briefs (`alexandria.sleep.anticipate`):** builds per-topic briefs
  before subject overviews, rolls up topic briefs + prioritized units via 2-level map-reduce when
  large subjects exceed prompt budgets, bounds stored `sources` refs, and skips regenerating
  unchanged clean briefs.
- **Premise Dependency Extraction (`depends_on`):** consolidation prompts & schemas now emit
  validated, cycle-safe, ACL-monotone `depends_on` links between Layer 2 units so transitive dirty
  cascades activate automatically in production.
- **Filtered Review Queue Bulk Actions & Stale Sweep (`alexandria.sleep.review`, `/api/changes/*`,
  `alexandria review`):** added `subject`/`op`/`min_confidence` filtering on `bulk-approve`, new
  `POST /api/changes/bulk-reject` (`alexandria review bulk-reject`), and
  `POST /api/changes/sweep-stale` (`alexandria review sweep-stale`), wired into the Web UI Inbox.
- **Guarded Same-Doc Internal `UPDATE` Auto-Apply (`review.auto_apply_same_doc_updates`):** allows
  multi-chunk refinements from the same internal `AUTO` document that pass all safety guards to
  auto-apply without creating deep serial `depends_on` review queues (toggleable live in Settings).
- **Paginated `/api/units` & Knowledge UI:** added `limit`, `offset`, `dirty_only`, `q`, and
  `X-Total-Count` response header to `GET /api/units` with debounced server-side search and
  Load More pagination in the Web UI.
- **Database Maintenance (`alexandria prune`) & Vault `bucket_overrides`:** prune old `llm_cache`,
  `sleep_runs`, and log tables with WAL checkpoint + optional `VACUUM`; map custom vault folders to
  lifecycle buckets via `sources[].bucket_overrides`.
- **FastEmbed Thread Cap & Telemetry Guards:** added `embedding.threads` and `reranker.threads`
  (default `4`) and set `HF_HUB_DISABLE_XET=1` / `HF_HUB_DISABLE_TELEMETRY=1` / `DO_NOT_TRACK=1`.

### Fixed
- **Catch-Up Final Pass Briefs & Probes (`alexandria.jobs`, `alexandria.sleep.cycle`):** Catch-Up
  now accumulates `touched_subjects` and `touched_units` across waves, includes subjects missing
  clean briefs and a bounded batch of units missing probes (surviving mid-catchup restarts), and
  runs a dedicated `max_chunks=0` finalization pass.
- **Multi-Line JSONL Trace Auto-Detection (`alexandria.ingest.traces`):** `parse_transcript` now
  scans up to 40 JSON lines instead of only line 1, fixing silent skipping of Claude Code logs
  starting with `last-prompt`/`session-owner` and OMP logs starting with `title`/`model_change`,
  and adds `toolCall`/`toolResult` support.
- **Model-Unloaded HTTP 404 Outage Detection (`alexandria.llm.router`):** `is_outage()` now
  recognizes HTTP 404 `model not currently loaded` / `model_not_found` responses so Catch-Up enters
  `waiting_llm` backoff instead of failing every batch.
- **Consolidation Speed & Determinism:** scoped `Consolidator.related()` to same-subject units
  first (with a stricter cross-subject floor) and added thread-safe concurrent consolidation across
  disjoint subjects within a batch.
- Removed duplicate `_as_datetime` definition in `alexandria.ingest.vault`.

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
