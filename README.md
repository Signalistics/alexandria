# Alexandria Engine

Alexandria is a standalone, model-agnostic AI knowledge, document store, and hybrid RAG engine.
It indexes your Markdown vaults and document libraries **without touching or pulling apart your
files**, pairs them with a parallel distilled knowledge layer, and serves everything to both
humans and AI agents over MCP (Streamable HTTP and stdio), REST, and CLI.

## Highlights

- **Untouched canonical docstore:** indexes Markdown vaults (YAML front matter, Obsidian
  `[[wikilinks]]`, `reference/` vs `plans/` vs `records/` vs `inbox/` lifecycle buckets,
  `superseded_by`, `review_after`) and general document libraries (`.md`, `.txt`, `.rst`, `.pdf`,
  `.docx`, `.html`) read-only.
- **Parallel distilled knowledge layer:** maintains an auditor-friendly, git-backed store of
  atomic Markdown units (`fact`, `lesson`, `decision`, `procedure`, `glossary`, `brief`) grounded
  by verbatim quotes and `doc_hash`/`chunk_id` citations, without modifying your canonical files.
- **Wake/Sleep curation & review gate:** runs a 7-stage sleep cycle (triage, extract, consolidate,
  review, anticipate topic briefs, rehearse probes & drift checks, git commit) with configurable
  per-bucket `distill_policy` (`auto`/`review`/`skip`), version-pinned human review, and
  background scheduling.
- **Traces, drops & portable exports:** ingests condensed agent transcripts (Antigravity, Claude
  Code, OMP, generic JSONL, plus incremental `claude-mem` SQLite import) and push-only `drop`
  notes, and exports Open Knowledge Format (`okf`), `SKILL.md` bundles, and compact `dream`
  summaries.
- **Built-in vault upkeep:** reports broken or ambiguous wikilinks, contested notes, overdue
  reference reviews, missing front matter, two-way supersede mismatches, and stuck inbox files
  (`lint_profile: obsidian | alexandria | off`).
- **Lifecycle-aware hybrid RAG:** fuses BM25 (SQLite FTS5) and dense vectors via Reciprocal Rank
  Fusion (RRF) with pre-ranking ACL filtering, relative similarity floors, `reference/` >
  `records/` ranking, and immediate dirty demotion when a cited canonical file changes.
- **Pluggable backends & models:**
  - Vectors: zero-dependency SQLite out of the box, or **Qdrant** via config.
  - Embeddings: local `fastembed` (ONNX), any OpenAI-compatible `/v1/embeddings` endpoint (TEI,
    Ollama, vLLM, LiteLLM), or deterministic `hash` fallback.
  - LLMs: any OpenAI `/chat/completions` or Ollama `/api/chat` endpoint with per-step model
    routing, graceful structured-output fallback, `<think>` stripping, and zero vendor SDKs.
- **Security by default:** skips secret filenames (`.env`, private keys, credentials), scrubs
  credentials/tokens before chunking/embedding, ignores front-matter `acl` overrides, supports
  scoped API keys and trusted-header reverse-proxy auth, defaults stdio MCP to `reader`, and
  sends zero telemetry.

## Quickstart

```bash
git clone <repo-url> alexandria && cd alexandria
uv venv .venv && uv pip install --python .venv/bin/python -e ".[dev]"

# Initialize config pointing at your vault
.venv/bin/alexandria init --name "My Knowledge" --vault /path/to/vault

# Ingest documents (read-only, zero LLM calls)
.venv/bin/alexandria ingest

# Search, ask with citations, inspect upkeep, or distill new knowledge
.venv/bin/alexandria search "deployment rollback"
.venv/bin/alexandria ask "how do we roll back a deploy?"
.venv/bin/alexandria sleep --max-chunks 24
.venv/bin/alexandria review list
.venv/bin/alexandria lint
.venv/bin/alexandria serve

# Push a quick note or export distilled knowledge
.venv/bin/alexandria drop --title "Release note" --subject ops --text "..."
.venv/bin/alexandria export okf ./export-okf
```

## Connecting AI Agents (MCP)

**Stdio (read-only by default):**

```json
{
  "mcpServers": {
    "alexandria": {
      "command": "/path/to/alexandria/.venv/bin/alexandria",
      "args": ["mcp", "--config", "/path/to/alexandria.yaml"]
    }
  }
}
```

**Streamable HTTP:** point any MCP client at `http://<host>:8780/mcp` with an `Authorization: Bearer <key>` header (or behind an authenticating reverse proxy using `auth.mode: proxy`).

## Documentation

- [Getting Started](docs/getting-started.md) — install, first ingest, Web UI tour, and sleep review
- [Configuration Reference](docs/configuration.md) — sources, `distill_policy`, models, embedders, rerankers, Qdrant, and auth
- [Connecting Agents & Clients](docs/connecting-agents.md) — stdio & Streamable HTTP MCP, push drops, `bisect`, and exports

## Testing

```bash
.venv/bin/pytest -v
.venv/bin/ruff check src tests
```

## License

MIT — Copyright (c) 2026 Signalistics. See [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
