# Getting Started

Alexandria indexes your Markdown vaults and document folders **read-only**, builds a parallel
git-backed distilled knowledge layer in a separate `data_dir`, and serves everything over a built-in
Web UI, REST API, CLI, and MCP server.

## Install

```bash
git clone <repo-url> alexandria && cd alexandria
uv venv .venv
uv pip install --python .venv/bin/python -e "."
```

Optional extras:

- Local ONNX embeddings and cross-encoder reranking: `uv pip install -e ".[embed]"`
- Qdrant vector backend: `uv pip install -e ".[qdrant]"`
- Both: `uv pip install -e ".[all]"`

## Initialize and ingest

```bash
# Create alexandria.yaml pointing at your Markdown vault (read-only)
.venv/bin/alexandria init --name "My Library" --vault /path/to/vault

# Ingest documents (zero LLM calls, never modifies your vault)
.venv/bin/alexandria ingest

# Search, inspect vault health, or launch the server + Web UI
.venv/bin/alexandria search "deployment rollback"
.venv/bin/alexandria lint
.venv/bin/alexandria serve
```

Open `http://127.0.0.1:8780/` (or your reverse-proxy URL) to use the built-in Web UI:

- **Ask & Search:** hybrid BM25 + vector search with lifecycle filters and cited AI answers.
- **Inbox:** review pending distilled changes side-by-side with verbatim source quotes, dismiss
  agent flags and unanswered gaps, audit auto-applied units, and check vault upkeep.
- **Documents:** browse your canonical vault/library files, wikilinks, and derived units.
- **Knowledge:** inspect distilled units and topic briefs with git history, Verify, Edit, and Retire.
- **Graph & Factory:** explore the subject/doc/unit link graph, trigger wake/sleep runs, inspect
  model usage, and run the `bisect` retrieval debugger.

## Running sleep distillation

```bash
# Distill a bounded batch of chunks into the parallel git-backed store
.venv/bin/alexandria sleep --max-chunks 24

# Review pending changes from the CLI (or use the Web UI Inbox)
.venv/bin/alexandria review list
.venv/bin/alexandria review show <change-id>
.venv/bin/alexandria review approve <change-id> --by alice
```
