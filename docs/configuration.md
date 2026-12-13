# Configuration Reference

Alexandria reads `alexandria.yaml` (override with `--config /path/to/file.yaml` or `ALEXANDRIA_CONFIG`).
Relative paths resolve against the directory containing the config file.

## Sources & `distill_policy`

Supported source types:

- `vault`: Markdown vault with YAML front matter, Obsidian `[[wikilinks]]`, lifecycle buckets
  (`reference/`, `records/`, `plans/`, `inbox/`), and built-in `vault-lint` (`lint_profile: obsidian | alexandria | off`).
- `library`: General document or intake folder (`.md`, `.txt`, `.rst`, `.pdf`, `.docx`, `.html`).
- `traces`: Condensed AI agent session transcripts (`claude_code`, `antigravity`, `omp`, `messages`, or `auto`).
  Raw trace documents are permanently excluded from search/ask and are never distilled into Layer 2 regardless of harness or model.

Per-source `distill_policy` maps bucket names or path globs (`auto`, `review`, or `skip`) to control
which documents auto-apply vs. wait for human review:

```yaml
sources:
  - name: vault
    type: vault
    path: /path/to/vault
    acl: [everyone]
    lint_profile: obsidian
    distill: true
    distill_policy:
      reference: auto
      records: auto
      plans: review
      inbox: review
      "**/archive/**": skip
```

## Models, Embeddings & Reranker

Alexandria talks directly to any OpenAI `/chat/completions` or Ollama `/api/chat` endpoint with
zero vendor SDKs:

```yaml
llm:
  base_url: http://127.0.0.1:4000/v1
  api_key_env: MY_LLM_API_KEY
  max_tokens: 4096
  extra_body: {}   # e.g. chat_template_kwargs for local reasoning servers
  models:
    fast: my-fast-model
    strong: my-strong-model
    answer: my-answer-model

embedding:
  provider: fastembed          # hash | fastembed | api
  model: BAAI/bge-small-en-v1.5
  dimensions: 384

reranker:
  provider: none               # none | api | fastembed
  flavor: cohere               # cohere (Cohere/Jina/vLLM/LiteLLM) | tei
  base_url: http://127.0.0.1:8081
  top_n: 20

vector_store:
  backend: sqlite              # sqlite | qdrant
  qdrant_url: http://127.0.0.1:6333
  collection: alexandria
```

## Authentication

- `auth.mode: none`: loopback-only local development.
- `auth.mode: api_keys`: Bearer tokens (`ax_...`) managed with `alexandria keys add/list/revoke`.
  The Web UI automatically displays a key sign-in dialog backed by an `HttpOnly`, `SameSite=Lax` cookie.
- `auth.mode: proxy`: trusts reverse-proxy identity headers (`Remote-User`, `Remote-Groups`) strictly
  from listed `trusted_proxies`, mapping groups to `reader`, `reviewer`, or `admin`. Bearer API keys
  remain accepted alongside proxy auth for headless agents and MCP clients.
