# Connecting AI Agents & Clients

Alexandria exposes the same ACL-scoped knowledge base over **MCP (Streamable HTTP and stdio)**,
**REST (`/api/*`)**, and **CLI**.

## MCP over Stdio (local coding agents)

Stdio defaults strictly to `role: reader` so coding agents can read, search, ask, fetch context,
and flag issues without inheriting reviewer/admin write privileges:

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

## MCP over Streamable HTTP (shared / networked agents)

Start the server (`alexandria serve`) and connect MCP clients to `<server-url>/mcp` with a scoped
Bearer API key:

```bash
.venv/bin/alexandria keys add coding-agent --groups everyone --role reader
```

```json
{
  "mcpServers": {
    "alexandria": {
      "url": "http://127.0.0.1:8780/mcp",
      "headers": {
        "Authorization": "Bearer ax_..."
      }
    }
  }
}
```

## Available MCP Tools

- **Read:** `list_subjects`, `browse_subject`, `search`, `get_document`, `get_unit`, `get_brief`,
  `ask_knowledge`, `get_context` (session summary or whole-envelope token-budgeted query context),
  `whats_new`, `find_experts`, `vault_health`.
- **Feedback:** `flag_knowledge` (agents report outdated or missing facts for human review).
- **Reviewer / Admin only:** `inbox`, `approve_change`, `reject_change`, `verify_knowledge`,
  `retire_knowledge`, `run_ingest`, `run_sleep`, `bisect_search`.

## Push Drops & Exports

```bash
# Push a quick note or web clipping without touching your vault
.venv/bin/alexandria drop --title "Release Note" --subject ops --url "https://example.org/r1" --text "..."

# Debug why a target doc or unit missed top-k
.venv/bin/alexandria bisect "database failover" --target ops/reference/failover.md

# Export distilled knowledge
.venv/bin/alexandria export okf ./export-okf
.venv/bin/alexandria export skills ./export-skills
.venv/bin/alexandria export dream ./dream.jsonl
```
