"""Command-line interface for Alexandria (`alexandria`)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import typer
import uvicorn
from rich.console import Console
from rich.table import Table

from .app import open_app
from .config import default_config_yaml
from .ingest.wake import run_wake
from .model import EVERYONE, Role, new_id
from .security.auth import generate_key, hash_key, normalize_caller_groups
from .serve.answer import ask as run_ask
from .serve.api import create_app
from .serve.mcp_server import build_mcp_server
from .store.search import SearchFilters, hybrid_search

cli = typer.Typer(name="alexandria", no_args_is_help=True, help="Alexandria Knowledge & RAG Engine")
keys_cli = typer.Typer(name="keys", no_args_is_help=True, help="Manage scoped API keys")
cli.add_typer(keys_cli, name="keys")

console = Console()


@cli.command("init")
def cmd_init(
    path: Path = typer.Argument(Path("."), help="Directory to initialize alexandria.yaml in"),
    name: str = typer.Option("Alexandria", "--name", help="Display name for this knowledge base"),
    vault: str = typer.Option("./vault", "--vault", help="Path to your Markdown vault"),
) -> None:
    """Create a starter `alexandria.yaml` configuration file."""
    target_dir = path.resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    cfg_file = target_dir / "alexandria.yaml"
    if cfg_file.exists():
        console.print(f"[yellow]Already exists:[/yellow] {cfg_file}")
        raise typer.Exit(code=1)
    cfg_file.write_text(default_config_yaml(name=name, vault_path=vault), encoding="utf-8")
    console.print(f"[green]Initialized[/green] {cfg_file}")


@cli.command("doctor")
def cmd_doctor(config: Path | None = typer.Option(None, "--config", "-c")) -> None:
    """Inspect config, sources, backends, and index counts."""
    app = open_app(config)
    try:
        console.print_json(json.dumps(app.doctor(), indent=2))
    finally:
        app.close()


@cli.command("ingest")
def cmd_ingest(
    config: Path | None = typer.Option(None, "--config", "-c"),
    source: list[str] = typer.Option([], "--source", "-s", help="Limit ingest to named sources"),
) -> None:
    """Run an incremental wake sync across configured vaults and libraries."""
    app = open_app(config)
    try:
        rep = run_wake(app, sources=source or None)
        console.print(
            f"Synced {rep.sources_synced} source(s): "
            f"+{rep.docs_added} added, ~{rep.docs_updated} updated, "
            f"={rep.docs_unchanged} unchanged, -{rep.docs_deleted} deleted, "
            f"{rep.chunks_written} chunks, {rep.secrets_redacted} secrets scrubbed, "
            f"{rep.dirty_units_marked} units marked dirty, {rep.lint_issues} lint issues."
        )
        for err in rep.errors:
            console.print(f"[red]Error:[/red] {err}")
    finally:
        app.close()


@cli.command("search")
def cmd_search(
    query: str = typer.Argument(..., help="Search query"),
    k: int = typer.Option(8, "-k"),
    layer: Literal["all", "docs", "units", "briefs"] = typer.Option("all", "--layer"),
    subject: str | None = typer.Option(None, "--subject"),
    bucket: str | None = typer.Option(None, "--bucket"),
    groups: str = typer.Option(EVERYONE, "--as", help="Comma-separated ACL groups"),
    include_history: bool = typer.Option(False, "--history"),
    config: Path | None = typer.Option(None, "--config", "-c"),
) -> None:
    """Run hybrid BM25 + vector search over canonical docs and distilled units."""
    app = open_app(config)
    try:
        caller_groups = [g.strip() for g in groups.split(",") if g.strip()]
        hits = hybrid_search(
            app.index,
            app.vectors,
            app.embedder,
            query,
            caller_groups,
            k=k,
            filters=SearchFilters(
                layer=layer,
                subject=subject,
                bucket=bucket,
                include_history=include_history,
            ),
        )
        if not hits:
            console.print("No matching results.")
            return
        table = Table(title=f"Search: {query}")
        table.add_column("#", style="dim")
        table.add_column("Layer")
        table.add_column("Subject/Bucket")
        table.add_column("Title")
        table.add_column("Score", justify="right")
        for i, h in enumerate(hits, 1):
            flags = []
            if h.dirty:
                flags.append("DIRTY")
            if h.stale:
                flags.append("STALE")
            if h.superseded_by:
                flags.append(f"-> {h.superseded_by}")
            suffix = f" [{' '.join(flags)}]" if flags else ""
            table.add_row(str(i), h.layer, f"{h.subject}/{h.bucket}", f"{h.title}{suffix}", f"{h.score:.4f}")
        console.print(table)
    finally:
        app.close()


@cli.command("ask")
def cmd_ask(
    question: str = typer.Argument(..., help="Question to answer with citations"),
    subject: str | None = typer.Option(None, "--subject"),
    groups: str = typer.Option(EVERYONE, "--as", help="Comma-separated ACL groups"),
    include_history: bool = typer.Option(False, "--history"),
    config: Path | None = typer.Option(None, "--config", "-c"),
) -> None:
    """Answer a question using cited context from Alexandria."""
    app = open_app(config)
    try:
        caller_groups = [g.strip() for g in groups.split(",") if g.strip()]
        ans = run_ask(
            app,
            question,
            caller_groups,
            caller="cli",
            subject=subject,
            include_history=include_history,
        )
        console.print(ans.text)
        if ans.citations:
            console.print("\n[bold]Sources:[/bold]")
            for c in ans.citations:
                where = f" ({c.uri})" if c.uri else ""
                console.print(f"  [{c.n}] {c.kind}: {c.title}{where}")
    finally:
        app.close()


@cli.command("lint")
def cmd_lint(
    subject: str | None = typer.Option(None, "--subject"),
    check: str | None = typer.Option(None, "--check"),
    config: Path | None = typer.Option(None, "--config", "-c"),
) -> None:
    """Display vault-lint upkeep issues from the latest ingest."""
    app = open_app(config)
    try:
        issues = app.index.list_lint_issues(subject=subject, check=check)
        if not issues:
            console.print("[green]No vault upkeep issues.[/green]")
            return
        for i in issues:
            console.print(f"[{i.check}] {i.path}: {i.message}")
    finally:
        app.close()


@cli.command("status")
def cmd_status(config: Path | None = typer.Option(None, "--config", "-c")) -> None:
    """Show index statistics."""
    app = open_app(config)
    try:
        console.print_json(json.dumps(app.index.stats(), indent=2))
    finally:
        app.close()


@cli.command("reindex")
def cmd_reindex(config: Path | None = typer.Option(None, "--config", "-c")) -> None:
    """Rebuild all vectors in the configured VectorStore from stored chunks and units."""
    app = open_app(config)
    try:
        counts = app.reindex()
        console.print(f"Reindexed {counts['chunks']} chunks and {counts['units']} units.")
    finally:
        app.close()


@keys_cli.command("add")
def cmd_keys_add(
    name: str = typer.Argument(..., help="Caller name (e.g. coding-agent)"),
    groups: str = typer.Option(EVERYONE, "--groups", help="Comma-separated ACL groups"),
    role: Role = typer.Option(Role.READER, "--role", help="reader | reviewer | admin"),
    config: Path | None = typer.Option(None, "--config", "-c"),
) -> None:
    """Create a scoped API key and print it once."""
    app = open_app(config)
    try:
        raw = generate_key()
        key_id = new_id("key")
        group_list = normalize_caller_groups(
            [g.strip() for g in groups.split(",") if g.strip()],
            role,
        )
        app.index.add_api_key(key_id, name, hash_key(raw), group_list, role)
        console.print(f"id={key_id} name={name} role={role.value} groups={','.join(group_list)}")
        console.print(f"key={raw}")
    finally:
        app.close()


@keys_cli.command("list")
def cmd_keys_list(config: Path | None = typer.Option(None, "--config", "-c")) -> None:
    """List issued API keys."""
    app = open_app(config)
    try:
        console.print_json(json.dumps(app.index.list_api_keys(), indent=2))
    finally:
        app.close()


@keys_cli.command("revoke")
def cmd_keys_revoke(
    key_id: str = typer.Argument(..., help="Key ID to revoke"),
    config: Path | None = typer.Option(None, "--config", "-c"),
) -> None:
    """Revoke an API key by ID."""
    app = open_app(config)
    try:
        if app.index.revoke_api_key(key_id):
            console.print(f"Revoked {key_id}")
        else:
            console.print(f"[red]No such key:[/red] {key_id}")
            raise typer.Exit(code=1)
    finally:
        app.close()


@cli.command("serve")
def cmd_serve(
    host: str | None = typer.Option(None, "--host"),
    port: int | None = typer.Option(None, "--port"),
    config: Path | None = typer.Option(None, "--config", "-c"),
) -> None:
    """Run the HTTP REST + Streamable HTTP MCP server."""
    app = open_app(config)
    bind_host = host or app.cfg.serve.host
    bind_port = port or app.cfg.serve.port
    console.print(f"Alexandria serving on http://{bind_host}:{bind_port}")
    console.print(f"  REST: http://{bind_host}:{bind_port}/api  (OpenAPI /docs)")
    console.print(f"  MCP:  http://{bind_host}:{bind_port}/mcp")
    uvicorn.run(create_app(app), host=bind_host, port=bind_port)


@cli.command("mcp")
def cmd_mcp(
    name: str = typer.Option("local-agent", "--name"),
    groups: str = typer.Option(EVERYONE, "--groups"),
    role: Role = typer.Option(Role.READER, "--role", help="Defaults strictly to reader"),
    config: Path | None = typer.Option(None, "--config", "-c"),
) -> None:
    """Run Alexandria as a local stdio MCP server (read-only by default)."""
    app = open_app(config)
    group_list = [g.strip() for g in groups.split(",") if g.strip()]
    server = build_mcp_server(app, default_name=name, default_groups=group_list, default_role=role)
    server.run(transport="stdio")


def main() -> None:
    cli()
