"""Command-line interface for Alexandria (`alexandria`)."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Literal

import typer
import uvicorn
from rich.console import Console
from rich.progress import BarColumn, MofNCompleteColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from rich.table import Table

from .app import open_app
from .config import default_config_yaml
from .export import export_dream, export_okf, export_skills
from .ingest.drops import save_drop
from .ingest.traces import import_claude_mem_db
from .ingest.wake import WakeReport, _build_chunks_for_doc, _commit_doc_batch, _scrub_document, run_wake
from .model import EVERYONE, ChangeStatus, Role, new_id
from .security.auth import generate_key, hash_key, normalize_caller_groups
from .serve.answer import ask as run_ask
from .serve.api import create_app
from .serve.mcp_server import build_mcp_server
from .sleep.cycle import run_sleep
from .sleep.review import (
    approve,
    approve_ready_changes,
    clear_regression,
    describe_change,
    reject,
    reject_pending_changes,
    retire_unit,
    sweep_stale_changes,
    verify_unit,
)
from .store.bisect import bisect_retrieval
from .store.search import SearchFilters, hybrid_search

cli = typer.Typer(name="alexandria", no_args_is_help=True, help="Alexandria Knowledge & RAG Engine")
keys_cli = typer.Typer(name="keys", no_args_is_help=True, help="Manage scoped API keys")
review_cli = typer.Typer(name="review", no_args_is_help=True, help="Review pending distilled knowledge changes")
export_cli = typer.Typer(name="export", no_args_is_help=True, help="Export distilled knowledge")
cli.add_typer(keys_cli, name="keys")
cli.add_typer(review_cli, name="review")
cli.add_typer(export_cli, name="export")

console = Console()
err_console = Console(stderr=True)


@contextmanager
def _cli_progress(initial_description: str) -> Iterator[Callable[[str, int, int, str], None]]:
    """Render a compact Rich progress meter on stderr so stdout output stays pipe/JSON-clean."""
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        console=err_console,
        transient=True,
    ) as prog:
        task_id = prog.add_task(initial_description, total=None)

        def _cb(_stage: str, done: int, total: int, message: str) -> None:
            prog.update(
                task_id,
                description=message,
                total=total if total > 0 else None,
                completed=done if total > 0 else 0,
            )

        yield _cb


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
        with _cli_progress("Scanning sources…") as on_progress:
            rep = run_wake(app, sources=source or None, progress=on_progress)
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
            reranker=app.reranker,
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
        with _cli_progress("Preparing reindex…") as on_progress:
            counts = app.reindex(progress=on_progress)
        console.print(f"Reindexed {counts['chunks']} chunks and {counts['units']} units.")
    finally:
        app.close()


@cli.command("prune")
def cmd_prune(
    cache_days: int = typer.Option(30, "--cache-days", help="Delete LLM cache entries older than N days"),
    cache_max_rows: int = typer.Option(5000, "--cache-max-rows", help="Keep at most N newest LLM cache entries"),
    keep_sleep_runs: int = typer.Option(50, "--keep-sleep-runs", help="Keep the N most recent sleep run rows"),
    log_days: int = typer.Option(30, "--log-days", help="Delete call_log and unit_usage rows older than N days"),
    vacuum: bool = typer.Option(False, "--vacuum", help="Run SQLite VACUUM to reclaim freed pages on disk"),
    config: Path | None = typer.Option(None, "--config", "-c"),
) -> None:
    """Prune old LLM cache entries, sleep_runs history, and logs; checkpoint WAL (and optionally VACUUM)."""
    app = open_app(config)
    try:
        label = "Pruning index & running SQLite VACUUM…" if vacuum else "Pruning index & checkpointing WAL…"
        with err_console.status(label), app.lock():
            removed = app.index.prune_maintenance(
                llm_cache_days=cache_days,
                llm_cache_max_rows=cache_max_rows,
                keep_sleep_runs=keep_sleep_runs,
                log_days=log_days,
                vacuum=vacuum,
            )
        console.print_json(json.dumps({"pruned": removed, "vacuum": vacuum}, indent=2))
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


@cli.command("sleep")
def cmd_sleep(
    max_chunks: int | None = typer.Option(None, "--max-chunks"),
    no_briefs: bool = typer.Option(False, "--no-briefs"),
    no_rehearsal: bool = typer.Option(False, "--no-rehearsal"),
    config: Path | None = typer.Option(None, "--config", "-c"),
) -> None:
    """Run one 7-stage sleep curation pass."""
    app = open_app(config)
    try:
        rep = run_sleep(
            app,
            max_chunks=max_chunks,
            briefs=not no_briefs,
            rehearsal=not no_rehearsal,
            progress=console.print,
        )
        console.print_json(json.dumps(rep.stats(), indent=2, default=str))
    finally:
        app.close()


@cli.command("drop")
def cmd_drop(
    file: Path | None = typer.Option(None, "--file", "-f", help="Path to a text/Markdown file to drop"),
    text: str | None = typer.Option(None, "--text", help="Inline text to capture"),
    title: str | None = typer.Option(None, "--title"),
    source_url: str | None = typer.Option(None, "--url"),
    subject: str = typer.Option("general", "--subject"),
    groups: str = typer.Option(EVERYONE, "--acl"),
    config: Path | None = typer.Option(None, "--config", "-c"),
) -> None:
    """Push an external note/article drop into Alexandria with drift detection."""
    body = file.read_text(encoding="utf-8", errors="replace") if file else (text or "")
    if not body.strip():
        console.print("[red]Provide --file or --text[/red]")
        raise typer.Exit(code=1)
    app = open_app(config)
    try:
        res = save_drop(
            app,
            text=body,
            title=title or (file.stem if file else None),
            source_url=source_url,
            subject=subject,
            acl=[g.strip() for g in groups.split(",") if g.strip()],
            reporter="cli",
        )
        console.print_json(json.dumps(res.__dict__, indent=2))
    finally:
        app.close()


@cli.command("import-claude-mem")
def cmd_import_claude_mem(
    db_path: Path = typer.Argument(..., help="Path to frozen claude-mem SQLite DB"),
    subject: str = typer.Option("general", "--subject"),
    limit: int | None = typer.Option(None, "--limit"),
    config: Path | None = typer.Option(None, "--config", "-c"),
) -> None:
    """Import observations from a frozen claude-mem SQLite DB into the review-only sleep buffer."""
    app = open_app(config)
    try:
        docs = import_claude_mem_db(db_path, subject=subject, limit=limit)
        rep = WakeReport()
        total = len(docs)
        with _cli_progress(f"Importing {total} claude-mem observations…") as on_progress, app.wake_lock():
            existing = app.index.document_hashes("claude-mem")
            pending_batch = []
            for idx, doc in enumerate(docs, 1):
                clean, redacted = _scrub_document(doc)
                if existing.get(clean.id) == clean.content_hash:
                    rep.docs_unchanged += 1
                else:
                    rep.secrets_redacted += redacted
                    pending_batch.append((clean, _build_chunks_for_doc(app, clean, rep)))
                    rep.docs_added += 1
                if pending_batch and (len(pending_batch) >= 64 or idx == total):
                    _commit_doc_batch(app, pending_batch, rep)
                    pending_batch.clear()
                if idx == total or idx % 20 == 0:
                    on_progress("import", idx, total, f"Importing claude-mem ({idx}/{total} observations)")
        console.print(
            f"Imported {rep.docs_added} claude-mem observations ({rep.docs_unchanged} unchanged, "
            f"{rep.chunks_written} chunks, {rep.secrets_redacted} secrets scrubbed) for review-only sleep."
        )
    finally:
        app.close()


@review_cli.command("list")
def cmd_review_list(config: Path | None = typer.Option(None, "--config", "-c")) -> None:
    """List pending distilled knowledge changes awaiting review."""
    app = open_app(config)
    try:
        pending = app.index.list_changes(status=ChangeStatus.PENDING)
        if not pending:
            console.print("[green]No pending changes.[/green]")
            return
        for c in pending:
            q = " [QUARANTINED]" if c.quarantine else ""
            console.print(f"{c.id}  {c.op.value:<10}  conf={c.confidence:.2f}{q}  {c.title}")
    finally:
        app.close()


@review_cli.command("show")
def cmd_review_show(
    change_id: str = typer.Argument(...),
    config: Path | None = typer.Option(None, "--config", "-c"),
) -> None:
    """Show one pending change side-by-side with its target unit(s)."""
    app = open_app(config)
    try:
        chg = app.index.get_change(change_id)
        if chg is None:
            console.print(f"[red]No change {change_id}[/red]")
            raise typer.Exit(code=1)
        console.print_json(json.dumps(describe_change(app, chg), indent=2, default=str))
    finally:
        app.close()


@review_cli.command("approve")
def cmd_review_approve(
    change_id: str = typer.Argument(...),
    by: str = typer.Option("cli-reviewer", "--by"),
    note: str | None = typer.Option(None, "--note"),
    redact_trace_quotes: bool = typer.Option(False, "--redact-trace-quotes"),
    config: Path | None = typer.Option(None, "--config", "-c"),
) -> None:
    """Approve a pending change and commit it to the distilled git store."""
    app = open_app(config)
    try:
        chg = approve(app, change_id, by=by, note=note, redact_trace_quotes=redact_trace_quotes)
        console.print(f"[green]Approved[/green] {chg.id}: {chg.title}")
    finally:
        app.close()


@review_cli.command("reject")
def cmd_review_reject(
    change_id: str = typer.Argument(...),
    by: str = typer.Option("cli-reviewer", "--by"),
    note: str | None = typer.Option(None, "--note"),
    config: Path | None = typer.Option(None, "--config", "-c"),
) -> None:
    """Reject a pending change."""
    app = open_app(config)
    try:
        chg = reject(app, change_id, by=by, note=note)
        console.print(f"[yellow]Rejected[/yellow] {chg.id}")
    finally:
        app.close()


@review_cli.command("clear-regression")
def cmd_review_clear_regression(config: Path | None = typer.Option(None, "--config", "-c")) -> None:
    """Clear an open retention regression lock so auto-apply can resume."""
    app = open_app(config)
    try:
        clear_regression(app)
        console.print("[green]Cleared retention regression lock.[/green]")
    finally:
        app.close()


@review_cli.command("bulk-approve")
def cmd_review_bulk_approve(
    subject: str | None = typer.Option(None, "--subject"),
    op: str | None = typer.Option(None, "--op", help="ADD | MERGE | UPDATE | SUPERSEDE | CONTRADICT | ARCHIVE"),
    min_confidence: float | None = typer.Option(None, "--min-confidence"),
    max_count: int = typer.Option(100, "--max-count"),
    by: str = typer.Option("cli-reviewer", "--by"),
    note: str | None = typer.Option(None, "--note"),
    config: Path | None = typer.Option(None, "--config", "-c"),
) -> None:
    """Bulk-approve ready pending changes in oldest-first dependency order."""
    from .model import ADMIN, Op

    op_enum = Op(op.upper()) if op else None
    app = open_app(config)
    try:
        res = approve_ready_changes(
            app,
            by=by,
            caller_groups=[ADMIN],
            subject=subject,
            op=op_enum,
            min_confidence=min_confidence,
            max_count=max_count,
            note=note,
        )
        console.print_json(json.dumps(res, indent=2))
    finally:
        app.close()


@review_cli.command("bulk-reject")
def cmd_review_bulk_reject(
    subject: str | None = typer.Option(None, "--subject"),
    op: str | None = typer.Option(None, "--op"),
    max_confidence: float | None = typer.Option(None, "--max-confidence"),
    max_count: int = typer.Option(100, "--max-count"),
    by: str = typer.Option("cli-reviewer", "--by"),
    note: str | None = typer.Option(None, "--note"),
    config: Path | None = typer.Option(None, "--config", "-c"),
) -> None:
    """Bulk-reject matching pending changes."""
    from .model import ADMIN, Op

    op_enum = Op(op.upper()) if op else None
    app = open_app(config)
    try:
        res = reject_pending_changes(
            app,
            by=by,
            caller_groups=[ADMIN],
            subject=subject,
            op=op_enum,
            max_confidence=max_confidence,
            max_count=max_count,
            note=note,
        )
        console.print_json(json.dumps(res, indent=2))
    finally:
        app.close()


@review_cli.command("sweep-stale")
def cmd_review_sweep_stale(config: Path | None = typer.Option(None, "--config", "-c")) -> None:
    """Mark pending changes whose pinned target moved on or parent failed as STALE."""
    from .model import ADMIN

    app = open_app(config)
    try:
        res = sweep_stale_changes(app, caller_groups=[ADMIN])
        console.print_json(json.dumps(res, indent=2))
    finally:
        app.close()


@cli.command("verify")
def cmd_verify(
    unit_id: str = typer.Argument(...),
    by: str = typer.Option("cli-reviewer", "--by"),
    config: Path | None = typer.Option(None, "--config", "-c"),
) -> None:
    """Confirm a distilled unit is still true."""
    app = open_app(config)
    try:
        u = verify_unit(app, unit_id, by=by)
        console.print(f"[green]Verified[/green] {u.id} (v{u.version}): {u.title}")
    finally:
        app.close()


@cli.command("retire")
def cmd_retire(
    unit_id: str = typer.Argument(...),
    by: str = typer.Option("cli-reviewer", "--by"),
    note: str | None = typer.Option(None, "--note"),
    config: Path | None = typer.Option(None, "--config", "-c"),
) -> None:
    """Archive/retire a distilled unit."""
    app = open_app(config)
    try:
        u = retire_unit(app, unit_id, by=by, note=note)
        console.print(f"[yellow]Retired[/yellow] {u.id}: {u.title}")
    finally:
        app.close()


@export_cli.command("okf")
def cmd_export_okf(
    out_dir: Path = typer.Argument(...),
    include_history: bool = typer.Option(False, "--include-history"),
    groups: str = typer.Option(EVERYONE, "--as"),
    config: Path | None = typer.Option(None, "--config", "-c"),
) -> None:
    """Export visible units as an Open Knowledge Format (OKF v0.3) JSON bundle."""
    app = open_app(config)
    try:
        res = export_okf(
            app,
            out_dir,
            groups=[g.strip() for g in groups.split(",") if g.strip()],
            include_history=include_history,
        )
        console.print_json(json.dumps(res, indent=2))
    finally:
        app.close()


@export_cli.command("skills")
def cmd_export_skills(
    out_dir: Path = typer.Argument(...),
    groups: str = typer.Option(EVERYONE, "--as"),
    config: Path | None = typer.Option(None, "--config", "-c"),
) -> None:
    """Export active procedure units as Agent Skills folders."""
    app = open_app(config)
    try:
        res = export_skills(app, out_dir, groups=[g.strip() for g in groups.split(",") if g.strip()])
        console.print_json(json.dumps(res, indent=2))
    finally:
        app.close()


@export_cli.command("dream")
def cmd_export_dream(
    out_path: Path = typer.Argument(...),
    config: Path | None = typer.Option(None, "--config", "-c"),
) -> None:
    """Export everyone-visible Q&A JSONL for optional weight consolidation."""
    app = open_app(config)
    try:
        res = export_dream(app, out_path)
        console.print_json(json.dumps(res, indent=2))
    finally:
        app.close()


@cli.command("bisect")
def cmd_bisect(
    query: str = typer.Argument(..., help="Search query to debug"),
    target: str = typer.Option(..., "--target", "-t", help="Expected doc_id, chunk_id, unit_id, or relative URI"),
    k: int = typer.Option(8, "--k", "-k"),
    subject: str | None = typer.Option(None, "--subject"),
    groups: str = typer.Option(EVERYONE, "--as", help="Comma-separated ACL groups"),
    include_history: bool = typer.Option(False, "--history"),
    config: Path | None = typer.Option(None, "--config", "-c"),
) -> None:
    """Explain why a target document or distilled unit missed top-k for a query."""
    app = open_app(config)
    try:
        caller_groups = [g.strip() for g in groups.split(",") if g.strip()]
        rep = bisect_retrieval(
            app,
            query,
            target,
            caller_groups,
            k=k,
            filters=SearchFilters(subject=subject, include_history=include_history),
            allow_acl_diagnostics=True,
        )
        console.print_json(json.dumps(rep.to_dict(), indent=2))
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
    # Keep proxy_headers=False so scope["client"] stays the real TCP peer IP for trusted_proxies checks
    # (otherwise Uvicorn's default ProxyHeadersMiddleware overwrites 127.0.0.1 with X-Forwarded-For).
    uvicorn.run(create_app(app), host=bind_host, port=bind_port, proxy_headers=False)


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
