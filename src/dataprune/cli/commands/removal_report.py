# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Removal-report command: where each recommended column stands, through removal (read-only)."""

from __future__ import annotations

import json
from datetime import date, datetime

import click
from rich.text import Text

from dataprune.cli.context import CommandContext, pass_command_context
from dataprune.cli.options import (
    HELP_CONTEXT_SETTINGS,
    adapter_name_option,
    config_option,
    store_option,
    table_filter_option,
)
from dataprune.cli.output import console, literal_text, stderr_status
from dataprune.cli.store import (
    DEFAULT_STORE,
    announce_store,
    busy_timeout_for_resolved_store,
    exit_store_read_error,
    open_services_or_exit,
    require_store_present,
    resolve_store,
)
from dataprune.core.runs import StoredRunError
from dataprune.core.text import display_path, escape_comment_text
from dataprune.services.bundle import ServicesFactory
from dataprune.services.removal_report import RemovalReport, removal_report
from dataprune.storage.contracts import (
    StoreBusyError,
    StoreReadOnlyError,
    StoreTooNewError,
    StoreUnreadableError,
)

LABELS = {
    "removed": "removed",
    "emitted_present": "emitted, still present",
    "emitted_not_rescanned": "emitted, not rescanned",
    "approved": "approved, not emitted",
    "undecided": "undecided",
    "held": "held",
    "kept": "kept",
}
# Column lines shown for emitted buckets before pointing at --json.
COLUMN_LINE_LIMIT = 50


def _print_text(report: RemovalReport) -> None:
    """Bucket counts, removal rate, then the emitted columns one per line."""
    counts = report.counts()
    tables = {(r.adapter, r.table) for r in report.rows}
    console.print(
        Text(f"Removal report: {len(report.rows)} recommended columns in {len(tables)} table(s)")
    )
    emitted = counts["removed"] + counts["emitted_present"] + counts["emitted_not_rescanned"]
    width = max(len(label) for label in LABELS.values())
    for bucket, label in LABELS.items():
        line = f"  {label:<{width}}  {counts[bucket]:>6}"
        if bucket == "removed" and emitted:
            line += (
                f"   ({counts['removed']} of {emitted} emitted, {counts['removed'] / emitted:.0%})"
            )
        console.print(Text(line))
    emitted_rows = [r for r in report.rows if r.emitted_at is not None or r.bucket == "removed"]
    for row in emitted_rows[:COLUMN_LINE_LIMIT]:
        when = f" since {row.since}" if row.since else ""
        console.print(
            Text.assemble(
                "  ",
                literal_text(f"{row.adapter}.{row.table}.{row.column}", "bold"),
                Text(f" {LABELS[row.bucket]}{escape_comment_text(when)}"),
            )
        )
    if len(emitted_rows) > COLUMN_LINE_LIMIT:
        console.print(
            Text(
                f"  ... (+{len(emitted_rows) - COLUMN_LINE_LIMIT} more emitted columns; "
                "use --json for all)",
                style="dim",
            )
        )


def show_removal_report(
    *,
    adapter: str | None,
    table: str | None,
    since: date | None,
    until: date | None,
    as_json: bool,
    store_path: str | None,
    config_path: str | None,
    open_services: ServicesFactory,
) -> None:
    """Print the removal report for the store (read-only).

    Args:
        adapter: Adapter to report on, or None for all.
        table: Table to report on, or None for all.
        since: Keep columns that entered their bucket on or after this date, or None.
        until: Keep columns that entered their bucket on or before this date, or None.
        as_json: Print JSON on stdout instead of text.
        store_path: Store file, or None to resolve it.
        config_path: Config file, or None to auto-load it.
        open_services: Factory opening the services bundle.
    """
    if since is not None and until is not None and since > until:
        raise click.UsageError("--since must not be after --until")
    path, store_source = resolve_store(store_path, config_path=config_path, default=DEFAULT_STORE)
    if as_json:
        # stdout carries only the JSON document.
        stderr_status(f"Store: {display_path(path)} ({store_source})")
    else:
        announce_store(path, store_source)
    require_store_present(path)
    services_cm = open_services_or_exit(
        path,
        read_only=True,
        open_services=open_services,
        busy_timeout_seconds=busy_timeout_for_resolved_store(
            source=store_source, config_path=config_path
        ),
    )
    try:
        with services_cm as services:
            recs = services.recommendations.list(adapter=adapter, table=table)

            def run_time(run_id: str, run_adapter: str, run_table: str) -> str | None:
                stored = services.runs.run_by_id(run_id, adapter=run_adapter, table=run_table)
                return stored.record.recorded_at if stored is not None else None

            report = removal_report(
                recs,
                run_time,
                services.recommendations.refreshed_runs,
                since=since,
                until=until,
            )
    except (
        StoreBusyError,
        StoreReadOnlyError,
        StoreUnreadableError,
        StoreTooNewError,
        StoredRunError,
    ) as exc:
        exit_store_read_error(path, exc, read_only=True)
    if as_json:
        click.echo(json.dumps(report.to_dict(), indent=2))
    else:
        _print_text(report)


def _to_date(ctx: click.Context, param: click.Parameter, value: datetime | None) -> date | None:
    """Click callback for --since/--until: keep the calendar date only."""
    return value.date() if value is not None else None


@click.command(name="removal-report", context_settings=HELP_CONTEXT_SETTINGS)
@adapter_name_option(help="Only this adapter (default: all)")
@table_filter_option(help="Only this table (default: all)")
@click.option(
    "--since",
    type=click.DateTime(formats=["%Y-%m-%d"]),
    callback=_to_date,
    default=None,
    help="Only columns that entered their bucket on or after this UTC date (YYYY-MM-DD)",
)
@click.option(
    "--until",
    type=click.DateTime(formats=["%Y-%m-%d"]),
    callback=_to_date,
    default=None,
    help="Only columns that entered their bucket on or before this UTC date (YYYY-MM-DD)",
)
@click.option("--json", "as_json", is_flag=True, help="Print JSON on stdout")
@store_option
@config_option
@pass_command_context
def removal_report_command(
    command_ctx: CommandContext,
    adapter: str | None,
    table: str | None,
    since: date | None,
    until: date | None,
    as_json: bool,
    store_path: str | None,
    config_path: str | None,
) -> None:
    """Show where each recommended column stands, through removal (read-only).

    Counts each column's newest recommendation as removed (emitted, then
    missing from a later scan), emitted and still present, emitted but not
    rescanned since, approved but not emitted, undecided, held, or kept. Never
    writes to the store.

    Example:
      dataprune removal-report --table synthetic_wide_table
    """
    return show_removal_report(
        adapter=adapter,
        table=table,
        since=since,
        until=until,
        as_json=as_json,
        store_path=store_path,
        config_path=config_path,
        open_services=command_ctx.open_services,
    )
