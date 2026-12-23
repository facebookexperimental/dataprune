# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Runs group and commands: list and export (read-only)."""

from __future__ import annotations

import json
import os
import sys
from typing import Any

import click
from rich.text import Text

from dataprune.cli.commands._protected_outputs import protected_output_files
from dataprune.cli.config import load_config_auto
from dataprune.cli.context import CommandContext, pass_command_context
from dataprune.cli.options import (
    HELP_CONTEXT_SETTINGS,
    config_option,
    run_id_option,
    store_option,
    table_filter_option,
)
from dataprune.cli.output import (
    console,
    exit_after_output_failure,
    exit_message,
    silence_broken_stdout,
    stderr_status,
    stdout_is_usable,
    write_to_descriptor,
)
from dataprune.cli.store import (
    DEFAULT_STORE,
    announce_store,
    busy_timeout_for_resolved_store,
    exit_store_read_error,
    exit_store_read_failed,
    open_services_or_exit,
    require_store_present,
    resolve_store,
)
from dataprune.core.config import DataPruneConfig
from dataprune.core.file_output import (
    descriptor_writable,
    overwritten_file,
    protected_content,
    stream_output_descriptor,
    write_text_atomically,
)
from dataprune.core.runs import StoredRun, StoredRunError
from dataprune.core.text import display_path, escape_comment_text
from dataprune.services.bundle import ServicesFactory
from dataprune.services.runs import RunService
from dataprune.storage.contracts import (
    StoreBusyError,
    StoreReadOnlyError,
    StoreTooNewError,
    StoreUnavailableError,
    StoreUnreadableError,
)


def _resolve_runs_store(
    store_path: str | None,
    config_path: str | None,
    *,
    store_line_to_stderr: bool | None = False,
) -> tuple[str, float | None]:
    """Resolve the store for a runs command and fail closed when missing.

    Runs commands never create a store: a missing file means no runs
    were ever recorded to it. Store errors go to stderr, so export's
    stdout stays pure JSONL; only the "Store:" announce line follows
    ``store_line_to_stderr``. None silences the announce: the export
    stream is stderr itself, so any announce line would pollute it.
    Returns (path, busy_timeout_seconds): the config's value when the
    path came from the config, else None (env or default applies).
    """
    path, store_source = resolve_store(store_path, config_path=config_path, default=DEFAULT_STORE)
    busy_timeout_seconds = busy_timeout_for_resolved_store(
        source=store_source, config_path=config_path
    )
    if store_line_to_stderr is None:
        pass
    elif store_line_to_stderr:
        stderr_status(f"Store: {display_path(path)} ({store_source})")
    else:
        announce_store(path, store_source)
    require_store_present(
        path,
        not_found_suffix="no runs have been recorded to it",
    )
    return path, busy_timeout_seconds


def _runs_list_line(stored: StoredRun) -> Text:
    """One line per run: id, adapter, table, time, outcome, counts, step statuses."""
    rec = stored.record
    outcome = "crashed" if rec.error is not None else "halted" if rec.halted else "ok"
    total = rec.total_columns if rec.total_columns is not None else "?"
    return Text.assemble(
        Text(escape_comment_text(stored.record.run_id)),
        Text(" | "),
        Text(escape_comment_text(stored.record.adapter)),
        Text(" | "),
        Text(escape_comment_text(stored.record.table)),
        Text(" | "),
        Text(escape_comment_text(stored.record.recorded_at)),
        Text(f" | {outcome}"),
        Text(f" | prunable={len(rec.prunable)} needs_review={len(rec.needs_review)} total={total}"),
        Text(
            " | run=saved"
            f" evidence={stored.evidence_status}"
            f" recommendations={stored.proposals_status}"
        ),
    )


def _first_unfinished_step(stored: StoredRun) -> str | None:
    """First non-terminal step of a run (``<step> <status>``), or None when finished.

    Terminal steps are saved, skipped, and superseded; pending and
    failed steps are unfinished.
    """
    for step, status in (
        ("evidence", stored.evidence_status),
        ("recommendations", stored.proposals_status),
    ):
        if status in ("pending", "failed"):
            return f"{step} {status}"
    return None


def _export_line(stored: StoredRun) -> dict[str, Any]:
    """One export line: the record plus the latest notify outcome.

    The blob no longer carries the notify fields; they read from
    the run's newest notify step, so a successful re-send shows
    null and ``[]`` instead of the original failure.
    """
    line = stored.record.to_dict()
    line["notify_error"] = stored.notify_error
    line["notify_undelivered"] = list(stored.notify_owed)
    return line


def _write_export_atomically(output: str, lines: list[str]) -> None:
    """Write export lines to a file atomically.

    A crash never leaves a torn export at the final path.
    A landed write that reports warnings (a group the
    writer could not keep, a directory sync that failed)
    prints each through the status line.
    """
    result = write_text_atomically(
        output, "".join(line + "\n" for line in lines), allow_in_place=True
    )
    for warning in result.warnings:
        stderr_status(f"Warning: {escape_comment_text(str(warning))}")


def _output_descriptor(output: str) -> int | None:
    """Open file descriptor an --output spelling names, or None for a path.

    Writing through the open fd keeps the shell's offset and
    append mode: nothing is truncated or replaced, so earlier
    lines in an appended file and neighbouring output in a
    compound redirect survive.
    """
    return stream_output_descriptor(output)


def _write_export_to_fd(fd: int, lines: list[str]) -> None:
    """Write export lines through an open descriptor."""
    data = "".join(line + "\n" for line in lines).encode("utf-8")
    write_to_descriptor(fd, data)


def _export_target_is_stderr(fd: int) -> bool:
    """Whether a descriptor is stderr itself, by number or open file."""
    if fd == 2:
        return True
    try:
        target = os.fstat(fd)
        err = os.fstat(2)
    except OSError:
        return False
    return (target.st_dev, target.st_ino) == (err.st_dev, err.st_ino)


def list_runs(
    *,
    table: str | None,
    limit: int,
    store_path: str | None,
    config_path: str | None,
    open_services: ServicesFactory,
) -> None:
    """Show stored scan runs, newest first (read-only).

    Prints one line per run. Exits non-zero on a read failure.

    Args:
        table: Table to list runs for, or None for all tables.
        limit: How many runs to show.
        store_path: Store file, or None to resolve it.
        config_path: Config file, or None to auto-load it.
        open_services: Factory opening the services bundle.
    """
    if limit < 0:
        raise click.UsageError("--limit must be >= 0")
    if limit > 2**63 - 1:
        raise click.UsageError("--limit must be at most 9223372036854775807")
    path, busy_timeout_seconds = _resolve_runs_store(store_path, config_path)
    if limit == 0:
        # Show zero runs: no rows and no "no runs recorded" claim.
        return
    services_cm = open_services_or_exit(
        path,
        read_only=True,
        open_services=open_services,
        busy_timeout_seconds=busy_timeout_seconds,
    )
    try:
        with services_cm as services:
            runs = services.runs.list_runs(table=table, limit=limit)
        if not runs:
            shown_table = f" for table {escape_comment_text(table)}" if table else ""
            console.print(
                Text(
                    f"No runs recorded{shown_table} in {escape_comment_text(path)}",
                    style="dim",
                )
            )
            return
        console.print(
            Text(
                "run_id | adapter | table | recorded_at | outcome | counts | steps",
                style="dim",
            )
        )
        for stored in runs:
            console.print(_runs_list_line(stored))
    except (
        StoreBusyError,
        StoreReadOnlyError,
        StoreUnreadableError,
        StoreTooNewError,
        StoredRunError,
    ) as exc:
        exit_store_read_error(path, exc, read_only=True)
    except StoreUnavailableError as exc:
        exit_store_read_failed(path, exc)


def _refuse_output_over_protected_files(
    output: str | None,
    path: str,
    config_path: str | None,
    *,
    cfg: DataPruneConfig,
    config_source: str | None,
) -> None:
    """Refuse an export output that would overwrite a protected file."""
    if output is None:
        return
    protected = protected_output_files(
        store_path=path,
        cfg=cfg,
        config_path=config_path,
        config_source=config_source,
    )
    label = overwritten_file(output, protected)
    if label is None:
        label = protected_content(output)
    if label is not None:
        exit_message(
            f"--output {escape_comment_text(output)} would overwrite "
            f"{escape_comment_text(label)} — choose a different output file"
        )


def _select_export_runs(
    runs_service: RunService,
    *,
    table: str | None,
    run_id: str | None,
    latest: bool,
    path: str,
) -> list[StoredRun]:
    """Select the runs to export; exits when the selection is empty."""
    shown_table = f" for table {escape_comment_text(table)}" if table else ""
    if run_id is not None:
        if table is not None:
            stored = runs_service.run_by_id(run_id, table=table)
            runs = [stored] if stored is not None else []
        else:
            runs = runs_service.runs_for_id(run_id)
        if not runs:
            exit_message(
                f"No run {escape_comment_text(run_id)}{shown_table} in {escape_comment_text(path)}"
            )
    elif latest:
        runs = runs_service.list_runs(table=table, limit=1)
        if not runs:
            exit_message(f"No runs recorded{shown_table} in {escape_comment_text(path)}")
    else:
        runs = runs_service.list_runs(table=table)
    return runs


def _report_unfinished_runs(
    runs: list[StoredRun],
    *,
    include_unfinished: bool,
) -> None:
    """Refuse unfinished runs, or warn about them when they are included."""
    unfinished = [
        (stored, step) for stored in runs if (step := _first_unfinished_step(stored)) is not None
    ]
    if unfinished and not include_unfinished:
        stderr_status(
            "Refusing to export unfinished runs (pass --include-unfinished to include them):"
        )
        for stored, step in unfinished:
            stderr_status(
                f"  run {escape_comment_text(stored.record.run_id)} for table "
                f"'{escape_comment_text(stored.record.table)}': {step}"
            )
        sys.exit(1)
    if include_unfinished:
        for stored, step in unfinished:
            stderr_status(
                f"warning: exporting unfinished run {stored.record.run_id} "
                f"for table '{stored.record.table}': {step}"
            )


def _write_export_output(lines: list[str], *, output: str | None) -> None:
    """Write export lines to a file, or print them to stdout.

    An --output naming stdout takes the stdout path, so the
    JSONL goes through the open fd. An --output naming any
    other open descriptor streams through it instead. The
    status line goes to stderr in every --output case except
    when the target stream is stderr itself: there it is left
    out, keeping the target stream pure JSONL.
    """
    fd = _output_descriptor(output) if output is not None else None
    if output is not None and fd is None:
        try:
            _write_export_atomically(output, lines)
        except OSError as exc:
            exit_message(
                "Could not write export to "
                f"{escape_comment_text(output)}: {escape_comment_text(str(exc))}"
            )
    elif output is not None and fd is not None and fd != 1:
        try:
            _write_export_to_fd(fd, lines)
        except OSError as exc:
            # As on the stdout path: silence the broken
            # standard stream first, so the shutdown flush
            # cannot fail again and turn exit 1 into exit 120.
            silence_broken_stdout(force=True)
            exit_after_output_failure(
                "Could not write export to "
                f"{escape_comment_text(output)}: {escape_comment_text(str(exc))}"
            )
    else:
        shown_output = output if output is not None else "stdout"
        try:
            for line in lines:
                click.echo(line)
            sys.stdout.flush()
        except BrokenPipeError as exc:
            # Silence the broken stdout before the error line, so
            # the shutdown flush cannot fail again and turn
            # exit 1 into exit 120. The write has failed, so
            # this holds whatever type stdout is.
            silence_broken_stdout(force=True)
            exit_after_output_failure(
                "Could not write export to "
                f"{escape_comment_text(shown_output)}: {escape_comment_text(str(exc))}"
            )
        except OSError as exc:
            # A failed stdout write fails the shutdown flush the
            # same way a broken pipe does, so it gets the same
            # silencing, whatever type stdout is.
            silence_broken_stdout(force=True)
            exit_after_output_failure(
                "Could not write export to "
                f"{escape_comment_text(shown_output)}: {escape_comment_text(str(exc))}"
            )
    if output is not None and not (fd is not None and fd != 1 and _export_target_is_stderr(fd)):
        stderr_status(f"Exported {len(lines)} run(s) to {escape_comment_text(output)}")


def export_runs(
    *,
    table: str | None,
    run_id: str | None,
    latest: bool,
    output: str | None,
    include_unfinished: bool,
    store_path: str | None,
    config_path: str | None,
    open_services: ServicesFactory,
) -> None:
    """Export stored run records as JSONL (read-only).

    Prints the records to stdout, or writes them to a file.
    Exits non-zero when the selection is empty or a write fails.

    Args:
        table: Table to export runs for, or None for all tables.
        run_id: Run to export, or None.
        latest: Export only the newest run.
        output: File to write to, or None for stdout.
        include_unfinished: Include runs whose steps did not finish.
        store_path: Store file, or None to resolve it.
        config_path: Config file, or None to auto-load it.
        open_services: Factory opening the services bundle.
    """
    if run_id is not None and latest:
        raise click.UsageError("pass exactly one of --run-id and --latest")
    descriptor = _output_descriptor(output) if output is not None else None
    if (output is None or descriptor == 1) and not stdout_is_usable():
        # The payload stream cannot carry the export: refuse
        # rather than report success with no data. The check
        # reads the sink state, never fd 1, which another open
        # may have reused.
        exit_message(
            "Refusing: stdout is closed or not writable, so the export cannot be written; pass --output FILE",
            stderr=True,
        )
    if (
        output is not None
        and descriptor is not None
        and descriptor != 1
        and not descriptor_writable(descriptor)
    ):
        # A closed or read-only descriptor refuses before the
        # store is read, like the stdout refusal above.
        exit_message(
            f"Refusing: {escape_comment_text(output)} is closed or not writable, "
            "so the export cannot be written; pass --output FILE"
        )
    export_to_stderr = (
        descriptor is not None and descriptor != 1 and _export_target_is_stderr(descriptor)
    )
    path, busy_timeout_seconds = _resolve_runs_store(
        store_path, config_path, store_line_to_stderr=None if export_to_stderr else True
    )
    cfg: DataPruneConfig | None = None
    config_source: str | None = None
    if output is not None:
        cfg, config_source = load_config_auto(config_path)
        _refuse_output_over_protected_files(
            output, path, config_path, cfg=cfg, config_source=config_source
        )
    # Store errors go to stderr here: stdout is the JSONL stream.
    services_cm = open_services_or_exit(
        path,
        read_only=True,
        stderr=True,
        open_services=open_services,
        busy_timeout_seconds=busy_timeout_seconds,
    )
    try:
        with services_cm as services:
            runs = _select_export_runs(
                services.runs, table=table, run_id=run_id, latest=latest, path=path
            )
        if output is not None:
            assert cfg is not None
            _refuse_output_over_protected_files(
                output,
                path,
                config_path,
                cfg=cfg,
                config_source=config_source,
            )
        _report_unfinished_runs(runs, include_unfinished=include_unfinished)
        # Oldest first: emit and checklist read the last line as the latest run.
        runs = list(reversed(runs))
        lines = [json.dumps(_export_line(stored), sort_keys=True, default=str) for stored in runs]
        _write_export_output(lines, output=output)
    except (
        StoreBusyError,
        StoreReadOnlyError,
        StoreUnreadableError,
        StoreTooNewError,
        StoredRunError,
    ) as exc:
        exit_store_read_error(path, exc, read_only=True, stderr=True)
    except StoreUnavailableError as exc:
        exit_message(f"Store at {display_path(path)} could not be read: {exc}", stderr=True)


@click.group(name="runs", context_settings=HELP_CONTEXT_SETTINGS)
def runs_group() -> None:
    """List and export stored scan runs (read-only)."""


def _runs_store_options(fn):
    """Shared store flags for the runs subcommands."""
    for option in (store_option, config_option):
        fn = option(fn)
    return fn


@runs_group.command(name="list", context_settings=HELP_CONTEXT_SETTINGS)
@table_filter_option
@click.option(
    "--limit",
    "-n",
    default=20,
    show_default=True,
    type=int,
    help="How many runs to show (newest first)",
)
@_runs_store_options
@pass_command_context
def runs_list(
    command_ctx: CommandContext,
    table: str | None,
    limit: int,
    store_path: str | None,
    config_path: str | None,
) -> None:
    """Show stored scan runs, newest first, with per-step save statuses.

    Example:
      dataprune runs list --table synthetic_wide_table
    """
    return list_runs(
        table=table,
        limit=limit,
        store_path=store_path,
        config_path=config_path,
        open_services=command_ctx.open_services,
    )


@runs_group.command(name="export", context_settings=HELP_CONTEXT_SETTINGS)
@table_filter_option
@run_id_option("Export only this run")
@click.option(
    "--latest",
    is_flag=True,
    default=False,
    help="Export only the newest run (for --table when given)",
)
@click.option(
    "--output",
    "-o",
    default=None,
    type=click.Path(path_type=str, readable=False, exists=False),
    help="Write to this file instead of stdout (written atomically when its directory is writable)",
)
@click.option(
    "--include-unfinished",
    is_flag=True,
    default=False,
    help="Include runs whose steps did not all finish (refused by default)",
)
@_runs_store_options
@pass_command_context
def runs_export(
    command_ctx: CommandContext,
    table: str | None,
    run_id: str | None,
    latest: bool,
    output: str | None,
    include_unfinished: bool,
    store_path: str | None,
    config_path: str | None,
) -> None:
    """Export stored run records as JSONL for inspection and archiving.

    Without --run-id/--latest, exports every stored run (for --table
    when given), oldest first, so the last line is the latest run.
    The store is never modified.

    Example:
      dataprune runs export --latest --output latest-run.jsonl
    """
    return export_runs(
        table=table,
        run_id=run_id,
        latest=latest,
        output=output,
        include_unfinished=include_unfinished,
        store_path=store_path,
        config_path=config_path,
        open_services=command_ctx.open_services,
    )
