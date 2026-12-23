# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""CLI store resolution, opening and exit messages; recommendation lookups."""

from __future__ import annotations

import os
from collections.abc import Collection
from pathlib import Path
from typing import TYPE_CHECKING, NoReturn, overload

import click
from rich.text import Text

from dataprune.cli.config import configured_store, load_config_auto
from dataprune.cli.output import closest_name, console, exit_message, stderr_status
from dataprune.cli.protocols import RecommendationReader
from dataprune.core.config import DataPruneConfig
from dataprune.core.paths import probe_path
from dataprune.core.recommendations import DecisionAction, RecommendationState, original_hold_parts
from dataprune.core.runs import StoredRunError
from dataprune.core.text import display_path, escape_comment_text, expand_path, refuse_tilde_user
from dataprune.services.bundle import Services, ServicesFactory
from dataprune.services.recommendation_resolvers import (
    RecommendationResolver,
    _list_for_target,
)
from dataprune.storage.contracts import (
    StoreBusyError,
    StoreReadOnlyError,
    StoreTooNewError,
    StoreUnavailableError,
    StoreUnreadableError,
)

DEFAULT_STORE = "dataprune.db"


BUSY_MESSAGE = (
    "store is busy (another DataPrune process is writing to it); nothing was recorded — retry"
)


# Read-only commands never record anything, so their busy message must
# not claim "nothing was recorded": it says what failed instead.
BUSY_READ_MESSAGE = (
    "could not read the store: store is busy (another DataPrune process is writing to it) — retry"
)


RECORDED_MESSAGE = (
    "recorded, but reading it back failed (store busy, or the row moved); check with history"
)


def exit_store_busy(*, read_only: bool = False) -> NoReturn:
    """Clean busy exit: one line, exit 1, no traceback."""
    exit_message(BUSY_READ_MESSAGE if read_only else BUSY_MESSAGE)


def _read_only_store_message(path: str | Path) -> str:
    """One clean line for an unwritable store, naming the fix.

    SQLite needs the file and its directory writable, since the
    journal lives beside the file.
    """
    shown = escape_comment_text(display_path(path))
    return (
        f"Store at {shown} could not be opened: store is read-only — "
        f"make {shown} and its directory writable"
    )


def exit_store_read_only(path: str | Path, *, stderr: bool = True) -> NoReturn:
    """Clean read-only exit: one line naming the path and the fix, exit 1."""
    exit_message(_read_only_store_message(path), stderr=stderr)


def open_services_or_exit(
    path: str | Path,
    *,
    read_only: bool = False,
    stderr: bool = True,
    open_services: ServicesFactory,
    busy_timeout_seconds: float | None = None,
    resolver: RecommendationResolver | None = None,
) -> Services:
    """Open a services bundle, failing closed on open errors.

    An open failure reports "could not be opened" (unlike a read
    failure inside a command, which reports "could not be read").
    Failures go to stderr, since stdout is report output; pass
    ``stderr=False`` only where a caller owns the channel.
    """
    try:
        return open_services(
            path,
            read_only=read_only,
            busy_timeout_seconds=busy_timeout_seconds,
            resolver=resolver,
        )
    except StoreBusyError:
        # A busy store at open keeps the "could not be opened" prefix:
        # the busy line alone loses it.
        busy = BUSY_READ_MESSAGE if read_only else BUSY_MESSAGE
        exit_message(
            f"Store at {escape_comment_text(display_path(path))} could not be opened: {busy}",
            stderr=stderr,
        )
    except StoreReadOnlyError:
        exit_store_read_only(path, stderr=stderr)
    except (StoreUnavailableError, StoreUnreadableError, StoreTooNewError, OSError) as exc:
        exit_message(
            f"Store at {escape_comment_text(display_path(path))} could not be opened: "
            f"{escape_comment_text(str(exc))}",
            stderr=stderr,
        )
    except ValueError as exc:
        # Invalid DATAPRUNE_STORE_BUSY_TIMEOUT: a clear error, not a traceback.
        exit_message(escape_comment_text(str(exc)), stderr=stderr)


@overload
def resolve_store(
    explicit: str | None,
    *,
    config: DataPruneConfig | None = ...,
    config_path: str | None = ...,
    config_source: str | None = ...,
    default: str,
) -> tuple[str, str]: ...


@overload
def resolve_store(
    explicit: str | None,
    *,
    config: DataPruneConfig | None = ...,
    config_path: str | None = ...,
    config_source: str | None = ...,
    default: None = ...,
) -> tuple[str | None, str]: ...


def resolve_store(
    explicit: str | None,
    *,
    config: DataPruneConfig | None = None,
    config_path: str | None = None,
    config_source: str | None = None,
    default: str | None = DEFAULT_STORE,
) -> tuple[str | None, str]:
    """The one resolver for every command's store.

    Precedence: flag (``--store``), then ``DATAPRUNE_STORE``, then
    ``store.path`` from the config, then the command's default.
    An empty or blank flag or env value means unset. The config is
    loaded only when the flag and the env var are both absent, so an
    explicit flag never fails on a malformed config in the working
    directory. Returns
    ``(path, source)`` with source ``flag``, ``environment``,
    ``config[: file]``, or ``default``; ``path`` is None when no
    default was given and nothing resolved. A leading ``~/``
    expands to the home directory on every layer.
    """
    explicit = (explicit or "").strip() or None
    if explicit:
        try:
            refuse_tilde_user(explicit)
        except ValueError as exc:
            raise click.UsageError(str(exc)) from exc
        return expand_path(explicit), "flag"
    env = os.environ.get("DATAPRUNE_STORE", "").strip()
    if env:
        try:
            refuse_tilde_user(env)
        except ValueError as exc:
            raise click.UsageError(str(exc)) from exc
        return expand_path(env), "environment"
    cfg: DataPruneConfig | None = config
    source_file = config_source
    if cfg is None:
        cfg, source_file = load_config_auto(config_path)
    if cfg is not None:
        path = configured_store(cfg)
        if path:
            return path, f"config: {source_file}" if source_file else "config"
    if default is not None:
        return default, "default"
    return None, "default"


def busy_timeout_for_resolved_store(*, source: str, config_path: str | None) -> float | None:
    """The busy timeout for a store resolved to ``source``.

    When the path came from the config, the config's value applies;
    otherwise (flag, env, default) the env var or the default applies,
    so the config is never read for those paths.
    """
    if not source.startswith("config"):
        return None
    cfg, _ = load_config_auto(config_path)
    return cfg.store.busy_timeout_seconds


def announce_store(path: str, source: str) -> None:
    """One line naming the store in use and its source, home-relative."""
    console.print(
        Text(f"Store: {escape_comment_text(display_path(path))} ({escape_comment_text(source)})")
    )


def require_store_present(
    path: str,
    *,
    stderr: bool = True,
    not_found_suffix: str | None = "run `dataprune scan --store PATH` first",
    not_found_stderr: bool | None = None,
    code: int = 2,
) -> None:
    """Exit when the store file is absent or cannot be probed.

    A probe failure reports "could not be opened"; an absent file
    reports "not found" with the suffix naming the fix. Both lines
    go to stderr by default. ``not_found_suffix=None`` reports no
    suffix. ``not_found_stderr=None`` sends the not-found line to
    the same channel as the probe-failure line.

    Args:
        path: Store file to check.
        stderr: Send the failure lines to stderr (the default) instead of stdout.
        not_found_suffix: Fix named after "Store not found" for an absent file.
        not_found_stderr: Channel for the not-found line alone, when it differs.
        code: Exit code for an absent store: 2 for commands that
            need the store to act. A protective check that refuses
            rather than acts passes 1. A store that cannot be
            probed always exits 1.
    """
    present, err = probe_path(path)
    if err is not None:
        # A store that exists but cannot be probed is an
        # environment failure, not a missing input: exit 1
        # whatever ``code`` the missing-store branch uses.
        exit_message(
            f"Store at {escape_comment_text(display_path(path))} could not be opened: "
            f"{escape_comment_text(str(err))}",
            stderr=stderr,
        )
    if not present:
        message = f"Store not found: {escape_comment_text(display_path(path))}"
        if not_found_suffix is not None:
            message += f" — {not_found_suffix}"
        exit_message(
            message,
            stderr=not_found_stderr if not_found_stderr is not None else stderr,
            code=code,
        )


def exit_store_read_failed(path: str, exc: BaseException) -> NoReturn:
    """One clean line for a store read failure (corrupt data, etc.)."""
    exit_message(
        f"Store at {escape_comment_text(display_path(path))} could not be read: "
        f"{escape_comment_text(str(exc))}"
    )


def exit_store_read_error(
    path: str,
    exc: BaseException,
    *,
    read_only: bool = False,
    stderr: bool = True,
) -> NoReturn:
    """Exit 1 for a store read failure, mapping the error to its line.

    A busy store reports the busy line (the read-only wording when
    ``read_only``); a read-only store reports the read-only line;
    an unreadable, too-new, or corrupt-run store reports the
    "could not be read" line. The line goes to stderr by default.
    Any other error propagates: the caller owns it.

    Args:
        path: Store file the read failed on.
        exc: The store error to map.
        read_only: Use the read-only busy wording.
        stderr: Send the failure line to stderr (the default) instead of stdout.
    """
    if isinstance(exc, StoreBusyError):
        if stderr:
            exit_message(BUSY_READ_MESSAGE if read_only else BUSY_MESSAGE, stderr=True)
        exit_store_busy(read_only=read_only)
    if isinstance(exc, StoreReadOnlyError):
        exit_store_read_only(path, stderr=stderr)
    if isinstance(exc, (StoreUnreadableError, StoreTooNewError, StoredRunError)):
        if stderr:
            # Escaped at construction, like the stdout line: the
            # channel must never be the escaping layer.
            exit_message(
                f"Store at {escape_comment_text(display_path(path))} could not be read: "
                f"{escape_comment_text(str(exc))}",
                stderr=True,
            )
        exit_store_read_failed(path, exc)
    raise exc


if TYPE_CHECKING:
    from dataprune.core.recommendations import Recommendation


def missing_recommendation_message(
    store: RecommendationReader,
    adapter: str | None,
    table: str,
    column: str,
) -> str:
    """Why a decision/history lookup found nothing, with a spelling suggestion.

    A missing column means the name is wrong (or the column was never
    proposed), not that the store was never scanned: the message says
    which of the table or the column has no recommendation in this
    store, and suggests the closest stored name when one exists.
    A listing failure raises the decision-target read error naming
    the table: the suggestion is never dropped silently, and the
    caller refuses cleanly instead of hiding a corrupt store.
    """
    adapter = (adapter or "").strip().lower() or None
    if adapter is not None:
        rows = _list_for_target(store, table, adapter=adapter)
        if rows:
            suggestion = closest_name(column, {r.column for r in rows})
            hint = f" Did you mean '{suggestion}'?" if suggestion else ""
            return (
                f"No recommendation for column '{column}' in table '{table}' "
                f"for adapter '{adapter}' — the column has no recommendation "
                f"in this store.{hint}"
            )
        any_rows = _list_for_target(store, table)
        if any_rows:
            others = sorted({r.adapter for r in any_rows})
            return (
                f"No recommendation for table '{table}' for adapter '{adapter}' — "
                "the table has no recommendation for this adapter in this store; "
                f"it has recommendations under: {', '.join(others)}."
            )
    rows = _list_for_target(store, table)
    if rows:
        suggestion = closest_name(column, {r.column for r in rows})
        hint = f" Did you mean '{suggestion}'?" if suggestion else ""
        return (
            f"No recommendation for column '{column}' in table '{table}' — "
            f"the column has no recommendation in this store.{hint}"
        )
    tables = sorted({r.table for r in _list_for_target(store, table, unfiltered=True)})
    suggestion = closest_name(table, tables)
    hint = f" Did you mean '{suggestion}'?" if suggestion else ""
    extra = " Run a scan with --store to populate it." if not tables else ""
    return (
        f"No recommendation for table '{table}' — "
        f"the table has no recommendation in this store.{hint}{extra}"
    )


def schema_reset_line(columns: Collection[str]) -> str | None:
    """One summary line for approvals a schema change reset, or None."""
    names = sorted(columns)
    if not names:
        return None
    joined = ", ".join(escape_comment_text(c) for c in names)
    return f"{len(names)} approvals were reset by a schema change — re-approve: {joined}"


def latest_by_column(
    store: RecommendationReader, adapter: str | None, table: str
) -> dict[str, Recommendation]:
    """Latest recommendation per column, by generation (``store.list()`` order)."""
    latest: dict[str, Recommendation] = {}
    for rec in store.list(adapter=adapter, table=table):
        latest[rec.column] = rec
    return latest


def _emit_event_run_id(event_reason: str | None, rec: Recommendation) -> str:
    """Run an EMIT event was recorded for: the reason suffix, else the record's run."""
    if event_reason and "for run " in event_reason:
        return event_reason.rsplit("for run ", 1)[1].strip()
    return rec.run_id


def warn_if_already_emitted(
    store: RecommendationReader, adapter: str | None, table: str, column: str
) -> None:
    """Warn on stderr when a DROP for the column was already emitted.

    The column's latest recommendation is EMITTED with an EMIT event
    for its current approval: a DROP may already be printed, so
    adding protection (or undoing the decision) must say so. The
    command still succeeds. Any read failure stays silent: a warning
    must never block a protective write.
    """
    try:
        latest = latest_by_column(store, adapter, table).get(column)
        if latest is None or latest.state != RecommendationState.EMITTED:
            return
        for event in reversed(latest.events):
            if event.action == DecisionAction.EMIT:
                _actor, reason, placed = original_hold_parts(event)
                run_id = _emit_event_run_id(reason, latest)
                stderr_status(
                    "Warning: a DROP for "
                    f"`{escape_comment_text(f'{table}.{column}')}` "
                    f"was already emitted at {escape_comment_text(placed)} "
                    f"(run {escape_comment_text(run_id)}); make sure it isn't executed."
                )
                return
    except Exception:
        return
