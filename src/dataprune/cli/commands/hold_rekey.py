# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""`hold rekey`: move store rows under old spellings to canonical keys, all or nothing."""

from __future__ import annotations

from collections.abc import Collection
from typing import Any

from rich.text import Text

from dataprune.adapters._contract import AdapterContractError
from dataprune.adapters.protocols import AdapterError, AmbiguousTableError
from dataprune.cli.commands._old_spellings import canonical_failure_message
from dataprune.cli.commands._rekey_common import (
    _canonicalize_rekey_table,
    _print_report_line,
    _rekey_error_text,
    _resolve_rekey_adapter,
    _validate_rekey_flags,
    hold_rekey_rerun,
    rekey_id_clash_text,
    rekey_to_refusal,
    render_rekey_item,
)
from dataprune.cli.output import (
    console,
    exit_contract_error,
    exit_message,
    exit_usage,
)
from dataprune.cli.store import (
    DEFAULT_STORE,
    exit_store_busy,
    exit_store_read_only,
    open_services_or_exit,
    require_store_present,
    resolve_store,
)
from dataprune.core.config import DataPruneConfig
from dataprune.core.keep_alive.holds import (
    RekeyNeedsInformationError,
    _validate_explicit_mapping,
)
from dataprune.core.recommendations import (
    IllegalTransitionError,
    resolve_actor,
    retired_by_rekey,
)
from dataprune.core.rekey import plan_store_rekey
from dataprune.core.table_identity import (
    HoldKeyRefusedError,
    adapter_places_spellings,
    hold_table_key,
)
from dataprune.core.text import escape_comment_text
from dataprune.services.bundle import ServicesFactory
from dataprune.services.errors import RekeyRefusedError
from dataprune.storage.contracts import (
    RekeyIdClashError,
    StoreBusyError,
    StoreReadOnlyError,
)

_BLOCKING_STATUSES = ("conflict", "unowned")

_INFORMATIONAL_STATUSES = ("ambiguous", "unmappable", "unclassifiable")

_PLANNED_STATUSES = ("move", "reset", "merge", "subsumed")


def _not_moved_summary(count: int) -> str:
    """Summary after items a run lists without moving, counting distinct tables."""
    if count == 1:
        return (
            "Not moved: 1 table this run cannot place; "
            "it can be mapped with --from/--to (shown above)."
        )
    return (
        f"Not moved: {count} tables this run cannot place; "
        "each can be mapped with --from/--to (shown above)."
    )


def _not_moved_tables(items: Any) -> int:
    """Distinct source tables among informational items."""
    return len({item.table for item in items})


def _would_refuse_summary(count: int) -> str:
    """Summary after a dry run of a plan a real run would refuse."""
    if count == 1:
        return "A real run would refuse: 1 item above blocks it, so nothing would change."
    return f"A real run would refuse: {count} items above block it, so nothing would change."


def _recorded_tables(rows: Any) -> list[str]:
    """Distinct row tables with any live column: newest generation per column."""
    newest: dict[tuple[str, str], Any] = {}
    for rec in rows:
        key = (rec.table, rec.column)
        if key not in newest or rec.generation > newest[key].generation:
            newest[key] = rec
    return sorted({table for (table, _column), rec in newest.items() if not retired_by_rekey(rec)})


def _hold_rekey_key(
    adapter_name: str,
    typed: str,
    hook_options: dict[str, str | None],
    recorded: Collection[str],
) -> str:
    """The canonical key for a --table/--to spelling, or a refusal."""
    try:
        return hold_table_key(adapter_name, typed, hook_options, recorded_tables=recorded)
    except HoldKeyRefusedError as exc:
        if adapter_places_spellings(adapter_name):
            exit_message(rekey_to_refusal(typed, exc.suggested), stderr=True)
        exit_message(escape_comment_text(str(exc)), stderr=True)
    except AmbiguousTableError as exc:
        exit_usage(escape_comment_text(str(exc)))
    except AdapterContractError as exc:
        exit_contract_error(exc)
    except AdapterError as exc:
        exit_message(escape_comment_text(str(exc)), stderr=True)
    except ValueError as exc:
        exit_message(escape_comment_text(str(exc)), stderr=True)
    except Exception as exc:  # noqa: BLE001 - a raising canonical hook refuses the rekey
        exit_message(canonical_failure_message(adapter_name, typed, exc), stderr=True)


def _read_hold_rekey_rows(
    resolved_store: str,
    adapter_name: str,
    open_services: ServicesFactory,
    cfg: DataPruneConfig,
) -> list[Any]:
    """The adapter's rows, read without migrating, or a refusal."""
    try:
        services_cm = open_services_or_exit(
            resolved_store,
            read_only=True,
            open_services=open_services,
            busy_timeout_seconds=cfg.store.busy_timeout_seconds,
        )
        with services_cm as services:
            return list(services.recommendations.list(adapter=adapter_name))
    except StoreBusyError:
        exit_store_busy()
    except StoreReadOnlyError:
        exit_store_read_only(resolved_store)
    except Exception as exc:  # noqa: BLE001 - a failed read reports cleanly
        exit_message(
            f"could not read store rows from {escape_comment_text(resolved_store)}: "
            f"{escape_comment_text(str(exc))}",
            stderr=True,
        )


def _render_hold_rekey_items(
    items: Any,
    adapter_name: str,
    adapter_options: tuple[str, ...],
    resolved_store: str,
    config: str | None,
) -> list[str]:
    """Every planned item line, with targets, statuses and remedies."""
    lines: list[str] = []
    for item in items:
        lines.extend(
            render_rekey_item(
                item,
                adapter=adapter_name,
                adapter_options=adapter_options,
                store_path=resolved_store,
                config=config,
            )
        )
    return lines


def _refuse_blocked_plan(
    plan: Any,
    adapter_name: str,
    adapter_options: tuple[str, ...],
    resolved_store: str,
    config: str | None,
) -> None:
    """Refuse a plan holding an item that cannot complete, changing nothing."""
    for item in plan:
        if item.status in _PLANNED_STATUSES:
            lines = render_rekey_item(
                item,
                adapter=adapter_name,
                adapter_options=adapter_options,
                store_path=resolved_store,
                config=config,
                tense="planned",
            )
        else:
            lines = render_rekey_item(
                item,
                adapter=adapter_name,
                adapter_options=adapter_options,
                store_path=resolved_store,
                config=config,
            )
        for line in lines:
            _print_report_line(line)
    exit_message("Nothing was changed.", stderr=True)


def rekey_hold(
    *,
    table: str | None,
    from_table: str | None,
    to_table: str | None,
    dry_run: bool,
    store_path: str | None,
    adapter: str | None,
    adapter_options: tuple[str, ...],
    actor: str | None,
    resolved_config: str | None,
    cfg: DataPruneConfig,
    config_source: str | None,
    open_services: ServicesFactory,
) -> None:
    """Move the store rows recorded under old spellings to their canonical keys.

    Store only. The plan opens the
    store read-only, so a dry run never migrates it. An explicit
    ``--from``/``--to`` mapping plans only its source's rows.
    Keys the run cannot place (ambiguous, unmappable, or
    unclassifiable) never block: they list with their remedies
    and a summary, while the other moves still apply. A blocking
    item (a conflict, or, for an adapter without a canonical
    hook, an unowned qualified spelling) refuses the whole run
    before any write; the apply moves every planned move in one
    transaction, and any group that changed since planning, or
    that turns out to conflict, rolls the whole transaction back.
    """
    _validate_rekey_flags(from_table, to_table, table)
    adapter_name, hook_options = _resolve_rekey_adapter(
        adapter, adapter_options, cfg, resolved_config, config_source, command="hold rekey"
    )
    resolved_store, _store_source = resolve_store(
        store_path, config=cfg, config_source=config_source, default=DEFAULT_STORE
    )
    require_store_present(resolved_store)
    rows = _read_hold_rekey_rows(resolved_store, adapter_name, open_services, cfg)
    recorded = _recorded_tables(rows)
    if table is None:
        canonical_table = None
    elif adapter_places_spellings(adapter_name):
        canonical_table = _canonicalize_rekey_table(adapter_name, table, hook_options)
    else:
        canonical_table = _hold_rekey_key(adapter_name, table, hook_options, recorded)
    to_key = (
        _hold_rekey_key(adapter_name, to_table, hook_options, recorded)
        if to_table is not None
        else None
    )
    explicit = (from_table, to_key) if from_table is not None and to_key is not None else None
    if explicit is not None and adapter_places_spellings(adapter_name):
        try:
            _validate_explicit_mapping(adapter_name, explicit, hook_options)
        except ValueError as exc:
            exit_message(escape_comment_text(str(exc)), stderr=True)
    sources: Collection[str] | None = {from_table} if from_table is not None else None
    try:
        plan = plan_store_rekey(
            adapter_name,
            rows,
            hook_options,
            table=canonical_table,
            explicit=explicit,
            recorded_tables=recorded,
            sources=sources,
        )
    except (RekeyNeedsInformationError, IllegalTransitionError) as exc:
        exit_message(escape_comment_text(str(exc)), stderr=True)
    except ValueError as exc:
        exit_message(escape_comment_text(str(exc)), stderr=True)
    except Exception as exc:  # noqa: BLE001 - a raising canonical hook refuses the rekey
        exit_message(
            canonical_failure_message(adapter_name, canonical_table, exc),
            stderr=True,
        )
    config = resolved_config or config_source
    blocked = [item for item in plan if item.status in _BLOCKING_STATUSES]
    leftovers = [item for item in plan if item.status in _INFORMATIONAL_STATUSES]
    if dry_run:
        if not plan:
            console.print(Text("Nothing to rekey.", style="dim"))
            return
        for line in _render_hold_rekey_items(
            plan, adapter_name, adapter_options, resolved_store, config
        ):
            _print_report_line(line)
        if blocked:
            console.print(Text(_would_refuse_summary(len(blocked))))
            return
        if leftovers:
            console.print(Text(_not_moved_summary(_not_moved_tables(leftovers))))
        return
    if not plan:
        console.print(Text("Nothing to rekey.", style="dim"))
        return
    if blocked:
        _refuse_blocked_plan(plan, adapter_name, adapter_options, resolved_store, config)
    moves = [
        item for item in plan if item.status not in _BLOCKING_STATUSES + _INFORMATIONAL_STATUSES
    ]
    if not moves:
        for line in _render_hold_rekey_items(
            plan, adapter_name, adapter_options, resolved_store, config
        ):
            _print_report_line(line)
        console.print(Text(_not_moved_summary(_not_moved_tables(leftovers))))
        return
    try:
        services_cm = open_services_or_exit(
            resolved_store,
            open_services=open_services,
            busy_timeout_seconds=cfg.store.busy_timeout_seconds,
        )
        with services_cm as services:
            applied = list(
                services.recommendations.rekey_rows(
                    adapter_name, plan, actor=resolve_actor(actor), atomic=True
                )
            )
    except StoreBusyError:
        exit_store_busy()
    except StoreReadOnlyError:
        exit_store_read_only(resolved_store)
    except RekeyRefusedError as exc:
        for line in _render_hold_rekey_items(
            [item for item in exc.items if item.status in ("changed", "conflict")],
            adapter_name,
            adapter_options,
            resolved_store,
            config,
        ):
            _print_report_line(line)
        rerun = hold_rekey_rerun(
            adapter_name,
            adapter_options,
            canonical_table,
            from_table,
            to_table,
            resolved_store,
            config,
        )
        exit_message(f"Nothing was changed. Re-run `{rerun}`.", stderr=True)
    except Exception as exc:  # noqa: BLE001 - a failed step reports cleanly
        clash = next(
            (
                item
                for item in (exc, getattr(exc, "wrapped", None), exc.__cause__)
                if isinstance(item, RekeyIdClashError)
            ),
            None,
        )
        if clash is not None:
            exit_message(rekey_id_clash_text(clash), stderr=True)
        rerun = hold_rekey_rerun(
            adapter_name,
            adapter_options,
            canonical_table,
            from_table,
            to_table,
            resolved_store,
            config,
        )
        exit_message(
            f"could not rekey store rows: {_rekey_error_text(exc)}. Nothing was changed. "
            f"Re-run `{rerun}`.",
            stderr=True,
        )
    for line in _render_hold_rekey_items(
        applied, adapter_name, adapter_options, resolved_store, config
    ):
        _print_report_line(line)
    if leftovers:
        console.print(Text(_not_moved_summary(_not_moved_tables(leftovers))))
