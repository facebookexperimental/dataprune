# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""History command: decision history for a column."""

from __future__ import annotations

import click
from rich.text import Text

from dataprune.cli.context import CommandContext, pass_command_context
from dataprune.cli.options import (
    HELP_CONTEXT_SETTINGS,
    adapter_name_option,
    column_filter_option,
    config_option,
    store_option,
    table_option,
)
from dataprune.cli.output import console, exit_decision_read_error, exit_message, literal_text
from dataprune.cli.store import (
    DEFAULT_STORE,
    announce_store,
    busy_timeout_for_resolved_store,
    exit_store_read_error,
    exit_store_read_failed,
    missing_recommendation_message,
    open_services_or_exit,
    require_store_present,
    resolve_store,
)
from dataprune.core.runs import StoredRunError
from dataprune.core.text import escape_comment_text
from dataprune.services.bundle import ServicesFactory
from dataprune.services.errors import DecisionTargetReadError
from dataprune.services.recommendation_resolvers import _list_for_target
from dataprune.storage.contracts import (
    StoreBusyError,
    StoreReadOnlyError,
    StoreTooNewError,
    StoreUnavailableError,
    StoreUnreadableError,
)


def show_history(
    *,
    table: str,
    column: str | None,
    adapter: str | None,
    store_path: str | None,
    config_path: str | None,
    open_services: ServicesFactory,
) -> None:
    """Show a column's decision history (read-only audit trail).

    Prints current state plus every event. Exits non-zero when a
    named column has no recommendation.

    Args:
        table: Table to show history for.
        column: Column to show, or None for all columns.
        adapter: Adapter to show, or None for all adapters.
        store_path: Store file, or None to resolve it.
        config_path: Config file, or None to auto-load it.
        open_services: Factory opening the services bundle.
    """
    path, store_source = resolve_store(store_path, config_path=config_path, default=DEFAULT_STORE)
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
            recs = _list_for_target(services.recommendations, table, adapter=adapter)
            if column is not None:
                recs = [r for r in recs if r.column == column]
            if not recs and column is not None:
                # A mistyped column is a lookup failure, not an empty
                # listing: name the column and exit non-zero, like a
                # decision command on a missing recommendation. The
                # message reads through the live service, before close.
                # The outer handler below refuses a listing
                # failure in this message cleanly, naming the
                # table, like the listing above it.
                exit_message(
                    escape_comment_text(
                        missing_recommendation_message(
                            services.recommendations, adapter, table, column
                        )
                    )
                )
        if not recs:
            shown_table = escape_comment_text(table)
            console.print(Text(f"No recommendations for table {shown_table}", style="dim"))
            return
        # Keyed by (adapter, column): the same column under two adapters has
        # a latest generation per adapter, not one shared across adapters.
        latest_generation: dict[tuple[str, str], int] = {}
        for rec in recs:
            key = (rec.adapter, rec.column)
            latest_generation[key] = max(latest_generation.get(key, rec.generation), rec.generation)
        for rec in sorted(recs, key=lambda r: (r.adapter, r.column, r.generation)):
            console.print(
                Text.assemble(
                    literal_text(f"{rec.adapter}.{rec.table}.{rec.column}", "bold"),
                    Text(f" state={rec.state.value} generation={rec.generation}"),
                )
            )
            if (
                rec.generation == latest_generation.get((rec.adapter, rec.column))
                and rec.absent_since_run_id is not None
            ):
                shown_run = escape_comment_text(rec.absent_since_run_id)
                console.print(
                    Text(f"  not in latest scan (absent since run {shown_run})"),
                )
            events = rec.events
            if not events:
                console.print("  (no events)")
                continue
            for event in events:
                prev = event.prev_state.value if event.prev_state is not None else "none"
                parts = [
                    f"{escape_comment_text(event.recorded_at)}",
                    f"{escape_comment_text(event.actor)}",
                    f"{event.action.value}",
                    f"{prev} -> {event.new_state.value}",
                ]
                if event.reason:
                    parts.append(f"reason={escape_comment_text(f'{event.reason!r}')}")
                if event.expires_at:
                    parts.append(f"expires_at={escape_comment_text(event.expires_at)}")
                if event.owner:
                    parts.append(f"owner={escape_comment_text(event.owner)}")
                console.print(Text("  " + " ".join(parts)))
    except DecisionTargetReadError as exc:
        exit_decision_read_error(exc)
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


@click.command(name="history", context_settings=HELP_CONTEXT_SETTINGS)
@table_option
@column_filter_option(help="Column name (default: all columns)")
@adapter_name_option(help="Adapter name (default: all adapters)")
@store_option
@config_option
@pass_command_context
def history(
    command_ctx: CommandContext,
    table: str,
    column: str | None,
    adapter: str | None,
    store_path: str | None,
    config_path: str | None,
):
    """Show a column's decision history (read-only audit trail).

    Prints current state plus every event (actor, time, action, reason,
    expiry when present). Never writes to the store.

    Example:
      dataprune history --table synthetic_wide_table --column user_id
    """
    return show_history(
        table=table,
        column=column,
        adapter=adapter,
        store_path=store_path,
        config_path=config_path,
        open_services=command_ctx.open_services,
    )
