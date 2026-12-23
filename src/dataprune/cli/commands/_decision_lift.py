# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Decision-hold lifting, shared by `hold remove` and the decide commands."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import click
from rich.text import Text

from dataprune.adapters._accessors import call_tag_matcher
from dataprune.adapters._contract import AdapterContractError
from dataprune.adapters.protocols import AmbiguousTableError
from dataprune.cli.commands._keep_alive_shared import print_console_line
from dataprune.cli.output import (
    exit_contract_error,
    exit_decision_read_error,
    exit_message,
    exit_usage,
)
from dataprune.cli.store import (
    DEFAULT_STORE,
    announce_store,
    exit_store_read_only,
    missing_recommendation_message,
    open_services_or_exit,
    require_store_present,
    resolve_store,
)
from dataprune.core.hold_resolver import decision_hold_event
from dataprune.core.keep_alive.holds import (
    RemedyContext,
    lift_hint,
    matcher_options_for_adapter,
    remedy_context,
    tag_matcher_for_adapter,
)
from dataprune.core.recommendations import (
    DecisionAction,
    DecisionEvent,
    Recommendation,
    RecommendationNotFoundError,
    RecommendationState,
    decision_expired,
    hold_run_candidates,
    operative_reject,
    original_hold_parts,
    resolve_actor,
)
from dataprune.core.table_identity import probe_table, resolve_table
from dataprune.core.text import escape_comment_text
from dataprune.services.bundle import ServicesFactory
from dataprune.services.errors import AmbiguousDecisionAdapterError, DecisionTargetReadError
from dataprune.services.recommendation_resolvers import _list_for_target, resolve_decision_adapter
from dataprune.storage.contracts import StoreReadOnlyError


@dataclass(frozen=True)
class LiftResult:
    """What `_lift_decision_hold` did, and the row it acted on.

    Attributes:
        lifted: True when a live hold was lifted.
        forced_pending: True when a forced approval will emit next.
        hold: The live hold event that was lifted, or None.
        adapter: The resolved adapter, or None when nothing matched.
        table: The stored table the lift resolved to.
        column: The stored column the lift resolved to; it differs from
            the typed one only when the adapter's matching mapped a
            case variant onto the one stored row.
    """

    lifted: bool
    forced_pending: bool
    hold: DecisionEvent | None
    adapter: str | None
    table: str
    column: str


def resolve_entry_table(
    adapter: str, table: str, hook_options: Mapping[str, str | None] | None = None
) -> str:
    """The canonical key for a table the operator typed, refusing cleanly.

    The one rule the decision and hold-remove commands
    use for an explicit adapter, before any store read: a malformed
    hook refuses with the contract message, an ambiguous name with a
    usage error, and any other hook error (an unparseable or unknown
    name) with the hook's own message, exactly as the decision
    commands report them.

    Args:
        adapter: Adapter the table is typed for.
        table: The table as typed.
        hook_options: Offline hook options, or None.

    Returns:
        The canonical key.
    """
    try:
        key = resolve_table(adapter, table, hook_options).key
    except AdapterContractError as exc:
        exit_contract_error(exc)
    except AmbiguousTableError as exc:
        exit_usage(escape_comment_text(str(exc)))
    except Exception as exc:  # noqa: BLE001 - typed-name errors report cleanly
        exit_message(escape_comment_text(str(exc)))
    if key is None:
        exit_message(
            escape_comment_text(f"Adapter {adapter!r} did not place table {table!r}; refusing")
        )
    return key


def _name_stored_spelling(
    reader: Any,
    adapter: str | None,
    pinned_adapter: str | None,
    spellings: tuple[str, ...],
    column: str,
    hook_options: Mapping[str, str | None] | None,
    remedy: RemedyContext,
) -> None:
    """Without --adapter: refuse naming the stored spelling the config's adapter matches."""
    if (adapter and adapter.strip()) or not pinned_adapter:
        return
    stored = _stored_spelling_of(reader, pinned_adapter, spellings, column, hook_options)
    if stored is not None:
        _exit_stored_spelling(spellings[0], column, stored, remedy)


def _pinned_canonical(
    adapter: str | None, table: str, hook_options: Mapping[str, str | None] | None
) -> str | None:
    """The config adapter's canonical key for a typed table, or None when it cannot place it."""
    if not adapter:
        return None
    result = probe_table(adapter, table, hook_options)
    if result.status in ("canonical", "old") and result.key and result.key != table:
        return result.key
    return None


def _superseded_reject(events: Any) -> Any | None:
    """Newest reject the lifted hold disposed: operative before the lifted run, still live."""
    live = [
        event for event in hold_run_candidates(events) if not decision_expired(event.expires_at)
    ]
    if not live:
        return None
    # The discarded reject sits before the newest live hold's run: an
    # older run's reject was already ended by what came between.
    effective = live[0]
    ka_idx = next(i for i, event in enumerate(events) if event is effective)
    # An extended hold is a run of keep-alives; the reject was disposed
    # when the first of them landed.
    while ka_idx > 0 and events[ka_idx - 1].action == DecisionAction.KEEP_ALIVE:
        ka_idx -= 1
    rej = operative_reject(events[:ka_idx])
    if rej is None or decision_expired(rej.expires_at):
        return None
    return rej


def _render_lift_notes(rec: Recommendation | None, hold: DecisionEvent, actor: str | None) -> bool:
    """Report a lifted hold: the lift, the superseded reject, verdict notes.

    Returns whether a forced approval is pending emit.
    """
    owner, _, _ = original_hold_parts(hold)
    shown_owner = escape_comment_text(owner or "unknown")
    print_console_line(Text(f"Lifted hold by {shown_owner}.", style="green"))
    superseded = _superseded_reject(rec.events if rec is not None else [])
    if superseded is not None:
        who = escape_comment_text(superseded.actor)
        why = escape_comment_text(superseded.reason or "no reason given")
        expiry = superseded.expires_at
        when = f", expires {escape_comment_text(expiry)}" if expiry else ", with no expiry"
        print_console_line(
            Text(
                f"Note: {who}'s earlier rejection (reason '{why}'{when}) "
                "was superseded by this hold.",
                style="yellow",
            )
        )
    lifter = resolve_actor(actor)
    if lifter != (owner or "unknown"):
        shown_lifter = escape_comment_text(lifter)
        print_console_line(
            Text(
                f"Note: you ({shown_lifter}) are lifting a hold placed by {shown_owner}.",
                style="yellow",
            )
        )
    if rec is not None and (rec.scan_verdict or "").strip().lower() == "keep":
        if rec.state == RecommendationState.APPROVED:
            print_console_line(
                Text(
                    "Note: the latest scan verdict is KEEP; the forced approval "
                    "stands and the column emits once a rescan clears the KEEP verdict.",
                    style="yellow",
                )
            )
        else:
            print_console_line(
                Text(
                    "Note: the latest scan verdict is KEEP; rescan to refresh it — "
                    "approve needs --force and emit withholds until then.",
                    style="yellow",
                )
            )
    if rec is not None and (rec.scan_verdict or "").strip().lower() == "already_scheduled":
        if rec.state == RecommendationState.APPROVED:
            print_console_line(
                Text(
                    "Note: the latest scan verdict is ALREADY_SCHEDULED; the forced "
                    "approval stands but emit withholds the column while scheduled.",
                    style="yellow",
                )
            )
        else:
            print_console_line(
                Text(
                    "Note: the latest scan verdict is ALREADY_SCHEDULED; rescan to "
                    "refresh it — approve is refused and emit withholds until then.",
                    style="yellow",
                )
            )
    # The forced-approval warning prints in the caller
    # succeeds; under a KEEP or scheduled verdict emit withholds, so it
    # stays silent.
    return _forced_approval_pending(rec)


def _forced_approval_pending(rec: Recommendation | None) -> bool:
    """Whether a forced approval stands ready to emit once holds clear."""
    return (
        rec is not None
        and rec.state == RecommendationState.APPROVED
        and (rec.scan_verdict or "").strip().lower() not in ("keep", "already_scheduled")
    )


def _lift_decision_hold(
    store_path: str | None,
    adapter: str | None,
    table: str,
    column: str,
    reason: str | None,
    config_path: str | None = None,
    *,
    open_services: ServicesFactory,
    actor: str | None = None,
    busy_timeout_seconds: float | None = None,
    adapter_options: Mapping[str, str] | None = None,
    pinned_adapter: str | None = None,
    hook_options: Mapping[str, str | None] | None = None,
    pinned_hook_options: Mapping[str, str | None] | None = None,
) -> LiftResult:
    """Lift a live decision hold.

    Returns (lifted, forced approval pending emit, the live hold
    event or None, the resolved adapter or None).
    """
    # Deferred import: decide.py imports this module for the lift
    # command, so a top-level import would cycle.
    from dataprune.cli.commands.decide import submit_decision

    resolved_table = (
        resolve_entry_table(adapter.strip().lower(), table, hook_options)
        if adapter and adapter.strip()
        else table
    )
    path, store_source = resolve_store(store_path, config_path=config_path, default=DEFAULT_STORE)
    announce_store(path, store_source)
    require_store_present(path)
    remedy = remedy_context(config=config_path, store=path, store_source=store_source)
    services_cm = open_services_or_exit(
        path, open_services=open_services, busy_timeout_seconds=busy_timeout_seconds
    )
    try:
        with services_cm as services:
            reader = services.recommendations
            try:
                try:
                    resolved_adapter = resolve_decision_adapter(
                        reader, adapter, resolved_table, column, pinned_adapter
                    )
                except RecommendationNotFoundError:
                    # Without --adapter, nothing sits under the typed
                    # spelling: try the key the config's adapter gives
                    # it, where a decision command records the column.
                    # A spelling that adapter cannot place stays not found.
                    canonical = (
                        None
                        if adapter and adapter.strip()
                        else _pinned_canonical(pinned_adapter, table, pinned_hook_options)
                    )
                    if canonical is None:
                        _name_stored_spelling(
                            reader,
                            adapter,
                            pinned_adapter,
                            (table,),
                            column,
                            pinned_hook_options,
                            remedy,
                        )
                        raise
                    try:
                        resolved_adapter = resolve_decision_adapter(
                            reader, adapter, canonical, column, pinned_adapter
                        )
                    except RecommendationNotFoundError:
                        _name_stored_spelling(
                            reader,
                            adapter,
                            pinned_adapter,
                            (table, canonical),
                            column,
                            pinned_hook_options,
                            remedy,
                        )
                        raise
                    resolved_table = canonical
            except AdapterContractError as exc:
                exit_contract_error(exc)
            except DecisionTargetReadError as exc:
                exit_decision_read_error(exc)
            except RecommendationNotFoundError:
                return LiftResult(False, False, None, None, resolved_table, column)
            except AmbiguousDecisionAdapterError as e:
                # Several adapters hold this column: the user must
                # disambiguate with --adapter, never guess.
                exit_usage(escape_comment_text(str(e)))
            rec = reader.get(resolved_adapter, resolved_table, column)
            if rec is None and adapter and adapter.strip():
                stored = _stored_spelling_of(
                    reader, resolved_adapter, (resolved_table,), column, hook_options
                )
                if stored is not None:
                    _exit_stored_spelling(table, column, stored, remedy)
                try:
                    rows = _rows_matching(
                        reader, resolved_adapter, (resolved_table,), column, hook_options
                    )
                except AdapterContractError as exc:
                    exit_contract_error(exc)
                except DecisionTargetReadError as exc:
                    exit_decision_read_error(exc)
                # One stored row the adapter's matching maps the typed
                # column onto (a case variant): the lift acts on it.
                if len({(r.table, r.column) for r in rows}) == 1:
                    rec = rows[0]
                    resolved_table, column = rec.table, rec.column
                if rec is None:
                    try:
                        message = missing_recommendation_message(reader, adapter, table, column)
                    except DecisionTargetReadError as exc:
                        exit_decision_read_error(exc)
                    exit_message(escape_comment_text(message))
            hold = decision_hold_event(rec) if rec is not None else None
            if hold is None:
                return LiftResult(
                    False,
                    _forced_approval_pending(rec),
                    None,
                    resolved_adapter,
                    resolved_table,
                    column,
                )
            if not reason:
                raise click.UsageError(
                    "lifting a decision hold needs --reason — lifting a hold without a reason is not auditable",
                )
    except StoreReadOnlyError:
        exit_store_read_only(path)
    submit_decision(
        DecisionAction.LIFT,
        adapter,
        resolved_table,
        column,
        reason,
        path,
        announce=False,
        store_source=store_source,
        config_path=config_path,
        actor=actor,
        adapter_options=adapter_options,
        open_services=open_services,
    )
    forced_pending = _render_lift_notes(rec, hold, actor)
    return LiftResult(True, forced_pending, hold, resolved_adapter, resolved_table, column)


def _rows_matching(
    reader: Any,
    adapter: str,
    spellings: tuple[str, ...],
    column: str,
    hook_options: Mapping[str, str | None] | None,
) -> list[Recommendation]:
    """Stored rows under any of the spellings whose column the adapter's removal matcher matches.

    Raises:
        AdapterContractError: The adapter's tag matcher is malformed.
        DecisionTargetReadError: The store could not be read.
    """
    matcher = tag_matcher_for_adapter(
        adapter, matcher_options_for_adapter(adapter, hook_options), for_removal=True
    )
    found: list[Recommendation] = []
    for spelling in dict.fromkeys(spellings):
        for row in _list_for_target(reader, spelling, adapter=adapter):
            matched = (
                call_tag_matcher(
                    matcher, row.table, row.column, spelling, column, adapter_name=adapter
                )
                if matcher is not None
                else row.column == column
            )
            if matched and row not in found:
                found.append(row)
    return found


def _stored_spelling_of(
    reader: Any,
    adapter: str,
    spellings: tuple[str, ...],
    column: str,
    hook_options: Mapping[str, str | None] | None,
) -> Recommendation | None:
    """The one stored row holding a live keep that the adapter matches for a typed column.

    A decision is recorded under the column as the scan stored it.
    When the typed column misses only by the adapter's own matching
    (such as letter case on Databricks), this names the row holding
    the keep, so the refusal can name its exact spelling and a lift
    that works as pasted. Several matches, or none, name nothing.
    """
    try:
        rows = _rows_matching(reader, adapter, spellings, column, hook_options)
    except AdapterContractError as exc:
        exit_contract_error(exc)
    except DecisionTargetReadError as exc:
        exit_decision_read_error(exc)
    held = [row for row in rows if decision_hold_event(row) is not None]
    places = {(row.table, row.column) for row in held}
    return held[0] if len(places) == 1 else None


def _exit_stored_spelling(
    typed_table: str, column: str, row: Recommendation, remedy: RemedyContext
) -> None:
    """Refuse a lift whose column the store holds under another spelling, naming it."""
    lift = lift_hint(row.table, row.column, dataclasses.replace(remedy, adapter=row.adapter))
    exit_message(
        f"No recommendation for {escape_comment_text(typed_table)}."
        f"{escape_comment_text(column)}: the store records this column as "
        f"{escape_comment_text(row.table)}.{escape_comment_text(row.column)} "
        f"for adapter {escape_comment_text(row.adapter)}. Lift it with {lift}."
    )
