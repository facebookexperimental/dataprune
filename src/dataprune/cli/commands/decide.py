# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Decision engine and commands: approve, reject, and reopen."""

from __future__ import annotations

import sys
from collections.abc import Mapping
from dataclasses import dataclass

import click
from rich.text import Text

from dataprune.adapters._accessors import adapter_display_name, adapter_option_specs
from dataprune.adapters._contract import AdapterContractError
from dataprune.adapters._registry import lookup_adapter_class
from dataprune.adapters.protocols import AmbiguousTableError
from dataprune.cli.commands._decision_lift import (
    resolve_entry_table,
)
from dataprune.cli.commands._old_spellings import (
    refuse_ambiguous_table,
    refuse_old_decision_rows,
)
from dataprune.cli.config import (
    load_config_auto,
    offline_adapter_options,
    pinned_adapter_name,
    resolve_offline_hook_options,
)
from dataprune.cli.context import CommandContext, pass_command_context
from dataprune.cli.options import (
    HELP_CONTEXT_SETTINGS,
    actor_option,
    adapter_name_option,
    adapter_option,
    column_option,
    config_option,
    expires_at_option,
    reason_option,
    store_option,
    table_option,
)
from dataprune.cli.output import (
    console,
    exit_contract_error,
    exit_decision_read_error,
    exit_message,
    exit_usage,
    literal_text,
    stderr_status,
)
from dataprune.cli.store import (
    DEFAULT_STORE,
    announce_store,
    exit_store_busy,
    exit_store_read_error,
    exit_store_read_failed,
    exit_store_read_only,
    missing_recommendation_message,
    open_services_or_exit,
    require_store_present,
    resolve_store,
    warn_if_already_emitted,
)
from dataprune.core.config import DataPruneConfig
from dataprune.core.expiry import PastExpiryError, validate_expiry_value
from dataprune.core.keep_alive.holds import (
    RemedyContext,
    canonical_table_or_none,
    lift_hint,
    remedy_adapter_options,
    remedy_context,
    spelling_set_for_adapter,
    until_phrase,
)
from dataprune.core.recommendations import (
    DecisionAction,
    IllegalTransitionError,
    RecommendationNotFoundError,
    default_reject_expiry,
    resolve_actor,
)
from dataprune.core.runs import StoredRunError
from dataprune.core.text import (
    display_path,
    escape_comment_text,
)
from dataprune.services.bundle import ServicesFactory
from dataprune.services.errors import (
    AmbiguousDecisionAdapterError,
    DecisionInputError,
    DecisionRefusedError,
    DecisionTargetReadError,
    IdempotencyConflictError,
)
from dataprune.services.recommendation_resolvers import (
    AdapterRecommendationResolver,
    _list_for_target,
)
from dataprune.services.recommendations import (
    DecisionCommand,
    DecisionFailedError,
    DecisionOutcome,
    Note,
    RecommendationService,
)
from dataprune.storage.contracts import (
    StaleVersionError,
    StoreBusyError,
    StoreReadOnlyError,
    StoreTooNewError,
    StoreUnavailableError,
    StoreUnreadableError,
)


def _followup_line(note: Note, hint: str) -> str:
    """Follow-up line for a service follow-up note, parts escaped.

    The hint is used verbatim: the lift hint already escapes its parts.
    """
    owner = escape_comment_text(note.fields.get("owner") or "unknown")
    when = until_phrase(note.fields.get("until") or None)
    if note.kind == "longer_hold":
        return f"Note: existing hold by {owner} {when} remains in effect; use {hint} to lift it."
    if note.kind == "reopen_hold_remains":
        return f"Note: live keep-alive hold by {owner} {when} remains. To lift it: {hint}."
    if note.kind == "reopen_lifted_hold":
        return f"Reopen lifted hold by {owner}."
    return f"Note: {escape_comment_text(note.detail)}"


def _refuse_unregistered_adapter(adapter_name: str | None) -> None:
    """Exit 1 when a decision target names an unregistered adapter."""
    if lookup_adapter_class(adapter_name) is None:
        exit_message(
            f"Adapter '{escape_comment_text((adapter_name or '').strip())}' is not installed; "
            "its rules are unavailable. Refusing."
        )


def print_longer_hold_note(owner: str | None, until: str | None, hint: str) -> None:
    """Note that a new shorter hold did not shorten the live one."""
    who = escape_comment_text(owner or "unknown")
    when = f"until {escape_comment_text(until)}" if until is not None else "with no expiry"
    console.print(
        Text(
            f"Note: existing hold by {who} {when} remains in effect; use {hint} to lift it.",
            style="yellow",
        )
    )


def _refusal_line(kind: str, identity: str, detail: str, lift: str) -> str:
    """Refusal line for a decision the gates refused, parts escaped."""
    if kind == "unsafe_name":
        # The detail already carries the revealed name; the identity
        # itself may hold terminal-active characters and never prints raw.
        return (
            "Refusing to approve: the name contains terminal-active "
            f"characters ({detail}). Rename the column, or drop it by hand "
            "after checking the exact name. No approval (including --force) "
            "can emit it."
        )
    identity = escape_comment_text(identity)
    detail = escape_comment_text(detail)
    lift = escape_comment_text(lift)
    if kind == "scheduled":
        return (
            f"Refusing to approve {identity}: the scan verdict is "
            f"ALREADY_SCHEDULED — already scheduled for removal by "
            f"{detail}. No approval (including --force) can emit it while scheduled; "
            f"rescan after the list entry goes away re-enables emission."
        )
    if kind == "live_hold":
        return (
            f"Refusing to approve {identity}: "
            f"live keep-alive hold (keep_alive guard) — {detail}. "
            "Re-run with --force to override this approval "
            "(emit still withholds the column while the hold is live), "
            f"or lift the hold: {lift}."
        )
    if kind == "keep_verdict":
        return (
            f"Refusing to approve {identity}: the scan verdict is KEEP — {detail}. "
            "Re-run with --force to override."
        )
    return f"Refusing to approve {identity}: {detail}."


def _warning_line(note: Note, identity: str) -> str:
    """Warning line for a force override the decision recorded, parts escaped."""
    identity = escape_comment_text(identity)
    detail = escape_comment_text(note.detail)
    if note.kind == "force_over_hold":
        return (
            f"Warning: approving {identity} over a live keep-alive hold "
            f"(keep_alive guard, --force override) — {detail} "
            "(emit still withholds it while the hold is live)"
        )
    if note.kind == "force_over_keep":
        return f"Warning: approving {identity} against a KEEP scan verdict (--force override)"
    return f"Warning: {detail}"


@dataclass(frozen=True)
class _DecisionContext:
    """Resolved inputs for recording one decision."""

    cfg: DataPruneConfig
    resolver: AdapterRecommendationResolver
    store_path: str
    store_source: str
    resolved_adapter: str
    table: str
    raw_table: str
    hook_options: Mapping[str, str | None]
    config_label: str | None = None
    # The config the user named, or None when it was auto-discovered:
    # printed commands carry only a named one.
    config_path: str | None = None


def _refuse_connection_option_without_adapter(
    *,
    adapter: str | None,
    adapter_options: Mapping[str, str] | None,
) -> None:
    """Refuse a connection option with no --adapter to read it for."""
    if adapter_options and "connection" in adapter_options and not (adapter or "").strip():
        # A profile is read for one adapter's options; without --adapter
        # there is no adapter to read it for, so the option would be
        # dropped while the decision is recorded. Refuse it instead.
        # database=/schema= are still consumed by canonicalization during resolution.
        raise click.UsageError("--adapter-option connection= needs --adapter")


def _load_decision_config(
    *,
    config_path: str | None,
) -> tuple[DataPruneConfig, str | None, str | None, AdapterRecommendationResolver]:
    """Load the decision config and build its recommendation resolver."""
    cfg, config_source = load_config_auto(config_path)
    config_label = config_path or config_source
    # The resolver is built from the adapter hooks; the service
    # resolves through it and never touches the registry. The
    # offline options are resolved in the command layer (which
    # may print and exit), after the store opens.
    resolver = AdapterRecommendationResolver()
    return cfg, config_source, config_label, resolver


def _resolve_decision_store(
    *,
    cfg: DataPruneConfig,
    config_source: str | None,
    store_path: str | None,
    store_source: str | None,
    announce: bool,
) -> tuple[str, str]:
    """Resolve the decision store; announce and require the store."""
    # Caller-resolved (the lift path) when both are given: the path is
    # final; keep the source the user actually used for the success-line
    # label instead of re-resolving the path as explicit.
    if store_source is None or store_path is None:
        store_path, store_source = resolve_store(
            store_path,
            config=cfg,
            config_source=config_source,
            default=DEFAULT_STORE,
        )
    if announce:
        announce_store(store_path, store_source)
    require_store_present(store_path)
    return store_path, store_source


def _store_adapter_hook_options(
    adapter: str,
    adapter_options: Mapping[str, str] | None,
    *,
    cfg: DataPruneConfig,
    config_label: str | None,
) -> dict[str, str | None]:
    """Offline hook options for an adapter the store or the config resolved, not the flag.

    The config block applies to that adapter only when every key it
    holds is one the adapter declares: an untyped block holding
    foreign keys belongs to no adapter.
    """
    specs = adapter_option_specs(adapter)
    declared = {spec.key for spec in specs} | {
        spec.offline_key for spec in specs if spec.offline_key is not None
    }
    block_applies = not specs or set(cfg.adapter.option_values()) <= declared
    return resolve_offline_hook_options(
        adapter,
        flags=adapter_options or {},
        cfg=cfg,
        config_label=config_label,
        explicit_adapter=block_applies,
    )


def _resolve_recommendation(
    *,
    resolver: AdapterRecommendationResolver,
    reader: RecommendationService,
    adapter: str | None,
    table: str,
    column: str,
    adapter_options: Mapping[str, str] | None,
    cfg: DataPruneConfig,
    config_label: str | None,
    store_path: str,
    action: DecisionAction | None = None,
) -> tuple[str, str, Mapping[str, str | None]]:
    """Resolve the recommendation target: adapter, table, hook options.

    Reopen does not canonicalize: it retires a stored row, so
    it must reach the row under its stored spelling (an old
    spelling the canonicalization would move away from).
    """
    # Offline options resolve here, after the store opens
    # (and the warning): this call may print and exit.
    resolved_opt = (adapter or "").strip().lower()
    hook_options = (
        resolve_offline_hook_options(
            resolved_opt,
            flags=adapter_options or {},
            cfg=cfg,
            config_label=config_label,
            explicit_adapter=True,
        )
        if resolved_opt
        else {}
    )
    try:
        if action == DecisionAction.REOPEN and resolved_opt:
            # Reopen skips canonicalization so it can retire a row
            # under its stored spelling — but when no row sits under
            # the typed spelling, an ambiguous name must refuse
            # instead of reporting "not found" for a guessable name.
            stored = _list_for_target(reader, table, adapter=resolved_opt)
            if not any(r.column == column for r in stored):
                refuse_ambiguous_table(resolved_opt, table, options=hook_options)
        # A config that types an adapter pins it as the
        # tie-breaker for ambiguous store spellings, the same
        # rule `hold add` uses for a new hold's spelling.
        pinned = pinned_adapter_name(cfg, config_label)
        resolved = resolver.resolve(
            reader,
            adapter,
            table,
            column,
            adapter_options or {},
            hook_options,
            canonicalize=action != DecisionAction.REOPEN,
            pinned_adapter=pinned,
        )
        table = resolved.table
        if action == DecisionAction.REOPEN and resolved_opt:
            # Reopen tries the typed spelling first (it may be
            # a stored old spelling to retire), then the
            # canonical one (a short name for a stored
            # canonical row): without the retry, a short
            # name reports "not found" for a stored row.
            stored = _list_for_target(reader, table, adapter=resolved_opt)
            if not any(r.column == column for r in stored):
                canonical = canonical_table_or_none(resolved_opt, table, hook_options)
                if (
                    canonical is not None
                    and canonical != table
                    and any(
                        r.column == column
                        for r in _list_for_target(reader, canonical, adapter=resolved_opt)
                    )
                ):
                    table = canonical
        if not resolved_opt and action != DecisionAction.REOPEN:
            # No explicit adapter: the resolver could not
            # canonicalize (hook options need the adapter).
            # Resolve them now for the resolved adapter and
            # canonicalize, as the scan does: a decision
            # records under the canonical table, never under
            # the spelling the user typed.
            hook_options = _store_adapter_hook_options(
                resolved.adapter, adapter_options, cfg=cfg, config_label=config_label
            )
            table = resolve_entry_table(resolved.adapter, table, hook_options)
    except RecommendationNotFoundError:
        # Store errors echo the user's identity: neutralize it like identity.
        try:
            message = missing_recommendation_message(reader, adapter, table, column)
        except DecisionTargetReadError as exc:
            exit_decision_read_error(exc)
        exit_message(escape_comment_text(message))
    except DecisionTargetReadError as exc:
        exit_decision_read_error(exc)
    except DecisionInputError as exc:
        if exc.usage:
            raise click.UsageError(escape_comment_text(str(exc)))
        exit_message(escape_comment_text(str(exc)))
    except AdapterContractError as exc:
        # A malformed hook is a clean refusal, never a traceback.
        exit_contract_error(exc)
    except (
        StoreBusyError,
        StoreReadOnlyError,
        StoreUnreadableError,
        StoreTooNewError,
        StoredRunError,
    ) as exc:
        exit_store_read_error(store_path, exc)
    except StoreUnavailableError as exc:
        exit_store_read_failed(store_path, exc)
    except AmbiguousTableError as exc:
        # The spelling matches more than one table for the
        # resolved adapter: refusing before work, never guessing.
        exit_usage(escape_comment_text(str(exc)))
    except AmbiguousDecisionAdapterError as exc:
        # Several adapters hold this column: refuse with the
        # disambiguation hint, never guess.
        exit_message(escape_comment_text(str(exc)))
    except Exception as exc:  # noqa: BLE001 - hook name errors report cleanly
        exit_message(escape_comment_text(str(exc)))
    return resolved.adapter, table, hook_options


def _check_decision_adapter_registered(
    *,
    action: DecisionAction,
    resolved_adapter: str,
) -> None:
    """Refuse protection-reducing decisions for an unregistered adapter; warn otherwise."""
    # Fail closed only for protection-reducing decisions: approving a
    # removal or lifting a hold needs the resolved_adapter's rules. Conservative
    # decisions (reject, reopen, keep-alive) proceed with a warning:
    # keep-alive matching degrades to exact matching without the
    # resolved_adapter's tag matcher, and the decision is still recorded.
    if action in (DecisionAction.APPROVE, DecisionAction.LIFT):
        _refuse_unregistered_adapter(resolved_adapter)
    elif lookup_adapter_class(resolved_adapter) is None:
        stderr_status(
            f"Warning: adapter '{escape_comment_text(adapter_display_name(resolved_adapter))}' "
            "is not installed; its rules are unavailable, so this decision "
            "proceeds with exact keep-alive matching only."
        )


def _resolve_decision(
    action: DecisionAction,
    adapter: str | None,
    table: str,
    column: str,
    store_path: str | None,
    *,
    config_path: str | None,
    announce: bool,
    store_source: str | None,
    adapter_options: Mapping[str, str] | None,
    open_services: ServicesFactory,
) -> _DecisionContext:
    """Resolve a decision's config, store, and target.

    Opens the store once to resolve the recommendation's adapter and
    table; the recording open happens in the caller. Exits non-zero
    on resolution failure.
    """
    _refuse_connection_option_without_adapter(adapter=adapter, adapter_options=adapter_options)
    cfg, config_source, config_label, resolver = _load_decision_config(config_path=config_path)
    store_path, store_source = _resolve_decision_store(
        cfg=cfg,
        config_source=config_source,
        store_path=store_path,
        store_source=store_source,
        announce=announce,
    )
    # Resolve first: the resolver owns canonicalization, the
    # stored-spelling preference, and the adapter resolution; the
    # service resolves again for the decision itself.
    raw_table = table
    # The spelling read opens read-write: a read-only open reports
    # a directory as "disk I/O error" where the read-write open
    # reports the raw "unable to open database file".
    try:
        with open_services_or_exit(
            store_path,
            open_services=open_services,
            busy_timeout_seconds=cfg.store.busy_timeout_seconds,
        ) as reader_services:
            reader = reader_services.recommendations
            resolved_adapter, table, hook_options = _resolve_recommendation(
                resolver=resolver,
                reader=reader,
                adapter=adapter,
                table=table,
                column=column,
                adapter_options=adapter_options,
                cfg=cfg,
                config_label=config_label,
                store_path=store_path,
                action=action,
            )
    except StoreBusyError:
        exit_store_busy()
    except StoreReadOnlyError:
        exit_store_read_only(store_path)
    _check_decision_adapter_registered(action=action, resolved_adapter=resolved_adapter)
    return _DecisionContext(
        cfg=cfg,
        resolver=resolver,
        store_path=store_path,
        store_source=store_source,
        resolved_adapter=resolved_adapter,
        table=table,
        raw_table=raw_table,
        hook_options=hook_options,
        config_label=config_label,
        config_path=config_path,
    )


def _render_decision_result(
    ctx: _DecisionContext,
    *,
    action: DecisionAction,
    column: str,
    outcome: DecisionOutcome,
    reader: RecommendationService,
) -> None:
    """Report a recorded decision: success line, then follow-ups."""
    rec = outcome.recommendation
    identity = f"{ctx.resolved_adapter}.{ctx.table}.{column}"
    status = "already recorded" if outcome.replayed else "recorded"
    last = rec.events[-1] if rec.events else None
    expiry_suffix = (
        f" expires_at={escape_comment_text(last.expires_at or '')}"
        if last is not None and last.expires_at
        else ""
    )
    owner_suffix = (
        f" owner={escape_comment_text(last.owner)}" if last is not None and last.owner else ""
    )
    # Post-commit: actor and reason are user input and print verbatim as Text.
    console.print(
        Text.assemble(
            Text(
                f"{action.value} {status} for {escape_comment_text(identity)}",
                style="green",
            ),
            Text(f" state={rec.state.value} actor="),
            literal_text(last.actor if last is not None else ""),
            Text(" reason="),
            literal_text(f"{last.reason!r}" if last is not None else ""),
            Text(expiry_suffix),
            Text(owner_suffix),
            Text(
                f" store={escape_comment_text(display_path(ctx.store_path))} "
                f"({escape_comment_text(ctx.store_source)})"
            ),
        )
    )
    if action in (DecisionAction.KEEP_ALIVE, DecisionAction.REOPEN):
        notes = reader.decision_followups(outcome)
        remedy = remedy_context(
            config=ctx.config_path,
            store=ctx.store_path,
            store_source=ctx.store_source,
        )
        hint = lift_hint(ctx.table, column, remedy)
        for followup in notes:
            style = "green" if followup.kind == "reopen_lifted_hold" else "yellow"
            console.print(
                Text(
                    _followup_line(followup, hint),
                    style=style,
                )
            )


def _record_decision(
    *,
    reader: RecommendationService,
    command: DecisionCommand,
    identity: str,
    table: str,
    column: str,
    store_path: str,
    adapter: str | None,
    remedy: RemedyContext | None = None,
) -> DecisionOutcome:
    """Run decide() with the command layer's error mapping and warnings."""
    try:
        outcome = reader.decide(command)
    except DecisionInputError as exc:
        if exc.usage:
            raise click.UsageError(str(exc))
        exit_message(escape_comment_text(str(exc)))
    except DecisionTargetReadError as exc:
        exit_decision_read_error(exc)
    except DecisionRefusedError as exc:
        exit_message(
            _refusal_line(
                exc.kind,
                identity,
                exc.detail,
                lift_hint(table, column, remedy or store_path),
            )
        )
    except RecommendationNotFoundError:
        try:
            message = missing_recommendation_message(reader, adapter, table, column)
        except DecisionTargetReadError as exc:
            exit_decision_read_error(exc)
        exit_message(escape_comment_text(message))
    except IllegalTransitionError as exc:
        # The gates ran before the record failed: print the
        # collected force warnings even though nothing landed.
        if isinstance(exc, DecisionFailedError):
            for warning in exc.warnings:
                stderr_status(_warning_line(warning, identity))
        stderr_status(escape_comment_text(str(exc)))
        sys.exit(1)
    except IdempotencyConflictError as exc:
        exit_message(escape_comment_text(str(exc)))
    except StaleVersionError as exc:
        exit_message(escape_comment_text(str(exc)))
    except (
        StoreBusyError,
        StoreReadOnlyError,
        StoreUnreadableError,
        StoreTooNewError,
        StoredRunError,
    ) as exc:
        exit_store_read_error(store_path, exc)
    except AdapterContractError as exc:
        # A malformed table hook (aliases, stale replacement) refuses
        # as the one contract line, before any decision is recorded.
        exit_contract_error(exc)
    # Only the named refusals above are caught: anything else
    # (an internal bug) propagates to the entry point's boundary.
    for warning in outcome.warnings:
        stderr_status(_warning_line(warning, identity))
    return outcome


def submit_decision(
    action: DecisionAction,
    adapter: str | None,
    table: str,
    column: str,
    reason: str,
    store_path: str | None,
    expires_at: str | None = None,
    force: bool = False,
    adapter_options: Mapping[str, str] | None = None,
    config_path: str | None = None,
    announce: bool = True,
    store_source: str | None = None,
    actor: str | None = None,
    owner: str | None = None,
    *,
    open_services: ServicesFactory,
) -> None:
    """Record one human decision and report it. Exits non-zero on failure."""
    ctx = _resolve_decision(
        action,
        adapter,
        table,
        column,
        store_path,
        config_path=config_path,
        announce=announce,
        store_source=store_source,
        adapter_options=adapter_options,
        open_services=open_services,
    )
    cfg = ctx.cfg
    resolver = ctx.resolver
    store_path = ctx.store_path
    store_source = ctx.store_source
    resolved_adapter = ctx.resolved_adapter
    table = ctx.table
    raw_table = ctx.raw_table
    hook_options = ctx.hook_options
    config_label = ctx.config_label
    # Opening the services is an open failure ("could not be opened"),
    # not a read failure: mapped separately from the body below.
    services_cm = open_services_or_exit(
        store_path,
        open_services=open_services,
        busy_timeout_seconds=cfg.store.busy_timeout_seconds,
        resolver=resolver,
    )
    try:
        with services_cm as services:
            reader = services.recommendations
            actor = resolve_actor(actor)
            # decide() stores actor/reason stripped, so normalize here:
            # the replay check and the decision then compare and record
            # the same stripped values. A padded reason must replay,
            # not append a second event.
            actor = actor.strip()
            if isinstance(reason, str):
                reason = reason.strip()
            # The identity is user input: neutralize control characters so escape
            # sequences never reach the terminal; Text keeps the rest verbatim.
            identity = f"{resolved_adapter}.{table}.{column}"
            # Old spellings refuse: no decision records while a
            # hold or decision sits under another spelling of
            # this table in the store. Reopen is exempt: it
            # retires a stored row, so it must reach the row
            # under its stored spelling.
            if action != DecisionAction.REOPEN:
                spelling_set = spelling_set_for_adapter(
                    resolved_adapter, table, options=hook_options
                )
                refuse_old_decision_rows(
                    resolved_adapter,
                    table,
                    spelling_set=spelling_set,
                    recommendations=reader,
                    store_path=store_path,
                    config=config_label,
                    options=hook_options,
                    adapter_options=remedy_adapter_options(resolved_adapter, adapter_options or {}),
                )
            if action == DecisionAction.APPROVE:
                # The recorded leg runs where the run record is
                # first read: a newer record refuses with the
                # upgrade line before any decision is recorded.
                services.runs.latest_run(resolved_adapter, table)
            if action in (
                DecisionAction.REJECT,
                DecisionAction.REOPEN,
                DecisionAction.KEEP_ALIVE,
            ):
                # A DROP for this column may already be printed:
                # warn before recording, while the latest
                # recommendation still shows the emission.
                warn_if_already_emitted(reader, resolved_adapter, table, column)
            # The raw target: decide() resolves it through the
            # resolver; the command already resolved for its own
            # checks above. The pin travels with the command so
            # the service layer breaks ties the same way the
            # command layer did.
            command = DecisionCommand(
                table=raw_table,
                column=column,
                action=action,
                actor=actor,
                reason=reason,
                adapter=adapter,
                adapter_options=adapter_options or {},
                hook_options=hook_options,
                pinned_adapter=pinned_adapter_name(cfg, config_label),
                expires_at=expires_at,
                force=force,
                owner=owner,
            )
            outcome = _record_decision(
                reader=reader,
                command=command,
                identity=identity,
                table=table,
                column=column,
                store_path=store_path,
                adapter=adapter,
                remedy=remedy_context(
                    config=config_path,
                    store=store_path,
                    store_source=store_source,
                ),
            )

    except (
        StoreBusyError,
        StoreReadOnlyError,
        StoreUnreadableError,
        StoreTooNewError,
        StoredRunError,
    ) as exc:
        exit_store_read_error(store_path, exc)
    except StoreUnavailableError as exc:
        exit_store_read_failed(store_path, exc)
    except AdapterContractError as exc:
        # A malformed table hook (aliases, stale replacement) refuses
        # as the one contract line, before any decision is recorded.
        exit_contract_error(exc)

    _render_decision_result(
        ctx,
        action=action,
        column=column,
        outcome=outcome,
        reader=reader,
    )


def validated_expiry(
    expires_at: str | None,
    *,
    permanent_hint: str = "or none for a permanent hold",
) -> str | None:
    """Strict expiry for audited decisions; garbage never becomes a permanent tag.

    Args:
        expires_at: Expiry value from ``--expires-at``.
        permanent_hint: How this command passes no expiry, for the
            past-expiry message (reject has ``--no-expiry``; the
            keep-alive paths omit ``--expires-at``).
    """
    if expires_at is None:
        return None
    text = expires_at.strip()
    if not text:
        return None
    try:
        return validate_expiry_value(text)
    except PastExpiryError as exc:
        raise click.UsageError(
            f"--expires-at: expiry {exc.normalized!r} is already in the past — "
            f"pass a future expiry {permanent_hint}"
        ) from None
    except ValueError as exc:
        raise click.UsageError(f"--expires-at: {exc}") from None


@click.command(name="approve", context_settings=HELP_CONTEXT_SETTINGS)
@table_option
@column_option
@adapter_name_option
@adapter_option
@reason_option("Why this removal is approved (recorded in the audit log)")
@store_option
@config_option
@click.option(
    "--force",
    is_flag=True,
    default=False,
    help="Approve even when the scan verdict is KEEP or a live keep-alive hold stands (overrides the approval refusal only; emit still withholds kept-on-request columns)",
)
@actor_option
@pass_command_context
def approve(
    command_ctx: CommandContext,
    table: str,
    column: str,
    adapter: str | None,
    adapter_options: tuple[str, ...],
    reason: str,
    store_path: str | None,
    config_path: str | None,
    force: bool,
    actor: str | None,
):
    """Approve a column's prune recommendation (human gate before emit).

    Example:
      dataprune approve --table events --column old_col --reason "owner confirmed unused"
    """
    submit_decision(
        DecisionAction.APPROVE,
        adapter,
        table,
        column,
        reason,
        store_path,
        force=force,
        adapter_options=offline_adapter_options("approve", adapter_options, adapter_name=adapter),
        config_path=config_path,
        actor=actor,
        open_services=command_ctx.open_services,
    )


@click.command(name="reject", context_settings=HELP_CONTEXT_SETTINGS)
@table_option
@column_option
@adapter_name_option
@adapter_option
@reason_option("Why this recommendation is rejected (recorded in the audit log)")
@store_option
@config_option
@expires_at_option(
    "Rejection expiry YYYY-MM-DD. A date-only expiry holds through the end of that day everywhere (AoE: expires the next day at 12:00 UTC). After expiry the column re-enters review. "
    "Default: 30 days from now. A blank value is a usage error."
)
@click.option(
    "--no-expiry",
    "no_expiry",
    is_flag=True,
    default=False,
    help="Reject permanently: the column never re-enters review on its own.",
)
@actor_option
@pass_command_context
def reject(
    command_ctx: CommandContext,
    table: str,
    column: str,
    adapter: str | None,
    adapter_options: tuple[str, ...],
    reason: str,
    store_path: str | None,
    config_path: str | None,
    expires_at: str | None,
    no_expiry: bool,
    actor: str | None,
):
    """Reject a column's prune recommendation (it will not emit, and rescan will not re-ask).

    A rejection is a snooze, not a verdict: it expires (default 30 days),
    after which the column re-enters review in case the evidence changed.

    Example:
      dataprune reject --table events --column user_id --reason "used by export"
    """
    if expires_at is not None and not expires_at.strip():
        # A blank value (an empty script variable, say) reads as a
        # typo, never as a permanent rejection: name the flag.
        raise click.UsageError(
            "--expires-at: blank value — pass a future expiry, omit "
            "--expires-at for the 30-day default, or pass --no-expiry "
            "for a permanent rejection"
        )
    if no_expiry and expires_at is not None and expires_at.strip():
        raise click.UsageError(
            "cannot combine --no-expiry with --expires-at: pass one or neither",
        )
    if no_expiry:
        expiry: str | None = None
    elif expires_at is not None:
        expiry = validated_expiry(expires_at, permanent_hint="or --no-expiry for a permanent hold")
    else:
        expiry = default_reject_expiry()
    submit_decision(
        DecisionAction.REJECT,
        adapter,
        table,
        column,
        reason,
        store_path,
        expires_at=expiry,
        adapter_options=offline_adapter_options("reject", adapter_options, adapter_name=adapter),
        config_path=config_path,
        actor=actor,
        open_services=command_ctx.open_services,
    )


@click.command(name="reopen", context_settings=HELP_CONTEXT_SETTINGS)
@table_option
@column_option
@adapter_name_option
@reason_option("Why this decision is being undone (recorded in the audit log)")
@store_option
@config_option
@actor_option
@pass_command_context
def reopen(
    command_ctx: CommandContext,
    table: str,
    column: str,
    adapter: str | None,
    reason: str,
    store_path: str | None,
    config_path: str | None,
    actor: str | None,
):
    # The blank-looking line in the docstring below is Click's no-rewrap marker (a backspace).
    """Return a decided column to review (PROPOSED).

    Undoes an approve / reject decision without deleting its audit event.
    A keep-alive hold lifts only when the reopen directly follows it;
    otherwise lift it with `dataprune hold remove`. A reopen notes a store
    hold that still holds the column.

    
    Example:
      dataprune reopen --table synthetic_wide_table --column user_id --reason "contract ended"
    """
    submit_decision(
        DecisionAction.REOPEN,
        adapter,
        table,
        column,
        reason,
        store_path,
        config_path=config_path,
        actor=actor,
        open_services=command_ctx.open_services,
    )
