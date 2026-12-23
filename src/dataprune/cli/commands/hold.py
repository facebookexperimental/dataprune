# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""The hold command family: one place to add, list, remove, rekey and import holds."""

from __future__ import annotations

import json
import os
import stat
from collections.abc import Collection, Mapping, Sequence
from typing import Any, NoReturn

import click
from rich.text import Text

from dataprune.adapters._accessors import adapter_option_specs
from dataprune.adapters._contract import AdapterContractError
from dataprune.adapters._registry import lookup_adapter_class
from dataprune.adapters.protocols import AmbiguousTableError
from dataprune.cli.commands._decision_lift import _lift_decision_hold
from dataprune.cli.commands._keep_alive_shared import print_console_line
from dataprune.cli.commands.decide import (
    _store_adapter_hook_options,
    submit_decision,
    validated_expiry,
)
from dataprune.cli.commands.hold_rekey import rekey_hold
from dataprune.cli.config import (
    load_config_auto,
    offline_adapter_options,
    parse_adapter_options,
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
    table_filter_option,
    table_option,
    validate_identifier,
)
from dataprune.cli.output import (
    console,
    exit_contract_error,
    exit_decision_read_error,
    exit_message,
    exit_refusal,
    exit_usage,
    literal_text,
    stderr_status,
)
from dataprune.cli.store import (
    DEFAULT_STORE,
    announce_store,
    busy_timeout_for_resolved_store,
    exit_store_busy,
    exit_store_read_error,
    exit_store_read_failed,
    exit_store_read_only,
    open_services_or_exit,
    require_store_present,
    resolve_store,
)
from dataprune.core.expiry import decision_expired, parse_expiry_value
from dataprune.core.hold_resolver import Hold, decision_holds
from dataprune.core.keep_alive.owners import owner_of
from dataprune.core.models import KeepAliveTag
from dataprune.core.recommendations import (
    DecisionAction,
    IllegalTransitionError,
    Recommendation,
    normalize_adapter_name,
    resolve_actor,
    retired_by_rekey,
)
from dataprune.core.runs import StoredRunError
from dataprune.core.table_identity import (
    HoldKeyRefusedError,
    hold_table_key,
    name_part_relation,
)
from dataprune.core.tag_keys import (
    MAX_TAG_KEY_LENGTH,
    TAG_FORMAT_MARKER,
    TAG_FORMAT_V2,
    decode_tag_key,
    encode_tag_key,
)
from dataprune.core.text import display_path, escape_comment_text, has_lone_surrogate
from dataprune.services.errors import (
    DecisionInputError,
    DecisionTargetReadError,
    HoldImportRefusedError,
)
from dataprune.services.recommendation_types import HoldImportEntry, HoldImportResult
from dataprune.storage.contracts import (
    StoreBusyError,
    StoreReadOnlyError,
    StoreTooNewError,
    StoreUnavailableError,
    StoreUnreadableError,
)


def _canonical_hold_table(
    adapter: str,
    typed: str,
    options: Mapping[str, str | None] | None,
    recorded_tables: Collection[str],
) -> str:
    """Canonical table key for a hold spelling, refusing anything else.

    The one call site onto the shared identity helper: hooked
    adapters resolve through their hooks, unhooked ones compare the
    store's recorded spellings. A refusal names the spelling to use.
    """
    try:
        return hold_table_key(
            adapter, typed, options, recorded_tables=recorded_tables, adapter_instance=None
        )
    except HoldKeyRefusedError:
        raise
    except AdapterContractError:
        raise
    except AmbiguousTableError:
        # Distinct, never wrapped: list exits usage on it, import
        # keeps it as a per-entry refusal line.
        raise
    except Exception as exc:  # noqa: BLE001 - the hook's own error refuses
        raise HoldKeyRefusedError(escape_comment_text(str(exc))) from exc


def _list_unpinned_table_refusal(typed: str, names: Sequence[str]) -> str:
    """Refusal for `hold list --table` with no adapter pinning the spelling.

    The spelling is a variant of stored tables, so the refusal names
    the spellings to list; --adapter resolves it through an adapter.
    """
    shown = escape_comment_text(typed)
    listed = ", ".join(f"'{escape_comment_text(name)}'" for name in names)
    if len(names) == 1:
        return (
            f"'{shown}' is not a stored table key: list it as {listed}, "
            "or pass --adapter to read the spelling through its adapter"
        )
    return (
        f"'{shown}' is not a stored table key: list it as one of {listed}, "
        "or pass --adapter to read the spelling through its adapter"
    )


def _list_table_refusal(adapter: str, typed: str, exc: HoldKeyRefusedError) -> str:
    """Refusal for `hold list --table`, worded for a listing.

    The helper's suggestions name the spellings to list; with no
    suggestion the helper's own message stands, since those never
    talk about recording.
    """
    if not exc.suggested:
        return exc.message
    names = ", ".join(f"'{escape_comment_text(name)}'" for name in exc.suggested)
    shown = escape_comment_text(typed)
    if len(exc.suggested) == 1:
        return f"'{shown}' is not the table key for adapter {adapter}: list it as {names}"
    return f"'{shown}' is not the table key for adapter {adapter}: list it as one of {names}"


class _DuplicateKeyError(ValueError):
    """A JSON object in the hold file repeats a key."""

    def __init__(self, key: str) -> None:
        super().__init__(key)
        self.key = key


def _object_without_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Build one JSON object, refusing a repeated key at any level."""
    obj = dict(pairs)
    if len(obj) != len(pairs):
        seen: set[str] = set()
        for key, _value in pairs:
            if key in seen:
                raise _DuplicateKeyError(key)
            seen.add(key)
    return obj


def _malformed_hold_file(shown_path: str, detail: str, *, hint: str = "") -> NoReturn:
    """Refuse a malformed hold file, naming the file and the detail."""
    exit_message(
        f"Hold file {shown_path} is malformed/corrupted — "
        f"{detail} Repair the file and re-run the import.{hint}",
        stderr=True,
    )


def _parse_hold_file(path: str) -> dict[str, tuple[Any, ...]]:
    """Raw entries per codec key from a holds JSON file.

    A pure, side-effect-free read: the file opens without locks
    and nothing is created or touched beside it.
    """
    try:
        file_stat = os.stat(path)
    except OSError as exc:
        exit_message(
            f"Hold file {escape_comment_text(path)} could not be read: "
            f"{escape_comment_text(str(exc))}.",
            stderr=True,
        )
    if not stat.S_ISREG(file_stat.st_mode):
        exit_message(
            f"Hold file {escape_comment_text(path)} is not a regular file: refusing to import it.",
            stderr=True,
        )
    try:
        with open(path, "rb") as handle:
            raw = handle.read()
    except OSError as exc:
        exit_message(
            f"Hold file {escape_comment_text(path)} could not be read: "
            f"{escape_comment_text(str(exc))}.",
            stderr=True,
        )
    shown_path = escape_comment_text(path)
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        _malformed_hold_file(shown_path, f"the file is not valid UTF-8 ({exc}).")
    try:
        data = json.loads(text, object_pairs_hook=_object_without_duplicates)
    except _DuplicateKeyError as exc:
        _malformed_hold_file(
            shown_path,
            f"key {json.dumps(exc.key, ensure_ascii=True)} appears more "
            "than once; duplicate keys are refused rather than keeping "
            "one entry and dropping the other.",
        )
    except Exception as exc:  # noqa: BLE001 - JSON decode error
        _malformed_hold_file(shown_path, f"it is not valid JSON. Error: {exc}")
    if not isinstance(data, dict):
        _malformed_hold_file(
            shown_path,
            f"expected a JSON object (dict) at top level, got {type(data).__name__}. "
            f"Contents: {str(data)[:200]!r}.",
        )
    if TAG_FORMAT_MARKER in data:
        marker = data[TAG_FORMAT_MARKER]
        if type(marker) is int and marker > TAG_FORMAT_V2:
            exit_message(
                f"Hold file {shown_path} was written by a newer DataPrune "
                f"(hold-file format {marker}; this DataPrune reads format "
                f"{TAG_FORMAT_V2}): upgrade DataPrune to import it; "
                "the file is not corrupt.",
                stderr=True,
            )
        if type(marker) is not int or marker != TAG_FORMAT_V2:
            _malformed_hold_file(
                shown_path,
                f"the format marker is {marker!r}, expected {TAG_FORMAT_V2}.",
                hint=" For a bad format marker, set it to the integer 2.",
            )
    elif data:
        _malformed_hold_file(shown_path, 'the "__format__": 2 marker is missing.')
    for key in data:
        if key == TAG_FORMAT_MARKER:
            continue
        if len(key) > MAX_TAG_KEY_LENGTH:
            _malformed_hold_file(
                shown_path,
                f"key of length {len(key)} (starts "
                f"{json.dumps(key[:60], ensure_ascii=True)}) exceeds the "
                f"maximum tag key length of {MAX_TAG_KEY_LENGTH}.",
            )
        if decode_tag_key(key) is None:
            _malformed_hold_file(
                shown_path,
                f"key {escape_comment_text(key)!r} does not strictly decode "
                f"as a codec key in a format {TAG_FORMAT_V2} file.",
            )
    tags: dict[str, tuple[Any, ...]] = {}
    for key, value in data.items():
        if key == TAG_FORMAT_MARKER:
            continue
        if isinstance(value, list):
            tags[key] = tuple(value)
        elif value is None:
            tags[key] = ()
        else:
            tags[key] = (value,)
    return tags


def _entry_label(adapter: str, table: str, column: str) -> str:
    """One entry as named in refusals: adapter.table.column, parts escaped.

    The table is the spelling as written; the adapter is normalized,
    or `unknown` when the entry names none.
    """
    return (
        f"{escape_comment_text(adapter)}.{escape_comment_text(table)}.{escape_comment_text(column)}"
    )


def _validate_owner(ctx: click.Context, param: click.Parameter, value: str | None) -> str | None:
    """Refuse a blank --owner, and a lone surrogate it cannot store."""
    if value is not None and not value.strip():
        raise click.UsageError("--owner must not be blank")
    if value is not None and has_lone_surrogate(value):
        raise click.UsageError(
            f"--owner must not contain a lone surrogate: {json.dumps(value, ensure_ascii=True)}"
        )
    return value


def _import_flag_options(pairs: tuple[str, ...], adapters: Sequence[str]) -> dict[str, str]:
    """--adapter-option pairs validated against every entry adapter's inputs.

    A flag is unknown only when no entry adapter declares it: each
    entry's canonicalization reads the flags for its own adapter.
    """
    parsed = parse_adapter_options(pairs)
    if not parsed:
        return {}
    allowed = {"database", "schema", "connection"}
    for name in adapters:
        for spec in adapter_option_specs(name):
            if spec.matcher_input:
                allowed.add(spec.key)
                if spec.offline_key is not None:
                    allowed.add(spec.offline_key)
    unknown = sorted(set(parsed) - allowed)
    if unknown:
        allowed_text = "database=, schema= and connection="
        if adapters:
            allowed_text += ", plus the entries' adapters' matcher inputs"
        raise click.UsageError(
            f"only {allowed_text} apply to hold import (got: "
            f"{', '.join(escape_comment_text(k) for k in unknown)})"
        )
    return parsed


@click.group(name="hold", context_settings=HELP_CONTEXT_SETTINGS)
def hold_group() -> None:
    """Manage holds: audited requests to keep columns whatever their usage.

    A hold protects a column from pruning until it lapses or is
    removed. Holds live in the store: `add` records one, `remove`
    ends one, `list` shows the live ones, `rekey` moves them after
    a rename, and `import` records each entry of a reviewed hold
    file in one transaction.
    """


@hold_group.command(name="add", context_settings=HELP_CONTEXT_SETTINGS)
@table_option
@column_option
@adapter_name_option
@adapter_option
@reason_option("Why this column must be kept (recorded in the audit log)")
@store_option
@config_option
@expires_at_option(
    "Expiry date YYYY-MM-DD or ISO datetime. A date-only expiry holds through the end of that day everywhere (AoE: expires the next day at 12:00 UTC). After expiry the column re-enters review."
)
@click.option(
    "--owner",
    "owner",
    default=None,
    callback=_validate_owner,
    help="Who the hold is held for (default: the actor)",
)
@actor_option
@pass_command_context
def hold_add(
    command_ctx: CommandContext,
    table: str,
    column: str,
    adapter: str | None,
    adapter_options: tuple[str, ...],
    reason: str,
    store_path: str | None,
    config_path: str | None,
    expires_at: str | None,
    owner: str | None,
    actor: str | None,
):
    """Record a hold so a column is protected from pruning.

    Records an audit event (actor, recorded_at, reason, optional
    expiry) moving it to REJECTED. The hold lives in the store:
    scans, approve, checklist and emit read it from there. --owner
    holds the column for someone else; the operator stays the
    audited actor.

    Example:
      dataprune hold add --table events --column old_col --reason "unused"
    """
    expiry = validated_expiry(expires_at)
    submit_decision(
        DecisionAction.KEEP_ALIVE,
        adapter,
        table,
        column,
        reason,
        store_path,
        expires_at=expiry,
        adapter_options=offline_adapter_options("hold add", adapter_options, adapter_name=adapter),
        config_path=config_path,
        actor=actor,
        owner=owner,
        open_services=command_ctx.open_services,
    )


@hold_group.command(name="remove", context_settings=HELP_CONTEXT_SETTINGS)
@table_option
@column_option
@adapter_name_option
@adapter_option
@reason_option("Why this hold is removed (recorded in the audit log)")
@store_option
@config_option
@actor_option
@pass_command_context
def hold_remove(
    command_ctx: CommandContext,
    table: str,
    column: str,
    adapter: str | None,
    adapter_options: tuple[str, ...],
    reason: str,
    store_path: str | None,
    config_path: str | None,
    actor: str | None,
):
    """End a live hold so a column returns to review.

    Records a LIFT event (actor, reason) ending the live hold in
    the store. With no live hold, refuses.

    Example:
      dataprune hold remove --table events --column old_col --reason "hold over"
    """
    cfg, config_source = load_config_auto(config_path)
    resolved_store, resolved_source = resolve_store(
        store_path, config=cfg, config_source=config_source, default=DEFAULT_STORE
    )
    options = offline_adapter_options("hold remove", adapter_options, adapter_name=adapter)
    hook_options = resolve_offline_hook_options(
        adapter,
        flags=options,
        cfg=cfg,
        config_label=config_path or config_source,
        explicit_adapter=True,
    )
    pinned = pinned_adapter_name(cfg, config_path or config_source)
    pinned_hook = (
        _store_adapter_hook_options(
            pinned, options, cfg=cfg, config_label=config_path or config_source
        )
        if pinned and not (adapter and adapter.strip())
        else None
    )
    lift_result = _lift_decision_hold(
        store_path,
        adapter,
        table,
        column,
        reason,
        config_path=config_path,
        open_services=command_ctx.open_services,
        actor=actor,
        busy_timeout_seconds=cfg.store.busy_timeout_seconds,
        adapter_options=options,
        pinned_adapter=pinned,
        hook_options=hook_options,
        pinned_hook_options=pinned_hook,
    )
    lifted, warn, hold, table, column = (
        lift_result.lifted,
        lift_result.forced_pending,
        lift_result.hold,
        lift_result.table,
        lift_result.column,
    )
    if not lifted:
        exit_message(
            _no_live_keep_refusal(
                table,
                column,
                resolved_store,
                resolved_source,
            ),
            stderr=True,
        )
    if lifted and hold is None:
        exit_message(
            "A hold was lifted but no live hold event was recorded.",
            stderr=True,
        )
    if warn:
        stderr_status(
            "Warning: this column has a forced approval and will be emitted on the next emit."
        )


def _no_live_keep_refusal(
    table: str,
    column: str,
    resolved_store: str,
    resolved_source: str,
) -> str:
    """The no-live-keep refusal."""
    return (
        f"No live keep decision for {escape_comment_text(table)}."
        f"{escape_comment_text(column)} in "
        f"{escape_comment_text(display_path(resolved_store))} "
        f"({escape_comment_text(resolved_source)}); nothing was lifted."
    )


@hold_group.command(name="rekey", context_settings=HELP_CONTEXT_SETTINGS)
@table_filter_option(help="Canonical table to rekey rows for (default: every table)")
@click.option(
    "--from",
    "from_table",
    default=None,
    callback=validate_identifier,
    help="Old spelling to move rows from (with --to)",
)
@click.option(
    "--to",
    "to_table",
    default=None,
    callback=validate_identifier,
    help="Canonical table to move rows to (with --from)",
)
@click.option(
    "--dry-run",
    "dry_run",
    is_flag=True,
    default=False,
    help="Print the plan without changing anything",
)
@store_option(help="SQLite store holding the decision rows")
@adapter_name_option
@adapter_option
@actor_option
@config_option
@pass_command_context
def hold_rekey(
    command_ctx: CommandContext,
    table: str | None,
    from_table: str | None,
    to_table: str | None,
    dry_run: bool,
    store_path: str | None,
    adapter: str | None,
    adapter_options: tuple[str, ...],
    actor: str | None,
    config_path: str | None,
):
    """Move store rows recorded under old spellings to their canonical keys.

    Store only: every planned move lands in one transaction, or
    none does. A plan holding a move that cannot complete refuses
    before any write, and a group that changed since planning
    rolls the whole apply back. --dry-run prints the plan without
    changing anything.

    Example:
      dataprune hold rekey --adapter dbt --table model.test.orders --dry-run
    """
    cfg, config_source = load_config_auto(config_path)
    return rekey_hold(
        table=table,
        from_table=from_table,
        to_table=to_table,
        dry_run=dry_run,
        store_path=store_path,
        adapter=adapter,
        adapter_options=adapter_options,
        actor=actor,
        resolved_config=config_path,
        cfg=cfg,
        config_source=config_source,
        open_services=command_ctx.open_services,
    )


def _hold_seq(hold: Hold) -> int:
    """Seq of a decision hold's event, or -1 without one."""
    event = hold.event
    return event.seq if event is not None and event.seq is not None else -1


def _live_store_holds(
    recs: Sequence[Recommendation],
) -> list[tuple[Recommendation, Hold]]:
    """Live holds on the latest generation of each column, governing first.

    Columns sort by (adapter, table, column); each column's
    governing hold comes first, then its other live holds oldest
    first.
    """
    latest: dict[tuple[str, str, str], Recommendation] = {}
    for rec in recs:
        key = (rec.adapter, rec.table, rec.column)
        if key not in latest or rec.generation > latest[key].generation:
            latest[key] = rec
    holds: list[tuple[Recommendation, Hold]] = []
    for rec in sorted(latest.values(), key=lambda r: (r.adapter, r.table, r.column)):
        rec_holds = decision_holds(rec)
        if not rec_holds:
            continue
        governing = rec_holds[0]
        rest = sorted(rec_holds[1:], key=_hold_seq)
        holds.extend((rec, hold) for hold in (governing, *rest))
    return holds


def _print_hold_text(holds: Sequence[tuple[Recommendation, Hold]]) -> None:
    """Print one line per hold: identity, owner, expiry, reason, time, adapter."""
    if not holds:
        console.print(Text("No live holds.", style="dim"))
        return
    for rec, hold in holds:
        event = hold.event
        assert event is not None  # decision holds always carry their event
        expiry = f"expires {event.expires_at}" if event.expires_at else "no expiry"
        console.print(
            Text.assemble(
                literal_text(f"{rec.table}.{rec.column}: "),
                Text(
                    f"owner {escape_comment_text(owner_of(event))} | {expiry} | "
                    f"reason {escape_comment_text(hold.reason or '')} | "
                    f"recorded {event.recorded_at} | "
                    f"adapter {escape_comment_text(rec.adapter)}"
                ),
            )
        )


def _print_hold_json(holds: Sequence[tuple[Recommendation, Hold]]) -> None:
    """Print the live holds as holds JSON (format 2), deterministic.

    Keys sort, so the marker comes last. Each entry carries the
    tag, reason, expiry (omitted without one), owner and adapter;
    created_at is omitted, so a list-import-list round trip is
    byte-identical.
    """
    grouped: dict[str, list[dict[str, Any]]] = {}
    for rec, hold in holds:
        event = hold.event
        assert event is not None  # decision holds always carry their event
        entry: dict[str, Any] = {
            "tag": "keep",
            "reason": hold.reason or "",
        }
        if event.expires_at is not None:
            entry["expires_at"] = event.expires_at
        entry["actor"] = owner_of(event)
        entry["adapter"] = rec.adapter
        grouped.setdefault(encode_tag_key(rec.table, rec.column), []).append(entry)
    payload: dict[str, Any] = {TAG_FORMAT_MARKER: TAG_FORMAT_V2}
    payload.update(grouped)
    # Sorted keys, no trailing newline.
    click.echo(json.dumps(payload, indent=2, sort_keys=True), nl=False)


@hold_group.command(name="list", context_settings=HELP_CONTEXT_SETTINGS)
@table_filter_option(help="Only holds for this table (a non-canonical spelling refuses)")
@adapter_name_option(help="Only holds for this adapter")
@adapter_option
@click.option(
    "--format",
    "output_format",
    type=click.Choice(["text", "json"]),
    default="text",
    show_default=True,
    help="Output format: one line per hold, or the holds JSON",
)
@store_option
@config_option
@pass_command_context
def hold_list(
    command_ctx: CommandContext,
    table: str | None,
    adapter: str | None,
    adapter_options: tuple[str, ...],
    output_format: str,
    store_path: str | None,
    config_path: str | None,
):
    """List the live holds in the store (read-only).

    Prints every standing live hold on each column's latest
    generation: the governing hold first, then the others oldest
    first. --format json writes the holds JSON, so the
    listing doubles as the export `hold import` reads.

    Example:
      dataprune hold list --format json
    """
    cfg, config_source = load_config_auto(config_path)
    config_label = config_path or config_source
    explicit = normalize_adapter_name(adapter) if adapter and adapter.strip() else None
    path, source = resolve_store(store_path, config_path=config_path, default=DEFAULT_STORE)
    if output_format == "json":
        # stdout carries only the JSON document.
        stderr_status(f"Store: {display_path(path)} ({source})")
    else:
        announce_store(path, source)
    require_store_present(path)
    services_cm = open_services_or_exit(
        path,
        read_only=True,
        open_services=command_ctx.open_services,
        busy_timeout_seconds=busy_timeout_for_resolved_store(
            source=source, config_path=config_path
        ),
    )
    try:
        with services_cm as services:
            recs = list(services.recommendations.list())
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
    if table is not None:
        pinned = pinned_adapter_name(cfg, config_label) or None
        adapter_ctx = explicit or pinned
        if adapter_ctx is None:
            # No adapter pins the spelling: refuse a case or qualified
            # variant of a stored table, else filter on the exact table.
            recorded = sorted({rec.table for rec in recs if not retired_by_rekey(rec)})
            if table not in recorded:
                variants = sorted(
                    name
                    for name in recorded
                    if name_part_relation(table, name) in ("variant", "suffix")
                )
                if variants:
                    exit_message(_list_unpinned_table_refusal(table, variants), stderr=True)
            recs = [rec for rec in recs if rec.table == table]
        else:
            try:
                hook_options = resolve_offline_hook_options(
                    adapter_ctx,
                    flags=offline_adapter_options(
                        "hold list", adapter_options, adapter_name=adapter
                    ),
                    cfg=cfg,
                    config_label=config_label,
                    explicit_adapter=True,
                )
                recorded = sorted(
                    {
                        rec.table
                        for rec in recs
                        if rec.adapter == adapter_ctx and not retired_by_rekey(rec)
                    }
                )
                canonical = _canonical_hold_table(adapter_ctx, table, hook_options, recorded)
            except AdapterContractError as exc:
                exit_contract_error(exc)
            except AmbiguousTableError as exc:
                exit_usage(escape_comment_text(str(exc)))
            except HoldKeyRefusedError as exc:
                exit_message(_list_table_refusal(adapter_ctx, table, exc), stderr=True)
            recs = [rec for rec in recs if rec.table == canonical]
    if explicit is not None:
        recs = [rec for rec in recs if rec.adapter == explicit]
    holds = _live_store_holds(recs)
    if output_format == "json":
        _print_hold_json(holds)
    else:
        _print_hold_text(holds)


def _refuse_import_entries(refusals: Sequence[str], total: int) -> NoReturn:
    """Refuse a hold import, printing every refused entry."""
    noun = "entry" if total == 1 else "entries"
    message = (
        f"Refusing the hold import: {len(refusals)} of {total} {noun} refused, "
        "nothing was recorded.\n" + "\n".join(f"  {line}" for line in refusals)
    )
    exit_refusal(message)


@hold_group.command(name="import", context_settings=HELP_CONTEXT_SETTINGS)
@click.argument("file_path", metavar="FILE", type=click.Path(exists=True, dir_okay=False))
@adapter_name_option
@adapter_option
@click.option(
    "--dry-run",
    "dry_run",
    is_flag=True,
    default=False,
    help="Run every check and report what would record, without writing anything",
)
@store_option
@config_option
@actor_option
@pass_command_context
def hold_import(
    command_ctx: CommandContext,
    file_path: str,
    adapter: str | None,
    adapter_options: tuple[str, ...],
    dry_run: bool,
    store_path: str | None,
    config_path: str | None,
    actor: str | None,
):
    """Record each entry of a holds JSON file as an audited hold.

    The file is what `dataprune hold list --format json` writes:
    `"__format__": 2` plus codec keys. Every entry is checked
    before anything records: each entry needs a reason, a parsable
    expiry and a canonical key, and the column must already have
    a recommendation. An identical standing live hold replays, so
    re-importing records nothing; an expired entry is skipped.
    Everything records in one store transaction.

    Example:
      dataprune hold import holds.json --adapter duckdb
    """
    cfg, config_source = load_config_auto(config_path)
    config_label = config_path or config_source
    explicit = normalize_adapter_name(adapter) if adapter and adapter.strip() else None
    pinned = pinned_adapter_name(cfg, config_label) or None
    raw_by_key = _parse_hold_file(file_path)
    items: list[tuple[str, str, Any, int, int]] = []
    for key, raws in raw_by_key.items():
        decoded = decode_tag_key(key)
        assert decoded is not None
        for index, raw in enumerate(raws):
            items.append((decoded[0], decoded[1], raw, index, len(raws)))
    if not items:
        console.print(Text("Nothing to import.", style="dim"))
        return
    parsed_pairs = parse_adapter_options(adapter_options)
    if "connection" in parsed_pairs and explicit is None:
        raise click.UsageError("--adapter-option connection= needs --adapter")
    # The entry adapters first: a stamp wins, then --adapter, then the
    # config's pinned adapter. Unknown stamps and conflicts refuse.
    targets: list[tuple[str, str, str, Any, int, int] | None] = []
    refusals: list[str] = []
    for typed_table, column, raw, index, total in items:
        stamp = raw.get("adapter") if isinstance(raw, dict) else None
        stamp = stamp.strip() if isinstance(stamp, str) and stamp.strip() else None
        if stamp is not None:
            name = normalize_adapter_name(stamp)
            label = _entry_label(name, typed_table, column)
            if lookup_adapter_class(name) is None:
                refusals.append(
                    f"{label}: stamped for unknown adapter '{escape_comment_text(stamp)}'"
                )
                targets.append(None)
                continue
            if explicit is not None and name != explicit:
                refusals.append(
                    f"{label}: stamped for adapter '{escape_comment_text(name)}' but "
                    f"--adapter names '{escape_comment_text(explicit)}'"
                )
                targets.append(None)
                continue
            targets.append((name, typed_table, column, raw, index, total))
        elif explicit is not None:
            targets.append((explicit, typed_table, column, raw, index, total))
        elif pinned is not None:
            targets.append((pinned, typed_table, column, raw, index, total))
        else:
            label = _entry_label("unknown", typed_table, column)
            refusals.append(f"{label}: no adapter recorded and no --adapter given — pass --adapter")
            targets.append(None)
    used_adapters = sorted({target[0] for target in targets if target is not None})
    if explicit is not None and explicit not in used_adapters:
        used_adapters.append(explicit)
    flags = _import_flag_options(adapter_options, used_adapters)
    hook_options_by_adapter: dict[str, dict[str, str | None]] = {}

    def _hook_options(name: str) -> dict[str, str | None]:
        if name not in hook_options_by_adapter:
            hook_options_by_adapter[name] = resolve_offline_hook_options(
                name,
                flags=flags,
                cfg=cfg,
                config_label=config_label,
                explicit_adapter=name == explicit or (pinned is not None and name == pinned),
            )
        return hook_options_by_adapter[name]

    # Canonicalization compares the store's recorded spellings, so the
    # store opens before the entry checks read them.
    resolved_store, store_source = resolve_store(
        store_path, config=cfg, config_source=config_source, default=DEFAULT_STORE
    )
    announce_store(resolved_store, store_source)
    require_store_present(resolved_store)
    try:
        with open_services_or_exit(
            resolved_store,
            read_only=True,
            open_services=command_ctx.open_services,
            busy_timeout_seconds=cfg.store.busy_timeout_seconds,
        ) as services:
            recorded_by_adapter = {
                name: sorted(
                    {
                        rec.table
                        for rec in services.recommendations.list(adapter=name)
                        if not retired_by_rekey(rec)
                    }
                )
                for name in sorted({target[0] for target in targets if target is not None})
            }
    except StoreBusyError:
        exit_store_busy()
    except StoreReadOnlyError:
        exit_store_read_only(resolved_store)
    except (
        StoreUnreadableError,
        StoreTooNewError,
        StoredRunError,
    ) as exc:
        exit_store_read_error(resolved_store, exc)
    except StoreUnavailableError as exc:
        exit_store_read_failed(resolved_store, exc)
    except AdapterContractError as exc:
        exit_contract_error(exc)

    entries: list[HoldImportEntry] = []
    skipped: list[str] = []
    for target in targets:
        if target is None:
            continue
        name, typed_table, column, raw, index, total = target
        label = _entry_label(name, typed_table, column)
        if not isinstance(raw, dict):
            refusals.append(f"{label}: not a tag object — each entry needs a reason")
            continue
        tag = KeepAliveTag.from_raw(raw)
        reason = tag.reason
        if reason is None or not reason.strip():
            refusals.append(f"{label}: has no reason — a hold without a reason is not auditable")
            continue
        if has_lone_surrogate(reason):
            refusals.append(f"{label}: reason holds a lone surrogate and cannot be recorded")
            continue
        try:
            canonical = _canonical_hold_table(
                name, typed_table, _hook_options(name), recorded_by_adapter[name]
            )
        except AdapterContractError as exc:
            exit_contract_error(exc)
        except AmbiguousTableError as exc:
            refusals.append(f"{label}: {escape_comment_text(str(exc))}")
            continue
        except HoldKeyRefusedError as exc:
            refusals.append(f"{label}: {exc.message}")
            continue
        raw_expiry = raw.get("expires_at")
        if raw_expiry is None or (isinstance(raw_expiry, str) and not raw_expiry.strip()):
            expiry = None
        else:
            parsed_expiry = parse_expiry_value(raw_expiry)
            if parsed_expiry is None:
                refusals.append(
                    f"{label}: unparsable expiry {str(raw_expiry)[:200]!r} — "
                    "use YYYY-MM-DD or RFC 3339 with an explicit offset"
                )
                continue
            expiry = parsed_expiry.isoformat()
            if decision_expired(expiry):
                skipped.append(f"{name}.{canonical}.{column}: skipped (expired {raw_expiry})")
                continue
        owner = tag.actor
        owner = owner.strip() if isinstance(owner, str) and owner.strip() else None
        if owner is not None and has_lone_surrogate(owner):
            refusals.append(f"{label}: owner holds a lone surrogate and cannot be recorded")
            continue
        entries.append(
            HoldImportEntry(
                adapter=name,
                table=canonical,
                column=column,
                reason=reason.strip(),
                expires_at=expiry,
                owner=owner,
            )
        )
    if entries:
        # Targets join the same refusal: one listing names every
        # refused entry, static and missing alike. The service
        # re-checks under the write lock.
        try:
            with open_services_or_exit(
                resolved_store,
                read_only=True,
                open_services=command_ctx.open_services,
                busy_timeout_seconds=cfg.store.busy_timeout_seconds,
            ) as services:
                refusals.extend(services.recommendations.check_import_targets(entries))
        except StoreBusyError:
            exit_store_busy()
        except StoreReadOnlyError:
            exit_store_read_only(resolved_store)
        except (
            StoreUnreadableError,
            StoreTooNewError,
            StoredRunError,
        ) as exc:
            exit_store_read_error(resolved_store, exc)
        except StoreUnavailableError as exc:
            exit_store_read_failed(resolved_store, exc)
        except AdapterContractError as exc:
            exit_contract_error(exc)
    if refusals:
        _refuse_import_entries(refusals, len(items))
    operator = resolve_actor(actor).strip()
    try:
        with open_services_or_exit(
            resolved_store,
            read_only=dry_run,
            open_services=command_ctx.open_services,
            busy_timeout_seconds=cfg.store.busy_timeout_seconds,
        ) as services:
            results = services.recommendations.import_keep_alives(
                entries, actor=operator, dry_run=dry_run
            )
    except HoldImportRefusedError as exc:
        lines = str(exc).split("\n")
        exit_refusal("\n".join(escape_comment_text(line) for line in lines))
    except DecisionInputError as exc:
        if exc.usage:
            raise click.UsageError(escape_comment_text(str(exc)))
        exit_message(escape_comment_text(str(exc)))
    except IllegalTransitionError as exc:
        exit_message(escape_comment_text(str(exc)))
    except StoreBusyError:
        exit_store_busy()
    except StoreReadOnlyError:
        exit_store_read_only(resolved_store)
    except (
        StoreUnreadableError,
        StoreTooNewError,
        StoredRunError,
    ) as exc:
        exit_store_read_error(resolved_store, exc)
    except StoreUnavailableError as exc:
        exit_store_read_failed(resolved_store, exc)
    except AdapterContractError as exc:
        exit_contract_error(exc)
    _print_import_summary(results, skipped, dry_run=dry_run)


def _print_import_summary(
    results: Sequence[HoldImportResult], skipped: Sequence[str], *, dry_run: bool
) -> None:
    """Per-entry import summary with totals."""
    recorded = 0
    replayed = 0
    for result in results:
        identity = (
            f"{escape_comment_text(result.entry.adapter)}."
            f"{escape_comment_text(result.entry.table)}."
            f"{escape_comment_text(result.entry.column)}"
        )
        if result.replayed:
            replayed += 1
            print_console_line(Text(f"{identity}: replayed (identical live hold stands)"))
        elif dry_run:
            recorded += 1
            print_console_line(Text(f"{identity}: would record"))
        else:
            recorded += 1
            print_console_line(Text(f"{identity}: recorded"))
    for line in skipped:
        print_console_line(Text(escape_comment_text(line)))
    if dry_run:
        print_console_line(
            Text(
                f"Would record {recorded}, {replayed} replayed, "
                f"{len(skipped)} skipped; nothing was written."
            )
        )
    else:
        print_console_line(
            Text(f"Recorded {recorded}, {replayed} replayed, {len(skipped)} skipped.")
        )
