# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Old-spelling refusal for CLI hold readers.

Each hold reader checks the store's decision rows for
spellings of the table other than the canonical key. Any old
spelling refuses: no reader ever treats one as a hold.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from typing import Any, NoReturn

import click

from dataprune.adapters._accessors import adapter_offline_source_note
from dataprune.adapters._contract import AdapterContractError
from dataprune.adapters.protocols import AdapterError, AmbiguousTableError, ManifestRequiredError
from dataprune.cli.config import resolve_offline_hook_options
from dataprune.cli.output import (
    exit_decision_read_error,
    exit_message,
    exit_refusal,
    exit_usage,
)
from dataprune.core.keep_alive.holds import (
    RecordedRelations,
    SpellingSet,
    build_recorded_relations,
    canonical_table_for_adapter,
    cli_command,
    decision_row_kind,
    find_old_decision_rows,
    find_stale_decision_rows,
    is_old_spelling,
    old_spelling_refusal_message,
    source_time_for_adapter,
    stale_match_name_for,
    stale_table_for_adapter,
    unquoted_spelling,
)
from dataprune.core.text import (
    escape_comment_text,
    needs_reveal,
    placeholder_exact_note,
    shell_command,
    substitute_placeholders,
)
from dataprune.services.errors import DecisionTargetReadError
from dataprune.storage.contracts import StorageError


def canonical_failure_message(adapter_name: str, table: str | None, exc: BaseException) -> str:
    """Refusal naming the adapter and the escaped canonical-hook failure."""
    if table is None:
        return (
            "could not canonicalize a table spelling "
            f"for adapter {escape_comment_text(adapter_name)}: "
            f"{escape_comment_text(str(exc))}"
        )
    return (
        f"could not canonicalize table {escape_comment_text(table)} "
        f"for adapter {escape_comment_text(adapter_name)}: "
        f"{escape_comment_text(str(exc))}"
    )


def refuse_old_spelling_run(
    rec: Any,
    *,
    cfg: Any | None,
    config_label: str | None,
    store_path: str | None = None,
    read_profiles: bool = True,
) -> str:
    """Refuse an old-spelling run record: exit 1, or 2 if ambiguous.

    Canonicalizes the run's table offline from the config. A run
    under an old spelling refuses with a re-scan under the
    canonical key; the run itself is never removed. Returns the
    canonical table, so callers read holds against the
    canonical key (a case-variant run must never make the
    canonical tag read as an old spelling). A manifest-needing
    canonicalization without a manifest refuses: the canonical
    form cannot be established.

    Args:
        rec: Run record with adapter, table, run_id.
        cfg: Loaded config, or None.
        config_label: Config file label, or None.
        store_path: Store for the re-scan command, or None.
        read_profiles: False to resolve without reading profiles,
            for commands that must never touch them.

    Returns:
        The canonical table.
    """
    options: Mapping[str, str | None] = (
        resolve_offline_hook_options(
            rec.adapter,
            flags={},
            cfg=cfg,
            config_label=config_label,
            explicit_adapter=True,
            read_profiles=read_profiles,
        )
        if cfg is not None
        else {}
    )
    store_args: list[str] = ["--store", store_path] if store_path else []
    try:
        is_stale, replacement, _candidates = stale_table_for_adapter(
            rec.adapter, rec.table, options
        )
    except AdapterContractError as exc:
        # An unreadable manifest is not a corrupt stored record:
        # refuse with the adapter's own words, for every reader.
        exit_message(f"Refusing: {escape_comment_text(str(exc))}", stderr=True)
    if is_stale:
        # A stale node ID passes canonicalization unchanged
        # (it is shaped canonical), so only this check
        # catches a run recorded under a renamed or deleted
        # model. With a replacement, re-scan under it; without
        # one, the model is gone and the run cannot be used.
        if replacement is None:
            try:
                note = adapter_offline_source_note(rec.adapter, options)
            except AdapterContractError as exc:
                exit_message(f"Refusing: {escape_comment_text(str(exc))}", stderr=True)
            if note:
                exit_message(
                    f"Refusing: run {escape_comment_text(rec.run_id)} is recorded under stale "
                    f"table {escape_comment_text(rec.table)}, which the manifest no longer "
                    f"contains. {escape_comment_text(note)} Otherwise the model no longer "
                    "exists and this run cannot be used.",
                    stderr=True,
                )
            exit_message(
                f"Refusing: run {escape_comment_text(rec.run_id)} is recorded under stale "
                f"table {escape_comment_text(rec.table)}, which the manifest no longer "
                "contains. The model no longer exists; this run cannot be used.",
                stderr=True,
            )
        rescan = cli_command(
            "scan",
            "--adapter",
            rec.adapter,
            "--table",
            replacement,
            *store_args,
            config=config_label,
        )
        note = (
            f" {placeholder_exact_note('Table', replacement)}" if needs_reveal(replacement) else ""
        )
        rerun = shell_command(substitute_placeholders(["--table", replacement]))
        exit_message(
            f"Refusing: run {escape_comment_text(rec.run_id)} is recorded under stale "
            f"table {escape_comment_text(rec.table)}, which the manifest no longer "
            "contains. The table was renamed; re-scan under the current key: "
            f"`{rescan}`. Then re-run with `{rerun}`{note}. "
            "The run itself is not removed.",
            stderr=True,
        )
    try:
        canonical = canonical_table_for_adapter(rec.adapter, rec.table, options)
    except ManifestRequiredError:
        exit_message(
            "Refusing: "
            f"run {escape_comment_text(rec.run_id)} is recorded under table "
            f"{escape_comment_text(rec.table)}, which needs a manifest to "
            "canonicalize. Pass --config with adapter.manifest set, or "
            "re-scan under the canonical key.",
            stderr=True,
        )
    except AmbiguousTableError as exc:
        exit_usage(
            f"Refusing: run {escape_comment_text(rec.run_id)} is recorded under table "
            f"{escape_comment_text(rec.table)}, which is ambiguous: "
            f"{escape_comment_text(str(exc))}"
        )
    except AdapterError as exc:
        # A spelling the adapter cannot resolve (not in the
        # manifest, hostile, or malformed) is not a key any
        # reader can trust: refuse, never emit from it.
        exit_message(
            f"Refusing: run {escape_comment_text(rec.run_id)} is recorded under table "
            f"{escape_comment_text(rec.table)}, which cannot be canonicalized: "
            f"{escape_comment_text(str(exc))}",
            stderr=True,
        )
    if canonical != rec.table:
        rescan = cli_command(
            "scan",
            "--adapter",
            rec.adapter,
            "--table",
            canonical,
            *store_args,
            config=config_label,
        )
        note = f" {placeholder_exact_note('Table', canonical)}" if needs_reveal(canonical) else ""
        rerun = shell_command(substitute_placeholders(["--table", canonical]))
        exit_message(
            f"Refusing: run {escape_comment_text(rec.run_id)} is recorded under "
            f"old spelling {escape_comment_text(rec.table)} of table "
            f"{escape_comment_text(canonical)} — each table has exactly one key. "
            f"Re-scan under the canonical key: `{rescan}`. "
            f"Then re-run with `{rerun}`{note}. "
            "The run itself is not removed.",
            stderr=True,
        )
    return canonical


def _spelling_set_unclassifiable(spelling_set: set[str] | None) -> bool:
    """True when classification needs information the set does not carry."""
    return spelling_set is None or (
        isinstance(spelling_set, SpellingSet) and spelling_set.unclassifiable_reason is not None
    )


def recorded_adapter_notes() -> list[str]:
    """Recorded-adapter skip notes printed in this CLI invocation, in order."""
    ctx = click.get_current_context(silent=True)
    if ctx is None:
        return []
    return list(ctx.meta.get("dataprune.recorded_adapter_note_texts", []))


def undeclared_spelling_notes() -> list[str]:
    """Undeclared-spelling notes printed in this CLI invocation."""
    ctx = click.get_current_context(silent=True)
    return list(ctx.meta.get("dataprune.undeclared_note_texts", [])) if ctx else []


def refuse_ambiguous_table(
    adapter_name: str | None,
    table: str,
    *,
    options: Mapping[str, str | None] | None = None,
) -> None:
    """Refuse (exit 2) when a typed table name matches more than one table.

    Canonicalizes only to detect ambiguity; the caller keeps its
    own spelling. Repair commands (reopen, remove) use this: they
    must reach the stored spelling, but never guess which table
    an ambiguous name means. An expected canonicalization failure
    means "not ambiguous": the caller's own lookup reports it.
    A malformed answer or a raising hook refuses here, naming
    the adapter and the cause: it is a hook failure, never
    "not ambiguous".

    Args:
        adapter_name: Adapter name, or None to skip the check.
        table: Typed table name.
        options: Adapter options for canonicalization, or None.
    """
    if adapter_name is None:
        return
    # Only ambiguity refuses here, and a malformed answer or a
    # raising hook refuses with the canonical message: neither
    # is "not ambiguous". An expected failure means "not
    # ambiguous", and the caller's own lookup reports it. The
    # exit inside still propagates: SystemExit is not an
    # Exception, so the handler never swallows the refusal.
    try:
        canonical_table_for_adapter(adapter_name, table, options)
    except AmbiguousTableError as exc:
        exit_usage(escape_comment_text(str(exc)))
    except AdapterContractError as exc:
        exit_message(canonical_failure_message(adapter_name, table, exc))
    except (AdapterError, ValueError):
        return
    except Exception as exc:  # noqa: BLE001 - a raising canonical hook refuses, never a traceback
        exit_message(canonical_failure_message(adapter_name, table, exc))


def _exit_store_read_error(store_path: str | None, exc: BaseException) -> NoReturn:
    """Clean exit for a store read failure: maps the error, never a traceback.

    Deferred import: this module is imported by ``cli.config``,
    which ``cli.store`` imports, so a top-level import would cycle.
    """
    from dataprune.cli.store import exit_store_read_error, exit_store_read_failed

    try:
        exit_store_read_error(store_path or "", exc)
    except StorageError:
        exit_store_read_failed(store_path or "", exc)


def read_recorded_relations(
    recommendations: Any,
    adapter_name: str | None,
    table: str,
    extra_relations: Collection[str | None] = (),
    options: Mapping[str, str | None] | None = None,
) -> RecordedRelations | None:
    """Recorded relations for a table read, or None without a recommendation service.

    Reads like :func:`check_old_decision_rows`: every stored
    table's rows plus the table's own rows. A storage failure
    propagates for the caller's store-error mapping; any other
    listing failure raises ``DecisionTargetReadError`` naming
    the table.

    Args:
        recommendations: Recommendation service with
            recommendation_tables/list, or None.
        adapter_name: Adapter name, or None.
        table: Table being read.
        extra_relations: Extra relations of the table read.
        options: Adapter options naming the source in use, or None.

    Returns:
        Recorded relations, or None without a service to read.

    Raises:
        DecisionTargetReadError: A non-storage listing failure.
        StorageError: A storage failure while listing.
    """
    if recommendations is None:
        return None
    tables = getattr(recommendations, "recommendation_tables", None)
    listing = getattr(recommendations, "list", None)
    if not callable(tables) or not callable(listing):
        return None
    try:
        stored_tables = tables(adapter=adapter_name)
    except StorageError:
        raise
    except Exception as exc:
        raise DecisionTargetReadError(table, exc) from exc
    rows_by_table: dict[str, Any] = {}
    for stored in stored_tables:
        try:
            rows_by_table[stored] = listing(adapter=adapter_name, table=stored)
        except StorageError:
            raise
        except Exception as exc:
            raise DecisionTargetReadError(table, exc) from exc
    if table not in rows_by_table:
        try:
            rows_by_table[table] = listing(adapter=adapter_name, table=table)
        except StorageError:
            raise
        except Exception as exc:
            raise DecisionTargetReadError(table, exc) from exc
    return build_recorded_relations(
        rows_by_table,
        table,
        extra_relations=extra_relations,
        source_time=source_time_for_adapter(adapter_name, options),
    )


def check_old_decision_rows(
    adapter_name: str | None,
    canonical_table: str,
    *,
    spelling_set: set[str] | None,
    recommendations: Any,
    store_path: str | None = None,
    config: str | None = None,
    require_manifest: bool = False,
    options: Mapping[str, str | None] | None = None,
    adapter_options: tuple[str, ...] = (),
) -> str | None:
    """Refusal message when the store holds decisions under an old spelling.

    Returns None when the listing is clean, or when there is no
    recommendation service to read. A storage failure propagates
    for the caller's store-error mapping; any other listing
    failure raises ``DecisionTargetReadError`` naming the table.

    Args:
        adapter_name: Adapter name, or None.
        canonical_table: Canonical table.
        spelling_set: Lowercased spellings of the canonical table.
        recommendations: Recommendation service with
            recommendation_tables/list, or None.
        store_path: Store for the commands, or None.
        config: Config file for the commands, or None.
        require_manifest: When True, an unclassifiable spelling
            set with a hold or rejection under a spelling that
            could be this table's refuses instead of falling
            back to the last-part rule: without the manifest, a
            stale spelling cannot be told from another table's
            key. A spelling refuses only when its match name is
            the canonical table's, or the last part of a
            canonical row's relation (a renamed model's
            relation keeps the old name). When the canonical
            table has no rows, or a row carries no relation,
            nothing distinguishes an unrelated key from a
            renamed model's, so any other spelling's hold or
            rejection refuses. Approvals protect nothing, so
            they never trigger it.
        options: Adapter options for the stale check, or None.
        adapter_options: Flag/env offline options.

    Returns:
        The refusal message, or None.

    Raises:
        DecisionTargetReadError: A non-storage listing failure.
        StorageError: A storage failure while listing.
    """
    if recommendations is None:
        return None
    tables = getattr(recommendations, "recommendation_tables", None)
    listing = getattr(recommendations, "list", None)
    if not callable(tables) or not callable(listing):
        return None
    stale = []
    old = []
    try:
        stored_tables = tables(adapter=adapter_name)
    except StorageError:
        raise
    except Exception as exc:
        raise DecisionTargetReadError(canonical_table, exc) from exc
    rows_by_table: dict[str, Any] = {}
    for stored in stored_tables:
        try:
            rows_by_table[stored] = listing(adapter=adapter_name, table=stored)
        except StorageError:
            raise
        except Exception as exc:
            raise DecisionTargetReadError(canonical_table, exc) from exc
    canonical_rows = rows_by_table.get(canonical_table)
    if canonical_rows is None:
        try:
            canonical_rows = listing(adapter=adapter_name, table=canonical_table)
        except StorageError:
            raise
        except Exception as exc:
            raise DecisionTargetReadError(canonical_table, exc) from exc
    relation_rows = dict(rows_by_table)
    relation_rows[canonical_table] = canonical_rows
    recorded = build_recorded_relations(
        relation_rows,
        canonical_table,
        source_time=source_time_for_adapter(adapter_name, options),
    )
    relations = [getattr(row, "relation_name", None) for row in canonical_rows]
    broad = not canonical_rows or any(relation is None for relation in relations)
    match_names = {stale_match_name_for(adapter_name, canonical_table)} | {
        unquoted_spelling(relation).rsplit(".", 1)[-1]
        for relation in relations
        if relation is not None
    }
    for stored, rows in rows_by_table.items():
        if (
            require_manifest
            and _spelling_set_unclassifiable(spelling_set)
            and stored != canonical_table
            and any(decision_row_kind(row) in ("hold", "rejected") for row in rows)
            and (broad or stale_match_name_for(adapter_name, stored) in match_names)
        ):
            return (
                "Refusing: cannot classify decision spellings for adapter "
                f"{escape_comment_text(adapter_name or '')} without a manifest. "
                "Pass --config with adapter.manifest set."
            )
        stale.extend(
            find_stale_decision_rows(
                rows,
                adapter=adapter_name,
                options=options,
                table=canonical_table,
                relations=recorded,
            )
        )
        if not is_old_spelling(stored, canonical_table, spelling_set):
            continue
        old.extend(
            find_old_decision_rows(
                canonical_table,
                rows,
                spelling_set=spelling_set,
            )
        )
    items = stale + old
    if not items:
        return None
    try:
        return old_spelling_refusal_message(
            adapter_name,
            canonical_table,
            items,
            store_path=store_path,
            config=config,
            options=options,
            relations=recorded,
            adapter_options=adapter_options,
        )
    except AdapterContractError as exc:
        return f"Refusing: {escape_comment_text(str(exc))}"


def refuse_old_decision_rows(
    adapter_name: str | None,
    canonical_table: str,
    *,
    spelling_set: set[str] | None,
    recommendations: Any,
    store_path: str | None = None,
    config: str | None = None,
    options: Mapping[str, str | None] | None = None,
    adapter_options: tuple[str, ...] = (),
) -> None:
    """Refuse (exit 1) when the store holds decisions under an old spelling.

    Args:
        adapter_name: Adapter name, or None.
        canonical_table: Canonical table.
        spelling_set: Lowercased spellings of the canonical table.
        recommendations: Recommendation service with
            recommendation_tables/list, or None.
        store_path: Store for the commands, or None.
        config: Config file for the commands, or None.
        options: Adapter options for the stale check, or None.
        adapter_options: Flag/env offline options.
    """
    try:
        message = check_old_decision_rows(
            adapter_name,
            canonical_table,
            spelling_set=spelling_set,
            recommendations=recommendations,
            store_path=store_path,
            config=config,
            options=options,
            adapter_options=adapter_options,
        )
    except StorageError as exc:
        _exit_store_read_error(store_path, exc)
    except DecisionTargetReadError as exc:
        exit_decision_read_error(exc)
    if message is not None:
        exit_refusal(message)
