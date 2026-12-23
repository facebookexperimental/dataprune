# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Store-only rekey planning: which decision rows move to which canonical key.

The row-group planner moved here from ``core/keep_alive/holds.py``.
``hold rekey`` plans through ``plan_store_rekey``: hooked adapters
(they place spellings) plan exactly as today's row planner, while
unhooked adapters plan by
name-part relation — a variant of ``--table`` moves, a qualified
or partial spelling lists as unowned, anything else is skipped —
and an explicit mapping moves its recorded source's groups.
"""

from __future__ import annotations

import difflib
from collections.abc import Collection, Mapping
from typing import Any

from dataprune.core.decision_policy import (
    project_rekey_step,
    rekey_row_kind,
    rekey_transition,
)
from dataprune.core.keep_alive.holds import (
    RekeyItem,
    _rekey_classify,
    _rekey_in_scope,
    _rekey_target_for,
    _validate_explicit_mapping,
    decision_row_kind,
    rekey_group_proof,
)
from dataprune.core.table_identity import adapter_places_spellings, name_part_relation


def _to_table_note(match: str, to_table: str) -> str:
    """A quoted suggestion, noting when it is the explicit target."""
    text = repr(match)
    if match == to_table:
        text += " (the --to table: a completed move leaves no rows under the old spelling)"
    return text


def _validate_store_explicit(
    adapter: str | None,
    explicit: tuple[str, str],
    options: Mapping[str, str | None] | None,
    recorded_tables: Collection[str],
) -> None:
    """Validate an explicit (old, new) mapping for a store-only rekey, or raise ValueError.

    Hooked adapters keep today's checks and texts, then take the
    recorded-rows check too. Unhooked ones take the operator's
    assertion: the source must be recorded in the store and must
    differ from the target. Close matches compare case-insensitively
    and print as stored; a suggestion naming the explicit target
    says a completed move leaves no rows under the old spelling.
    """
    old, new = explicit
    if adapter_places_spellings(adapter):
        _validate_explicit_mapping(adapter, explicit, options)
    elif old == new:
        raise ValueError(
            f"cannot rekey {old!r} to itself: --from and --to must name different tables"
        )
    if old not in tuple(recorded_tables):
        message = (
            f"cannot rekey from {old!r}: adapter {adapter} records no rows under that spelling"
        )
        lowered: dict[str, list[str]] = {}
        for table in recorded_tables:
            lowered.setdefault(table.lower(), []).append(table)
        close = difflib.get_close_matches(old.lower(), sorted(lowered), n=3, cutoff=0.6)
        found: list[str] = []
        for match in close:
            found.extend(sorted(lowered[match]))
        found = found[:3]
        if len(found) == 1:
            message += f"; closest recorded spelling: {_to_table_note(found[0], new)}"
        elif found:
            quoted = ", ".join(_to_table_note(match, new) for match in found)
            message += f"; closest recorded spellings: {quoted}"
        raise ValueError(message)


def _plan_rekey_row_items(
    rows: Any,
    explicit: tuple[str, str] | None,
    classified: dict[str, tuple[str, str | None, tuple[str, ...]]],
    adapter_name: str | None,
    options: Mapping[str, str | None] | None,
    table: str | None,
    sources: Collection[str] | None = None,
) -> list[RekeyItem]:
    """Planned items for the store rows, one per (table, column) group.

    Groups keep their first-appearance order; generations inside
    a group order by generation. A group plans only when some
    generation is flagged by the detector's rule, and then
    every generation plans together: moving an older decided
    generation alone would make it the canonical latest,
    resurrecting a decision a newer generation replaced. The
    group's kind and coverage judge on the latest generation,
    since readers read the latest. After planning a move, the
    group stands as the target's rows for later groups, so a
    dry run plans exactly what the apply will do when two old
    spellings map to one target.
    """
    groups: dict[tuple[str, str], list[Any]] = {}
    for rec in rows:
        groups.setdefault((rec.table, rec.column), []).append(rec)
    for group in groups.values():
        group.sort(key=lambda rec: rec.generation)
    target_groups: dict[tuple[str, str], list[Any]] = dict(groups)
    items: list[RekeyItem] = []
    spelling_cache: dict[str, Any] = {}
    for (source_table, column), group in groups.items():
        if sources is not None and source_table not in sources:
            continue
        if not any(decision_row_kind(rec) is not None for rec in group):
            continue
        latest = group[-1]
        kind = rekey_row_kind(latest) or "proposed"
        proof = rekey_group_proof(group)
        target, status, candidates = _rekey_target_for(
            source_table, explicit, classified, adapter_name, options, table, spelling_cache
        )
        if status == "skip" or target is None:
            if status in ("ambiguous", "unmappable", "unclassifiable") and _rekey_in_scope(
                source_table, status, candidates, table
            ):
                classify_status, _t, _c = _rekey_classify(
                    classified, adapter_name, source_table, options, table, spelling_cache
                )
                items.append(
                    RekeyItem(
                        table=source_table,
                        column=column,
                        kind=kind,
                        source="store",
                        target=None,
                        status=status,
                        candidates=candidates,
                        rows=proof,
                        stale=classify_status in ("stale_ambiguous", "unmappable"),
                    )
                )
            continue
        if table is not None and target != table:
            continue
        target_group = target_groups.get((target, column), [])
        step = rekey_transition(latest, target_group[-1] if target_group else None)
        item_status = step.status
        items.append(
            RekeyItem(
                table=source_table,
                column=column,
                kind=kind,
                source="store",
                target=target,
                status=item_status,
                rows=proof,
                carried=tuple(e.action.value for e in step.carried),
                emission_not_carried=step.emission_not_carried,
            )
        )
        # Later groups mapping to this key plan against what the
        # rekey will have written for this one.
        target_groups[(target, column)] = project_rekey_step(step, group, target_group)
    return items


def _plan_unhooked_row_items(
    rows: Any,
    explicit: tuple[str, str] | None,
    table: str | None,
    sources: Collection[str] | None = None,
) -> list[RekeyItem]:
    """Planned items for an adapter that places no spellings.

    With an explicit mapping, the source's groups target it.
    With ``--table``, a variant group moves to it through the
    shared transition (merge, subsumed, conflict and the carries
    all apply), a suffix group lists as unowned, and anything
    else is skipped. With neither, nothing plans.
    """
    groups: dict[tuple[str, str], list[Any]] = {}
    for rec in rows:
        groups.setdefault((rec.table, rec.column), []).append(rec)
    for group in groups.values():
        group.sort(key=lambda rec: rec.generation)
    target_groups: dict[tuple[str, str], list[Any]] = dict(groups)
    items: list[RekeyItem] = []
    for (source_table, column), group in groups.items():
        if sources is not None and source_table not in sources:
            continue
        if not any(decision_row_kind(rec) is not None for rec in group):
            continue
        latest = group[-1]
        kind = rekey_row_kind(latest) or "proposed"
        proof = rekey_group_proof(group)
        if explicit is not None:
            if sources is None and source_table != explicit[0]:
                continue
            target = explicit[1]
        elif table is None or source_table == table:
            continue
        else:
            relation = name_part_relation(source_table, table)
            if relation == "other":
                continue
            if relation == "suffix":
                items.append(
                    RekeyItem(
                        table=source_table,
                        column=column,
                        kind=kind,
                        source="store",
                        target=table,
                        status="unowned",
                        candidates=(table,),
                        rows=proof,
                    )
                )
                continue
            target = table
        if table is not None and target != table and explicit is None:
            continue
        target_group = target_groups.get((target, column), [])
        step = rekey_transition(latest, target_group[-1] if target_group else None)
        items.append(
            RekeyItem(
                table=source_table,
                column=column,
                kind=kind,
                source="store",
                target=target,
                status=step.status,
                rows=proof,
                carried=tuple(e.action.value for e in step.carried),
                emission_not_carried=step.emission_not_carried,
            )
        )
        target_groups[(target, column)] = project_rekey_step(step, group, target_group)
    return items


def plan_store_rekey(
    adapter: str | None,
    rows: Any,
    options: Mapping[str, str | None] | None,
    *,
    table: str | None = None,
    explicit: tuple[str, str] | None = None,
    recorded_tables: Collection[str] = (),
    sources: Collection[str] | None = None,
) -> list[RekeyItem]:
    """Plan moving the adapter's store rows to their canonical keys.

    Hooked adapters plan exactly as today's row planner. Unhooked
    adapters plan by name-part relation (above). Store items only;
    tags never plan here.

    Args:
        adapter: Adapter holding the rows, or None.
        rows: Store recommendation rows, all generations.
        options: Adapter options, or None.
        table: Canonical table to scope to, or None.
        explicit: Explicit ``(old, new)`` mapping, or None.
        recorded_tables: The adapter's recorded tables, for
            validating an explicit mapping.
        sources: Source spellings to plan, or None for every
            group. An explicit mapping passes its source here,
            so another key's classification cannot affect the
            run; every row stays visible for the target lookup.

    Returns:
        Planned store items, in first-appearance group order.

    Raises:
        ValueError: An explicit mapping the adapter refuses.
        RekeyNeedsInformationError: Stale spellings cannot be
            told from current ones without more information.
    """
    if explicit is not None:
        _validate_store_explicit(adapter, explicit, options, recorded_tables)
    if adapter_places_spellings(adapter):
        return _plan_rekey_row_items(rows, explicit, {}, adapter, options, table, sources)
    return _plan_unhooked_row_items(rows, explicit, table, sources)
