# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Recommendation resolution: resolve (adapter, table) from the raw flags and the store.

The command builds the resolver from the adapter hooks; the service
resolves through it, so the service never touches the adapter
registry. The command resolves once for the registry checks;
``decide()`` resolves again for the decision itself.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

from dataprune.adapters._contract import AdapterContractError
from dataprune.adapters.protocols import AmbiguousTableError
from dataprune.core.keep_alive.holds import (
    can_adapter_accept_options,
    canonical_table_for_adapter,
    canonical_table_or_none,
    claim_probe_adapters,
)
from dataprune.core.recommendations import Recommendation, RecommendationNotFoundError
from dataprune.services.errors import (
    AmbiguousDecisionAdapterError,
    DecisionInputError,
    DecisionTargetReadError,
)
from dataprune.storage.contracts import StorageError


@dataclass(frozen=True)
class ResolvedRecommendation:
    """A decision target after resolution: the adapter and the stored table spelling.

    Args:
        adapter: Resolved adapter.
        table: Stored table spelling.
    """

    adapter: str
    table: str


class RecommendationListing(Protocol):
    """The recommendation listing the resolver reads through."""

    def list(
        self, *, adapter: str | None = None, table: str | None = None
    ) -> Sequence[Recommendation]:
        """Recommendations, optionally filtered by adapter and table.

        Args:
            adapter: Adapter to filter by, or None for all.
            table: Table to filter by, or None for all.

        Returns:
            Matching recommendations in store order.
        """
        ...


class RecommendationResolver(Protocol):
    """Resolves a decision target: canonicalize, prefer the stored spelling, resolve the adapter."""

    def resolve(
        self,
        reader: RecommendationListing,
        adapter: str | None,
        table: str,
        column: str,
        adapter_options: Mapping[str, str],
        hook_options: Mapping[str, str | None] | None = None,
        *,
        canonicalize: bool = True,
        pinned_adapter: str | None = None,
    ) -> ResolvedRecommendation:
        """Resolve a decision target.

        Args:
            reader: Recommendation listing to read through.
            adapter: Raw adapter flag, or None to resolve from the store.
            table: Raw table flag.
            column: Column to decide.
            adapter_options: Raw adapter-option pairs.
            hook_options: Offline hook options, or None.
            canonicalize: False to return the stored spelling
                without canonicalizing (reopen).
            pinned_adapter: Adapter the resolved config types, or
                None. It breaks ties only: when store hits land
                under several spellings, the pinned adapter's
                spelling wins instead of refusing.

        Returns:
            Resolved adapter and stored table spelling.
        """
        ...


def _list_for_target(
    reader: RecommendationListing,
    table: str,
    *,
    adapter: str | None = None,
    unfiltered: bool = False,
) -> list[Recommendation]:
    """Store rows for a decision target: a listing failure is a target-read error.

    Storage errors pass through unchanged: the caller already maps
    them. Any other listing failure refuses cleanly through the
    typed error, never as a traceback. ``table`` names the target
    in the error; with ``unfiltered`` every row is listed and
    ``table`` only names the target, for suggestion lookups
    that must see rows under other tables.
    """
    try:
        if unfiltered:
            return list(reader.list())
        return list(reader.list(adapter=adapter, table=table))
    except StorageError:
        raise
    except Exception as exc:
        raise DecisionTargetReadError(table, exc) from exc


def resolve_decision_adapter(
    reader: RecommendationListing,
    adapter: str | None,
    table: str,
    column: str,
    pinned_adapter: str | None = None,
) -> str:
    """Resolve the adapter component of a recommendation identity.

    Explicit ``--adapter`` (case-insensitive, stored lowercase) wins. Without
    it, the store is searched: exactly one adapter must hold this column, else
    the user must disambiguate — guessing across adapters could approve the
    wrong store's column. A pinned adapter (the resolved config's type)
    breaks the tie when it holds the column; otherwise it changes nothing.

    Args:
        reader: Recommendation listing to read through.
        adapter: Raw adapter flag, or None to resolve from the store.
        table: Raw table flag.
        column: Column to decide.
        pinned_adapter: Adapter the resolved config types, or None.

    Returns:
        Resolved adapter.

    Raises:
        RecommendationNotFoundError: No recommendation for the column.
        AmbiguousDecisionAdapterError: The column has recommendations
            under several adapters.
    """
    if adapter and adapter.strip():
        return adapter.strip().lower()
    rows = _list_for_target(reader, table)
    candidates = sorted({r.adapter for r in rows if r.column == column})
    if not candidates:
        identity = f"{adapter}.{table}.{column}" if adapter else f"{table}.{column}"
        raise RecommendationNotFoundError(f"no recommendation for {identity} — scan first")
    if len(candidates) > 1:
        pinned = (pinned_adapter or "").strip().lower()
        if pinned in candidates:
            return pinned
        raise AmbiguousDecisionAdapterError(
            f"column {column} in table {table} has recommendations under multiple adapters: "
            f"{', '.join(candidates)} — pass --adapter to disambiguate",
        )
    return candidates[0]


def _prefer_stored_spelling(
    reader: RecommendationListing,
    table: str,
    column: str,
    options: Mapping[str, str] | None = None,
    pinned_adapter: str | None = None,
) -> str:
    """Prefer the store's spelling of a table when the raw one misses.

    Decisions without --adapter resolve against the store: if the raw
    table has no row but some registered adapter's canonical FQN does,
    use that canonical spelling. Adapters without offline
    canonicalization return the table unchanged and never match.
    When store hits land under different canonical spellings, the
    name is ambiguous: refuse instead of taking the first adapter's
    spelling, unless a pinned adapter (the resolved config's type)
    is among the hits — its spelling wins. Raw-first ordering keeps
    every other adapter's behavior identical.
    """
    if any(r.column == column for r in _list_for_target(reader, table)):
        return table
    hits: list[tuple[str, str]] = []
    malformed: AdapterContractError | None = None
    for name in claim_probe_adapters(running=None):
        try:
            canonical = canonical_table_or_none(name, table, options)
        except AdapterContractError as exc:
            # A malformed hook is not this adapter's spelling, but it
            # must still fail closed when no adapter resolves: keep the
            # first one and raise it below if nothing hits.
            if malformed is None:
                malformed = exc
            continue
        if (
            canonical is not None
            and canonical != table
            and any(r.column == column for r in _list_for_target(reader, canonical))
            and all(spelling != canonical for _, spelling in hits)
        ):
            hits.append((name, canonical))
    if not hits and malformed is not None:
        raise malformed
    if len({spelling for _, spelling in hits}) > 1:
        pinned = (pinned_adapter or "").strip().lower()
        for hit_name, hit_spelling in hits:
            if hit_name == pinned:
                return hit_spelling
        detail = ", ".join(f"adapter '{name}' reads it as '{spelling}'" for name, spelling in hits)
        raise AmbiguousTableError(
            f"'{table}' is ambiguous: {detail} — pass --adapter to disambiguate",
            candidates=tuple(spelling for _, spelling in hits),
        )
    if hits:
        return hits[0][1]
    return table


def _usage_error(adapter: str | None, adapter_options: Mapping[str, str]) -> DecisionInputError:
    """Usage error for adapter options the adapter does not accept."""
    return DecisionInputError(
        f"adapter '{(adapter or '').strip()}' does not accept "
        f"--adapter-option (got: {', '.join(sorted(adapter_options))})",
        usage=True,
    )


class AdapterRecommendationResolver:
    """Recommendation resolution from the adapter hooks.

    The resolver never calls a function that prints or exits: the
    command resolves the offline options (it loads the config)
    and passes them per call. The resolver raises typed errors;
    the command prints and exits.
    """

    def resolve(
        self,
        reader: RecommendationListing,
        adapter: str | None,
        table: str,
        column: str,
        adapter_options: Mapping[str, str],
        hook_options: Mapping[str, str | None] | None = None,
        *,
        canonicalize: bool = True,
        pinned_adapter: str | None = None,
    ) -> ResolvedRecommendation:
        """Resolve (adapter, table): canonicalize, prefer the stored spelling, resolve the adapter.

        Args:
            reader: Recommendation listing to read through.
            adapter: Raw adapter flag, or None to resolve from the store.
            table: Raw table flag.
            column: Column to decide.
            adapter_options: Raw adapter-option pairs.
            hook_options: Offline hook options, or None.
            canonicalize: False to return the stored spelling
                without canonicalizing. Reopen uses that: it
                retires a stored row, so it must reach the row
                under its stored spelling.
            pinned_adapter: Adapter the resolved config types, or
                None. It breaks spelling and adapter ties only.

        Returns:
            Resolved adapter and stored table spelling.
        """
        resolved_opt = (adapter or "").strip().lower()
        if resolved_opt:
            # Refuse before canonicalizing: a canonicalization hook
            # that needs the manifest must never turn an unaccepted
            # option into a manifest error — the option itself is
            # refused. Canonicalization is pure, so the order is
            # unobservable for adapters that accept their options.
            if adapter_options and not can_adapter_accept_options(resolved_opt, adapter_options):
                raise _usage_error(adapter, adapter_options)
            if canonicalize:
                table = canonical_table_for_adapter(
                    resolved_opt, table, hook_options if hook_options is not None else {}
                )
            return ResolvedRecommendation(adapter=resolved_opt, table=table)
        table = _prefer_stored_spelling(reader, table, column, adapter_options, pinned_adapter)
        resolved_adapter = resolve_decision_adapter(reader, adapter, table, column, pinned_adapter)
        if canonicalize:
            table = canonical_table_for_adapter(
                resolved_adapter, table, hook_options if hook_options is not None else {}
            )
        return ResolvedRecommendation(adapter=resolved_adapter, table=table)
