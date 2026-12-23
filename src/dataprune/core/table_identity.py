# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""How every command resolves a table spelling: one module, one error contract.

This module is the only caller of the adapters' canonical, stale and
quoted-identifier hooks. It turns every hook outcome into a
``ResolvedTable`` with one classification, in two roles:

- ``resolve_table`` resolves operator input (``--table``, config
  tables, the scan loop) and re-raises a hook's error unchanged, so
  every message and exit code stays what the hook said;
- ``probe_table`` classifies stored spellings (hold keys, store
  rows, claim probes, scan dedupe) and raises only a contract error.

A probe ``other`` means only "this adapter cannot place this spelling
now". Callers use it to classify and display; none persists it or
decides a hold from it.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass
from typing import Any, Literal

from dataprune.adapters._accessors import (
    adapter_canonical_table,
    adapter_canonical_table_offline,
    adapter_defines_hook,
    adapter_has_canonical_table,
    adapter_quoted_identifier_refusal,
    adapter_stale_table_replacement,
)
from dataprune.adapters._contract import AdapterContractError
from dataprune.adapters.protocols import AdapterError, AmbiguousTableError, ManifestRequiredError
from dataprune.core.text import escape_comment_text

NamePartRelation = Literal["exact", "variant", "suffix", "other"]

TableStatus = Literal[
    "canonical",
    "old",
    "stale",
    "stale_ambiguous",
    "unmappable",
    "ambiguous",
    "unclassifiable",
    "malformed",
    "other",
]


@dataclass(frozen=True)
class ResolvedTable:
    """One table spelling, as the adapter placed it.

    Attributes:
        adapter: Adapter the spelling was resolved for, or None.
        typed: The spelling as written.
        status: ``canonical`` (the spelling is the key), ``old``
            (another spelling of ``key``), ``stale`` (a stale spelling
            with a replacement), ``stale_ambiguous`` (several
            replacements), ``unmappable`` (stale, nothing replaces it),
            ``ambiguous`` (several tables match), ``unclassifiable``
            (the adapter needs more information, such as a manifest),
            ``malformed`` (the adapter's identifier grammar refuses
            it) or ``other`` (the adapter cannot place it).
        key: The canonical key for ``canonical``, ``old`` and
            ``stale``; otherwise None.
        claimed: True when an adapter hook placed the spelling; False
            when the adapter has no canonical hook (the spelling is
            its own key by default) or nothing placed it.
        candidates: Candidate tables for an ambiguous or stale
            spelling.
        reason: The hook's message, when it gave one.
        error: The hook's original exception, so the input role
            re-raises it unchanged.
    """

    adapter: str | None
    typed: str
    status: TableStatus
    key: str | None
    claimed: bool
    candidates: tuple[str, ...] = ()
    reason: str | None = None
    error: Exception | None = None


def grammar_refusal(adapter: str | None, spelling: str) -> str | None:
    """Why the adapter's quoted-identifier grammar refuses a spelling, or None.

    Grammar only: misplaced or unterminated quotes, text after a
    closing quote. A broken hook refuses too, so a stored key whose
    syntax cannot be read is never treated as no hold; a malformed
    return refuses through the accessor's contract check. No adapter
    name, or an adapter without the hook, means no refusal.

    Args:
        adapter: Adapter whose grammar applies, or None.
        spelling: Spelling to check.

    Returns:
        The refusal reason, or None.
    """
    if not adapter:
        return None
    try:
        return adapter_quoted_identifier_refusal(adapter, spelling)
    except Exception as exc:  # noqa: BLE001 - a broken grammar hook fails closed
        return f"identifier grammar could not be read: {exc}"


def _classify(adapter: str | None, typed: str, exc: Exception) -> ResolvedTable:
    """The one classification of a canonical hook's exception.

    A contract error always raises. An exception outside the
    contract propagates unchanged: the accessors already wrap a
    hook's foreign raises into contract errors.
    """
    if isinstance(exc, AdapterContractError):
        raise exc
    if isinstance(exc, AmbiguousTableError):
        return ResolvedTable(
            adapter,
            typed,
            "ambiguous",
            None,
            False,
            tuple(getattr(exc, "candidates", ()) or ()),
            str(exc),
            exc,
        )
    if isinstance(exc, ManifestRequiredError):
        return ResolvedTable(
            adapter, typed, "unclassifiable", None, False, reason=str(exc), error=exc
        )
    if isinstance(exc, (ValueError, AdapterError)):
        return ResolvedTable(adapter, typed, "other", None, False, reason=str(exc), error=exc)
    raise exc


def stale_table_replacement(
    adapter: str | None, typed: str, options: Mapping[str, str | None] | None = None
) -> tuple[bool, str | None, tuple[str, ...]]:
    """The adapter's stale-spelling answer: (is stale, replacement, candidates)."""
    return adapter_stale_table_replacement(adapter, typed, options)


def probe_table(
    adapter: str | None,
    typed: str,
    options: Mapping[str, str | None] | None = None,
    *,
    adapter_instance: Any = None,
    check_stale: bool = False,
    grammar: bool = False,
) -> ResolvedTable:
    """Classify a stored spelling; it raises only a contract error.

    Args:
        adapter: Adapter the spelling is checked for, or None.
        typed: The spelling as stored.
        options: Adapter options, or None.
        adapter_instance: A live adapter whose own ``canonical_table``
            hook is preferred when it has one, as the scan does.
        check_stale: Consult the stale hook first, as rekey does.
        grammar: Check the quoted-identifier grammar first.

    Returns:
        The resolved spelling. An instance hook that declines (None)
        is ``other`` with no error: the adapter did not place it.

    Raises:
        AdapterContractError: A hook broke its contract.
        RekeyNeedsInformationError: ``check_stale`` and the stale hook
            needs more information, such as a manifest.
    """
    if grammar and (reason := grammar_refusal(adapter, typed)) is not None:
        return ResolvedTable(adapter, typed, "malformed", None, False, reason=reason)
    if check_stale and adapter is not None:
        try:
            stale, replacement, candidates = stale_table_replacement(adapter, typed, options)
        except ManifestRequiredError as exc:
            # Imported here: the keep-alive module imports this one.
            from dataprune.core.keep_alive.holds import RekeyNeedsInformationError

            raise RekeyNeedsInformationError(
                f"rekey cannot find stale spellings for adapter {adapter} "
                f"without more information: {exc}"
            ) from exc
        if stale:
            if replacement is not None:
                return ResolvedTable(adapter, typed, "stale", replacement, True, candidates)
            if candidates:
                return ResolvedTable(adapter, typed, "stale_ambiguous", None, False, candidates)
            return ResolvedTable(adapter, typed, "unmappable", None, False)
    instance_hook = adapter_instance is not None and adapter_has_canonical_table(adapter_instance)
    try:
        key = (
            adapter_canonical_table(adapter_instance, typed)
            if instance_hook
            else adapter_canonical_table_offline(adapter, typed, options)
        )
    except Exception as exc:
        return _classify(adapter, typed, exc)
    if key is None:
        return ResolvedTable(
            adapter,
            typed,
            "other",
            None,
            False,
            reason="the adapter's canonical_table hook declined to place it",
        )
    claimed = instance_hook or adapter_defines_hook(adapter, "canonical_table_offline")
    return ResolvedTable(adapter, typed, "canonical" if key == typed else "old", key, claimed)


def resolve_table(
    adapter: str | None,
    typed: str,
    options: Mapping[str, str | None] | None = None,
    *,
    adapter_instance: Any = None,
) -> ResolvedTable:
    """Resolve operator input: a hook's error re-raises unchanged.

    Args:
        adapter: Adapter the table is resolved for, or None.
        typed: The table as the operator wrote it.
        options: Adapter options, or None.
        adapter_instance: A live adapter whose own hook is preferred.

    Returns:
        The resolved table. A declining instance hook comes back as
        ``other`` with no key, for the caller to refuse.

    Raises:
        AdapterContractError: A hook broke its contract.
        Exception: The hook's own error (ambiguity, a missing
            manifest, an unparseable name), unchanged.
    """
    result = probe_table(adapter, typed, options, adapter_instance=adapter_instance)
    if result.status not in ("canonical", "old") and result.error is not None:
        raise result.error
    return result


class HoldKeyRefusedError(ValueError):
    """A table spelling a hold cannot be recorded under; names the spelling to use."""

    def __init__(self, message: str, suggested: tuple[str, ...] = ()) -> None:
        """Store the one-line message and suggested spellings."""
        super().__init__(message)
        self.message = message
        self.suggested = suggested


def adapter_places_spellings(adapter: str | None, adapter_instance: Any = None) -> bool:
    """Whether the adapter places table spellings through a canonical hook.

    Hooked adapters map every spelling through their hook; unhooked
    ones leave each spelling as its own key, so callers compare
    recorded spellings by name part instead.

    Args:
        adapter: Adapter name, or None.
        adapter_instance: A live adapter whose own hook counts, or None.

    Returns:
        True when a canonical hook places spellings for the adapter.
    """
    return (
        adapter_instance is not None and adapter_has_canonical_table(adapter_instance)
    ) or adapter_defines_hook(adapter, "canonical_table_offline")


def name_part_relation(a: str, b: str) -> NamePartRelation:
    """How two table spellings relate by name part.

    ``exact`` is the same string; ``variant`` is the same name
    parts, so a case or quote variant; ``suffix`` is a proper
    name-part suffix in either direction, so a qualified or
    partial spelling; anything else is ``other``.

    Args:
        a: First spelling.
        b: Second spelling.

    Returns:
        The relation of ``a`` to ``b``.
    """
    # Local: keep_alive.holds imports this module.
    from dataprune.core.keep_alive.holds import _spelling_parts, _unquoted

    if a == b:
        return "exact"

    def key(name: str) -> tuple[str, ...]:
        return tuple(_unquoted(part).lower() for part in _spelling_parts(name))

    first, second = key(a), key(b)
    if first == second:
        return "variant"
    shorter, longer = sorted((first, second), key=len)
    if len(shorter) < len(longer) and longer[-len(shorter) :] == shorter:
        return "suffix"
    return "other"


def hold_table_key(
    adapter: str,
    typed: str,
    options: Mapping[str, str | None] | None = None,
    *,
    recorded_tables: Collection[str] = (),
    adapter_instance: Any = None,
) -> str:
    """Canonical table key for a hold, or a refusal naming it.

    Hooked adapters use the input role. Unhooked refusals are new
    policy for hold recording (today's DuckDB keep only warns), for
    hold import and hold rekey; never guess from a last part.
    """
    shown = escape_comment_text(typed)
    hooked = adapter_places_spellings(adapter, adapter_instance)
    if hooked:
        result = resolve_table(adapter, typed, options, adapter_instance=adapter_instance)
        if result.status == "canonical" and result.key is not None:
            return result.key
        if result.status == "old" and result.key is not None:
            raise HoldKeyRefusedError(
                f"'{shown}' is an old spelling for adapter {adapter}: "
                f"record the hold under '{escape_comment_text(result.key)}'.",
                (result.key,),
            )
        raise HoldKeyRefusedError(result.reason or f"adapter {adapter} did not place '{shown}'")
    if not typed.strip():
        raise HoldKeyRefusedError("table spelling must not be blank")
    quote = None
    for char in typed:
        if quote is None and char in ('"', "`"):
            quote = char
        elif quote is None and char == "[":
            quote = "]"
        elif char == quote:
            quote = None
    if quote is not None:
        raise HoldKeyRefusedError(f"table spelling '{shown}' has an unterminated quote")
    recorded = tuple(recorded_tables)
    if typed in recorded:
        return typed
    variants = tuple(
        sorted({name for name in recorded if name_part_relation(typed, name) == "variant"})
    )
    if variants:
        listed = ", ".join(f"'{escape_comment_text(name)}'" for name in variants)
        raise HoldKeyRefusedError(
            f"Adapter {adapter} records this table as {listed}: use {listed}.", variants
        )
    partial = tuple(
        sorted({name for name in recorded if name_part_relation(typed, name) == "suffix"})
    )
    if partial:
        listed = ", ".join(f"'{escape_comment_text(name)}'" for name in partial)
        raise HoldKeyRefusedError(
            f"Adapter {adapter} does not map table spellings, and '{shown}' may name "
            f"{listed}: use {listed}, or map it explicitly.",
            partial,
        )
    return typed
