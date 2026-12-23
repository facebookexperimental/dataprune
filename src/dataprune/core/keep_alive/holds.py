# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Keep-alive hold rules."""

from __future__ import annotations

import logging
import os
import re
import shlex
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from types import MappingProxyType
from typing import Any, Literal, NamedTuple

from dataprune.adapters._accessors import (
    _probed_callable,
    adapter_defines_hook,
    adapter_has_canonical_table,
    adapter_keep_alive_tag_matcher,
    adapter_offline_source_note,
    adapter_option_specs,
    adapter_scan_stale_table_replacement,
    adapter_source_generated_at,
    adapter_stale_match_name,
    adapter_synthetic_data,
    adapter_table_aliases,
    adapter_table_aliases_offline,
    wrap_tag_matcher,
)
from dataprune.adapters._contract import AdapterContractError
from dataprune.adapters._registry import (
    ADAPTER_REGISTRY,
    normalize_adapter_key,
)
from dataprune.adapters.options import option_is_secret
from dataprune.adapters.protocols import AdapterError, AmbiguousTableError, ManifestRequiredError
from dataprune.core.expiry import decision_expired, expiry_sort_key
from dataprune.core.keep_alive.owners import owner_of
from dataprune.core.recommendations import (
    RecommendationState,
    live_keep_alive_hold,
    normalized_place,
    reject_to_carry,
)
from dataprune.core.runs import RunRecordTooNewError
from dataprune.core.table_identity import (
    grammar_refusal,
    probe_table,
    resolve_table,
    stale_table_replacement,
)
from dataprune.core.text import (
    escape_comment_text,
    needs_reveal,
    placeholder_exact_note,
    shell_command,
    substitute_placeholders,
)
from dataprune.errors import DataPruneError

logger = logging.getLogger(__name__)


def until_phrase(expires_at: str | None) -> str:
    """Expiry phrase: "until <expiry>" for a dated hold, "with no expiry" for a permanent one.

    Args:
        expires_at: Hold expiry, or None for a permanent hold.

    Returns:
        Expiry phrase.
    """
    if expires_at:
        return f"until {escape_comment_text(expires_at)}"
    return "with no expiry"


def describe_decision_hold(event: Any) -> str:
    """One-line description naming a live keep-alive decision hold.

    A hold stored for someone else names the owner and the
    recorder; every other hold keeps the actor-only text.

    Args:
        event: Live keep-alive decision event.

    Returns:
        One-line hold description.
    """
    owner = owner_of(event)
    if owner != event.actor:
        return (
            f"keep-alive hold for {owner} (recorded by {event.actor}): "
            f"{event.reason!r} {until_phrase(event.expires_at)}"
        )
    return f"keep-alive hold by {event.actor}: {event.reason!r} {until_phrase(event.expires_at)}"


def adapters_with_hook(hook: str):
    """Registered adapter names defining ``hook``, in registry order.

    Args:
        hook: Hook name to look for.

    Returns:
        Adapter names defining the hook, in registry order.
    """
    for name in ADAPTER_REGISTRY:
        if adapter_defines_hook(name, hook):
            yield name


def claim_probe_adapters(hook: str = "canonical_table_offline", *, running: str | None = None):
    """Adapters a cross-adapter claim probe may ask, in registry order.

    Synthetic adapters are skipped, except the running one: generated
    data must never claim a real adapter's key. A malformed
    ``synthetic_data`` declaration counts as not synthetic, so the
    adapter stays in and more claims fail closed.

    Args:
        hook: Hook name to look for.
        running: Running adapter name, or None.
    """
    running_key = normalize_adapter_key(running) if running is not None else None
    for name in adapters_with_hook(hook):
        if running_key is not None and normalize_adapter_key(name) == running_key:
            yield name
            continue
        try:
            synthetic = adapter_synthetic_data(name)
        except AdapterContractError:
            synthetic = False
        if not synthetic:
            yield name


_OFFLINE_FLAG_KEYS = frozenset({"database", "schema", "connection"})


def can_adapter_accept_options(adapter_name: str | None, keys: Collection[str] = ()) -> bool:
    """True when the adapter consumes offline ``--adapter-option`` pairs.

    A canonicalization hook alone does not count: an adapter
    accepts offline pairs only when its specs cover an offline
    flag key (database, schema, connection), or when its specs
    declare no offline inputs at all — in which case flags
    validate against the specs. When specs DO declare offline
    inputs (``offline_key``) but none is an offline flag key,
    the offline surface is exactly those inputs: database= /
    schema= / connection= are not accepted. dbt canonicalizes
    through its manifest, not through option pairs, so it
    refuses them; an adapter without specs consumes whatever
    its hooks consume.

    Args:
        adapter_name: Adapter name, or None.
        keys: Option keys given.

    Returns:
        True when the adapter consumes offline adapter options.
    """
    if not (
        adapter_defines_hook(adapter_name, "canonical_table_offline")
        or adapter_defines_hook(adapter_name, "keep_alive_tag_matcher")
    ):
        return False
    specs = adapter_option_specs(adapter_name)
    if not specs:
        return True
    covered = {spec.key for spec in specs} | {
        spec.offline_key for spec in specs if spec.offline_key is not None
    }
    if covered & _OFFLINE_FLAG_KEYS:
        return True
    offline = {
        name
        for spec in specs
        if spec.offline_key is not None and not spec.secret
        for name in (spec.key, spec.offline_key)
    }
    return not offline or (bool(keys) and set(keys) <= offline)


def matcher_options_for_adapter(
    adapter_name: str | None,
    options: Mapping[str, str | None] | None,
) -> dict[str, str | None] | None:
    """Matcher inputs for an adapter: what its tag matcher receives.

    Adapters declare which options their tag matchers need as data
    via ``OptionSpec(matcher_input=True)``. Options may be keyed by
    the spec key (config block) or the offline key (resolved hooks):
    either spelling resolves to the offline key the matcher reads.
    An adapter without option specs passes its options through
    unresolved, so its matcher receives every option. No declared
    inputs present means the bare matcher: hold evaluation must
    never narrow because a default changed.

    Args:
        adapter_name: Adapter name, or None.
        options: Available options, or None for the bare matcher.

    Returns:
        Matcher options, or None for the bare matcher.
    """
    if options is None:
        return None
    specs = adapter_option_specs(adapter_name)
    if not specs:
        return dict(options) or None
    result: dict[str, str | None] = {}
    for spec in specs:
        if not spec.matcher_input:
            continue
        target = spec.offline_key or spec.key
        for candidate in (spec.key, spec.offline_key):
            if candidate is not None and candidate in options:
                result[target] = options[candidate]
                break
    return result or None


def tag_matcher_for_adapter(
    adapter_name: str | None,
    options: Mapping[str, str | None] | None = None,
    for_removal: bool = False,
):
    """Tag matcher declared by the adapter class, else None (exact matching).

    Delegates to the adapter's ``keep_alive_tag_matcher(options,
    for_removal)`` hook. The returned callable takes the decoded
    stored pair and the queried pair:
    ``matcher(stored_table, stored_column, table, column)``.
    Callers decode stored keys before calling, so dotted tables
    and columns match exactly. ``options=None`` means no defaults
    (partial keys resolve against the scanned table's own
    parts); a dict resolves missing database/schema keys from
    the adapter's environment defaults. For removal, only exact
    or fully-qualified owned keys match, so a bare key that may
    belong to another adapter survives.

    Args:
        adapter_name: Adapter name, or None.
        options: Adapter options, or None for no defaults.
        for_removal: True when matching for removal.

    Returns:
        Tag matcher, or None for exact matching.
    """
    return wrap_tag_matcher(
        adapter_keep_alive_tag_matcher(adapter_name, options, for_removal), adapter_name
    )


class OldSpelling(NamedTuple):
    """A hold or decision recorded under another spelling of a table.

    Attributes:
        table: Stored table spelling (the old spelling).
        column: Column the hold or decision is for.
        key: Full key (``table.column`` for a tag, the table for a decision row).
        kind: ``tag`` for a file tag, ``hold`` for a live hold decision,
            ``rejected`` for a rejection, ``approved`` for an approval.
        reason: Original reason, or None.
        stale: True when the table is a stale spelling (renamed or
            deleted), not merely an old spelling of the canonical table.
        replacement: Current canonical spelling for a stale table, or None.
        candidates: Candidate canonical tables for a stale table.
        unclassifiable_reason: Why the adapter could not classify
            this spelling without more information, or None.
        related_by_relation: True when the recorded-relation rule
            is what made this item relevant to the table read.
        checkout_behind: True when a relation-only item's rows were
            created after the source in use was generated, or the
            direction is unknown: update advice prints before
            the preview mapping.
        grammar_refusal: Why an adapter's quoted-identifier grammar
            refuses the stored spelling, or None.
        grammar_adapter: Adapter whose grammar refused it, or None.
    """

    table: str
    column: str
    key: str
    kind: str
    reason: str | None
    stale: bool = False
    replacement: str | None = None
    candidates: tuple[str, ...] = ()
    unclassifiable_reason: str | None = None
    related_by_relation: bool = False
    checkout_behind: bool = False
    grammar_refusal: str | None = None
    grammar_adapter: str | None = None


class SpellingSet(set[str]):
    """Spellings of one canonical table, with the adapter context that built them.

    A plain set of lowercased spellings, plus what classification
    needs to ask the adapter about a stored spelling: the adapter
    name, the resolved options, and the adapter instance when one
    was given. ``unclassifiable_reason`` carries the adapter's own
    message when its alias hook needed information it was not
    given (a missing manifest): the set then holds only the
    canonical table, and spellings the adapter cannot place stay
    refused, naming that message. A plain ``set`` or ``None``
    from a legacy caller carries no context and keeps the
    context-free rules.

    Attributes:
        adapter_name: Adapter name, or None.
        options: Resolved adapter options, or None.
        adapter_instance: Adapter instance, or None.
        unclassifiable_reason: Why aliases could not be read, or None.
    """

    def __init__(
        self,
        spellings: Any = (),
        *,
        adapter_name: str | None = None,
        options: Mapping[str, str | None] | None = None,
        adapter_instance: Any = None,
        unclassifiable_reason: str | None = None,
    ) -> None:
        super().__init__(spellings)
        self.adapter_name = adapter_name
        self.options = dict(options) if options is not None else None
        self.adapter_instance = adapter_instance
        self.unclassifiable_reason = unclassifiable_reason


def spelling_set_for_adapter(
    adapter_name: str | None,
    table: str,
    *,
    options: Mapping[str, str | None] | None = None,
    adapter_instance: Any = None,
) -> SpellingSet:
    """Lowercased spellings of a canonical table, including itself.

    From the adapter instance's alias set when given, else from
    the manifest in options (offline). An adapter without
    aliases contributes only the canonical table itself. When
    the alias hook needs a manifest that was not given, the set
    holds only the canonical table and carries the adapter's
    message as its unclassifiable reason: classification then
    asks the adapter to place each spelling, and refuses the
    ones it cannot place instead of assuming there are none.
    An unreadable manifest still raises.

    Args:
        adapter_name: Adapter name, or None.
        table: Canonical table.
        options: Adapter options, or None.
        adapter_instance: Adapter instance, or None.

    Returns:
        Lowercased spellings, including the canonical table.
    """
    unclassifiable_reason: str | None = None
    try:
        if adapter_instance is not None and _probed_callable(adapter_instance, "table_aliases"):
            aliases = adapter_table_aliases(adapter_instance, table)
        else:
            aliases = adapter_table_aliases_offline(adapter_name, table, options)
    except ManifestRequiredError as exc:
        aliases = []
        unclassifiable_reason = str(exc)
    return SpellingSet(
        {table.lower()} | {alias.lower() for alias in aliases},
        adapter_name=adapter_name,
        options=options,
        adapter_instance=adapter_instance,
        unclassifiable_reason=unclassifiable_reason,
    )


def _unquoted(name: str) -> str:
    """One identifier without surrounding quotes (``"``, `` ` ``, ``[]``)."""
    name = name.strip()
    if len(name) >= 2 and name[0] == name[-1] and name[0] in ('"', "`"):
        return name[1:-1]
    if len(name) >= 2 and name[0] == "[" and name[-1] == "]":
        return name[1:-1]
    return name


def _spelling_parts(spelling: str) -> list[str]:
    """Raw parts of a spelling, split on dots outside quotes and brackets.

    A quoted part containing a dot (``"my.table"``) stays one
    part, quotes retained; ``unquoted_spelling`` normalizes
    each part, and the part count tells a partial spelling
    from a fully qualified one.
    """
    parts: list[str] = []
    current: list[str] = []
    quote: str | None = None
    for char in spelling:
        if quote is None:
            if char in ('"', "`"):
                quote = char
                current.append(char)
            elif char == "[":
                quote = "]"
                current.append(char)
            elif char == ".":
                parts.append("".join(current))
                current = []
            else:
                current.append(char)
        elif char == quote:
            quote = None
            current.append(char)
        else:
            current.append(char)
    parts.append("".join(current))
    return parts


def unquoted_spelling(spelling: str) -> str:
    """One spelling with identifier quotes stripped per part, lowercased.

    ``"a"``, ```a``` and ``[a]`` all normalize to ``a``. Every
    spelling comparison normalizes both sides through here, so
    quoted and unquoted forms of the same spelling always
    compare equal.
    """
    return ".".join(_unquoted(part).lower() for part in _spelling_parts(spelling))


def _refused_spelling_could_apply(part: str, canonical_table: str) -> bool:
    """True when a grammar-refused spelling names the table read.

    Both spellings strip quote characters, lowercase, and split on
    dots: the refused parts equal the table's parts, or are a
    trailing suffix of them.
    """

    def parts(value: str) -> list[str]:
        return re.sub(r'["`\[\]]', "", value).lower().split(".")

    refused, table = parts(part), parts(canonical_table)
    return len(refused) <= len(table) and table[-len(refused) :] == refused


def is_unclassifiable_spelling(table_part: str, canonical_table: str) -> bool:
    """True when a table part could be an old spelling but cannot be classified.

    Without a spelling set (no manifest), a key whose last
    part matches the canonical table's last part could be a
    qualified spelling of this table, and only the manifest
    could tell it from another table's same name. Refuse it
    rather than assume it belongs elsewhere. Quoted spellings
    (``"T"``, ```T```, ``[T]``) compare unquoted and
    case-insensitively.
    """
    if table_part == canonical_table:
        return False
    left = unquoted_spelling(table_part).rsplit(".", 1)[-1]
    right = unquoted_spelling(canonical_table).rsplit(".", 1)[-1]
    return left == right


def _canonical_claim(spelling_set: set[str] | None, part: str) -> str | None:
    """The adapter's canonical form for a stored spelling, or None.

    None means the adapter cannot place the spelling: it has no
    canonical hook, no context was carried, or the hook could
    not resolve this spelling (ambiguous, missing manifest, not
    found). A hook failure on a stored spelling — an expected
    error, a raise, or a malformed answer — also reads as
    "cannot place", logged at debug level: stored spellings
    include other adapters' keys, which a hook cannot be
    expected to parse. When the spelling set is unclassifiable
    (its alias hook needed more information), canonical answers
    cannot place spellings either — a hook may echo a stale
    spelling as its own canonical form — so the claim is None
    and classification falls back to the context-free rules.
    """
    if not isinstance(spelling_set, SpellingSet):
        return None
    if spelling_set.unclassifiable_reason is not None:
        return None
    instance = spelling_set.adapter_instance
    if instance is not None and adapter_has_canonical_table(instance):
        try:
            result = probe_table(None, part, adapter_instance=instance)
        except AdapterContractError as exc:
            logger.debug("Adapter cannot place stored spelling %r: %s", part, exc)
            return None
        if result.error is not None:
            logger.debug("Adapter cannot place stored spelling %r: %s", part, result.error)
            return None
        return result.key
    adapter_name = spelling_set.adapter_name
    if adapter_name is not None and adapter_defines_hook(adapter_name, "canonical_table_offline"):
        try:
            return canonical_table_or_none(adapter_name, part, spelling_set.options)
        except (AmbiguousTableError, AdapterContractError) as exc:
            logger.debug("Adapter %s cannot place stored spelling %r: %s", adapter_name, part, exc)
            return None
    return None


def _classify_table_part(
    part: str,
    canonical_table: str,
    spelling_set: set[str] | None,
    *,
    check_grammar: bool = True,
) -> tuple[bool, str | None, str | None]:
    """(is_old, unclassifiable_reason, grammar_refusal) for one stored part.

    A spelling the running adapter's quoted-identifier grammar
    refuses is always reported: it cannot match any table, so
    ignoring it could silently end a hold. ``check_grammar``
    is off only for a key recorded for another adapter, whose
    own grammar the caller checks instead.

    A spelling is old only on a positive claim: the adapter's
    canonical form for it is this table, or it is one of this
    table's declared spellings. A spelling the adapter places
    on another table is that table's key, never old by shared
    last part. A partial spelling places elsewhere only when
    the parts it wrote differ from the canonical table's last
    parts: ``RAW.ORDERS`` writes its schema, so it is that
    schema's table whatever the defaults fill in for the rest.
    Only a claim that differs from the canonical table solely
    in parts the defaults filled is dropped, because it
    cannot tell this table's key from another's. A partial
    spelling with no claim at all — no defaults to place it
    with — is placed against the canonical table's own
    parts, as the bare matcher resolves it: padded with the
    canonical's leading parts, a written part that differs
    in the adapter's canonical form is another table's key.
    Only when the adapter cannot place a spelling does the
    context-free fallback apply: a declared spelling is
    old, an authoritative set (aliases supplied) clears the
    rest, and otherwise a shared last part refuses, carrying
    the reason classification needs more information.
    Without a canonical hook, or without context, the
    fallback alone decides, exactly as before positive
    claims existed.
    """
    if check_grammar and isinstance(spelling_set, SpellingSet):
        grammar = grammar_refusal(spelling_set.adapter_name, part)
        if grammar is not None:
            return (True, None, grammar)
    if part == canonical_table:
        return (False, None, None)
    claim = _canonical_claim(spelling_set, part)
    if claim == canonical_table:
        return (True, None, None)
    if claim is not None:
        written = _spelling_parts(part)
        canonical_parts = _spelling_parts(canonical_table)
        if len(written) >= len(canonical_parts):
            return (False, None, None)
        claim_parts = _spelling_parts(claim)
        if len(claim_parts) >= len(written) and (
            claim_parts[-len(written) :] != canonical_parts[-len(written) :]
        ):
            return (False, None, None)
    member = spelling_set is not None and unquoted_spelling(part) in {
        unquoted_spelling(spelling) for spelling in spelling_set
    }
    reason = spelling_set.unclassifiable_reason if isinstance(spelling_set, SpellingSet) else None
    if member:
        return (True, reason, None)
    if spelling_set is not None and len(spelling_set) > 1:
        return (False, None, None)
    if (
        claim is None
        and isinstance(spelling_set, SpellingSet)
        and spelling_set.unclassifiable_reason is None
    ):
        written = _spelling_parts(part)
        canonical_parts = _spelling_parts(canonical_table)
        if len(written) < len(canonical_parts):
            padded = ".".join([*canonical_parts[: len(canonical_parts) - len(written)], *written])
            padded_claim = _canonical_claim(spelling_set, padded)
            if padded_claim is not None:
                padded_parts = _spelling_parts(padded_claim)
                if len(padded_parts) >= len(written) and (
                    padded_parts[-len(written) :] != canonical_parts[-len(written) :]
                ):
                    return (False, None, None)
    if is_unclassifiable_spelling(part, canonical_table):
        return (True, reason, None)
    return (False, None, None)


def is_old_spelling(table_part: str, canonical_table: str, spelling_set: set[str] | None) -> bool:
    """True when a table part is an old spelling of the canonical table.

    See ``_classify_table_part``: a spelling counts as old only
    when the adapter positively claims it for this table, or
    when it cannot be placed and the fallback refuses it.
    """
    return _classify_table_part(table_part, canonical_table, spelling_set)[0]


def store_evidence_reader(
    adapter: str | None,
    *,
    runs: Any = None,
    recommendations: Any = None,
    store_present: bool = True,
    known_tables: Collection[str] | None = None,
) -> Callable[[str], bool | None]:
    """Reader answering whether this adapter's store knows a table spelling.

    True when the store has a run or a recommendation row for
    that exact stored spelling; False when it has neither, or
    when there is no store at all; None (unknown, so no recorded
    adapter is honoured) when no reader was given or a read raises,
    except a newer run record, which propagates.

    Args:
        adapter: Adapter whose store rows count as evidence.
        runs: Run reader with ``latest_run``, or None.
        recommendations: Recommendation reader with
            ``recommendation_tables``, or None.
        store_present: False when there is no store at all.
        known_tables: Stored recommendation tables already read,
            replacing the ``recommendation_tables`` read, or None.

    Returns:
        A callable from table spelling to True, False, or None.
    """
    recommendation_tables: list[str] | None = (
        list(known_tables) if known_tables is not None else None
    )

    def evidence(table: str) -> bool | None:
        nonlocal recommendation_tables
        if not store_present:
            return False
        if not adapter or (runs is None and recommendations is None and known_tables is None):
            return None
        try:
            if runs is not None and runs.latest_run(adapter, table) is not None:
                return True
            if recommendation_tables is None and recommendations is not None:
                recommendation_tables = list(recommendations.recommendation_tables(adapter))
            if recommendation_tables is not None and table in recommendation_tables:
                return True
        except RunRecordTooNewError:
            raise
        except Exception as exc:  # noqa: BLE001 - an unreadable store is unknown evidence
            logger.debug("Store evidence for %r unreadable: %s", table, exc)
            return None
        return False

    return evidence


def decision_row_kind(rec: Any) -> str | None:
    """Detector kind for one decision row.

    Also used by the store planner in core/rekey.py; keep it when the tag rekey goes.

    None means the row holds no decision the detector flags: a
    proposed row with no live hold. Reopening a decision
    retires it to proposed, and the resolution path (retire,
    re-scan, re-record) relies on proposed rows being ignored.

    Args:
        rec: Recommendation row with ``state`` and ``events``.

    Returns:
        ``hold`` for a live hold, ``rejected`` for a rejection,
        ``approved`` for an approval or emission, or None for a
        proposed row with no live hold.
    """
    if live_keep_alive_hold(rec) is not None:
        return "hold"
    if rec.state == RecommendationState.PROPOSED:
        return None
    if rec.state == RecommendationState.REJECTED:
        return "rejected"
    return "approved"


def _standing_rejection(events: Any) -> Any:
    """Latest rejection that still protects, including beneath a live hold.

    A rejection superseded by a hold resumes when the hold
    lapses, so coverage reads it through ``reject_to_carry``
    rather than the operative rejection alone. An expired
    rejection protects nothing and reads as None.
    """
    rejection = reject_to_carry(events)
    if rejection is None or decision_expired(rejection.expires_at):
        return None
    return rejection


def decision_covers(target: Any, source: Any) -> bool:
    """True when the target's decision protects at least as long as the source's.

    Each protection kind is checked separately: the target's
    live hold must last at least as long as the source's live
    hold, and its rejection — including one that resumes when
    a hold lapses — at least as long as the source's rejection
    (no expiry beats any date). A source with no live
    protection (an approval, proposed, or expired) is covered
    by any target. Callers pass the latest generations, since
    readers read the latest.
    """
    source_hold = live_keep_alive_hold(source)
    if source_hold is not None:
        target_hold = live_keep_alive_hold(target)
        if target_hold is None or expiry_sort_key(target_hold.expires_at) < expiry_sort_key(
            source_hold.expires_at
        ):
            return False
    source_rejection = _standing_rejection(source.events)
    if source_rejection is not None:
        target_rejection = _standing_rejection(target.events)
        if target_rejection is None or expiry_sort_key(
            target_rejection.expires_at
        ) < expiry_sort_key(source_rejection.expires_at):
            return False
    return True


def find_old_decision_rows(
    canonical_table: str,
    recs: Any,
    *,
    spelling_set: set[str] | None,
) -> list[OldSpelling]:
    """Decision rows recorded under an old spelling of a table.

    Proposed rows do not block: reopening a decision retires
    it to proposed, and the resolution path (retire, re-scan,
    re-record) relies on proposed rows being ignored.
    Holds, rejections, approvals, and emitted rows do block:
    they are decisions under an old spelling (see
    ``is_old_spelling``).

    Args:
        canonical_table: Canonical table.
        recs: Recommendation rows.
        spelling_set: Lowercased spellings of the canonical table,
            carrying the adapter context when built by
            ``spelling_set_for_adapter``.

    Returns:
        Old spellings, in row order.
    """
    found: list[OldSpelling] = []
    classified: dict[str, tuple[bool, str | None, str | None]] = {}
    for rec in recs:
        if rec.table not in classified:
            classified[rec.table] = _classify_table_part(rec.table, canonical_table, spelling_set)
        is_old, unclassifiable_reason, grammar = classified[rec.table]
        if not is_old:
            continue
        kind = decision_row_kind(rec)
        if kind is None:
            continue
        reason = None
        events = getattr(rec, "events", None) or []
        if events and getattr(events[-1], "reason", None):
            reason = str(events[-1].reason)
        found.append(
            OldSpelling(
                table=rec.table,
                column=rec.column,
                key=f"{rec.table}.{rec.column}",
                kind=kind,
                reason=reason,
                unclassifiable_reason=unclassifiable_reason,
                grammar_refusal=grammar,
                grammar_adapter=(
                    spelling_set.adapter_name
                    if grammar is not None and isinstance(spelling_set, SpellingSet)
                    else None
                ),
            )
        )
    return found


def stale_table_for_adapter(
    adapter_name: str | None,
    table: str,
    options: Mapping[str, str | None] | None = None,
    adapter_instance: Any = None,
) -> tuple[bool, str | None, tuple[str, ...]]:
    """(is_stale, replacement, candidates) for a table spelling, via the adapter hook.

    A loaded adapter instance that defines the scan stale hook
    answers from its loaded state, so scan checks keep working
    when the run options name no manifest; otherwise the
    class-level hook answers from ``options``. (False, None, ())
    without either hook, and when the manifest is missing
    (staleness cannot be determined without it); an unreadable
    manifest propagates, like the spelling set.
    """
    try:
        if adapter_instance is not None:
            instance_result = adapter_scan_stale_table_replacement(adapter_instance, table)
            if instance_result is not None:
                return instance_result
        return stale_table_replacement(adapter_name, table, options)
    except ManifestRequiredError:
        return (False, None, ())


def stale_match_name_for(adapter_name: str | None, spelling: str) -> str:
    """Match name telling whether a stale key could belong to a table.

    The adapter's declared match name for the unquoted
    spelling (a versioned dbt ID matches by model name), or
    the unquoted last part when the adapter declares none.

    Args:
        adapter_name: Adapter name, or None.
        spelling: Stored table spelling.

    Returns:
        The match name.
    """
    unquoted = unquoted_spelling(spelling)
    return adapter_stale_match_name(adapter_name, unquoted) or unquoted.rsplit(".", 1)[-1]


class RecordedRelations(NamedTuple):
    """Recorded warehouse relations, for relating a stale key to the table read.

    A hold must never silently stop protecting a relation it
    protected: when the store recorded, for a stale key's
    table, a relation equal to the relation of the table being
    read, the key is relevant to that read. Both sides hold
    normalized relations (blank and unknown dropped, quotes
    stripped, lowercased); unknown never matches.

    Attributes:
        table: Normalized relations of the table being read.
        by_table: Normalized relations per stored table.
        latest_by_table: Newest parseable row creation time per
            stored table. Decision events do not count: a keep
            landing on a stale table does not make it current.
        source_time: Generation time of the source in use, or
            None when unknown.
    """

    table: frozenset[str]
    by_table: Mapping[str, frozenset[str]]
    latest_by_table: Mapping[str, str] = MappingProxyType({})
    source_time: str | None = None

    def related(self, table_part: str) -> bool:
        """True when the stored table shares a relation with the table read."""
        return bool(self.table & self.by_table.get(table_part, frozenset()))

    def behind(self, table_part: str) -> bool | None:
        """Whether the stale table's rows postdate the source, or None unknown.

        Unknown (no parseable row or source time) is for the
        caller to read as behind, so unknown direction still
        gets the update advice.
        """
        latest = _parsed_record_time(self.latest_by_table.get(table_part))
        source = _parsed_record_time(self.source_time)
        if latest is None or source is None:
            return None
        return latest > source


def _parsed_record_time(value: Any) -> datetime | None:
    """Aware datetime for an ISO time (naive meaning UTC), or None."""
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)


def source_time_for_adapter(
    adapter_name: str | None, options: Mapping[str, str | None] | None = None
) -> str | None:
    """Source generation time, or None unknown.

    The one place the accessor's contract error does not refuse
    on its own: a raising or malformed timestamp hook records
    unknown, which the direction rule reads as behind, and the
    relation-only item refuses anyway.
    """
    try:
        return adapter_source_generated_at(adapter_name, options)
    except AdapterContractError:
        return None


def _normalized_relations(values: Any) -> frozenset[str]:
    """Normalized relations from raw values, unknown dropped."""
    out: set[str] = set()
    for value in values:
        relation = normalized_place(value, None)[0]
        if relation is not None:
            out.add(unquoted_spelling(relation))
    return frozenset(out)


def build_recorded_relations(
    rows_by_table: Mapping[str, Any],
    table: str,
    extra_relations: Any = (),
    source_time: str | None = None,
) -> RecordedRelations:
    """Recorded relations from store rows plus the read table's extras.

    Every row counts, whatever its state; the read table's set
    is its own rows' relations plus the extras the caller
    contributes (the run record's relation, or the adapter's
    current relation at scan). Pure: it reads only its inputs.

    Args:
        rows_by_table: Store rows per stored table.
        table: Table being read.
        extra_relations: Extra relations of the table read.
        source_time: Generation time of the source in use, or None.

    Returns:
        Relations of the table read and per stored table.
    """
    by_table = {
        stored: _normalized_relations(getattr(row, "relation_name", None) for row in rows)
        for stored, rows in rows_by_table.items()
    }
    latest: dict[str, str] = {}
    for stored, rows in rows_by_table.items():
        timed = [
            (parsed, raw)
            for row in rows
            if isinstance((raw := getattr(row, "created_at", None)), str)
            and (parsed := _parsed_record_time(raw)) is not None
        ]
        if timed:
            latest[stored] = max(timed)[1]
    return RecordedRelations(
        table=by_table.get(table, frozenset()) | _normalized_relations(extra_relations),
        by_table=by_table,
        latest_by_table=latest,
        source_time=source_time,
    )


def _stale_relevant_to_table(
    adapter: str | None,
    table_part: str,
    replacement: str | None,
    table: str,
    candidates: tuple[str, ...] = (),
    relations: RecordedRelations | None = None,
) -> bool:
    """True when a stale key is relevant to the table being read.

    A stale key refuses only a table it could belong to: its
    replacement is that table, the table is one of its
    candidates, or its match name matches the table's match
    name. The match name comes from the adapter when it
    declares one (a versioned dbt ID matches by model name,
    never by version suffix), else the last dotted part. On
    top, the recorded-relation rule relates a stale table the
    store recorded under the read table's relation. Every
    other table reads past it (a rekey of that table fixes it),
    so one renamed model never blocks the whole file.
    """
    if replacement is not None and unquoted_spelling(replacement) == unquoted_spelling(table):
        return True
    if any(unquoted_spelling(candidate) == unquoted_spelling(table) for candidate in candidates):
        return True
    if relations is not None and relations.related(table_part):
        return True

    def match_name(spelling: str) -> str:
        unquoted = unquoted_spelling(spelling)
        return adapter_stale_match_name(adapter, unquoted) or unquoted.rsplit(".", 1)[-1]

    return match_name(table_part) == match_name(table)


def _related_by_relation_only(
    adapter: str | None,
    table_part: str,
    replacement: str | None,
    table: str | None,
    candidates: tuple[str, ...],
    relations: RecordedRelations | None,
) -> bool:
    """True when the relation rule alone made an item relevant to ``table``."""
    return (
        table is not None
        and relations is not None
        and relations.related(table_part)
        and not _stale_relevant_to_table(adapter, table_part, replacement, table, candidates)
    )


def _checkout_behind(related: bool, relations: RecordedRelations | None, table_part: str) -> bool:
    """True for a relation-only item behind the source, unknown included."""
    return related and relations is not None and relations.behind(table_part) is not False


def other_table_stale_decision_rows(
    recs: Any,
    *,
    adapter: str | None,
    options: Mapping[str, str | None] | None = None,
    table: str,
    adapter_instance: Any = None,
    relations: RecordedRelations | None = None,
) -> list[OldSpelling]:
    """Stale decision rows not relevant to ``table``, for the scan warning.

    Proposed rows never block, as in the refusal finder; live
    holds, rejections and approvals do. A scan reads past
    these rows and warns about each once, instead of dropping
    them silently until their own table is scanned.
    """
    return [
        item
        for item in find_stale_decision_rows(
            recs, adapter=adapter, options=options, adapter_instance=adapter_instance
        )
        if not _stale_relevant_to_table(
            adapter, item.table, item.replacement, table, item.candidates, relations
        )
    ]


def find_stale_decision_rows(
    recs: Any,
    *,
    adapter: str | None,
    options: Mapping[str, str | None] | None = None,
    table: str | None = None,
    adapter_instance: Any = None,
    relations: RecordedRelations | None = None,
) -> list[OldSpelling]:
    """Decision rows whose table is a stale spelling (renamed or deleted).

    Proposed rows do not block, as for old spellings. Live
    holds, rejections, and approvals do. With ``table``, only
    stale rows relevant to that table are returned.
    """
    found: list[OldSpelling] = []
    checked: dict[str, tuple[bool, str | None, tuple[str, ...]]] = {}
    for rec in recs:
        if rec.table not in checked:
            checked[rec.table] = stale_table_for_adapter(
                adapter, rec.table, options, adapter_instance=adapter_instance
            )
        is_stale, replacement, candidates = checked[rec.table]
        if not is_stale:
            continue
        if table is not None and not _stale_relevant_to_table(
            adapter, rec.table, replacement, table, candidates, relations
        ):
            continue
        if live_keep_alive_hold(rec) is not None:
            kind = "hold"
        elif rec.state == RecommendationState.PROPOSED:
            continue
        elif rec.state == RecommendationState.REJECTED:
            kind = "rejected"
        else:
            kind = "approved"
        reason = None
        events = getattr(rec, "events", None) or []
        if events and getattr(events[-1], "reason", None):
            reason = str(events[-1].reason)
        found.append(
            OldSpelling(
                table=rec.table,
                column=rec.column,
                key=f"{rec.table}.{rec.column}",
                kind=kind,
                reason=reason,
                stale=True,
                replacement=replacement,
                candidates=candidates,
                related_by_relation=(
                    related := _related_by_relation_only(
                        adapter, rec.table, replacement, table, candidates, relations
                    )
                ),
                checkout_behind=_checkout_behind(related, relations, rec.table),
            )
        )
    return found


class RekeyRow(NamedTuple):
    """One generation of a rekey group, as planned.

    The pair is the proof of freshness the apply re-checks: a
    decision landing after planning changes a row's last event
    seq (or adds or removes a generation), and the group then
    reports ``changed`` instead of moving a decision nobody
    planned to move.

    Attributes:
        rec_id: Store row id.
        last_event_seq: Seq of the row's last event, or None
            when the row has no events.
    """

    rec_id: str
    last_event_seq: int | None


class RekeyItem(NamedTuple):
    """One stored item to move from a non-canonical spelling to its canonical key.

    Also used by the store planner in core/rekey.py; keep it when the tag rekey goes.

    Store items cover a whole (table, column) group: every
    generation moves, retires, or stays together.

    Attributes:
        table: Source spelling the item sits under.
        column: Column the item protects.
        kind: ``tag`` for a file tag; for a store group, the
            latest generation's kind, by its state first:
            ``emitted`` for an emitted row, ``approved`` for an
            approval (even over a live hold), ``hold`` for a live
            hold decision, ``rejected`` for a rejection,
            ``proposed`` when the latest holds no decision.
        source: ``tag`` for a file tag, ``store`` for a decision group.
        target: Canonical table, or None when the item cannot be mapped.
        status: ``move`` (re-key keeping the decision; an emitted
            row stays emitted), ``reset`` (an approval moves as
            proposed: never carried), ``merge`` (the target holds
            only a proposal: the source's standing decision is
            carried onto it and the source rows retire, their
            history kept),
            ``subsumed`` (the target protects the column at
            least as long: its live hold lasts at least as long
            as the source's live hold and its rejection,
            including one that resumes when a hold lapses, at
            least as long as the source's rejection, no
            expiry counting as longest, and a source with
            neither is subsumed by any target: the source rows
            retire to proposed, their history kept), ``conflict``
            (the target holds a different or shorter decision:
            leave unchanged), ``changed`` (the group changed
            since planning: leave unchanged), ``ambiguous``
            (several tables match: pass ``--from``/``--to``),
            ``unmappable`` (no table matches: pass ``--from``/``--to``),
            ``unclassifiable`` (no manifest to map with),
            ``unowned`` (a tag spelling reaching the target only
            through defaults or a partial name: listed with its
            explicit mapping, not moved), ``claimed`` (a tag
            spelling another adapter claims as its own canonical
            key that does not hold for the target here: listed
            with its explicit mapping, not moved), ``copy`` (a
            claimed tag spelling that is the target's declared
            alias: its entries are copied to the target key, and
            the other adapter's key stays), ``covered`` (a
            claimed spelling planned for a copy whose entries
            an equal entry on the target already carries after
            this run's moves and earlier copies, so nothing is
            copied and the other adapter's key stays),
            ``stale_copy`` (a copied entry whose source no
            longer carries it: reported, left unchanged,
            still holding), ``foreign`` (entries recorded for
            another adapter, with nothing saying the key is
            this adapter's too: reported, left in place).
        candidates: Candidate canonical tables for an ambiguous item.
        rows: Every generation of a store group, in generation
            order; empty for a tag item.
        stale: True on an ``ambiguous`` or ``unmappable``
            item whose spelling is stale (absent from the
            manifest): it may be another adapter's or another
            project's key, so its explicit mapping is printed
            commented, never ready to run.
        adapters: Other adapters recorded on the entries a
            ``foreign`` item leaves in place, or on the entries
            a ``copy`` item copies; empty otherwise.
    """

    table: str
    column: str
    kind: str
    source: str
    target: str | None
    status: str
    candidates: tuple[str, ...] = ()
    rows: tuple[RekeyRow, ...] = ()
    stale: bool = False
    adapters: tuple[str, ...] = ()
    # For a store ``merge``: the carried decision actions, oldest first.
    carried: tuple[str, ...] = ()
    emission_not_carried: bool = False


class RekeyNeedsInformationError(DataPruneError):
    """Rekey cannot tell stale spellings from current ones without more information.

    Raised when the adapter's stale hook needs information the
    run was not given (a manifest): planning further would
    silently leave stale keys behind, so the whole rekey
    refuses instead of reporting nothing to do.
    """


def classify_spelling(
    adapter_name: str | None,
    spelling: str,
    options: Mapping[str, str | None] | None = None,
    role: Literal["input", "probe"] = "probe",
) -> tuple[str, str | None, tuple[str, ...]]:
    """Map one stored table spelling to its canonical key.

    Stale is checked first: a node-ID-shaped spelling absent from
    the manifest is stale (or ambiguous/unmappable), never an old
    spelling, so one item never lists twice. A stale spelling
    with candidates but no single replacement is
    ``stale_ambiguous``, distinct from a canonical-alias
    ambiguity: it may be another adapter's or another
    project's key, so it gets no ready-to-run mapping.
    Otherwise the spelling canonicalizes through the adapter: a
    canonical spelling maps to itself, an old spelling to its
    canonical table, an ambiguous one lists its candidates, a
    spelling needing a manifest is unclassifiable, and a
    spelling the adapter cannot resolve belongs to another
    adapter (or to no table) and is out of scope.

    Args:
        adapter_name: Adapter name, or None.
        spelling: Stored table spelling.
        options: Adapter options, or None.
        role: ``probe`` for stored spellings, ``input`` for typed names.

    Returns:
        (status, target or None, candidates): status is
        ``canonical``, ``old``, ``stale``, ``ambiguous``,
        ``stale_ambiguous``, ``unmappable``,
        ``unclassifiable`` or ``other``.

    Raises:
        RekeyNeedsInformationError: The stale hook needs more
            information (a manifest) to tell stale spellings
            from current ones.
    """
    if adapter_name is None:
        return ("other", None, ())
    result = probe_table(adapter_name, spelling, options, check_stale=True)
    if role == "input" and isinstance(result.error, ValueError):
        raise result.error
    return (result.status, result.key, result.candidates)


def _quoted_claimed_classification(
    adapter_name: str | None,
    spelling: str,
    options: Mapping[str, str | None] | None,
    role: Literal["input", "probe"] = "probe",
) -> tuple[str, str | None, tuple[str, ...]] | None:
    """Classification of a quoted spelling's unquoted form, when claimed.

    A quoted spelling this adapter cannot place (``other``)
    but another adapter claims as its own key would
    otherwise dead-end: the detector refuses it by its
    unquoted match, and rekey plans nothing. When the
    unquoted form classifies ``old`` or ``canonical``, that
    classification is the remedy's target.

    Returns:
        (status, target, claimed_by), or None when the
        spelling is not a quoted claimed ``other``.
    """

    def classify(name: str) -> tuple[str, str | None, tuple[str, ...]]:
        return classify_spelling(adapter_name, name, options, role=role)

    status, _target, _candidates = classify(spelling)
    if status != "other":
        return None
    if not any(part[:1] in ('"', "`", "[") for part in _spelling_parts(spelling)):
        return None
    claimed_by = _claimed_by_other_adapter(adapter_name, spelling)
    if not claimed_by:
        return None
    unquoted_status, unquoted_target, _c = classify(unquoted_spelling(spelling))
    if unquoted_status not in ("old", "canonical") or unquoted_target is None:
        return None
    return (unquoted_status, unquoted_target, claimed_by)


def _declared_alias_target(
    adapter_name: str | None,
    part: str,
    table: str,
    options: Mapping[str, str | None] | None,
    cache: dict[str, Any],
) -> bool:
    """True when ``part`` is a declared alias of ``table`` the adapter places nowhere.

    Only for an adapter with no canonical-name hook: one with a
    hook already places its own spellings, and a spelling it
    does not place is not this table's. The alias set must be
    authoritative (no unclassifiable reason), and a malformed
    alias answer reads as "no alias" here: the detectors still
    refuse it. Never the shared-last-part fallback, so nothing
    moves on a guess.

    Args:
        adapter_name: Adapter name, or None.
        part: Stored table spelling.
        table: Canonical table the rekey is scoped to.
        options: Offline hook options, or None.
        cache: Spelling sets per table, filled in place.

    Returns:
        True when the rekey may map ``part`` to ``table``.
    """
    if adapter_defines_hook(adapter_name, "canonical_table_offline") or adapter_defines_hook(
        adapter_name, "canonical_table"
    ):
        return False
    if table not in cache:
        try:
            cache[table] = spelling_set_for_adapter(adapter_name, table, options=options)
        except AdapterContractError as exc:
            logger.debug("Declared-alias check cannot read aliases: %s", exc)
            return False
    spelling_set = cache[table]
    return (
        spelling_set.unclassifiable_reason is None
        and unquoted_spelling(part) != unquoted_spelling(table)
        and unquoted_spelling(part) in {unquoted_spelling(x) for x in spelling_set}
        and _canonical_claim(spelling_set, part) is None
    )


def _validate_explicit_mapping(
    adapter_name: str | None,
    explicit: tuple[str, str],
    options: Mapping[str, str | None] | None,
) -> None:
    """Validate an explicit (old, new) mapping, or raise ValueError.

    Also used by the store planner in core/rekey.py; keep it when the tag rekey goes.

    A source the adapter's quoted-identifier grammar refuses
    maps only explicitly: the operator asserts the target,
    which must still be canonical.
    """
    old, new = explicit
    if grammar_refusal(adapter_name, old) is not None:
        status, target = "grammar", None
    else:
        status, target, _candidates = classify_spelling(adapter_name, old, options, role="input")
    if status == "other":
        quoted = _quoted_claimed_classification(adapter_name, old, options, role="input")
        if quoted is not None:
            # The quoted form is itself non-canonical: its
            # unquoted target is the table it names.
            status, target = "old", quoted[1]
    if status == "canonical":
        raise ValueError(
            f"cannot rekey {old!r}: it is already a canonical table; "
            "rekey only moves non-canonical spellings"
        )
    if status == "other":
        raise ValueError(
            f"cannot rekey {old!r}: it is not a spelling of adapter {adapter_name or ''}"
        )
    to_status, to_target, _to_candidates = classify_spelling(
        adapter_name, new, options, role="input"
    )
    if to_status != "canonical":
        canonical = f" The canonical spelling is {to_target!r}." if to_target else ""
        raise ValueError(
            f"cannot rekey to {new!r}: it is not a canonical table.{canonical} "
            "rekey --to must name the canonical table a scan matches, "
            "or holds move to a key no scan matches"
        )
    if status == "old" and target is not None and target != new:
        raise ValueError(
            f"cannot rekey {old!r} to {new!r}: adapter {adapter_name or ''} "
            f"places it at {target!r}; rekey maps a spelling only to the "
            "table it names"
        )


def _rekey_classify(
    classified: dict[str, tuple[str, str | None, tuple[str, ...]]],
    adapter_name: str | None,
    spelling: str,
    options: Mapping[str, str | None] | None,
    table: str | None = None,
    cache: dict[str, Any] | None = None,
) -> tuple[str, str | None, tuple[str, ...]]:
    """Classify one spelling, memoizing the adapter's answer by spelling.

    Also used by the store planner in core/rekey.py; keep it when the tag rekey goes.

    With a scope ``table``, a spelling the adapter reads as its
    own (``canonical``) or cannot place (``other``) is an old
    spelling of that table when the table declares it
    (``_declared_alias_target``). The override is applied on
    every read, never memoized, so a lookup without a scope
    cannot hide it.
    """
    if spelling not in classified:
        classified[spelling] = classify_spelling(adapter_name, spelling, options)
    result = classified[spelling]
    if (
        result[0] in ("canonical", "other")
        and table is not None
        and _declared_alias_target(
            adapter_name, spelling, table, options, cache if cache is not None else {}
        )
    ):
        return ("old", table, ())
    return result


def _rekey_target_for(
    spelling: str,
    explicit: tuple[str, str] | None,
    classified: dict[str, tuple[str, str | None, tuple[str, ...]]],
    adapter_name: str | None,
    options: Mapping[str, str | None] | None,
    table: str | None = None,
    cache: dict[str, Any] | None = None,
) -> tuple[str | None, str, tuple[str, ...]]:
    """Resolve a spelling to its rekey target and status.

    Also used by the store planner in core/rekey.py; keep it when the tag rekey goes.
    """
    if explicit is not None and spelling == explicit[0]:
        return (explicit[1], "move", ())
    status, target, candidates = _rekey_classify(
        classified, adapter_name, spelling, options, table, cache
    )
    if status in ("old", "stale"):
        return (target, "move", candidates)
    if status in ("ambiguous", "stale_ambiguous"):
        return (None, "ambiguous", candidates)
    if status == "unmappable":
        return (None, "unmappable", ())
    if status == "unclassifiable":
        return (None, "unclassifiable", ())
    return (None, "skip", ())


def _rekey_in_scope(
    spelling: str,
    status: str,
    candidates: tuple[str, ...],
    table: str | None,
) -> bool:
    """Whether an unmappable item belongs to the --table scope.

    Also used by the store planner in core/rekey.py; keep it when the tag rekey goes.
    """
    if table is None:
        return True
    if status == "ambiguous":
        return table in candidates
    # Unmappable/unclassifiable items have no known target:
    # scope by the shared last part, the detector's rule.
    return (
        unquoted_spelling(spelling).rsplit(".", 1)[-1]
        == unquoted_spelling(table).rsplit(".", 1)[-1]
    )


def _claimed_by_other_adapter(adapter_name: str | None, spelling: str) -> tuple[str, ...]:
    """Names of other adapters claiming a spelling as their own canonical key.

    Claimed means its offline canonical form, with no options,
    is the spelling itself: the spelling already is that
    adapter's key, so this adapter must not move it. An
    ambiguous answer counts as claimed (the spelling names
    that adapter's tables, and guessing would move a hold).
    A malformed answer or a raising hook reads as "not
    claimed", logged at debug level: another adapter's hook
    failure on a foreign spelling is never an error here. An
    empty tuple means no other adapter claims the spelling.
    """
    self_key = normalize_adapter_key(adapter_name) if adapter_name is not None else None
    names: list[str] = []
    for other in claim_probe_adapters(running=adapter_name):
        if self_key is not None and normalize_adapter_key(other) == self_key:
            continue
        try:
            claimed = canonical_table_or_none(other, spelling, None)
        except AmbiguousTableError:
            names.append(other)
            continue
        except AdapterContractError as exc:
            logger.debug("Adapter %s cannot place spelling %r: %s", other, spelling, exc)
            continue
        if claimed == spelling:
            names.append(other)
    return tuple(names)


def rekey_group_proof(group: list[Any]) -> tuple[RekeyRow, ...]:
    """Freshness proof for a rekey group, built the same way at plan and apply.

    Also used by the store planner in core/rekey.py; keep it when the tag rekey goes.

    Args:
        group: Recommendation rows of one (table, column) group,
            in generation order.

    Returns:
        One ``RekeyRow`` per generation: the row id with the seq
        of its last event, or None when the row has no events.
    """
    proof: list[RekeyRow] = []
    for rec in group:
        events = getattr(rec, "events", None) or []
        proof.append(
            RekeyRow(
                rec_id=getattr(rec, "id", None) or "",
                last_event_seq=events[-1].seq if events else None,
            )
        )
    return tuple(proof)


@dataclass(frozen=True)
class RemedyContext:
    """The sources a printed command must carry to act where the run acted.

    Built by :func:`remedy_context` from each value's source, never
    from its name: a value the user gave by flag or environment
    variable prints as that flag, exactly as given; a value read from
    the config file is reproduced by ``--config``; an auto-discovered
    config and every default print nothing.

    Attributes:
        config: The config file the user named, or None.
        store: The store the user named by flag or environment, or None.
        adapter: The adapter the command is scoped to, or None.
    """

    config: str | None = None
    store: str | None = None
    adapter: str | None = None
    adapter_options: tuple[str, ...] = ()


def remedy_adapter_options(
    adapter: str | None, flags: Mapping[str, str], environ: Mapping[str, str] | None = None
) -> tuple[str, ...]:
    """Flag/env non-secret offline options exactly as given.

    Config rides on ``--config``; defaults and secrets never print.

    Args:
        adapter: Adapter name.
        flags: Flag options.
        environ: Environment, or None.

    Returns:
        ``key=value`` options.
    """
    environ = os.environ if environ is None else environ
    result = []
    for spec in adapter_option_specs(adapter):
        if spec.offline_key is None:
            continue
        key = next((k for k in (spec.key, spec.offline_key) if k in flags), None)
        value = (
            flags[key]
            if key
            else next((environ[e] for e in spec.env if environ.get(e, "").strip()), None)
        )
        key = key or spec.key
        if value is not None and not option_is_secret(spec, key, value):
            result.append(f"{key}={value}")
    return tuple(result)


def remedy_context(
    *,
    config: str | None = None,
    store: str | None = None,
    store_source: str | None = None,
    adapter: str | None = None,
    adapter_options: tuple[str, ...] = (),
) -> RemedyContext:
    """The remedy context for one command, by source.

    Args:
        config: The config the user named (``--config``), or None
            when it was auto-discovered: callers never pass a
            discovered config, whatever its name.
        store: The resolved store path, as given.
        store_source: Where the store came from: printed only for
            ``flag`` and ``environment``.
        adapter: The adapter the printed command is scoped to, or None.
        adapter_options: Flag/env offline options.

    Returns:
        The context.
    """
    return RemedyContext(
        config=config,
        store=store if store_source in ("flag", "environment") else None,
        adapter=adapter,
        adapter_options=adapter_options,
    )


def rekey_command(
    *,
    adapter: str | None = None,
    adapter_options: Sequence[str] = (),
    table: str | None = None,
    from_table: str | None = None,
    to_table: str | None = None,
    dry_run: bool = False,
    store_path: str | None = None,
    config: str | None = None,
) -> str:
    """One `hold rekey` command line, through the shared command helper.

    Used by the old-spelling refusals: every rekey a refusal prints
    is a store remedy.
    """
    args: list[str] = ["rekey"]
    if adapter:
        args += ["--adapter", adapter]
    for option in adapter_options:
        args += ["--adapter-option", option]
    if table:
        args += ["--table", table]
    if from_table is not None and to_table is not None:
        args += ["--from", from_table, "--to", to_table]
    if dry_run:
        args.append("--dry-run")
    if store_path:
        args += ["--store", store_path]
    return cli_command(*args, config=config, group="hold")


def _quoted(value: str) -> str:
    """Shell-quoted value for a printed command."""
    return shlex.quote(escape_comment_text(value))


def remedy_args(remedy: RemedyContext | None) -> tuple[str, ...]:
    """Store/config argv for a printed remedy command.

    The same sources other printed remedies carry: ``--store``
    when the store came from the flag or environment, ``--config``
    when it came from the config flag. None prints no args.

    Args:
        remedy: The run's remedy context, or None.

    Returns:
        Raw argv pieces, quoted by the caller that renders them.
    """
    if remedy is None:
        return ()
    args: list[str] = []
    if remedy.store:
        args += ["--store", remedy.store]
    if remedy.config:
        args += ["--config", remedy.config]
    return tuple(args)


def cli_command(*args: str, config: str | None = None, group: str | None = None) -> str:
    """One `dataprune` command line, built from raw argv.

    Every printed command goes through here, so the shape cannot
    drift: ``--config`` comes after the command's own flags, since
    it is an option of the command (a top-level command or a
    group's subcommand), not of the group. ``args`` are the raw
    command and flags after ``dataprune`` (for a group, the
    subcommand first, then its flags): each argument is quoted as
    needed, so no caller can forget to quote a hostile name. The
    line is printed plainly, with no backslash doubling, so it
    pastes back to the exact argv; a table or column value that
    cannot copy exactly becomes a placeholder instead.

    Args:
        args: Raw command and flags after ``dataprune``.
        config: Config file, or None.
        group: Click group name (``hold``), or None.

    Returns:
        One command line.
    """
    argv = ["dataprune"]
    if group is not None:
        argv.append(group)
    argv += list(args)
    if config is not None:
        argv += ["--config", config]
    return shell_command(substitute_placeholders(argv))


def _shared_recorded_relation(relations: RecordedRelations | None, table: str) -> str | None:
    """One shared normalized relation for a stale table, or None."""
    if relations is None:
        return None
    shared = sorted(relations.table & relations.by_table.get(table, frozenset()))
    return shared[0] if shared else None


def _grammar_refusal_lines(
    adapter_name: str | None,
    canonical_table: str,
    items: list[OldSpelling],
    *,
    store_path: str | None,
    config: str | None,
    adapter_options: tuple[str, ...] = (),
) -> list[str]:
    """Refusal lines for stored keys an identifier grammar refuses.

    Each stored decision is named with the adapter and reason
    that refused it and a repair that keeps protection first:
    move it with an explicit rekey when this adapter knows the
    target. A key for another table, or one read under its own
    refused spelling, gets no invented target.
    """
    lines = [
        "Refusing: stored holds or decisions whose keys the identifier "
        "grammar refuses — a refused key cannot hold a column, so it is "
        "never ignored."
    ]
    target_known = grammar_refusal(adapter_name, canonical_table) is None
    for item in items:
        verb = {"tag": "Tag", "hold": "Hold", "rejected": "Rejection", "approved": "Approval"}.get(
            item.kind, item.kind
        )
        grammar_adapter = item.grammar_adapter or adapter_name or ""
        lines.append(
            f"  {verb} {_quoted(f'{item.table}.{item.column}')}: adapter "
            f"{_quoted(grammar_adapter)} identifier grammar refuses it: "
            f"{escape_comment_text(item.grammar_refusal or '')}"
        )
        relevant = (
            target_known
            and item.table != canonical_table
            and _refused_spelling_could_apply(item.table, canonical_table)
        )
        rekey = (
            rekey_command(
                adapter=adapter_name,
                from_table=item.table,
                to_table=canonical_table,
                store_path=store_path,
                config=config,
                adapter_options=adapter_options,
            )
            if relevant and grammar_adapter == adapter_name
            else None
        )
        lines.append(
            f"  Rekey it explicitly with `{rekey}`."
            if rekey
            else "  Rekey it explicitly to the table's correct spelling."
        )
    return lines


def old_spelling_refusal_message(
    adapter_name: str | None,
    canonical_table: str,
    old: list[OldSpelling],
    *,
    store_path: str | None = None,
    config: str | None = None,
    options: Mapping[str, str | None] | None = None,
    relations: RecordedRelations | None = None,
    adapter_options: tuple[str, ...] = (),
) -> str:
    """Refusal naming old spellings, with the one rekey remedy.

    The remedy is a single ``hold rekey`` line for the
    table: rekey moves every item in place, so no hold or
    decision is retired before its replacement is recorded,
    and a failure partway leaves every column protected.
    Items needing an explicit mapping (ambiguous, unmappable)
    are listed by the rekey plan, not here: preview with
    ``--dry-run``. Every command carries the flags the
    operator ran with (``--store``, ``--config``),
    so it fixes the same state. When the
    caller passes its resolved options, the adapter's
    offline-source note (the default manifest it fell back
    to) is named before the remedy, so a refusal caused by
    another project's manifest says which manifest was used.
    Items relevant only through the recorded relation print
    only a preview of their explicit mapping, in either
    direction: a time check cannot settle direction, since
    regenerating a manifest resets its time. The table-scoped
    rekey does not find them, so when every item is
    relation-only the scoped lines are left out. Behind or
    unknown direction adds update advice before the preview.

    Args:
        adapter_name: Adapter name, or None.
        canonical_table: Canonical table.
        old: Old spellings found.
        store_path: Store for decision commands, or None.
        config: Config file for every command, or None.
        options: Resolved adapter options, or None to name no
            source.
        relations: Recorded relations naming the shared
            relation, or None.
        adapter_options: Flag/env offline options.

    Returns:
        Refusal message.

    Raises:
        AdapterContractError: The adapter's source-note hook
            failed; callers refuse with its words.
    """
    adapter = adapter_name or ""
    grammar = [item for item in old if item.grammar_refusal is not None]
    old = [item for item in old if item.grammar_refusal is None]
    lines = (
        _grammar_refusal_lines(
            adapter_name,
            canonical_table,
            grammar,
            store_path=store_path,
            config=config,
            adapter_options=adapter_options,
        )
        if grammar
        else []
    )
    if not old:
        return "\n".join(lines)
    stale = any(item.stale for item in old)
    lines.append(
        "Refusing: holds or decisions under "
        f"{'old or stale' if stale else 'old'} spellings of table "
        f"{_quoted(canonical_table)} — each table has exactly one key."
    )
    for item in old:
        verb = {"tag": "Tag", "hold": "Hold", "rejected": "Rejection", "approved": "Approval"}.get(
            item.kind, item.kind
        )
        shown = _quoted(f"{item.table}.{item.column}")
        if item.stale:
            lines.append(f"  Stale {verb} {shown}")
        else:
            lines.append(f"  {verb} {shown}")
    unclassifiable = list(
        dict.fromkeys(item.unclassifiable_reason for item in old if item.unclassifiable_reason)
    )
    if unclassifiable:
        lines.append(
            "Some spellings cannot be classified without more information: "
            + "; ".join(escape_comment_text(reason) for reason in unclassifiable)
        )
    note = (
        f" {placeholder_exact_note('Table', canonical_table)}"
        if needs_reveal(canonical_table)
        else ""
    )
    if options is not None:
        source_note = adapter_offline_source_note(adapter_name, options)
        if source_note:
            lines.append(escape_comment_text(source_note))
    by_relation: dict[str, OldSpelling] = {}
    for item in old:
        if item.related_by_relation and item.table not in by_relation:
            by_relation[item.table] = item
    for from_table, item in by_relation.items():
        shared = _shared_recorded_relation(relations, from_table)
        if shared is not None:
            lines.append(
                f"  {_quoted(from_table)} shares recorded relation {_quoted(shared)} "
                f"with {_quoted(canonical_table)}; the table-scoped rekey does not find it."
            )
        else:
            lines.append(
                f"  {_quoted(from_table)} relates to {_quoted(canonical_table)} "
                "through a shared recorded relation; the table-scoped rekey does not find it."
            )
        if item.checkout_behind:
            if relations is None or relations.behind(from_table) is None:
                lines.append(
                    f"The store's records for {_quoted(from_table)} cannot be "
                    "ordered against this checkout's manifest (its generation "
                    "time or the records' times are unknown); it may be "
                    "outdated. Update or regenerate it before confirming."
                )
            else:
                generated = escape_comment_text(relations.source_time or "")
                lines.append(
                    f"The store recorded {_quoted(from_table)} after this "
                    f"checkout's manifest was generated ({generated}): this "
                    "checkout's manifest may be outdated. Update or "
                    "regenerate it before confirming."
                )
        move_note = "".join(
            f" {placeholder_exact_note('Table', value)}"
            for value in (from_table, canonical_table)
            if needs_reveal(value)
        )
        lines.append(
            "Preview the move with: "
            + "`"
            + rekey_command(
                adapter=adapter or None,
                from_table=from_table,
                to_table=canonical_table,
                dry_run=True,
                store_path=store_path,
                config=config,
                adapter_options=adapter_options,
            )
            + "`"
            + move_note
        )
        lines.append(
            f"Confirm {_quoted(canonical_table)} is the current name in your "
            "project's manifest, then run the same command without --dry-run."
        )
    if old and all(item.related_by_relation for item in old):
        return "\n".join(lines)
    lines.append(
        "Fix with: "
        + "`"
        + rekey_command(
            adapter=adapter or None,
            table=canonical_table,
            store_path=store_path,
            config=config,
            adapter_options=adapter_options,
        )
        + "`"
        + note
    )
    lines.append(
        "Preview the plan first with: "
        + "`"
        + rekey_command(
            adapter=adapter or None,
            table=canonical_table,
            dry_run=True,
            store_path=store_path,
            config=config,
            adapter_options=adapter_options,
        )
        + "`"
        + note
    )
    return "\n".join(lines)


def _exact_notes(table: str, column: str) -> str:
    """Exact notes for placeholdered lift-hint values, or "" when none."""
    notes = []
    if needs_reveal(table):
        notes.append(placeholder_exact_note("Table", table))
    if needs_reveal(column):
        notes.append(placeholder_exact_note("Column", column))
    return f" {' '.join(notes)}" if notes else ""


def canonical_table_for_adapter(
    adapter_name: str, table: str, options: Mapping[str, str | None] | None = None
) -> str:
    """Canonicalize a table via the adapter's offline hook; others untouched.

    Delegates to the adapter class's ``canonical_table_offline(table,
    options)`` hook. Tracking, the store and tags key on the canonical
    form so holds and decisions apply regardless of spelling.
    Database/schema defaults come from ``options`` first, then the
    adapter's environment defaults inside the hook; no connection is
    opened. Scans prefer the adapter instance's own canonical_table.
    Adapters without the hook return ``table`` unchanged.

    Args:
        adapter_name: Adapter name.
        table: Table to canonicalize.
        options: Adapter options, or None.

    Returns:
        Canonical table.
    """
    key = resolve_table(adapter_name, table, options).key
    if key is None:
        # Offline hooks never decline (the accessor refuses a None
        # answer); refuse rather than fall back to the typed name.
        raise AdapterError(
            f"Adapter {adapter_name!r} did not place table {table!r}; refusing to use it unplaced"
        )
    return key


def canonical_table_or_none(
    adapter_name: str, table: str, options: Mapping[str, str | None] | None = None
) -> str | None:
    """Canonical table, or None when this adapter cannot canonicalize it.

    A malformed hook raises AdapterContractError (fail-closed), and
    an ambiguous name raises AmbiguousTableError: ambiguity is
    never "not this adapter's spelling". Any other hook failure
    means "not this adapter's spelling".

    Args:
        adapter_name: Adapter name.
        table: Table to canonicalize.
        options: Adapter options, or None.

    Returns:
        Canonical table, or None.
    """
    try:
        result = probe_table(adapter_name, table, options)
    except AdapterContractError:
        raise
    except Exception as exc:
        logger.debug("Adapter %s cannot canonicalize %r: %s", adapter_name, table, exc)
        return None
    if result.status == "ambiguous" and result.error is not None:
        raise result.error
    if result.status in ("canonical", "old"):
        return result.key
    logger.debug("Adapter %s cannot canonicalize %r: %s", adapter_name, table, result.error)
    return None


def lift_hint(
    table: str,
    column: str,
    ctx: RemedyContext | str,
    config: str | None = None,
    *,
    adapter: str | None = None,
) -> str:
    """`hold remove` command for notes, carrying the run's sources."""
    if isinstance(ctx, str):
        ctx = RemedyContext(config=config, store=ctx, adapter=adapter)
    # A store from the config or the default resolves the same way when
    # the command is pasted, so only a named store prints.
    store = ctx.store
    args = [
        "remove",
        "--table",
        table,
        "--column",
        column,
        *(["--store", store] if store else []),
        *(["--adapter", ctx.adapter] if ctx.adapter else []),
        "--reason",
        "<why>",
    ]
    command = cli_command(*args, group="hold", config=ctx.config)
    return f"`{command}`{_exact_notes(table, column)}"
