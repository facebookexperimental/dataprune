# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Notifier discovery: entry points plus the built-ins."""

from __future__ import annotations

import warnings
from importlib.metadata import entry_points

from pydantic import BaseModel

from dataprune.notifiers.protocol import (
    _BUILTIN_ENTRIES,
    _NOTIFIER_REGISTRY,
    BUILTIN_NOTIFIER_TYPES,
    NOTIFIER_REGISTRY,
    EmptyNotifierOptions,
    NotifierApiVersionError,
    NotifierDiscoveryWarning,
    NotifierEntry,
    _drop_non_builtin_notifiers,
    _register_notifier,
)

ENTRY_POINT_GROUP = "dataprune.notifiers"


def _resolve_entry(loaded: object) -> NotifierEntry | None:
    """An entry-point value as an entry: a factory, or a (factory, options model) pair."""
    if callable(loaded):
        return NotifierEntry(factory=loaded, options_model=EmptyNotifierOptions)
    if (
        isinstance(loaded, tuple)
        and len(loaded) == 2
        and callable(loaded[0])
        and isinstance(loaded[1], type)
        and issubclass(loaded[1], BaseModel)
    ):
        return NotifierEntry(factory=loaded[0], options_model=loaded[1])
    return None


def discover_notifiers() -> list[tuple[str, NotifierEntry]]:
    """Notifier entries from the ``dataprune.notifiers`` entry-point group.

    Returns (entry-point name, entry) pairs in entry-point order.
    A name may appear twice when two distributions declare it; the
    merge step resolves duplicates. Names are normalized (stripped,
    lowercased) by the merge step. An entry point that fails to load,
    or does not resolve to a callable factory or a (factory, options
    model) pair, is skipped with a warning, never a crash. A blank
    name is skipped without loading: it can never be addressed. A
    plugin that exits at import is skipped like any other load
    failure; KeyboardInterrupt still propagates.
    """
    discovered: list[tuple[str, NotifierEntry]] = []
    for entry_point in entry_points(group=ENTRY_POINT_GROUP):
        key = entry_point.name.strip().lower()
        if not key:
            warnings.warn(
                f"Ignoring notifier entry point {entry_point.name!r}: blank name",
                NotifierDiscoveryWarning,
                stacklevel=2,
            )
            continue
        try:
            loaded = entry_point.load()
        except (Exception, SystemExit) as exc:
            reason = str(exc)
            warnings.warn(
                f"Ignoring notifier entry point {entry_point.name!r}: {reason}",
                NotifierDiscoveryWarning,
                stacklevel=2,
            )
            continue
        entry = _resolve_entry(loaded)
        if entry is None:
            warnings.warn(
                f"Ignoring notifier entry point {entry_point.name!r}: "
                "not a callable factory or a (factory, options model) pair",
                NotifierDiscoveryWarning,
                stacklevel=2,
            )
            continue
        discovered.append((entry_point.name, entry))
    return discovered


# Registration runs once per process: the CLI registers eagerly at
# startup (routing warnings to its warning output), and get_notifier
# registers lazily for library callers. Either path alone discovers.
_DISCOVERED = False


def register_discovered_notifiers() -> None:
    """Register discovered notifier entries. Built-ins win.

    Runs once per process. When two or more distinct entries claim
    one normalized name, every claimant is rejected as ambiguous, so
    the winner never depends on entry-point order; repeated
    references to the same entry are not ambiguous. One factory
    claimed with different options models is ambiguous too: the two
    registrations would validate settings differently. A name a
    built-in owns is never ambiguous: the built-in keeps winning,
    and each third-party claimant is skipped with the built-in
    warning. An entry point resolving to the already-registered
    entry is a silent no-op.
    """
    global _DISCOVERED
    if _DISCOVERED:
        return
    _DISCOVERED = True
    # Drop anything written during plugin import before loading
    # entry points, so it cannot claim a built-in or win a name.
    dropped = _drop_non_builtin_notifiers()
    # Loading entry points imports plugins, which may write into
    # the registry (private API) or overwrite a built-in. The
    # drops and the restore below undo that, against the entries
    # recorded when the built-in module was imported.
    items = discover_notifiers()
    dropped.extend(_drop_non_builtin_notifiers())
    # Built-in-named entries with no recorded real entry are
    # bypass writes from loading: drop them, so a later built-in
    # import does not raise "already registered".
    for name in [
        key
        for key in _NOTIFIER_REGISTRY
        if key in BUILTIN_NOTIFIER_TYPES and key not in _BUILTIN_ENTRIES
    ]:
        dropped.append(name)
        del _NOTIFIER_REGISTRY[name]
    restored = [
        name
        for name, entry in _BUILTIN_ENTRIES.items()
        if _NOTIFIER_REGISTRY.get(name) is not entry
    ]
    _NOTIFIER_REGISTRY.update(_BUILTIN_ENTRIES)
    if dropped or restored:
        # One line for dropped private-API registrations and
        # restored built-ins: it says dropped/restored, never
        # ignored, since the plugin's entry-point claim (if any)
        # still applies.
        clauses = []
        unique = list(dict.fromkeys(dropped))
        if unique:
            names = ", ".join(f"{name!r}" for name in unique)
            noun = "registration" if len(unique) == 1 else "registrations"
            clauses.append(
                f"Dropped private-API notifier {noun} for {names}: only entry-point claims apply"
            )
        if restored:
            names = ", ".join(f"{name!r}" for name in sorted(restored))
            noun = "built-in" if len(restored) == 1 else "built-ins"
            clauses.append(f"Restored {noun} {names}")
        warnings.warn(
            "; ".join(clauses),
            NotifierDiscoveryWarning,
            stacklevel=2,
        )
    # Ambiguity: two or more distinct entries claiming one normalized
    # key — reject every claimant, so the winner never depends on
    # entry-point order. Repeated references to the same entry (one
    # distinct factory with one options model) are not ambiguous.
    by_key: dict[str, list[tuple[str, NotifierEntry]]] = {}
    for raw_name, entry in items:
        by_key.setdefault(raw_name.strip().lower(), []).append((raw_name, entry))
    ambiguous: dict[str, str] = {}
    for key, claimants in by_key.items():
        identities = {(id(entry.factory), id(entry.options_model)) for _, entry in claimants}
        if len(identities) <= 1:
            continue
        if key in BUILTIN_NOTIFIER_TYPES:
            # A built-in name is never ambiguous: the built-in owns
            # it, and the normal flow rejects third-party claimants
            # with the built-in reason.
            continue
        names = ", ".join(sorted(raw_name for raw_name, _ in claimants))
        ambiguous[key] = (
            f"ambiguous: {len(claimants)} entry points claim notifier name {key!r} ({names})"
        )
    warned: set[tuple[str, int, int]] = set()
    for raw_name, entry in items:
        key = raw_name.strip().lower()
        if key in ambiguous:
            # One warning per claimant, in the same shape as adapter
            # discovery, so the CLI routes it to stderr instead of
            # re-raising it as a raw warning.
            pair = (raw_name, id(entry.factory), id(entry.options_model))
            if pair not in warned:
                warned.add(pair)
                warnings.warn(
                    f"Ignoring notifier entry point {raw_name!r}: {ambiguous[key]}",
                    NotifierDiscoveryWarning,
                    stacklevel=2,
                )
            continue
        existing = NOTIFIER_REGISTRY.get(key)
        if existing is not None and existing.factory is entry.factory:
            continue
        if key in BUILTIN_NOTIFIER_TYPES:
            # The name belongs to a built-in, whether or not its
            # module has been imported yet (discovery can run
            # first): refuse the claimant so the later built-in
            # import does not raise "already registered".
            reason = "already registered; built-ins win"
        elif existing is not None:
            # Unreachable: ambiguity rejects distinct claimants
            # first. Never silently overwrite.
            reason = "already registered"
        else:
            reason = None
        if reason is not None:
            warnings.warn(
                f"Ignoring notifier entry point {raw_name!r}: {reason}",
                NotifierDiscoveryWarning,
                stacklevel=2,
            )
            continue
        try:
            _register_notifier(key, entry.factory, entry.options_model)
        except NotifierApiVersionError as exc:
            # A factory predating the version symbol is skipped, never
            # a crash: one stale plugin must not break every command.
            warnings.warn(
                f"Ignoring notifier entry point {raw_name!r}: {exc}",
                NotifierDiscoveryWarning,
                stacklevel=2,
            )
            continue
