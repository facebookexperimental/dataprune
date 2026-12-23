# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Third-party adapter discovery via package entry points.

Built-in adapters stay hardcoded in ``ADAPTER_REGISTRY``. Anything else ships
as its own distribution and registers under the ``dataprune.adapters`` group::

    [project.entry-points."dataprune.adapters"]
    mywarehouse = "my_plugin.module:MyAdapter"

A bad plugin must never break the CLI: unloadable, version-mismatched,
missing-required-provider, or colliding entries are skipped with a
visible warning, never an exception. Names normalize to registry
keys (stripped, lowercased) at merge; a blank name is rejected, and
a name claimed by two or more distinct classes in one pass is
rejected as ambiguous, with every claimant rejected. Any plugin
failure except KeyboardInterrupt rejects the plugin, at import
and during validation; KeyboardInterrupt still propagates.
An entry point resolving to the already-registered class (this distribution's
own built-ins) is a silent no-op. Entry points load and validate once
per process; registration merges them into each registry it is given.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterable
from importlib.metadata import EntryPoint
from importlib.metadata import entry_points as _metadata_entry_points

from dataprune.adapters._contract import (
    REQUIRED_METHODS,
    AdapterApiVersionError,
    AdapterContractError,
    check_method_signature,
    normalized_adapter_api_version,
    validate_adapter_hooks,
)
from dataprune.adapters._registry import normalize_adapter_key
from dataprune.adapters.protocols import ADAPTER_API_VERSION

ENTRY_POINT_GROUP = "dataprune.adapters"


class AdapterDiscoveryWarning(UserWarning):
    """An adapter-discovery warning: the CLI routes it to stderr by category, not by text."""


# Entry-point names rejected during discovery, mapped to the rejection
# reason. Retained so unknown-adapter errors can name the reason instead
# of only listing registered adapters. Lives here, where discovery
# populates it; the composition root passes it to commands through the
# context, so the adapter contract module stays free of discovery state.
REJECTED_ENTRY_POINTS: dict[str, str] = {}

# Entry points loaded and validated this process, as (entry-point
# name, class) pairs in entry-point order. None until the first load
# pass completes, so a pass a KeyboardInterrupt stops is retried by
# the next call instead of standing as a partial set. Merge
# decisions stay out of the cache: whether a name collides or is
# reserved depends on the registry being filled.
_LOADED_ENTRY_POINTS: tuple[tuple[str, type], ...] | None = None

# Merge rejections already warned about this process, keyed by
# (name, id), so repeated registration (scan plus list-adapters in
# one session, or a second registry) warns at most once per plugin
# without skipping the merge itself. The id is part of the key: two
# distributions may declare the same name, and each claimant gets
# its own rejection. Classes are keyed by id(), never hashed: a
# plugin class may be unhashable, or raise from __hash__.
_SEEN_ENTRY_POINTS: set[tuple[str, int]] = set()


def check_adapter_api_version(name: str, cls: type) -> None:
    """Fail closed unless ``cls`` declares the current API version.

    A missing attribute counts as a mismatch: a plugin that predates the
    version symbol cannot prove it implements this contract. The check is
    a strict int: ``True`` and ``1.0`` both equal ``1`` in Python, so an
    equality test alone would admit them.
    """
    declared = getattr(cls, "adapter_api_version", None)
    if normalized_adapter_api_version(cls) != ADAPTER_API_VERSION:
        raise AdapterApiVersionError(
            f"Adapter {name!r} declares adapter_api_version={declared!r}, "
            f"expected {ADAPTER_API_VERSION}",
        )


def check_adapter_contract(name: str, cls: type) -> None:
    """Fail closed unless ``cls`` implements the required providers.

    Each required method (Schema + Usage) must exist, be callable, and
    accept the documented call. Protocol inheritance is not a shortcut:
    a subclass can still shadow a method with a bad signature. The
    error names only the actually failing method(s). Everything else
    is an optional capability, probed per use.
    """
    if not isinstance(cls, type):
        raise AdapterContractError(f"Adapter {name!r} must be a class, got {cls!r}")
    missing = [
        label for method, (label, _args) in REQUIRED_METHODS.items() if not hasattr(cls, method)
    ]
    if missing:
        raise AdapterContractError(
            f"Adapter {name!r} is missing required provider method(s): {', '.join(missing)}",
        )
    problems: list[str] = []
    for method, (_label, args) in REQUIRED_METHODS.items():
        try:
            check_method_signature(name, cls, method, args)
        except AdapterContractError as exc:
            problems.append(str(exc))
    if problems:
        raise AdapterContractError("; ".join(problems))
    # Declared hooks must have the documented kind and signature; a
    # malformed hook fails registration, never emit time.
    validate_adapter_hooks(name, cls)


def _iter_group_entry_points() -> Iterable[EntryPoint]:
    try:
        return _metadata_entry_points(group=ENTRY_POINT_GROUP)
    except TypeError:
        # Older importlib.metadata only takes no arguments.
        all_points = _metadata_entry_points()
        if hasattr(all_points, "select"):
            return all_points.select(group=ENTRY_POINT_GROUP)
        return all_points.get(ENTRY_POINT_GROUP, ())


def _reject_entry_point(name: str, reason: str) -> None:
    """Record a rejection and warn: the one path for every bad plugin."""
    REJECTED_ENTRY_POINTS[name] = reason
    warnings.warn(
        f"Ignoring adapter entry point {name!r}: {reason}",
        AdapterDiscoveryWarning,
        # Past this module's loader and merge helpers.
        stacklevel=4,
    )


def _reject_entry_point_once(name: str, cls: type, reason: str) -> None:
    """Record and warn a merge rejection once per (name, class); the first reason stands."""
    if (name, id(cls)) in _SEEN_ENTRY_POINTS:
        return
    _SEEN_ENTRY_POINTS.add((name, id(cls)))
    _reject_entry_point(name, reason)


def discover_adapters() -> list[tuple[str, type]]:
    """Load and validate third-party adapters. Never raises for a bad plugin.

    A name may appear twice when two distributions declare it; the
    merge step resolves duplicates. A blank name is rejected without
    loading. Any plugin failure except KeyboardInterrupt rejects
    the plugin with a warning, at import and during validation;
    KeyboardInterrupt still propagates. Entry points load and
    validate once per process, so a rejection warns on the first
    call and later calls reuse the validated set.

    Returns:
        A copy of the (entry-point name, class) pairs, in entry-point order.
    """
    # Built-ins register before any entry point is read: the
    # rejection and ambiguity decisions compare plugins against
    # the registered built-ins, so a plugin sharing a built-in's
    # name, or a malformed hook, must be judged with the built-ins
    # present. The prime step takes the same lock as every other
    # first read.
    from dataprune.adapters import _ensure_builtins_registered

    _ensure_builtins_registered()
    return list(_load_entry_points())


def _load_entry_points() -> tuple[tuple[str, type], ...]:
    """The validated entry points, loaded on the first completed pass."""
    global _LOADED_ENTRY_POINTS
    if _LOADED_ENTRY_POINTS is not None:
        return _LOADED_ENTRY_POINTS
    found: list[tuple[str, type]] = []
    for entry_point in _iter_group_entry_points() or ():
        if not normalize_adapter_key(entry_point.name):
            _reject_entry_point(entry_point.name, "blank name")
            continue
        try:
            cls = entry_point.load()
        except KeyboardInterrupt:
            raise
        except BaseException as exc:  # noqa: BLE001 - plugin code; only Ctrl-C propagates
            # SystemExit escapes `except Exception`: a plugin that exits
            # at import is a rejected plugin, never a silent exit 0.
            # Any other BaseException is rejected the same way.
            if isinstance(exc, SystemExit):
                reason = (
                    f"failed to load: plugin exited during import (SystemExit code {exc.code!r})"
                )
            else:
                reason = (
                    f"failed to load ({exc})"
                    if isinstance(exc, Exception)
                    else f"failed to load ({type(exc).__name__}: {exc})"
                )
            _reject_entry_point(entry_point.name, reason)
            continue
        try:
            # A plugin object can raise from __class__ or __repr__: inspect it
            # inside the guard, like the import and the validation.
            not_a_class = None if isinstance(cls, type) else f"loaded {cls!r} is not a class"
        except KeyboardInterrupt:
            raise
        except BaseException as exc:  # noqa: BLE001 - plugin code; only Ctrl-C propagates
            not_a_class = f"loaded object cannot be inspected ({type(exc).__name__})"
        if not_a_class is not None:
            _reject_entry_point(entry_point.name, not_a_class)
            continue
        try:
            check_adapter_api_version(entry_point.name, cls)
            check_adapter_contract(entry_point.name, cls)
        except KeyboardInterrupt:
            raise
        except BaseException as exc:  # noqa: BLE001 - plugin code; only Ctrl-C propagates
            # Any validation failure rejects the plugin (warning, skip
            # it): contract errors, and any other failure a buggy hook
            # or signature check raises — including BaseException.
            reason = (
                str(exc)
                if isinstance(exc, Exception)
                else f"{type(exc).__name__} during validation ({exc!r})"
            )
            _reject_entry_point(entry_point.name, reason)
            continue
        found.append((entry_point.name, cls))
    _LOADED_ENTRY_POINTS = tuple(found)
    return _LOADED_ENTRY_POINTS


def register_discovered_adapters(registry: dict[str, type] | None = None) -> dict[str, type]:
    """Merge entry-point adapters into ``registry``.

    Every call merges the validated entry points into the registry
    it is given, so a fresh registry receives the same plugins as an
    earlier one in the same state and a repeat call into one registry
    changes nothing. Loading and validation run once per process,
    and each rejection warns at most once. Built-in names always win
    a collision, and in-tree built-in names are reserved even when
    the built-in failed to import: a third-party plugin cannot shadow
    ``duckdb``/``dbt``/``snowflake``/``databricks``. Entry-point names
    normalize to registry keys (stripped, lowercased), so a plugin
    registered as ``CamelWarehouse`` resolves as ``camelwarehouse``.
    When two or more distinct classes claim one normalized key, every
    claimant is rejected as ambiguous, so the winner never depends on
    entry-point order; a package own built-in entry point keeps
    winning. The CLI calls this before resolving an adapter name.

    Args:
        registry: Registry to fill in place; None fills the global registry.

    Returns:
        The registry filled: the one given, or the global registry.
    """
    # Built-ins register first: the merge below treats an existing
    # registration as a built-in win and a reserved name with no
    # registration as a failed built-in. Without this, the package's
    # own entry points would read as squatters on the first call.
    from dataprune.adapters import _ensure_builtins_registered

    _ensure_builtins_registered()
    if registry is None:
        from dataprune.adapters import ADAPTER_REGISTRY

        registry = ADAPTER_REGISTRY
    # Imported lazily: this module loads while ``dataprune.adapters`` is
    # still initializing (it imports discovery), so a top-level import
    # would be circular.
    from dataprune.adapters import ADAPTER_REGISTRY as _GLOBAL_ADAPTER_REGISTRY
    from dataprune.adapters import RESERVED_BUILTIN_ADAPTER_NAMES

    items = discover_adapters()
    # Ambiguity: two or more distinct classes claiming one normalized
    # key — reject every claimant, so the winner never depends on
    # entry-point order. A package own built-in entry point is
    # excluded: built-ins keep winning. The check reads every cached
    # claimant on each merge, so a same-name pair is not dropped
    # before its case variant is considered.
    by_key: dict[str, list[tuple[str, type]]] = {}
    for raw_name, cls in items:
        by_key.setdefault(normalize_adapter_key(raw_name), []).append((raw_name, cls))
    ambiguous: dict[str, str] = {}
    for key, claimants in by_key.items():
        if len({id(cls) for _, cls in claimants}) <= 1:
            continue
        if key in RESERVED_BUILTIN_ADAPTER_NAMES:
            # A reserved built-in name is never ambiguous: the built-in
            # owns it, and the normal flow rejects third-party
            # claimants with the built-in reason. Exempting by key,
            # not by global-registry membership, keeps a caller
            # supplied registry order-independent.
            continue
        names = ", ".join(sorted(raw_name for raw_name, _ in claimants))
        ambiguous[key] = (
            f"ambiguous: {len(claimants)} entry points claim adapter name {key!r} ({names})"
        )

    for raw_name, cls in items:
        key = normalize_adapter_key(raw_name)
        if key in ambiguous:
            _reject_entry_point_once(raw_name, cls, ambiguous[key])
            continue
        existing = registry.get(key)
        if existing is cls:
            # Own-distribution entry points resolve to the built-in class that
            # is already registered — same mechanism, no-op, no warning.
            continue
        if existing is not None:
            _reject_entry_point_once(raw_name, cls, "a built-in adapter already owns that name")
            continue
        if cls is _GLOBAL_ADAPTER_REGISTRY.get(key):
            # Own-distribution entry point into a caller-supplied registry:
            # the package's own built-in class registers, never a
            # reservation rejection — a caller-supplied registry starts
            # empty, so without this the reservation below would reject
            # the package's own entry points.
            registry[key] = cls
            continue
        if key in RESERVED_BUILTIN_ADAPTER_NAMES:
            # The built-in failed to import (or was never registered into
            # this registry): the name stays reserved, so a plugin cannot
            # take over the built-in's records.
            _reject_entry_point_once(
                raw_name, cls, f"{raw_name!r} is a reserved built-in adapter name"
            )
            continue
        registry[key] = cls
    return registry
