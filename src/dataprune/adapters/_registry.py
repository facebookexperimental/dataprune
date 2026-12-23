# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Private registry implementation for the adapter boundary.

The ``dataprune.adapters`` package re-exports this module's registry;
the registry itself lives here so a lookup by name never imports a
concrete adapter.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterator
from typing import Any, TypeVar, overload

_T = TypeVar("_T")


# Registry lives here (not in ``dataprune.adapters``) so core can look an
# adapter class up by name without importing concrete adapters. The
# ``dataprune.adapters`` package populates this same dict and re-exports
# it; every holder must mutate it in place, never rebind it. The
# built-ins register lazily, on the first read of the registry, so
# importing this module never loads a concrete adapter.


class _AdapterRegistry(dict[str, type]):
    """Registry dict that registers the built-ins on its first read.

    The package sets ``_prime`` to its lazy registration step when it
    imports; importing the package always runs before any read of
    this dict, so a lookup through any holder primes the built-ins
    without the boundary module importing the package. Priming is
    once, under a lock: the fast path returns when ``_primed`` is
    set, other threads block on ``_prime_lock`` until the first
    prime completes, and a thread already priming (the prime step
    itself reads the registry) re-enters through the RLock and the
    thread-local guard instead of recursing. Writes never prime,
    and a deletion after priming stays deleted: a caller that
    clears or replaces entries is stating the registry it wants.
    """

    _prime: Callable[[], None] | None = None
    _prime_lock = threading.RLock()
    _primed = False
    _priming_local = threading.local()

    def _maybe_prime(self) -> None:
        if self._primed:
            return
        if getattr(self._priming_local, "priming", False):
            return
        with self._prime_lock:
            if self._primed:
                return
            if getattr(self._priming_local, "priming", False):
                return
            prime = self._prime
            if prime is None:
                return
            try:
                prime()
            except BaseException:
                raise
            else:
                self._primed = True

    def __getitem__(self, key: str) -> type:
        self._maybe_prime()
        return super().__getitem__(key)

    @overload
    def get(self, key: str, default: None = ..., /) -> type | None: ...

    @overload
    def get(self, key: str, default: type, /) -> type: ...

    @overload
    def get(self, key: str, default: _T, /) -> type | _T: ...

    def get(self, key: str, default: _T | None = None, /) -> type | _T | None:
        self._maybe_prime()
        return super().get(key, default)

    def __contains__(self, key: object) -> bool:
        self._maybe_prime()
        return super().__contains__(key)

    def __iter__(self) -> Iterator[str]:
        self._maybe_prime()
        return super().__iter__()

    def __len__(self) -> int:
        self._maybe_prime()
        return super().__len__()

    def keys(self) -> Any:
        self._maybe_prime()
        return super().keys()

    def items(self) -> Any:
        self._maybe_prime()
        return super().items()

    def values(self) -> Any:
        self._maybe_prime()
        return super().values()


ADAPTER_REGISTRY = _AdapterRegistry()


def normalize_adapter_key(name: str) -> str:
    """Adapter registry key: stripped, lowercased.

    Registration, discovery, and lookup share this, so a name resolves
    the same way however it was registered.
    """
    return name.strip().lower()


def lookup_adapter_class(name: str | None) -> type | None:
    """Adapter class for ``name`` (case-insensitive), or None if unknown.

    Pure class lookup (no instantiation, no connection), so offline paths
    can resolve hooks safely. The built-ins register on the first
    read of the registry, which this lookup performs. An unknown name
    returns None; callers must treat None as "adapter unavailable"
    and refuse, never as a default.
    """
    if not isinstance(name, str):
        return None
    key = normalize_adapter_key(name)
    if not key:
        return None
    return ADAPTER_REGISTRY.get(key)
