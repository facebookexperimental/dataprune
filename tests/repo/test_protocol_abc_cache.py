# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""The ABC-cache behavior the cache backstop relies on holds on every Python.

A raw check populates the protocol's cache, clearing empties it, and
detection through ``provides_protocol`` leaves it empty. The backstop
in the root conftest snapshots the same dump, so these are the
behaviors it observes. The checks here use a local protocol: a raw
check against a product protocol would itself trip the backstop.
"""

from __future__ import annotations

import weakref
from typing import Protocol, runtime_checkable

import pytest

try:
    import _abc

    _get_dump = _abc._get_dump
except (ImportError, AttributeError):  # pragma: no cover - CPython always has it
    _get_dump = None

pytestmark = pytest.mark.skipif(_get_dump is None, reason="interpreter has no ABC dump")


@runtime_checkable
class _Describes(Protocol):
    """A local protocol with one method, for cache behavior only."""

    def describe(self) -> None: ...


class _WithDescribe:
    """A class providing the local protocol's method."""

    def describe(self) -> None:
        return None


class _WithoutDescribe:
    """A class providing nothing."""


def _live_entries(group: object) -> set[type]:
    """Live classes in one cache group, dropping dead weak references."""
    live: set[type] = set()
    for entry in group:  # type: ignore[union-attr]
        cls = entry() if isinstance(entry, weakref.ReferenceType) else entry
        if cls is not None:
            live.add(cls)
    return live


def _dump(protocol: type) -> tuple[set[type], set[type], set[type]]:
    """(registry, positive cache, negative cache) of ``protocol``, live classes."""
    assert _get_dump is not None
    registry, cache, negative, _version = _get_dump(protocol)
    return _live_entries(registry), _live_entries(cache), _live_entries(negative)


def _clear_caches(protocol: type) -> None:
    """Empty the ABC caches of ``protocol``."""
    clear = getattr(protocol, "_abc_caches_clear", None)
    if clear is not None:
        clear()
        return
    _abc._reset_caches(protocol)


def test_raw_check_populates_negative_cache_and_clearing_empties_it() -> None:
    """A failing raw check leaves a negative-cache entry until cleared."""
    _clear_caches(_Describes)
    assert _dump(_Describes) == (set(), set(), set())
    assert isinstance(_WithoutDescribe(), _Describes) is False
    assert _dump(_Describes)[2] == {_WithoutDescribe}
    _clear_caches(_Describes)
    assert _dump(_Describes) == (set(), set(), set())


def test_raw_check_populates_positive_cache_and_clearing_empties_it() -> None:
    """A passing raw check leaves a positive-cache entry until cleared."""
    _clear_caches(_Describes)
    assert isinstance(_WithDescribe(), _Describes) is True
    assert _dump(_Describes)[1] == {_WithDescribe}
    _clear_caches(_Describes)
    assert _dump(_Describes) == (set(), set(), set())


def test_provides_protocol_leaves_product_protocol_caches_empty() -> None:
    """Detection through the helper populates no product protocol cache."""
    from dataprune.adapters import protocols as protocols_mod
    from dataprune.adapters._contract import provides_protocol
    from dataprune.adapters.duckdb_adapter import DuckDBAdapter

    protocols = [
        cls
        for name, cls in vars(protocols_mod).items()
        if name in protocols_mod.__all__
        and isinstance(cls, type)
        and getattr(cls, "_is_runtime_protocol", False)
    ]
    assert protocols
    before = {protocol: _dump(protocol) for protocol in protocols}
    adapter = DuckDBAdapter(table_name="t", num_columns=1, seed=1)
    for protocol in protocols:
        provides_protocol(adapter, protocol)
        provides_protocol(DuckDBAdapter, protocol)
    assert {protocol: _dump(protocol) for protocol in protocols} == before
