# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""A store listing failure while resolving a decision target is a typed error.

Storage errors pass through unchanged, and interrupts are never
wrapped: only a non-storage listing failure becomes the typed
error the command layer refuses cleanly with.
"""

from __future__ import annotations

import pytest

from dataprune.adapters._registry import ADAPTER_REGISTRY
from dataprune.core.recommendations import Recommendation, RecommendationState
from dataprune.services.errors import DecisionTargetReadError
from dataprune.services.recommendation_resolvers import AdapterRecommendationResolver
from dataprune.storage.contracts import StorageError


class _ListingError(RuntimeError):
    """A non-storage listing failure."""


def _rec() -> Recommendation:
    return Recommendation(
        id="dbt.orders.amount",
        adapter="dbt",
        table="orders",
        column="amount",
        schema_fingerprint="fp",
        generation=1,
        state=RecommendationState.PROPOSED,
        run_id="run1",
    )


class _Reader:
    """Listing that fails on a chosen call, returning rows otherwise."""

    def __init__(self, fail_on: int | None, error: BaseException) -> None:
        self._fail_on = fail_on
        self._error = error
        self.calls = 0

    def list(self, *, adapter=None, table=None):
        self.calls += 1
        if self._fail_on is not None and self.calls == self._fail_on:
            raise self._error
        return [_rec()]


def test_stored_spelling_listing_failure_is_target_read_error() -> None:
    """A listing failure in the stored-spelling preference is typed."""
    reader = _Reader(fail_on=1, error=_ListingError("boom"))
    with pytest.raises(DecisionTargetReadError) as excinfo:
        AdapterRecommendationResolver().resolve(reader, None, "orders", "amount", {})
    assert excinfo.value.table == "orders"
    assert isinstance(excinfo.value.wrapped, _ListingError)
    assert str(excinfo.value.wrapped) == "boom"


def test_adapter_resolution_listing_failure_is_target_read_error() -> None:
    """A listing failure in adapter resolution is typed, after the preference."""
    reader = _Reader(fail_on=2, error=_ListingError("boom"))
    with pytest.raises(DecisionTargetReadError) as excinfo:
        AdapterRecommendationResolver().resolve(reader, None, "orders", "amount", {})
    assert excinfo.value.table == "orders"
    assert reader.calls == 2


def test_listing_storage_error_passes_through_unchanged() -> None:
    """A storage listing failure is not wrapped as a target-read error."""
    reader = _Reader(fail_on=1, error=StorageError("boom"))
    with pytest.raises(StorageError, match="boom") as excinfo:
        AdapterRecommendationResolver().resolve(reader, None, "orders", "amount", {})
    assert not isinstance(excinfo.value, DecisionTargetReadError)


def test_listing_interrupt_is_never_wrapped() -> None:
    """An interrupt in a listing propagates, never as a refusal."""
    reader = _Reader(fail_on=1, error=KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt):
        AdapterRecommendationResolver().resolve(reader, None, "orders", "amount", {})


class _HookedAdapter:
    """Adapter whose canonical hook moves a short name to a canonical one."""

    @classmethod
    def canonical_table_offline(cls, table, options=None):
        return table if table.startswith("CANON:") else f"CANON:{table}"


class _TableReader:
    """Listing that fails only for one table spelling."""

    def __init__(self, failing_table: str, error: BaseException) -> None:
        self._failing_table = failing_table
        self._error = error

    def list(self, *, adapter=None, table=None):
        if table == self._failing_table:
            raise self._error
        return []


def test_canonical_listing_failure_is_target_read_error(monkeypatch) -> None:
    """A listing failure in the canonical branch is typed with the canonical table."""
    monkeypatch.setitem(ADAPTER_REGISTRY, "hooked", _HookedAdapter)
    reader = _TableReader("CANON:t", _ListingError("boom"))
    with pytest.raises(DecisionTargetReadError) as excinfo:
        AdapterRecommendationResolver().resolve(reader, None, "t", "c", {})
    assert excinfo.value.table == "CANON:t"
    assert isinstance(excinfo.value.wrapped, _ListingError)


def test_canonical_listing_storage_error_passes_through(monkeypatch) -> None:
    """A storage failure in the canonical branch is not wrapped."""
    monkeypatch.setitem(ADAPTER_REGISTRY, "hooked", _HookedAdapter)
    reader = _TableReader("CANON:t", StorageError("boom"))
    with pytest.raises(StorageError, match="boom") as excinfo:
        AdapterRecommendationResolver().resolve(reader, None, "t", "c", {})
    assert not isinstance(excinfo.value, DecisionTargetReadError)
