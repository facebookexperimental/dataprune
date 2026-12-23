# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Synthetic adapters never claim another adapter's keys."""

from __future__ import annotations

from types import SimpleNamespace

from dataprune.adapters._contract import AmbiguousTableError
from dataprune.adapters._registry import ADAPTER_REGISTRY
from dataprune.core.keep_alive.holds import _claimed_by_other_adapter, canonical_table_for_adapter
from dataprune.services.recommendation_resolvers import _prefer_stored_spelling


class _SyntheticAdapter:
    synthetic_data = True

    @classmethod
    def canonical_table_offline(cls, table, options=None):
        return table


class _Reader:
    def list(self, *, adapter=None, table=None):
        return [SimpleNamespace(column="cold")] if table == "DB.SCH.T" else []


def test_synthetic_adapter_changes_no_other_claims(monkeypatch) -> None:
    """Claims and store lookup ignore a synthetic fake."""
    resolver_before = _prefer_stored_spelling(_Reader(), "db.sch.t", "cold")
    snowflake_before = _claimed_by_other_adapter("databricks", "DB.SCH.T")
    monkeypatch.setitem(ADAPTER_REGISTRY, "synthetic-fake", _SyntheticAdapter)
    assert _claimed_by_other_adapter("dbt", "model.demo.orders") == ("databricks",)
    assert _claimed_by_other_adapter("databricks", "DB.SCH.T") == snowflake_before
    assert _prefer_stored_spelling(_Reader(), "db.sch.t", "cold") == resolver_before
    assert canonical_table_for_adapter("synthetic-fake", "anything") == "anything"


class _AmbiguousAdapter:
    synthetic_data = False

    @classmethod
    def canonical_table_offline(cls, table, options=None):
        raise AmbiguousTableError(f"ambiguous {table!r}", candidates=("a", "b"))


class _ContractAdapter:
    synthetic_data = False

    @classmethod
    def canonical_table_offline(cls, table, options=None):
        raise RuntimeError("boom")


def test_ambiguous_other_adapter_claims(monkeypatch) -> None:
    """An ambiguous answer counts as claimed: guessing would move a hold."""
    monkeypatch.setitem(ADAPTER_REGISTRY, "ambig-fake", _AmbiguousAdapter)
    assert _claimed_by_other_adapter("dbt", "whatever") == ("ambig-fake",)


def test_contract_broken_other_adapter_claims_nothing(monkeypatch) -> None:
    """A raising hook reads as not claimed, never an error here."""
    monkeypatch.setitem(ADAPTER_REGISTRY, "contract-fake", _ContractAdapter)
    assert _claimed_by_other_adapter("dbt", "whatever") == ()
