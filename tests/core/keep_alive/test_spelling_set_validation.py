# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Spelling sets reject malformed alias answers instead of using them.

A string answer would split into single characters and pollute the
spelling set; a number would crash the set build. Both are contract
errors at the accessor, so no caller can observe the bad set.
"""

from __future__ import annotations

from typing import Any

import pytest

from dataprune.adapters import ADAPTER_REGISTRY
from dataprune.adapters._contract import AdapterContractError
from dataprune.core.keep_alive.holds import spelling_set_for_adapter


def _probe(**attrs: Any) -> Any:
    """Object answering probe names from instance attributes."""

    class _Probe:
        pass

    probe = _Probe()
    for name, value in attrs.items():
        setattr(probe, name, value)
    return probe


def test_spelling_set_uses_good_instance_aliases() -> None:
    probe = _probe(table_aliases=lambda t: ["Old.Orders"])
    assert spelling_set_for_adapter(None, "orders", adapter_instance=probe) == {
        "orders",
        "old.orders",
    }


@pytest.mark.parametrize("bad", ["orders", 42, ("old",), ["old", 42], None])
def test_spelling_set_rejects_malformed_instance_aliases(bad: Any) -> None:
    probe = _probe(table_aliases=lambda t: bad)
    with pytest.raises(AdapterContractError, match="table_aliases"):
        spelling_set_for_adapter(None, "orders", adapter_instance=probe)


def test_spelling_set_uses_good_offline_aliases(monkeypatch) -> None:
    class _AliasesAdapter:
        @classmethod
        def table_aliases_offline(cls, table, options=None):
            return ["old.orders"]

    monkeypatch.setitem(ADAPTER_REGISTRY, "goodaliases", _AliasesAdapter)
    assert spelling_set_for_adapter("goodaliases", "orders") == {
        "orders",
        "old.orders",
    }


def test_spelling_set_rejects_malformed_offline_aliases(monkeypatch) -> None:
    class _AliasesAdapter:
        @classmethod
        def table_aliases_offline(cls, table, options=None):
            return 42

    monkeypatch.setitem(ADAPTER_REGISTRY, "badaliases", _AliasesAdapter)
    with pytest.raises(AdapterContractError, match="table_aliases_offline"):
        spelling_set_for_adapter("badaliases", "orders")
