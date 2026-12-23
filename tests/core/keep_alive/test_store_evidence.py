# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""The store-evidence reader behind the old-spelling detectors."""

from __future__ import annotations

from dataprune.core.keep_alive import holds

SOURCE = "model.demo.orders"
TARGET = "model.demo.fct_orders"


def test_store_evidence_is_explicit_or_unknown() -> None:
    """No store is False; a missing or raising reader is unknown."""
    assert hasattr(holds, "store_evidence_reader")
    assert holds.store_evidence_reader("dbt", store_present=False)(SOURCE) is False
    assert holds.store_evidence_reader("dbt")(SOURCE) is None

    class _Runs:
        def latest_run(self, adapter: str, table: str) -> object | None:
            return object() if table == SOURCE else None

    class _Recommendations:
        calls = 0

        def recommendation_tables(self, adapter: str) -> list[str]:
            self.calls += 1
            return [TARGET]

    recommendations = _Recommendations()
    reader = holds.store_evidence_reader("dbt", runs=_Runs(), recommendations=recommendations)
    assert reader(SOURCE) is True
    assert reader(TARGET) is True
    assert reader("model.demo.other") is False
    assert recommendations.calls == 1

    class _Raising:
        def latest_run(self, adapter: str, table: str) -> None:
            raise RuntimeError("unreadable")

    assert holds.store_evidence_reader("dbt", runs=_Raising())(SOURCE) is None
