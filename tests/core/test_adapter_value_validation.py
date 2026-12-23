# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Malformed typed values fail closed through each site's existing path."""

from __future__ import annotations

from datetime import date, datetime
from typing import Any

import pytest

from dataprune.adapters._contract import AdapterContractError
from dataprune.adapters.protocols import (
    ColumnAge,
    ColumnReport,
    Failed,
    Known,
    ProvenAge,
    RecencyCheckpoint,
    SchemaColumn,
    Unknown,
)
from dataprune.core import adapter_values
from dataprune.core.config import DataPruneConfig
from dataprune.core.guards.base import GuardContext
from dataprune.core.guards.cleanup_list import CleanupListGuard, CleanupListGuardConfig
from dataprune.core.guards.keep_alive import KeepAliveGuard, KeepAliveGuardConfig
from dataprune.core.guards.lineage import LineageGuard, LineageGuardConfig
from dataprune.core.models import ColumnMetadata
from dataprune.core.pipeline import DataPrunePipeline

_STAMP = datetime(2098, 1, 1, 12, 0)


@pytest.mark.parametrize(
    "row",
    [
        ColumnReport("c", "t", 0),  # type: ignore[arg-type]
        ColumnReport("c", "t", Known(0), created_on=Known(_STAMP)),  # type: ignore[arg-type]
        ColumnReport("c", "t", Unknown("")),
        ColumnReport("c", "t", Failed("down", "ok")),
        ColumnReport("c", "t", Failed("down", " ")),
        ColumnReport("c", "t", Known(0), proven_age=Known(ProvenAge(True, date(2098, 1, 1)))),  # type: ignore[arg-type]
        ColumnReport("c", "t", Known(0), proven_age=Known(ProvenAge(90, _STAMP))),  # type: ignore[arg-type]
        ColumnMetadata("c", "t", Known(0), "2098-01-01"),  # type: ignore[arg-type]
    ],
)
def test_malformed_usage_rows_are_contract_errors(row: Any) -> None:
    with pytest.raises(AdapterContractError, match="adapter fake: get_column_usage returned"):
        adapter_values.usage_rows([row], "fake")


@pytest.mark.parametrize(
    "result",
    [
        RecencyCheckpoint({"c": Known(ColumnAge(True))}),  # type: ignore[arg-type]
        RecencyCheckpoint(Known([])),  # type: ignore[arg-type]
        RecencyCheckpoint(Known({3: Known(ColumnAge(True))})),  # type: ignore[dict-item]
        RecencyCheckpoint(Known({"c": ColumnAge(True)})),  # type: ignore[dict-item]
        RecencyCheckpoint(Known({"c": Known(ColumnAge(1))})),  # type: ignore[arg-type]
        RecencyCheckpoint(Known({"c": Known(ColumnAge(False, 3))})),  # type: ignore[arg-type]
        RecencyCheckpoint(Unknown("gap"), max_as_of=Known(_STAMP)),  # type: ignore[arg-type]
        RecencyCheckpoint(Failed("down", "not applicable")),
        RecencyCheckpoint(Failed("")),
    ],
)
def test_malformed_checkpoint_parts_raise_for_recency_failure(result: Any) -> None:
    with pytest.raises(TypeError, match="adapter fake: get_recency_checkpoint_columns returned"):
        adapter_values.checkpoint(result, "fake", "t")


class _Fake:
    kind: Any = Known("native")
    usage: Any = None
    checkpoint_result: Any = None
    relation_result: Any = Known("db.s.t")
    team: Any = Known("team-a")

    def get_all_columns(self, table: str) -> list[SchemaColumn]:
        return [SchemaColumn("cold", self.kind)]

    def get_column_usage(self, table: str, window_days: int) -> Any:
        if self.usage is not None:
            return self.usage
        return [
            ColumnReport(
                "cold", table, Known(0), created_on=Known(date(2020, 1, 1)), data_type=Known("INT")
            )
        ]

    def get_recency_checkpoint_columns(self, table: str, min_age_days: int) -> Any:
        return self.checkpoint_result or RecencyCheckpoint(
            Known({"cold": Known(ColumnAge(True))}),
            checkpoint_as_of=Known(date(2098, 1, 1)),
            max_as_of=Known(date(2098, 4, 1)),
        )

    def get_relation_name(self, table: str) -> Any:
        return self.relation_result

    def resolve_owner(self, table: str, column: str) -> Any:
        return self.team

    def get_downstream_consumers(self, table: str, column: str) -> Any:
        return Known([])


def _run(fake: _Fake) -> Any:
    config = DataPruneConfig(table="t", adapter={"type": "fake"})
    config.circuit_breaker.max_prune_fraction = 1.0
    return DataPrunePipeline(
        usage_provider=fake,
        schema_provider=fake,
        lineage_provider=adapter_values.LineageView(fake, "fake"),
        owner_provider=adapter_values.OwnerView(fake, "fake"),
        config=config,
    ).run("t")


def test_table_failing_sites() -> None:
    fake = _Fake()
    fake.kind = Known(3)
    with pytest.raises(AdapterContractError, match="for kind"):
        _run(fake)
    fake = _Fake()
    fake.usage = [ColumnReport("cold", "t", Known(0), created_on=Known(_STAMP))]
    with pytest.raises(AdapterContractError, match="for created_on"):
        _run(fake)
    fake = _Fake()
    fake.checkpoint_result = RecencyCheckpoint(Unknown("gap"), checkpoint_as_of=Known(_STAMP))
    with pytest.raises(AdapterContractError, match="for checkpoint_as_of"):
        _run(fake)


def test_checkpoint_and_relation_failures_keep_columns() -> None:
    fake = _Fake()
    fake.checkpoint_result = RecencyCheckpoint(Known({"cold": Known(ColumnAge(1))}))
    result = _run(fake)
    assert [f.check for f in result.data_source_failures] == ["recency"]
    assert not result.prunable
    fake = _Fake()
    fake.relation_result = Failed("")
    result = _run(fake)
    assert [(f.check, "adapter fake:" in f.cause) for f in result.data_source_failures] == [
        ("relation", True)
    ]
    assert not result.prunable


def test_team_and_contact_malformed_paths() -> None:
    fake = _Fake()
    fake.team = Failed("")
    result = _run(fake)
    assert result.evidence_cards[0].owner_team.startswith("unknown (owner lookup failed: adapter")
    assert "owner" in result.warnings

    class _Contact:
        def resolve_owner_contact(self, table: str, column: str) -> Any:
            return Failed("")

    assert adapter_values.owner_contact_resolver(_Contact(), "t", "fake")("cold") is None


def test_guard_malformed_typed_values_are_provider_errors() -> None:
    col = ColumnMetadata("cold", "t", 0, "2020-01-01")

    class _Hooks:
        def get_downstream_consumers(self, table: str, column: str) -> Any:
            return Unknown("")

        def is_keep_alive(self, table: str, column: str) -> Any:
            return Failed("")

        def get_keep_alive_tags(self, table: str, column: str) -> Any:
            return Known([])

        def is_on_cleanup_list(self, table: str, column: str) -> Any:
            return Failed("down", "ok")

    hooks = _Hooks()
    lineage = LineageGuard().run(
        [col],
        LineageGuardConfig(enabled=True),
        context=GuardContext(lineage_provider=adapter_values.LineageView(hooks, "fake")),
    )
    keep = KeepAliveGuard().run(
        [col],
        KeepAliveGuardConfig(),
        context=GuardContext(keep_alive_provider=adapter_values.KeepAliveView(hooks, "fake")),
    )
    cleanup = CleanupListGuard().run(
        [col],
        CleanupListGuardConfig(enabled=True),
        context=GuardContext(cleanup_list_provider=adapter_values.CleanupView(hooks, "fake")),
    )
    for result in (lineage, keep, cleanup):
        assert result.failed == [col]
        assert "adapter fake:" in str(result.metadata)


@pytest.mark.parametrize("entry", [Unknown("too recent: x"), Failed("too recent: x")])
def test_reserved_recency_prefix_is_a_data_source_failure(entry: Any) -> None:
    fake = _Fake()
    fake.checkpoint_result = RecencyCheckpoint(Known({"cold": entry}))
    result = _run(fake)
    assert [f.check for f in result.data_source_failures] == ["recency"]
    assert result.data_source_failures[0].cause.startswith(
        "TypeError: adapter fake: get_recency_checkpoint_columns returned str for "
        "columns['cold']; expected a reason that does not start with 'too recent: '"
    )
    with pytest.raises(TypeError) as caught:
        adapter_values.checkpoint(RecencyCheckpoint(Known({"cold": entry})), "fake", "t")
    assert str(caught.value) == (
        "adapter fake: get_recency_checkpoint_columns returned str for "
        "columns['cold']; expected a reason that does not start with "
        "'too recent: ' (a column that is too recent is "
        "Known(ColumnAge(False, note)))"
    )
    assert not result.prunable
    assert "too recent: x" not in str(result.evidence_cards[0].to_dict())


@pytest.mark.parametrize(
    ("entry", "text"),
    [
        (Known(ColumnAge(False, "x")), "too recent: x"),
        (Unknown("Too recent: x"), "age unknown: Too recent: x"),
        (Unknown("x too recent: y"), "age unknown: x too recent: y"),
    ],
)
def test_recency_texts_outside_reserved_prefix(entry: Any, text: str) -> None:
    fake = _Fake()
    fake.checkpoint_result = RecencyCheckpoint(Known({"cold": entry}))
    result = _run(fake)
    assert text in str(result.evidence_cards[0].to_dict())
