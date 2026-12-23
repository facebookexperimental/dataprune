# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Typed adapter values become today's internal encodings."""

from __future__ import annotations

from datetime import date
from typing import Any

import pytest

from dataprune.adapters import ADAPTER_REGISTRY
from dataprune.adapters._contract import (
    LineageUnavailableError,
    LineageUndeterminableError,
    provides_protocol,
)
from dataprune.adapters.protocols import (
    CleanupListCoverageProvider,
    CleanupListProvider,
    CleanupListVersionProvider,
    ColumnAge,
    ColumnReport,
    Failed,
    KeepAliveLockState,
    KeepAliveProvider,
    Known,
    LineageProvider,
    OwnerContactProvider,
    OwnerProvider,
    OwnerWarningsProvider,
    ProvenAge,
    RecencyCheckpoint,
    RecencyCheckpointProvider,
    SchemaProvider,
    SchemaWarningsProvider,
    Unknown,
    UsageAsOfProvider,
    UsageProvider,
)
from dataprune.core import adapter_values
from dataprune.core.busy import is_busy_error
from dataprune.core.models import ColumnMetadata

_PROTOCOLS = (
    UsageProvider,
    SchemaProvider,
    LineageProvider,
    OwnerProvider,
    OwnerContactProvider,
    OwnerWarningsProvider,
    KeepAliveProvider,
    KeepAliveLockState,
    CleanupListProvider,
    CleanupListVersionProvider,
    CleanupListCoverageProvider,
    RecencyCheckpointProvider,
    UsageAsOfProvider,
    SchemaWarningsProvider,
)
_VIEWS = (
    adapter_values.LineageView,
    adapter_values.OwnerView,
    adapter_values.OwnerContactView,
    adapter_values.KeepAliveView,
    adapter_values.CleanupView,
)


def test_usage_and_checkpoint_mappers() -> None:
    rows = adapter_values.usage_rows(
        [
            ColumnReport(
                "cold",
                "t",
                Known(0),
                created_on=Known(date(2098, 1, 1)),
                data_type=Known(""),
                proven_age=Known(ProvenAge(90, date(2098, 2, 1))),
            ),
            ColumnReport("hot", "t", Failed("down"), data_type=Unknown("absent")),
        ],
        "fake",
    )
    assert rows[0] == ColumnMetadata("cold", "t", 0, "2098-01-01", "", None, 90, "2098-02-01", None)
    assert (rows[1].query_count, rows[1].created_date, rows[1].data_type) == (None, "", None)
    result = adapter_values.checkpoint(
        RecencyCheckpoint(
            Known(
                {
                    "cold": Known(ColumnAge(True)),
                    "new": Known(ColumnAge(False, "3 days old")),
                    "gap": Unknown("no catalog"),
                    "bad": Failed("query down"),
                }
            ),
            checkpoint_as_of=Known(date(2098, 1, 1)),
            max_as_of=Known(date(2098, 4, 1)),
        ),
        "fake",
        "t",
    )
    assert (result.columns, result.status, result.checkpoint_as_of, result.max_as_of) == (
        {"cold"},
        "ok",
        "2098-01-01",
        "2098-04-01",
    )
    assert result.unproven_reasons == {
        "new": "too recent: 3 days old",
        "gap": "no catalog",
        "bad": "query down",
    }
    assert [(f.check, f.columns, f.cause) for f in result.value_failures] == [
        ("recency", ["bad"], "query down")
    ]
    failed = adapter_values.checkpoint(
        RecencyCheckpoint(Failed("down", "checkpoint_query_failed")), "fake", "t"
    )
    assert (failed.status, failed.warning) == ("checkpoint_query_failed", "down")
    unknown = adapter_values.checkpoint(RecencyCheckpoint(Unknown("n/a")), "fake", "t")
    assert unknown.status == "not applicable"


class _Fake:
    lineage_consumer_label = "model"
    cleanup_list_path = "cleanup.json"
    answer: Any = Known([])

    def get_downstream_consumers(self, table: str, column: str) -> Any:
        return self.answer

    def get_non_blocking_consumers(self, table: str, column: str) -> Any:
        return self.answer

    def resolve_owner(self, table: str, column: str) -> Any:
        return self.answer

    def resolve_owner_contact(self, table: str, column: str) -> Any:
        return self.answer

    def is_keep_alive(self, table: str, column: str) -> Any:
        return self.answer

    def get_keep_alive_tags(self, table: str, column: str) -> Any:
        return self.answer

    def get_lock_state(self) -> Any:
        return (False, None)

    def is_on_cleanup_list(self, table: str, column: str) -> Any:
        return self.answer

    def get_cleanup_list_version(self, table: str, column: str) -> Any:
        return self.answer

    def covers_table(self, table: str) -> Any:
        return self.answer

    def coverage_warning(self, table: str) -> Any:
        return "not covered"


def test_view_semantics_and_passthrough() -> None:
    fake = _Fake()
    fake.answer = Unknown("gap")
    with pytest.raises(LineageUndeterminableError, match="gap"):
        adapter_values.LineageView(fake).get_downstream_consumers("t", "c")
    fake.answer = Failed("store busy: down")
    with pytest.raises(LineageUnavailableError):
        adapter_values.LineageView(fake).get_downstream_consumers("t", "c")
    with pytest.raises(adapter_values.AdapterValueError) as caught:
        adapter_values.KeepAliveView(fake).is_keep_alive("t", "c")
    assert not is_busy_error(caught.value)
    fake.answer = Unknown("gap")
    assert adapter_values.OwnerView(fake).resolve_owner("t", "c") is None
    assert adapter_values.OwnerContactView(fake).resolve_owner_contact("t", "c") is None
    assert adapter_values.CleanupView(fake).get_cleanup_list_version("t", "c") is None
    with pytest.raises(adapter_values.AdapterValueError, match="gap"):
        adapter_values.CleanupView(fake).covers_table("t")
    fake.answer = ["raw"]
    with pytest.raises(adapter_values.AdapterValueError, match="expected a source value"):
        adapter_values.LineageView(fake).get_downstream_consumers("t", "c")
    assert adapter_values.LineageView(fake).lineage_consumer_label == "model"
    assert adapter_values.CleanupView(fake).cleanup_list_path == "cleanup.json"
    assert adapter_values.CleanupView(fake).coverage_warning("t") == "not covered"
    assert adapter_values.KeepAliveView(fake).get_lock_state() == (False, None)


def test_views_preserve_builtin_and_missing_presence() -> None:
    adapters = [object.__new__(cls) for cls in ADAPTER_REGISTRY.values()]
    # One fake missing each optional hook in turn.
    for missing in (
        "get_non_blocking_consumers",
        "resolve_owner_contact",
        "get_lock_state",
        "get_cleanup_list_version",
        "covers_table",
        "coverage_warning",
    ):
        namespace = {
            name: value
            for name, value in vars(_Fake).items()
            if name != missing and not name.startswith("_")
        }
        adapters.append(type("Missing", (), namespace)())
    adapters.append(object())
    names = (
        "get_downstream_consumers",
        "get_non_blocking_consumers",
        "resolve_owner",
        "resolve_owner_contact",
        "is_keep_alive",
        "get_keep_alive_tags",
        "get_lock_state",
        "is_on_cleanup_list",
        "get_cleanup_list_version",
        "covers_table",
        "coverage_warning",
        "lineage_consumer_label",
        "cleanup_list_path",
    )
    for adapter in adapters:
        for view_type in _VIEWS:
            view = view_type(adapter)
            for protocol in _PROTOCOLS:
                assert provides_protocol(view, protocol) == provides_protocol(adapter, protocol)
            for name in names:
                assert (getattr(view, name, None) is None) == (getattr(adapter, name, None) is None)


def test_views_do_not_inherit_declared_capabilities() -> None:
    from dataprune.core.pipeline import _declared_attr

    class _Parent:
        declared_capabilities = {"column_kind": False}

    class _Child(_Parent):
        pass

    for view_type in _VIEWS:
        assert _declared_attr(_Child(), "declared_capabilities") is None
        assert _declared_attr(view_type(_Child()), "declared_capabilities") is None
        assert _declared_attr(view_type(_Parent()), "declared_capabilities") == {
            "column_kind": False
        }
        instance = _Child()
        instance.declared_capabilities = {"lineage": False}  # type: ignore[attr-defined]
        assert _declared_attr(view_type(instance), "declared_capabilities") == {"lineage": False}


def test_duckdb_subclass_without_capabilities_prunes_nothing_through_views() -> None:
    from dataprune.adapters.duckdb_adapter import DuckDBAdapter
    from dataprune.core.config import DataPruneConfig
    from dataprune.core.pipeline import DataPrunePipeline

    class _SubDuck(DuckDBAdapter):
        pass

    adapter = _SubDuck()
    config = DataPruneConfig(table="synthetic_wide_table")
    config.circuit_breaker.enabled = False
    result = DataPrunePipeline(
        usage_provider=adapter,
        schema_provider=adapter,
        lineage_provider=adapter_values.LineageView(adapter, "duckdb"),
        owner_provider=adapter,
        keep_alive_provider=adapter_values.KeepAliveView(adapter, "duckdb"),
        cleanup_list_provider=adapter_values.CleanupView(adapter, "duckdb"),
        config=config,
    ).run("synthetic_wide_table")
    assert result.prunable == []


def test_pipeline_wraps_guard_providers_once() -> None:
    from datetime import date

    from dataprune.adapters.protocols import ColumnReport, SchemaColumn
    from dataprune.core.config import DataPruneConfig
    from dataprune.core.models import ColumnMetadata
    from dataprune.core.pipeline import DataPrunePipeline

    class _Adapter:
        def __init__(self, typed: bool) -> None:
            self.typed = typed

        def get_all_columns(self, table: str) -> list:
            return [SchemaColumn("cold", Known("native") if self.typed else "native")]

        def get_column_usage(self, table: str, window_days: int) -> list:
            if self.typed:
                return [
                    ColumnReport(
                        "cold",
                        table,
                        Known(0),
                        created_on=Known(date(2020, 1, 1)),
                        data_type=Known("INT"),
                    )
                ]
            return [ColumnMetadata("cold", table, 0, "2020-01-01", "INT")]

        def get_downstream_consumers(self, table: str, column: str):
            return Known([]) if self.typed else []

        def resolve_owner(self, table: str, column: str):
            return Known("team-a") if self.typed else "team-a"

        def is_on_cleanup_list(self, table: str, column: str):
            return Known(False) if self.typed else False

    def run(adapter: _Adapter):
        config = DataPruneConfig(table="t", adapter={"type": "fake"})
        config.circuit_breaker.max_prune_fraction = 1.0
        config.lineage_guard.enabled = True
        config.cleanup_list_guard.enabled = True
        pipeline = DataPrunePipeline(
            usage_provider=adapter,
            schema_provider=adapter,
            lineage_provider=adapter,
            owner_provider=adapter,
            cleanup_list_provider=adapter,
            config=config,
        )
        result = pipeline.run("t")
        return pipeline, (
            result.prunable,
            result.warnings,
            result.data_source_failures,
            [card.to_dict() for card in result.evidence_cards],
        )

    typed_pipeline, typed = run(_Adapter(True))
    assert typed[0] == ["cold"] and typed[2] == []
    for provider, protocol in (
        (typed_pipeline.lineage_provider, LineageProvider),
        (typed_pipeline.owner_provider, OwnerProvider),
        (typed_pipeline.cleanup_list_provider, CleanupListProvider),
    ):
        assert provides_protocol(provider, protocol)
    view = adapter_values.LineageView(_Adapter(True), "fake")
    config = DataPruneConfig(table="t", adapter={"type": "fake"})
    pipeline = DataPrunePipeline(
        usage_provider=_Adapter(True),
        schema_provider=_Adapter(True),
        lineage_provider=view,
        config=config,
    )
    assert pipeline.lineage_provider is view
