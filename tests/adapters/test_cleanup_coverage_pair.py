# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""The cleanup-list coverage hooks are a pair: one alone is refused.

The cleanup-list guard reads coverage only from a provider that
defines both ``covers_table`` and ``coverage_warning``, so an adapter
defining exactly one would never have it called. Registration refuses
a half pair, and a pipeline refuses an unregistered half instance
before any table is scanned. Both methods, or neither, still work.
"""

from __future__ import annotations

import pytest
from guard_contexts import make_guard_context
from helpers import make_column
from outcomes import assert_refused

from dataprune.adapters import ADAPTER_REGISTRY, register_adapter
from dataprune.adapters._contract import AdapterContractError, validate_adapter_hooks
from dataprune.adapters.protocols import ADAPTER_API_VERSION, Known
from dataprune.cli.app import cli
from dataprune.core.adapter_values import CleanupView
from dataprune.core.config import DataPruneConfig
from dataprune.core.guards.cleanup_list import CleanupListGuard, CleanupListGuardConfig
from dataprune.core.pipeline import DataPrunePipeline


class _Adapter:
    adapter_api_version = ADAPTER_API_VERSION

    def __init__(self, table_name: str = "orders"):
        self._table_name = table_name
        self.calls: list[str] = []

    def get_all_columns(self, table):
        self.calls.append("get_all_columns")
        return []

    def get_column_usage(self, table, window_days):
        self.calls.append("get_column_usage")
        return []


class _CoversOnlyAdapter(_Adapter):
    def covers_table(self, table):
        self.calls.append(f"covers_table:{table}")
        return Known(False)


class _WarningOnlyAdapter(_Adapter):
    def coverage_warning(self, table):
        return "no cleanup entries"


class _FullCoverageAdapter(_CoversOnlyAdapter):
    def coverage_warning(self, table):
        return "no cleanup entries"

    def is_on_cleanup_list(self, table, column):
        return Known(False)


class _ClassCoverageAdapter(_CoversOnlyAdapter):
    def is_on_cleanup_list(self, table, column):
        return Known(False)


class _CoversOnlyCleanupProvider:
    def is_on_cleanup_list(self, table, column):
        return Known(False)

    def covers_table(self, table):
        return Known(True)


_HALF_ADAPTERS = [
    (_CoversOnlyAdapter, "covers_table", "coverage_warning"),
    (_WarningOnlyAdapter, "coverage_warning", "covers_table"),
]


def _refusal(adapter_name: str, present: str, missing: str) -> str:
    return (
        f"Adapter {adapter_name!r}: implements {present!r} without {missing!r} "
        "— a half cleanup-list coverage adapter is refused; "
        "implement both cleanup-list coverage methods, or neither"
    )


def _config() -> DataPruneConfig:
    return DataPruneConfig(table="orders", adapter={"type": "halfcoverage"})


@pytest.mark.parametrize(("adapter_cls", "present", "missing"), _HALF_ADAPTERS)
def test_validate_adapter_hooks_refuses_a_half_coverage_pair(
    adapter_cls, present: str, missing: str
) -> None:
    with pytest.raises(AdapterContractError) as excinfo:
        validate_adapter_hooks("halfcoverage", adapter_cls)
    assert str(excinfo.value) == _refusal("halfcoverage", present, missing)


@pytest.mark.parametrize("adapter_cls", [_FullCoverageAdapter, _Adapter])
def test_validate_adapter_hooks_accepts_both_coverage_methods_or_neither(adapter_cls) -> None:
    validate_adapter_hooks("halfcoverage", adapter_cls)


@pytest.mark.parametrize(("adapter_cls", "present", "missing"), _HALF_ADAPTERS)
def test_register_adapter_refuses_a_half_coverage_pair(
    adapter_cls, present: str, missing: str
) -> None:
    with pytest.raises(AdapterContractError) as excinfo:
        register_adapter("halfcoverage", adapter_cls)
    assert str(excinfo.value) == _refusal("halfcoverage", present, missing)
    assert "halfcoverage" not in ADAPTER_REGISTRY


@pytest.mark.parametrize(("adapter_cls", "present", "missing"), _HALF_ADAPTERS)
def test_pipeline_refuses_an_unregistered_half_adapter_before_any_table(
    adapter_cls, present: str, missing: str
) -> None:
    """No cleanup slot: the adapter wired as usage/schema is still refused."""
    adapter = adapter_cls()
    with pytest.raises(AdapterContractError) as excinfo:
        DataPrunePipeline(usage_provider=adapter, schema_provider=adapter, config=_config())
    assert str(excinfo.value) == _refusal("halfcoverage", present, missing)
    assert adapter.calls == []


@pytest.mark.parametrize("pre_wrapped", [False, True])
def test_pipeline_refuses_a_distinct_half_cleanup_provider(pre_wrapped: bool) -> None:
    adapter = _Adapter()
    provider = _CoversOnlyCleanupProvider()
    with pytest.raises(AdapterContractError) as excinfo:
        DataPrunePipeline(
            usage_provider=adapter,
            schema_provider=adapter,
            cleanup_list_provider=(
                CleanupView(provider, "halfcoverage") if pre_wrapped else provider
            ),
            config=_config(),
        )
    assert str(excinfo.value) == _refusal("halfcoverage", "covers_table", "coverage_warning")
    assert adapter.calls == []


def test_pipeline_accepts_a_full_coverage_pair() -> None:
    adapter = _FullCoverageAdapter()
    pipeline = DataPrunePipeline(
        usage_provider=adapter,
        schema_provider=adapter,
        cleanup_list_provider=adapter,
        config=_config(),
    )
    assert isinstance(pipeline.cleanup_list_provider, CleanupView)


def test_pipeline_accepts_an_adapter_with_neither_coverage_method() -> None:
    adapter = _Adapter()
    pipeline = DataPrunePipeline(usage_provider=adapter, schema_provider=adapter, config=_config())
    assert pipeline.cleanup_list_provider is None


def test_cli_scan_refuses_a_registry_bypass_half_adapter(tmp_path, monkeypatch, cli_runner) -> None:
    """A covers-only adapter has no cleanup slot, yet the scan refuses it cleanly."""
    monkeypatch.setitem(ADAPTER_REGISTRY, "halfcoverage", _CoversOnlyAdapter)
    monkeypatch.chdir(tmp_path)
    result = cli_runner.invoke(
        cli, ["scan", "--adapter", "halfcoverage", "--table", "orders", "--no-notify"]
    )
    assert_refused(result, message=_refusal("halfcoverage", "covers_table", "coverage_warning"))


@pytest.mark.parametrize(
    ("present", "missing"),
    [("covers_table", "coverage_warning"), ("coverage_warning", "covers_table")],
)
def test_pipeline_refuses_an_instance_only_half_coverage_pair(present: str, missing: str) -> None:
    adapter = _Adapter()
    if present == "covers_table":
        adapter.covers_table = lambda table: Known(True)
    else:
        adapter.coverage_warning = lambda table: "no cleanup entries"
    with pytest.raises(AdapterContractError) as excinfo:
        DataPrunePipeline(usage_provider=adapter, schema_provider=adapter, config=_config())
    assert str(excinfo.value) == _refusal("halfcoverage", present, missing)
    assert adapter.calls == []


def test_guard_uses_a_class_and_instance_coverage_pair() -> None:
    adapter = _ClassCoverageAdapter()

    def coverage_warning(table):
        adapter.calls.append(f"coverage_warning:{table}")
        return "orders has no cleanup entries"

    adapter.coverage_warning = coverage_warning
    pipeline = DataPrunePipeline(
        usage_provider=adapter,
        schema_provider=adapter,
        cleanup_list_provider=adapter,
        config=_config(),
    )
    result = CleanupListGuard().run(
        [make_column("col_a", table="orders", age_days=400)],
        CleanupListGuardConfig(enabled=True, columns=[]),
        context=make_guard_context(cleanup_list_provider=pipeline.cleanup_list_provider),
    )
    assert [column.name for column in result.passed] == ["col_a"]
    assert result.metadata["warning"] == "orders has no cleanup entries"
    assert adapter.calls == ["covers_table:orders", "coverage_warning:orders"]


def test_pipeline_refuses_a_coverage_method_set_to_none_on_the_instance() -> None:
    adapter = _FullCoverageAdapter()
    adapter.covers_table = None
    with pytest.raises(AdapterContractError) as excinfo:
        DataPrunePipeline(usage_provider=adapter, schema_provider=adapter, config=_config())
    assert str(excinfo.value) == _refusal("halfcoverage", "coverage_warning", "covers_table")
    assert adapter.calls == []


def test_registration_ignores_a_metaclass_coverage_method() -> None:
    class _CoverageMeta(type):
        def covers_table(cls, table):
            return Known(True)

    class _MetaclassCoverageAdapter(_WarningOnlyAdapter, metaclass=_CoverageMeta):
        pass

    with pytest.raises(AdapterContractError) as excinfo:
        register_adapter("metacoverage", _MetaclassCoverageAdapter)
    assert str(excinfo.value) == _refusal("metacoverage", "coverage_warning", "covers_table")
    assert "metacoverage" not in ADAPTER_REGISTRY
