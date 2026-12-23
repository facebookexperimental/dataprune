# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Usage windows come from the adapter, not from a fixed set.

Core accepts any positive window up to 30. An adapter may declare
`supported_usage_windows` (a class attribute, inherited through
the MRO); absent means core's old {1, 7, 30}. The pipeline checks
the declaration once, at construction, before any table and
before any record is written. For an adapter declaring {1, 7, 30},
a window of 14 is refused with the same message and exit code as
before.
"""

from __future__ import annotations

from datetime import date

import pytest
from pydantic import ValidationError

from dataprune.adapters._contract import AdapterContractError
from dataprune.adapters.duckdb_adapter import DuckDBAdapter
from dataprune.adapters.protocols import ColumnReport, Known, SchemaColumn
from dataprune.cli.app import cli
from dataprune.core.adapter_values import KeepAliveView
from dataprune.core.config import DataPruneConfig
from dataprune.core.guards.usage import UsageGuardConfig
from dataprune.core.pipeline import DataPrunePipeline

TODAY_MESSAGE = "window_days must be one of [1, 7, 30] (adapter supports 1d/7d/30d); got 14"


class _Schema:
    def get_all_columns(self, table):
        return [SchemaColumn(name="a", kind=Known("native"))]


class _Usage:
    supported_usage_windows = None

    def __init__(self, windows=None):
        if windows is not None:
            self.supported_usage_windows = windows

    def get_column_usage(self, table, window):
        return [
            ColumnReport(
                name="a", table=table, query_count=Known(0), created_on=Known(date(2020, 1, 1))
            )
        ]


def _pipeline(usage, window: int):
    config = DataPruneConfig(table="t")
    config.usage_guard.window_days = window
    config.circuit_breaker.enabled = False
    return DataPrunePipeline(
        usage_provider=usage,
        schema_provider=_Schema(),
        config=config,
    )


def test_config_accepts_any_window_up_to_30() -> None:
    assert UsageGuardConfig(window_days=1).window_days == 1
    assert UsageGuardConfig(window_days=14).window_days == 14
    assert UsageGuardConfig(window_days=30).window_days == 30


@pytest.mark.parametrize("bad", [0, -1, 31, 365])
def test_config_still_rejects_out_of_range(bad) -> None:
    with pytest.raises(ValidationError):
        UsageGuardConfig(window_days=bad)


def test_pipeline_refuses_unsupported_window() -> None:
    with pytest.raises(AdapterContractError) as exc_info:
        _pipeline(_Usage({1, 7, 30}), 14)
    assert str(exc_info.value) == TODAY_MESSAGE


def test_pipeline_accepts_declared_window() -> None:
    result = _pipeline(_Usage({1, 7, 14, 30}), 14).run("t")
    assert result.prunable == ["a"]


def test_pipeline_refuses_undeclared_window_with_old_default() -> None:
    # Absent means core's old {1, 7, 30}: an undeclared adapter
    # refuses 14, and accepts a window inside the old set.
    with pytest.raises(AdapterContractError) as exc_info:
        _pipeline(_Usage(), 14)
    assert str(exc_info.value) == TODAY_MESSAGE
    assert _pipeline(_Usage(), 7).run("t").prunable == ["a"]


def test_pipeline_refuses_malformed_declaration() -> None:
    with pytest.raises(AdapterContractError, match="supported_usage_windows"):
        _pipeline(_Usage("all"), 14)


def test_subclass_inherits_supported_windows() -> None:
    class _BaseUsage(_Usage):
        supported_usage_windows = {1, 7, 30}

    class _ChildUsage(_BaseUsage):
        pass

    with pytest.raises(AdapterContractError) as exc_info:
        _pipeline(_ChildUsage(), 14)
    assert str(exc_info.value) == TODAY_MESSAGE
    assert _pipeline(_ChildUsage(), 7).run("t").prunable == ["a"]


def test_any_window_adapters_declare_full_range() -> None:
    from dataprune.adapters.databricks import DatabricksAdapter
    from dataprune.adapters.dbt_adapter import DbtAdapter
    from dataprune.adapters.snowflake import SnowflakeAdapter

    full = frozenset(range(1, 31))
    assert SnowflakeAdapter.supported_usage_windows == full
    assert DatabricksAdapter.supported_usage_windows == full
    assert DbtAdapter.supported_usage_windows == full


def test_scan_unsupported_window_exits_1_with_nothing_written(tmp_path, monkeypatch, cli_runner):
    monkeypatch.setenv("DATAPRUNE_ACTOR", "exit_tester")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(DuckDBAdapter, "supported_usage_windows", {1, 7, 30}, raising=False)
    cfg = tmp_path / "dataprune.yml"
    cfg.write_text(
        "adapter:\n  type: duckdb\ntable: synthetic_wide_table\n\nusage_guard:\n  window_days: 14\n"
    )
    store_path = tmp_path / "new.db"
    out = cli_runner.invoke(
        cli, ["scan", "--config", str(cfg), "--no-notify", "--store", str(store_path)]
    )
    assert out.exit_code == 1, out.stdout + out.stderr
    assert TODAY_MESSAGE in out.stdout + out.stderr
    assert "Traceback" not in out.stdout + out.stderr
    assert "Pipeline failed for table" not in out.stdout + out.stderr
    assert not store_path.exists()


def test_evidence_unsupported_window_exits_1_with_nothing_written(
    tmp_path, monkeypatch, cli_runner
):
    monkeypatch.setenv("DATAPRUNE_ACTOR", "exit_tester")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(DuckDBAdapter, "supported_usage_windows", {1, 7, 30}, raising=False)
    cfg = tmp_path / "dataprune.yml"
    cfg.write_text(
        "adapter:\n  type: duckdb\ntable: synthetic_wide_table\n\nusage_guard:\n  window_days: 14\n"
    )
    store_path = tmp_path / "new.db"
    out = cli_runner.invoke(
        cli,
        [
            "evidence",
            "--table",
            "synthetic_wide_table",
            "--config",
            str(cfg),
            "--fresh",
            "--store",
            str(store_path),
        ],
    )
    assert out.exit_code == 1, out.stdout + out.stderr
    assert TODAY_MESSAGE in out.stdout + out.stderr
    assert "Traceback" not in out.stdout + out.stderr
    assert not store_path.exists()


def test_subclass_capabilities_not_inherited_zero_prune() -> None:
    from dataprune.core.config import DataPruneConfig
    from dataprune.core.pipeline import DataPrunePipeline

    class _SubDuck(DuckDBAdapter):
        pass

    def _run(adapter):
        config = DataPruneConfig(table="synthetic_wide_table")
        config.circuit_breaker.enabled = False
        pipeline = DataPrunePipeline(
            usage_provider=adapter,
            schema_provider=adapter,
            lineage_provider=adapter,
            owner_provider=adapter,
            keep_alive_provider=KeepAliveView(adapter, "duckdb"),
            cleanup_list_provider=adapter,
            config=config,
        )
        return pipeline.run("synthetic_wide_table")

    # The parent's declared capabilities are not inherited: without
    # them the column-kind guard runs, kinds are unknown, and nothing
    # is prunable.
    assert _run(_SubDuck()).prunable == []
    # Control: the parent adapter declares column_kind False, so its
    # columns pass the column-kind guard and the scan finds prunable.
    assert len(_run(DuckDBAdapter()).prunable) > 0


def test_subclass_windows_inherited_through_duckdb(monkeypatch) -> None:
    from dataprune.core.config import DataPruneConfig
    from dataprune.core.pipeline import DataPrunePipeline

    class _SubDuck(DuckDBAdapter):
        pass

    monkeypatch.setattr(DuckDBAdapter, "supported_usage_windows", {1, 7, 30}, raising=False)

    def _pipeline(window):
        config = DataPruneConfig(table="synthetic_wide_table")
        config.usage_guard.window_days = window
        return DataPrunePipeline(
            usage_provider=_SubDuck(),
            schema_provider=_SubDuck(),
            config=config,
        )

    with pytest.raises(AdapterContractError) as exc_info:
        _pipeline(14)
    assert str(exc_info.value) == TODAY_MESSAGE
    _pipeline(7)
