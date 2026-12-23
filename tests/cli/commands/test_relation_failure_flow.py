# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""An unknown relation never guesses a target or resets approvals.

A malformed relation answer fails the scan like a raising hook, and
a failed relation lookup leaves the existing approval standing:
the recommendation refresh is skipped, and emit refuses from the
incomplete run until a clean retry establishes the place. A
declared hook answering None after a known relation likewise
leaves the approval standing, without failing the scan, and the
scan warns that the refresh was skipped.
"""

from __future__ import annotations

from datetime import date

import pytest
from strict_cli_runner import StrictCliRunner

from dataprune.adapters import ADAPTER_REGISTRY, register_adapter
from dataprune.adapters.protocols import ColumnReport, Known, SchemaColumn, Unknown
from dataprune.cli.app import cli, open_sqlite_services

ADAPTER = "relation_probe"
TABLE = "logical_orders"
PHYSICAL = '"warehouse"."physical_orders"'


class _FixtureAdapter:
    adapter_api_version = 1
    emit_dialect = "duckdb"
    relation_mode = "valid"

    def __init__(self, table_name=""):
        self.table_name = table_name

    @classmethod
    def from_options(cls, options, table_name=""):
        return cls(table_name)

    def get_all_columns(self, table):
        return [SchemaColumn("cold", Known("native")), SchemaColumn("hot", Known("native"))]

    def get_column_usage(self, table, window_days):
        return [
            ColumnReport("cold", table, Known(0), Known(date(2020, 1, 1)), Known("VARCHAR")),
            ColumnReport("hot", table, Known(100), Known(date(2020, 1, 1)), Known("VARCHAR")),
        ]

    def get_downstream_consumers(self, table, column):
        return Known([])

    def is_on_cleanup_list(self, table, column):
        return Known(False)

    def get_relation_name(self, table):
        if self.relation_mode == "raise":
            raise RuntimeError("relation service unavailable")
        if self.relation_mode == "malformed":
            return Known(17)
        if self.relation_mode == "none":
            return Unknown("no relation recorded for the table")
        return Known("warehouse.physical_orders")


@pytest.fixture
def probe_adapter():
    register_adapter(ADAPTER, _FixtureAdapter)
    _FixtureAdapter.relation_mode = "valid"
    try:
        yield
    finally:
        ADAPTER_REGISTRY.pop(ADAPTER, None)
        _FixtureAdapter.relation_mode = "valid"


@pytest.fixture
def case_paths(tmp_path, monkeypatch):
    path = tmp_path / "case"
    path.mkdir()
    monkeypatch.chdir(path)
    cfg = path / "cfg.yml"
    cfg.write_text(
        "adapter: {type: relation_probe}\n"
        "circuit_breaker: {max_prune_fraction: 1.0}\n"
        "lineage_guard: {enabled: true}\n"
        "cleanup_list_guard: {enabled: true}\n"
    )
    return {"dir": path, "config": str(cfg), "store": str(path / "store.db")}


def _invoke(args):
    return StrictCliRunner().invoke(cli, args)


def _scan(paths, run_id):
    return _invoke(
        [
            "scan",
            "--adapter",
            ADAPTER,
            "--table",
            TABLE,
            "--config",
            paths["config"],
            "--store",
            paths["store"],
            "--run-id",
            run_id,
            "--no-notify",
        ]
    )


def _approve(paths):
    result = _invoke(
        [
            "approve",
            "--adapter",
            ADAPTER,
            "--table",
            TABLE,
            "--column",
            "cold",
            "--reason",
            "fixture approval",
            "--config",
            paths["config"],
            "--store",
            paths["store"],
        ]
    )
    assert result.exit_code == 0, result.output
    return result


def _emit(paths):
    return _invoke(
        ["emit", "--format", "ddl", "--config", paths["config"], "--store", paths["store"]]
    )


def _state(paths):
    with open_sqlite_services(paths["store"], read_only=True) as services:
        rec = services.recommendations.get(ADAPTER, TABLE, "cold")
        if rec is None:
            return None
        return {
            "state": rec.state.value,
            "generation": rec.generation,
            "relation": rec.relation_name,
        }


def _latest_run(paths):
    with open_sqlite_services(paths["store"], read_only=True) as services:
        return services.runs.latest_run(ADAPTER, TABLE).record


def _assert_relation_failure(paths):
    record = _latest_run(paths)
    assert sorted(record.no_refresh_columns) == ["cold", "hot"]
    assert any(failure.check == "relation" for failure in record.data_source_failures)


def test_malformed_relation_fails_scan_and_emit_refuses_until_retry(
    probe_adapter, case_paths
) -> None:
    _FixtureAdapter.relation_mode = "malformed"
    scanned = _scan(case_paths, "malformed")
    assert scanned.exit_code == 1, scanned.output
    _assert_relation_failure(case_paths)
    assert _state(case_paths) is None

    _FixtureAdapter.relation_mode = "valid"
    assert _scan(case_paths, "clean").exit_code == 0
    _approve(case_paths)
    before = _state(case_paths)
    assert before["state"] == "approved"
    assert before["relation"] == "warehouse.physical_orders"

    _FixtureAdapter.relation_mode = "malformed"
    failed = _scan(case_paths, "malformed-again")
    assert failed.exit_code == 1, failed.output
    _assert_relation_failure(case_paths)
    assert _state(case_paths) == before
    refused = _emit(case_paths)
    assert refused.exit_code != 0, refused.output
    assert "DROP COLUMN" not in refused.output
    assert "recommendations skipped" in refused.output

    _FixtureAdapter.relation_mode = "valid"
    assert _scan(case_paths, "retry").exit_code == 0
    assert _state(case_paths) == before
    emitted = _emit(case_paths)
    assert emitted.exit_code == 0, emitted.output
    assert f"ALTER TABLE {PHYSICAL} DROP COLUMN " in emitted.output


def test_none_relation_after_known_keeps_approval_and_warns(probe_adapter, case_paths) -> None:
    assert _scan(case_paths, "clean").exit_code == 0
    _approve(case_paths)
    before = _state(case_paths)
    assert before["state"] == "approved"
    assert before["relation"] == "warehouse.physical_orders"

    _FixtureAdapter.relation_mode = "none"
    unknown = _scan(case_paths, "unknown")
    assert unknown.exit_code == 0, unknown.output
    assert (
        "Recommendations for 'logical_orders' not refreshed: "
        "the relation lookup returned no relation" in unknown.output
    ), unknown.output
    record = _latest_run(case_paths)
    assert record.relation_name is None
    assert record.data_source_failures == []
    assert _state(case_paths) == before
    refused = _emit(case_paths)
    assert refused.exit_code != 0, refused.output
    assert "DROP COLUMN" not in refused.output
    assert "recommendations skipped" in refused.output

    _FixtureAdapter.relation_mode = "valid"
    assert _scan(case_paths, "retry").exit_code == 0
    assert _state(case_paths) == before
    emitted = _emit(case_paths)
    assert emitted.exit_code == 0, emitted.output
    assert f"ALTER TABLE {PHYSICAL} DROP COLUMN " in emitted.output


def test_raising_relation_scan_preserves_approval(probe_adapter, case_paths) -> None:
    assert _scan(case_paths, "clean").exit_code == 0
    _approve(case_paths)
    before = _state(case_paths)
    assert before["state"] == "approved"
    assert before["relation"] == "warehouse.physical_orders"

    _FixtureAdapter.relation_mode = "raise"
    failed = _scan(case_paths, "outage")
    assert failed.exit_code == 1, failed.output
    _assert_relation_failure(case_paths)
    assert _state(case_paths) == before
    refused = _emit(case_paths)
    assert refused.exit_code != 0, refused.output
    assert "DROP COLUMN" not in refused.output

    _FixtureAdapter.relation_mode = "valid"
    assert _scan(case_paths, "retry").exit_code == 0
    assert _state(case_paths) == before
    emitted = _emit(case_paths)
    assert emitted.exit_code == 0, emitted.output
    assert f"ALTER TABLE {PHYSICAL} DROP COLUMN " in emitted.output
