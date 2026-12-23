# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Provider warning failures surface as scan warnings, not only log lines.

A failing schema-warning lookup or latency note is recorded on the
scan result, so it shows in the scan output and the report. The
scan still succeeds and the verdicts stand: warnings never
decided them.
"""

from __future__ import annotations

from datetime import date

import pytest
from strict_cli_runner import StrictCliRunner

from dataprune.adapters import ADAPTER_REGISTRY, register_adapter
from dataprune.adapters.protocols import ColumnReport, Known, SchemaColumn
from dataprune.cli.app import cli, open_sqlite_services

ADAPTER = "warning_probe"
TABLE = "orders"


class _ProbeAdapter:
    adapter_api_version = 1
    emit_dialect = "duckdb"
    warnings_mode = "raise"
    latency_mode = "ok"

    def __init__(self, table_name=""):
        self.table_name = table_name

    @property
    def usage_latency_note(self):
        """Latency note that raises when the probe is in latency failure mode."""
        if type(self).latency_mode == "raise":
            raise RuntimeError("evil\u202e note \x1b]52;c;eG9zdA==\x07")
        return None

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

    def get_schema_warnings(self):
        if self.warnings_mode == "raise":
            raise RuntimeError("warning service down")
        return {}


@pytest.fixture
def probe_adapter():
    register_adapter(ADAPTER, _ProbeAdapter)
    _ProbeAdapter.warnings_mode = "raise"
    _ProbeAdapter.latency_mode = "ok"
    try:
        yield
    finally:
        ADAPTER_REGISTRY.pop(ADAPTER, None)
        _ProbeAdapter.warnings_mode = "raise"
        _ProbeAdapter.latency_mode = "ok"


@pytest.fixture
def case_paths(tmp_path, monkeypatch):
    path = tmp_path / "case"
    path.mkdir()
    monkeypatch.chdir(path)
    cfg = path / "cfg.yml"
    cfg.write_text(
        "adapter: {type: warning_probe}\n"
        "circuit_breaker: {max_prune_fraction: 1.0}\n"
        "lineage_guard: {enabled: true}\n"
        "cleanup_list_guard: {enabled: true}\n"
    )
    return {"dir": path, "config": str(cfg), "store": str(path / "store.db")}


def _scan(paths, report):
    return StrictCliRunner().invoke(
        cli,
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
            "--no-notify",
            "--output",
            str(report),
        ],
    )


def _prunable(paths):
    with open_sqlite_services(paths["store"], read_only=True) as services:
        record = services.runs.latest_run(ADAPTER, TABLE).record
        return record.prunable, record.warnings


def test_schema_warning_failure_is_a_result_warning(probe_adapter, case_paths, tmp_path) -> None:
    report = tmp_path / "report.md"
    result = _scan(case_paths, report)
    assert result.exit_code == 0, result.output
    warning = "Failed to retrieve adapter schema warnings: warning service down"
    assert warning in result.output, result.output
    assert warning in report.read_text(), report.read_text()
    prunable, warnings = _prunable(case_paths)
    assert prunable == ["cold"]
    assert warnings.get("schema_warnings_error") == warning


def test_latency_note_failure_through_cli_header_is_a_result_warning(
    probe_adapter, case_paths, tmp_path
) -> None:
    """A raising latency note fails the header read, not the scan.

    The property raises on the adapter itself, so the scan
    header hits it first: the scan still exits 0, the failure
    is recorded once on the result with its hostile text
    escaped in the output and the report, and the verdicts
    stand.
    """
    from dataprune.core.text import escape_comment_text, escape_markdown_text

    _ProbeAdapter.warnings_mode = "ok"
    _ProbeAdapter.latency_mode = "raise"
    hostile = "evil\u202e note \x1b]52;c;eG9zdA==\x07"
    warning = f"Failed to retrieve adapter latency note: {hostile}"
    report = tmp_path / "report.md"
    result = _scan(case_paths, report)
    assert result.exit_code == 0, result.output
    assert hostile not in result.output, result.output
    assert escape_comment_text(warning) in result.output, result.output
    report_text = report.read_text()
    assert hostile not in report_text, report_text
    assert escape_markdown_text(warning) in report_text, report_text
    prunable, warnings = _prunable(case_paths)
    assert prunable == ["cold"]
    assert warnings.get("usage_latency_error") == warning
    assert list(warnings.values()).count(warning) == 1
