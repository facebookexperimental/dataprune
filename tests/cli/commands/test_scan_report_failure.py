# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
#

"""A report failure never hides the newer scan result.

The report is a side output: when writing it fails, the completed
pipeline result must still persist, the scan must continue with the
remaining tables, and the failure must make the exit code non-zero.
"""

from __future__ import annotations

from datetime import date

import pytest
import yaml

from dataprune.adapters import ADAPTER_REGISTRY
from dataprune.adapters.protocols import ColumnReport, Known, SchemaColumn, SourceValue, Unknown
from dataprune.cli.app import cli


class _CountsAdapter:
    """One column per table, with a query count the test sets between scans."""

    adapter_api_version = 1
    # No native/derived kind source, so that guard reads NOT APPLICABLE.
    declared_capabilities = {"column_kind": False}
    COUNTS: dict[str, int] = {}
    COLUMNS: dict[str, str] = {}
    FAIL: set[str] = set()

    def __init__(self, table_name: str = "") -> None:
        self.table_name = table_name

    @classmethod
    def from_options(cls, options, table_name: str = "") -> _CountsAdapter:
        return cls(table_name)

    def get_all_columns(self, table: str) -> list[SchemaColumn]:
        if table in self.FAIL:
            raise RuntimeError("boom")
        return [SchemaColumn(name=self.COLUMNS.get(table, "x"))]

    def get_column_usage(self, table: str, window_days: int) -> list[ColumnReport]:
        return [
            ColumnReport(
                name=self.COLUMNS.get(table, "x"),
                table=table,
                query_count=Known(self.COUNTS.get(table, 0)),
                created_on=Known(date(2020, 1, 1)),
                data_type=Known("VARCHAR"),
            )
        ]

    def get_downstream_consumers(self, table: str, column: str) -> SourceValue[list[str]]:
        return Known([])

    def resolve_owner(self, table: str, column: str) -> SourceValue[str]:
        return Known("team-test")

    def is_keep_alive(self, table: str, column: str) -> SourceValue[bool]:
        return Known(False)

    def get_keep_alive_tags(self, table: str, column: str) -> SourceValue[list[str]]:
        return Known([])

    def is_on_cleanup_list(self, table: str, column: str) -> SourceValue[bool]:
        return Known(False)

    def get_cleanup_list_version(self, table: str, column: str) -> SourceValue[str]:
        return Unknown("cleanup-list version not reported")

    def describe(self) -> dict:
        return {"source": "counts", "manifest_path": None, "has_catalog": True}

    def get_schema_warnings(self) -> dict[str, str]:
        return {}


def _config(tmp_path, tables: list[str]):
    path = tmp_path / "dataprune.yml"
    path.write_text(
        yaml.safe_dump(
            {
                "adapter": {"type": "counts"},
                "tables": [{"name": t} for t in tables],
                # One column per table: allow the breaker to pass a full-table prune.
                "circuit_breaker": {"enabled": True, "max_prune_fraction": 1.0},
                # Guards the adapter evaluates, so emit gates on the
                # verdicts, not on unevaluated guards.
                "lineage_guard": {"enabled": True},
                "cleanup_list_guard": {"enabled": True},
            }
        ),
        encoding="utf-8",
    )
    return path


def _assert_on_stderr(result, *texts: str) -> None:
    """Stream reads stay here: the guard only allows them on direct fixture results."""
    for text in texts:
        assert text in result.stderr, text


def _assert_absent(result, text: str) -> None:
    """A phrase must appear on neither stream."""
    assert text not in result.stdout + result.stderr, text


def _scan(
    tmp_path, monkeypatch, cli_runner, config, store, output=None, no_notify=True, run_id=None
):
    monkeypatch.chdir(tmp_path)
    args = [
        "scan",
        "--config",
        str(config),
        "--store",
        str(store),
    ]
    if no_notify:
        args.append("--no-notify")
    if output is not None:
        args += ["--output", str(output)]
    if run_id is not None:
        args += ["--run-id", run_id]
    return cli_runner.invoke(cli, args)


def _approve(tmp_path, monkeypatch, cli_runner, store, table, column="x"):
    monkeypatch.chdir(tmp_path)
    return cli_runner.invoke(
        cli,
        [
            "approve",
            "--table",
            table,
            "--column",
            column,
            "--reason",
            "approved in test",
            "--store",
            str(store),
        ],
    )


def _emit(tmp_path, monkeypatch, cli_runner, store, table=None):
    monkeypatch.chdir(tmp_path)
    args = ["emit", "--format", "ddl", "--store", str(store)]
    if table is not None:
        args += ["--table", table]
    return cli_runner.invoke(cli, args)


def test_failed_report_rescan_does_not_emit_stale_drop(
    tmp_path, monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    """Approve a PRUNE, then rescan with usage and a bad report path."""
    monkeypatch.setitem(ADAPTER_REGISTRY, "counts", _CountsAdapter)
    config = _config(tmp_path, ["x"])
    store = tmp_path / "dataprune.db"
    _CountsAdapter.COUNTS = {"x": 0}
    result = _scan(tmp_path, monkeypatch, cli_runner, config, store)
    assert result.exit_code == 0, result.output
    result = _approve(tmp_path, monkeypatch, cli_runner, store, "x")
    assert result.exit_code == 0, result.output
    # Rescan with usage: the verdict flips to KEEP. The report path is a
    # directory, so writing the report fails — but the new result must
    # still persist, and emit must not print the old DROP.
    report_dir = tmp_path / "report"
    report_dir.mkdir()
    _CountsAdapter.COUNTS = {"x": 100}
    result = _scan(tmp_path, monkeypatch, cli_runner, config, store, output=report_dir)
    assert result.exit_code == 1, result.output
    # The per-table line names the exception class and the remedy;
    # the saved claim lands only in the end-of-scan summary, after
    # the save.
    _assert_on_stderr(result, "Failed to write report")
    _assert_on_stderr(result, "IsADirectoryError")
    _assert_on_stderr(result, "same --run-id")
    _assert_on_stderr(result, "1 table(s) had report failures (results saved):")
    result = _emit(tmp_path, monkeypatch, cli_runner, store)
    assert result.exit_code == 0, result.output
    assert "DROP COLUMN" not in result.output


def test_multi_table_scan_continues_after_first_report_fails(
    tmp_path, monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    """First table's report fails (a directory sits at its report path); the second still scans."""
    monkeypatch.setitem(ADAPTER_REGISTRY, "counts", _CountsAdapter)
    config = _config(tmp_path, ["a", "b"])
    store = tmp_path / "dataprune.db"
    _CountsAdapter.COUNTS = {"a": 0, "b": 0}
    # The first table's report path is a directory, so only its report fails.
    (tmp_path / "out_a.md").mkdir()
    result = _scan(tmp_path, monkeypatch, cli_runner, config, store, output=tmp_path / "out.md")
    assert result.exit_code == 1, result.output
    _assert_on_stderr(result, "Failed to write report")
    _assert_on_stderr(result, "1 table(s) had report failures (results saved):")
    # The second table's report was written.
    assert (tmp_path / "out_b.md").is_file()
    # Both tables' results persisted: approving both and emitting prints both DROPs.
    for table in ("a", "b"):
        result = _approve(tmp_path, monkeypatch, cli_runner, store, table)
        assert result.exit_code == 0, result.output
    for table in ("a", "b"):
        result = _emit(tmp_path, monkeypatch, cli_runner, store, table)
        assert result.exit_code == 0, result.output
        assert result.output.count("DROP COLUMN") == 1


def test_report_failure_still_notifies(
    tmp_path, monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    """Notify runs after a report failure: the report never blocks it."""
    monkeypatch.setitem(ADAPTER_REGISTRY, "counts", _CountsAdapter)
    config = _config(tmp_path, ["x"])
    store = tmp_path / "dataprune.db"
    _CountsAdapter.COUNTS = {"x": 0}
    report_dir = tmp_path / "report"
    report_dir.mkdir()
    result = _scan(
        tmp_path,
        monkeypatch,
        cli_runner,
        config,
        store,
        output=report_dir,
        no_notify=False,
    )
    assert result.exit_code == 1, result.output
    _assert_on_stderr(result, "Failed to write report")
    assert "[notify:stdout] Notification summary:" in result.output
    _assert_on_stderr(result, "1 table(s) had report failures (results saved):")


def test_report_failure_without_store_reports_unsaved(
    tmp_path, monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    """No store, no save: the summary says so instead of claiming saved."""
    monkeypatch.setitem(ADAPTER_REGISTRY, "counts", _CountsAdapter)
    config = _config(tmp_path, ["x"])
    _CountsAdapter.COUNTS = {"x": 0}
    report_dir = tmp_path / "report"
    report_dir.mkdir()
    monkeypatch.chdir(tmp_path)
    result = cli_runner.invoke(
        cli,
        [
            "scan",
            "--no-notify",
            "--config",
            str(config),
            "--output",
            str(report_dir),
        ],
    )
    assert result.exit_code == 1, result.output
    _assert_on_stderr(result, "Failed to write report")
    _assert_on_stderr(result, "1 table(s) had report failures (results not saved):")
    _assert_absent(result, "results saved):")


def test_failed_save_after_failed_report_claims_not_saved(
    tmp_path, monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    """A failed save after a failed report claims not saved, never saved."""
    monkeypatch.setitem(ADAPTER_REGISTRY, "counts", _CountsAdapter)
    config = _config(tmp_path, ["x"])
    store = tmp_path / "dataprune.db"
    _CountsAdapter.COUNTS = {"x": 0}
    report_dir = tmp_path / "report"
    report_dir.mkdir()

    def _failing_save(*args, **kwargs):
        raise RuntimeError("save failed")

    monkeypatch.setattr("dataprune.services.scan.save_table_scan", _failing_save)
    result = _scan(tmp_path, monkeypatch, cli_runner, config, store, output=report_dir)
    assert result.exit_code == 1, result.output
    _assert_on_stderr(result, "Failed to write report")
    # The save failed too, so the persistence failure is reported
    # alongside the report failure.
    _assert_on_stderr(result, "Scan could not persist what emit reads back:")
    _assert_on_stderr(result, "1 table(s) had report failures (results not saved):")
    _assert_absent(result, "results saved):")


def test_empty_report_error_prints_class_alone(
    tmp_path, monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    """An empty report error prints the class alone, never a dangling colon."""
    monkeypatch.setitem(ADAPTER_REGISTRY, "counts", _CountsAdapter)
    config = _config(tmp_path, ["x"])
    store = tmp_path / "dataprune.db"
    _CountsAdapter.COUNTS = {"x": 0}

    def _empty_error(*args, **kwargs):
        raise RuntimeError()

    monkeypatch.setattr("dataprune.services.scan.write_report", _empty_error)
    result = _scan(tmp_path, monkeypatch, cli_runner, config, store, output=tmp_path / "out.md")
    assert result.exit_code == 1, result.output
    _assert_on_stderr(result, "RuntimeError. Fix the report output")
    _assert_absent(result, "RuntimeError: ")


def test_slash_table_labels_do_not_lose_rescan(
    tmp_path, monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    """Slash labels sanitize to report files; the rescan still persists and emit shows no stale DROP."""
    monkeypatch.setitem(ADAPTER_REGISTRY, "counts", _CountsAdapter)
    tables = ["folder/orders", "folder/items"]
    config = _config(tmp_path, tables)
    store = tmp_path / "dataprune.db"
    _CountsAdapter.COLUMNS = {"folder/orders": "cold"}
    _CountsAdapter.COUNTS = {"folder/orders": 0, "folder/items": 0}
    result = _scan(tmp_path, monkeypatch, cli_runner, config, store)
    assert result.exit_code == 0, result.output
    result = _approve(tmp_path, monkeypatch, cli_runner, store, "folder/orders", column="cold")
    assert result.exit_code == 0, result.output
    # Rescan with usage: cold flips to KEEP. The slash labels must not
    # break the report paths: each table gets its own sanitized file.
    _CountsAdapter.COUNTS = {"folder/orders": 100, "folder/items": 100}
    result = _scan(tmp_path, monkeypatch, cli_runner, config, store, output=tmp_path / "out.md")
    assert result.exit_code == 0, result.output
    assert (tmp_path / "out_folder_orders.md").is_file()
    assert (tmp_path / "out_folder_items.md").is_file()
    result = _emit(tmp_path, monkeypatch, cli_runner, store, "folder/orders")
    assert result.exit_code == 0, result.output
    assert "DROP COLUMN" not in result.output


def test_same_sanitized_name_tables_keep_separate_reports(
    tmp_path, monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    """Two labels sanitizing to one name get suffixed files, not one overwritten file."""
    monkeypatch.setitem(ADAPTER_REGISTRY, "counts", _CountsAdapter)
    config = _config(tmp_path, ["a/b", "a_b"])
    store = tmp_path / "dataprune.db"
    _CountsAdapter.COLUMNS = {}
    _CountsAdapter.COUNTS = {"a/b": 0, "a_b": 100}
    result = _scan(tmp_path, monkeypatch, cli_runner, config, store, output=tmp_path / "out.md")
    assert result.exit_code == 0, result.output
    first = tmp_path / "out_a_b.md"
    second = tmp_path / "out_a_b_2.md"
    assert first.is_file()
    assert second.is_file()
    assert "a/b" in first.read_text(encoding="utf-8")
    assert "a/b" not in second.read_text(encoding="utf-8")


def test_resume_keeps_each_table_report_name(
    tmp_path, monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    """A resumed table keeps its precomputed name; it never takes a skipped table's name."""
    monkeypatch.setitem(ADAPTER_REGISTRY, "counts", _CountsAdapter)
    store = tmp_path / "dataprune.db"
    config = _config(tmp_path, ["a/b", "a_b"])
    _CountsAdapter.COLUMNS = {}
    _CountsAdapter.COUNTS = {"a/b": 0, "a_b": 0}
    _CountsAdapter.FAIL = {"a_b"}
    # First run: a/b writes its report; a_b fails and writes none.
    result = _scan(
        tmp_path, monkeypatch, cli_runner, config, store, output=tmp_path / "out.md", run_id="run-1"
    )
    assert result.exit_code == 1, result.output
    assert "a/b" in (tmp_path / "out_a_b.md").read_text(encoding="utf-8")
    assert not (tmp_path / "out_a_b_2.md").exists()
    # Resume: a/b is done, so it keeps its name; a_b retries and takes
    # the precomputed suffixed name instead of overwriting a/b's report.
    _CountsAdapter.FAIL = set()
    result = _scan(
        tmp_path, monkeypatch, cli_runner, config, store, output=tmp_path / "out.md", run_id="run-1"
    )
    assert result.exit_code == 0, result.output
    assert "a/b" in (tmp_path / "out_a_b.md").read_text(encoding="utf-8")
    assert (tmp_path / "out_a_b_2.md").is_file()
    assert "a/b" not in (tmp_path / "out_a_b_2.md").read_text(encoding="utf-8")


def test_case_only_names_keep_separate_reports(
    tmp_path, monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    """Names differing only in case get suffixed files: they share one file on case-insensitive systems."""
    monkeypatch.setitem(ADAPTER_REGISTRY, "counts", _CountsAdapter)
    config = _config(tmp_path, ["Orders", "orders"])
    store = tmp_path / "dataprune.db"
    _CountsAdapter.COLUMNS = {}
    _CountsAdapter.COUNTS = {"Orders": 0, "orders": 100}
    result = _scan(tmp_path, monkeypatch, cli_runner, config, store, output=tmp_path / "out.md")
    assert result.exit_code == 0, result.output
    assert (tmp_path / "out_Orders.md").is_file()
    assert (tmp_path / "out_orders_2.md").is_file()


def test_case_only_names_keep_separate_reports_reversed(
    tmp_path, monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    """The same, with the lowercase name first: uniqueness is case-insensitive in both orders."""
    monkeypatch.setitem(ADAPTER_REGISTRY, "counts", _CountsAdapter)
    config = _config(tmp_path, ["orders", "Orders"])
    store = tmp_path / "dataprune.db"
    _CountsAdapter.COLUMNS = {}
    _CountsAdapter.COUNTS = {"orders": 0, "Orders": 100}
    result = _scan(tmp_path, monkeypatch, cli_runner, config, store, output=tmp_path / "out.md")
    assert result.exit_code == 0, result.output
    assert (tmp_path / "out_orders.md").is_file()
    assert (tmp_path / "out_Orders_2.md").is_file()
