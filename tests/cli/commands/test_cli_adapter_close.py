# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""The adapter's close() runs exactly once per command.

The command closes the adapter in a ``finally`` covering every exit
path; the at-exit hook is only a backstop and never re-closes. The
fake below counts every close() call, so a double close fails.
"""

from __future__ import annotations

import yaml

from dataprune.adapters import ADAPTER_REGISTRY
from dataprune.adapters.protocols import ColumnReport, ScanContext, SchemaColumn
from dataprune.cli.app import cli
from dataprune.storage.sqlite_backend import SqliteBackend


class _ClosingAdapter:
    """Counts every close() call; close is not self-guarding."""

    # No kind distinction: previously this fake had no with-kind method.
    declared_capabilities = {"column_kind": False}

    adapter_api_version = 1
    CLOSED: list[str] = []
    FAILURE: str | None = None

    def __init__(self, table_name: str = "") -> None:
        self.table_name = table_name

    def set_scan_context(self, context: ScanContext) -> None:
        pass

    def get_all_columns(self, table: str) -> list[SchemaColumn]:
        if self.FAILURE == "keyboard":
            raise KeyboardInterrupt
        if self.FAILURE == "exit":
            raise SystemExit(1)
        if self.FAILURE == "table":
            raise RuntimeError("table read failed")
        return [SchemaColumn(name="A")]

    def get_column_usage(self, table: str, window_days: int) -> list[ColumnReport]:
        return []

    def close(self) -> None:
        self.CLOSED.append("closed")


def _assert_on_stderr(result, text: str) -> None:
    """Stream reads stay here: the guard only allows them on direct fixture results."""
    assert text in result.stderr, text


def _run_scan(tmp_path, monkeypatch, cli_runner, failure):
    _ClosingAdapter.CLOSED.clear()
    _ClosingAdapter.FAILURE = failure
    monkeypatch.setitem(ADAPTER_REGISTRY, "closing", _ClosingAdapter)
    monkeypatch.chdir(tmp_path)
    config_path = tmp_path / "dataprune.yml"
    config_path.write_text(
        yaml.safe_dump({"adapter": {"type": "closing"}, "tables": [{"name": "T1"}]}),
        encoding="utf-8",
    )
    return cli_runner.invoke(cli, ["scan", "--no-notify", "--config", str(config_path)])


def test_close_runs_on_keyboard_interrupt(tmp_path, monkeypatch, cli_runner) -> None:
    result = _run_scan(tmp_path, monkeypatch, cli_runner, "keyboard")
    assert _ClosingAdapter.CLOSED == ["closed"]
    # Click converts the interrupt to SystemExit(1) under CliRunner;
    # the real entry point's clean-130 contract is covered by
    # tests/cli/test_cli_interrupt.py. What matters here is the close.
    assert result.exit_code == 1


def test_close_runs_on_early_exit(tmp_path, monkeypatch, cli_runner) -> None:
    result = _run_scan(tmp_path, monkeypatch, cli_runner, "exit")
    assert _ClosingAdapter.CLOSED == ["closed"]
    assert result.exit_code == 1


class _SlotsAdapter:
    """Slots adapter with no close(): weakref must not crash the scan."""

    __slots__ = ("table_name",)
    adapter_api_version = 1
    declared_capabilities = {"column_kind": False}

    def __init__(self, table_name: str = "") -> None:
        self.table_name = table_name

    def get_all_columns(self, table: str) -> list[SchemaColumn]:
        return [SchemaColumn(name="A")]

    def get_column_usage(self, table: str, window_days: int) -> list[ColumnReport]:
        return []


def test_slots_adapter_without_close_does_not_crash(tmp_path, monkeypatch, cli_runner) -> None:
    monkeypatch.setitem(ADAPTER_REGISTRY, "slots", _SlotsAdapter)
    monkeypatch.chdir(tmp_path)
    config_path = tmp_path / "dataprune.yml"
    config_path.write_text(
        yaml.safe_dump({"adapter": {"type": "slots"}, "tables": [{"name": "T1"}]}),
        encoding="utf-8",
    )
    result = cli_runner.invoke(cli, ["scan", "--no-notify", "--config", str(config_path)])
    assert result.exit_code == 0


def test_close_runs_on_normal_path_once(tmp_path, monkeypatch, cli_runner) -> None:
    result = _run_scan(tmp_path, monkeypatch, cli_runner, None)
    # No .stderr read here: the stream guard requires stream reads to
    # come from a direct cli_runner.invoke assignment, not a helper.
    assert result.exit_code == 0
    assert _ClosingAdapter.CLOSED == ["closed"]


def test_close_runs_once_when_store_close_raises(tmp_path, monkeypatch, cli_runner) -> None:
    """A raising store close still closes the adapter once, and the store error propagates."""
    _ClosingAdapter.CLOSED.clear()
    _ClosingAdapter.FAILURE = None
    store_closes: list[str] = []
    original_close = SqliteBackend.close

    def _raising_close(self) -> None:
        store_closes.append("closed")
        original_close(self)
        raise RuntimeError("store close down")

    monkeypatch.setattr(SqliteBackend, "close", _raising_close)
    monkeypatch.setitem(ADAPTER_REGISTRY, "closing", _ClosingAdapter)
    monkeypatch.chdir(tmp_path)
    config_path = tmp_path / "dataprune.yml"
    config_path.write_text(
        yaml.safe_dump({"adapter": {"type": "closing"}, "tables": [{"name": "T1"}]}),
        encoding="utf-8",
    )
    # The store close error propagates out of the command; the
    # adapter close still runs exactly once.
    result = cli_runner.invoke(
        cli,
        [
            "scan",
            "--no-notify",
            "--config",
            str(config_path),
            "--store",
            str(tmp_path / "rec.db"),
        ],
        expect_exception=RuntimeError,
    )
    assert result.exit_code == 1
    assert isinstance(result.exception, RuntimeError)
    assert str(result.exception) == "store close down"
    assert store_closes == ["closed"]
    assert _ClosingAdapter.CLOSED == ["closed"]


def test_close_runs_once_when_table_fails(tmp_path, monkeypatch, cli_runner) -> None:
    result = _run_scan(tmp_path, monkeypatch, cli_runner, "table")
    assert result.exit_code == 1
    _assert_on_stderr(result, "Pipeline failed for table 'T1'")
    assert _ClosingAdapter.CLOSED == ["closed"]


def test_close_runs_once_on_refused_scan(tmp_path, monkeypatch, cli_runner) -> None:
    _ClosingAdapter.CLOSED.clear()
    _ClosingAdapter.FAILURE = None
    monkeypatch.setitem(ADAPTER_REGISTRY, "closing", _ClosingAdapter)
    monkeypatch.chdir(tmp_path)
    config_path = tmp_path / "dataprune.yml"
    config_path.write_text(
        yaml.safe_dump({"adapter": {"type": "closing"}, "tables": [{"name": "T1"}]}),
        encoding="utf-8",
    )
    store_path = tmp_path / "rec.db"
    first = cli_runner.invoke(
        cli,
        [
            "scan",
            "--no-notify",
            "--config",
            str(config_path),
            "--store",
            str(store_path),
            "--run-id",
            "run-1",
        ],
    )
    assert first.exit_code == 0, first.output
    _ClosingAdapter.CLOSED.clear()
    second = cli_runner.invoke(
        cli,
        [
            "scan",
            "--no-notify",
            "--config",
            str(config_path),
            "--store",
            str(store_path),
            "--run-id",
            "run-1",
            "--table",
            "other_table",
        ],
    )
    assert second.exit_code == 2, second.output
    assert "different table set" in second.stderr
    assert _ClosingAdapter.CLOSED == ["closed"]


def test_close_runs_once_on_config_error_after_adapter_built(
    tmp_path, monkeypatch, cli_runner
) -> None:
    _ClosingAdapter.CLOSED.clear()
    _ClosingAdapter.FAILURE = None
    monkeypatch.setitem(ADAPTER_REGISTRY, "closing", _ClosingAdapter)
    monkeypatch.chdir(tmp_path)
    config_path = tmp_path / "dataprune.yml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "adapter": {"type": "closing"},
                "tables": [{"name": "T1"}],
                "notification": {"type": "no-such-notifier"},
            }
        ),
        encoding="utf-8",
    )
    result = cli_runner.invoke(cli, ["scan", "--config", str(config_path)])
    assert result.exit_code == 2, result.output
    _assert_on_stderr(result, "Notification config could not be used:")
    assert _ClosingAdapter.CLOSED == ["closed"]


def test_close_runs_once_on_evidence_fallback_scan(tmp_path, monkeypatch, cli_runner) -> None:
    _ClosingAdapter.CLOSED.clear()
    _ClosingAdapter.FAILURE = None
    monkeypatch.setitem(ADAPTER_REGISTRY, "closing", _ClosingAdapter)
    monkeypatch.chdir(tmp_path)
    config_path = tmp_path / "dataprune.yml"
    config_path.write_text(
        yaml.safe_dump({"adapter": {"type": "closing"}, "tables": [{"name": "T1"}]}),
        encoding="utf-8",
    )
    result = cli_runner.invoke(cli, ["evidence", "--table", "T1", "--config", str(config_path)])
    assert result.exit_code == 0, result.output
    assert _ClosingAdapter.CLOSED == ["closed"]
