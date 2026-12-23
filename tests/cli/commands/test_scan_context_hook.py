# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Optional ``set_scan_context`` hook: one call per scan, adapters without it unaffected.

Core hands the adapter the resolved scan facts (tables, usage window,
recency threshold, lineage enabled, scan clock) before the first
per-table provider call, so an adapter that prefetches or batches
reads does not have to wait for each provider call to learn its own
parameter.
"""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
import yaml

from dataprune.adapters import ADAPTER_REGISTRY
from dataprune.adapters._contract import AdapterContractError, validate_adapter_hooks
from dataprune.adapters.protocols import ColumnReport, ScanContext, SchemaColumn
from dataprune.cli.app import cli

_SCAN_NOW = datetime(2024, 3, 15, 12, 0, tzinfo=UTC)
_SCAN_TODAY = _SCAN_NOW.astimezone().date()


class _HookedAdapter:
    """Records the scan contexts it receives; answers empty usage."""

    adapter_api_version = 1
    # No kind distinction: previously this fake had no with-kind method.
    declared_capabilities = {"column_kind": False}

    def __init__(self, table_name: str = "") -> None:
        self.table_name = table_name
        self.contexts: list[ScanContext] = []

    def set_scan_context(self, context: ScanContext) -> None:
        self.contexts.append(context)

    def get_all_columns(self, table: str) -> list[SchemaColumn]:
        return [SchemaColumn(name="A")]

    def get_column_usage(self, table: str, window_days: int) -> list[ColumnReport]:
        return []


def test_scan_context_is_frozen_and_validated() -> None:
    context = ScanContext(
        tables=("t1",),
        usage_window_days=30,
        min_age_days=90,
        lineage_enabled=True,
        now=_SCAN_NOW,
        today=_SCAN_TODAY,
    )
    with pytest.raises(Exception, match="cannot assign to field"):
        context.min_age_days = 7  # type: ignore[misc]
    with pytest.raises(TypeError):
        ScanContext(
            tables=["t1"],  # type: ignore[arg-type]
            usage_window_days=30,
            min_age_days=90,
            lineage_enabled=True,
            now=_SCAN_NOW,
            today=_SCAN_TODAY,
        )
    with pytest.raises(TypeError):
        ScanContext(
            tables=("t1",),
            usage_window_days=True,  # type: ignore[arg-type]
            min_age_days=90,
            lineage_enabled=True,
            now=_SCAN_NOW,
            today=_SCAN_TODAY,
        )


def test_scan_context_requires_the_scan_clock() -> None:
    with pytest.raises(TypeError):
        ScanContext(
            tables=("t1",),
            usage_window_days=30,
            min_age_days=90,
            lineage_enabled=True,
        )
    with pytest.raises(TypeError):
        ScanContext(
            tables=("t1",),
            usage_window_days=30,
            min_age_days=90,
            lineage_enabled=True,
            now=_SCAN_NOW,
        )


def test_scan_context_rejects_a_bad_clock() -> None:
    base = dict(tables=("t1",), usage_window_days=30, min_age_days=90, lineage_enabled=True)
    naive = datetime(2024, 3, 15, 12, 0)
    with pytest.raises(ValueError, match="must be aware"):
        ScanContext(**base, now=naive, today=_SCAN_TODAY)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="today must be a date"):
        ScanContext(**base, now=_SCAN_NOW, today=_SCAN_NOW)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="local date of now"):
        ScanContext(
            **base,
            now=datetime(2024, 3, 20, 12, 0, tzinfo=UTC),
            today=_SCAN_TODAY,
        )


def test_validate_accepts_plain_instance_method_hook() -> None:
    validate_adapter_hooks("hooked", _HookedAdapter)


def test_validate_rejects_classmethod_or_bad_arity_hook() -> None:
    class _ClassmethodHook:
        @classmethod
        def set_scan_context(cls, context):
            pass

    with pytest.raises(AdapterContractError, match="plain instance method"):
        validate_adapter_hooks("bad", _ClassmethodHook)

    class _NoArgHook:
        def set_scan_context(self):
            pass

    with pytest.raises(AdapterContractError, match="cannot be called"):
        validate_adapter_hooks("bad", _NoArgHook)

    class _AttrHook:
        set_scan_context = "context"

    with pytest.raises(AdapterContractError, match="plain instance method"):
        validate_adapter_hooks("bad", _AttrHook)


def test_validate_rejects_async_hook() -> None:
    class _AsyncHook:
        async def set_scan_context(self, context):
            pass

    with pytest.raises(AdapterContractError, match="not async"):
        validate_adapter_hooks("bad", _AsyncHook)


def test_cli_scan_context_called_once_with_resolved_values(
    tmp_path, monkeypatch, cli_runner, frozen_clock
) -> None:
    """The CLI passes the config's tables, window, min_age, lineage flag, and clock."""
    seen: list[ScanContext] = []

    class _RecordingAdapter(_HookedAdapter):
        def set_scan_context(self, context: ScanContext) -> None:
            seen.append(context)

    monkeypatch.setitem(ADAPTER_REGISTRY, "recording", _RecordingAdapter)
    monkeypatch.chdir(tmp_path)
    config_path = tmp_path / "dataprune.yml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "adapter": {"type": "recording"},
                "tables": [{"name": "T1"}, {"name": "T2"}],
                "usage_guard": {"window_days": 7},
                "recency_guard": {"min_age_days": 14},
                "lineage_guard": {"enabled": True},
            }
        ),
        encoding="utf-8",
    )
    result = cli_runner.invoke(cli, ["scan", "--no-notify", "--config", str(config_path)])
    assert result.exit_code == 0, result.stderr
    assert seen == [
        ScanContext(
            tables=("T1", "T2"),
            usage_window_days=7,
            min_age_days=14,
            lineage_enabled=True,
            now=frozen_clock,
            today=frozen_clock.astimezone().date(),
        )
    ]


def test_cli_scan_request_carries_the_handoff_clock(
    tmp_path, monkeypatch, cli_runner, frozen_clock
) -> None:
    """The services request carries the same clock the handoff gave the adapter."""
    import dataprune.cli.commands.scan as scan_command

    seen: list[ScanContext] = []
    clocks: list[object] = []
    real_run_scan = scan_command.run_scan

    def _spy(request, deps, reporter):
        clocks.append(request.clock)
        return real_run_scan(request, deps, reporter)

    class _RecordingAdapter(_HookedAdapter):
        def set_scan_context(self, context: ScanContext) -> None:
            seen.append(context)

    monkeypatch.setitem(ADAPTER_REGISTRY, "recording-carry", _RecordingAdapter)
    monkeypatch.setattr(scan_command, "run_scan", _spy)
    monkeypatch.chdir(tmp_path)
    config_path = tmp_path / "dataprune.yml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "adapter": {"type": "recording-carry"},
                "tables": [{"name": "T1"}, {"name": "T2"}],
            }
        ),
        encoding="utf-8",
    )
    result = cli_runner.invoke(cli, ["scan", "--no-notify", "--config", str(config_path)])
    assert result.exit_code == 0, result.stderr
    assert len(seen) == 1
    assert len(clocks) == 1
    assert clocks[0] is not None
    assert clocks[0].now == seen[0].now == frozen_clock
    assert clocks[0].today == seen[0].today == frozen_clock.astimezone().date()


def test_cli_scan_context_before_first_provider_call(tmp_path, monkeypatch, cli_runner) -> None:
    """The context arrives before the first per-table provider call."""
    events: list[str] = []

    class _OrderingAdapter(_HookedAdapter):
        # Declarations are read from the concrete class, never inherited.
        declared_capabilities = {"column_kind": False}

        def set_scan_context(self, context: ScanContext) -> None:
            events.append("context")
            super().set_scan_context(context)

        def get_all_columns(self, table: str) -> list[SchemaColumn]:
            events.append(f"columns:{table}")
            return super().get_all_columns(table)

    monkeypatch.setitem(ADAPTER_REGISTRY, "ordering", _OrderingAdapter)
    monkeypatch.chdir(tmp_path)
    config_path = tmp_path / "dataprune.yml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "adapter": {"type": "ordering"},
                "tables": [{"name": "T1"}, {"name": "T2"}],
            }
        ),
        encoding="utf-8",
    )
    result = cli_runner.invoke(cli, ["scan", "--no-notify", "--config", str(config_path)])
    assert result.exit_code == 0, result.stderr
    assert events[0] == "context"
    assert events[1:] == ["columns:T1", "columns:T2"]


def test_cli_hook_failure_refuses_without_traceback(tmp_path, monkeypatch, cli_runner) -> None:
    """A hook that raises refuses the scan with one line, never a traceback."""

    class _RaisingAdapter(_HookedAdapter):
        def set_scan_context(self, context: ScanContext) -> None:
            raise RuntimeError("boom")

    monkeypatch.setitem(ADAPTER_REGISTRY, "raising", _RaisingAdapter)
    monkeypatch.chdir(tmp_path)
    config_path = tmp_path / "dataprune.yml"
    config_path.write_text(
        yaml.safe_dump({"adapter": {"type": "raising"}, "tables": [{"name": "T1"}]}),
        encoding="utf-8",
    )
    result = cli_runner.invoke(cli, ["scan", "--no-notify", "--config", str(config_path)])
    assert result.exit_code == 1
    assert "set_scan_context" in result.stderr
    assert "boom" in result.stderr
    assert "Traceback" not in result.stdout


def test_cli_scan_without_hook_is_unaffected(tmp_path, monkeypatch, cli_runner) -> None:
    """DuckDB declares no ``set_scan_context``; its scan still passes."""
    monkeypatch.chdir(tmp_path)
    result = cli_runner.invoke(
        cli, ["scan", "--adapter", "duckdb", "--no-notify", "--max-prune-fraction", "0.5"]
    )
    assert result.exit_code == 0, result.stderr
