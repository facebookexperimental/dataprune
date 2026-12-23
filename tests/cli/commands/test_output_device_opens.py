# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""No --output path opens a device or a system FIFO before it is judged.

Every --output writer runs the protection checks (paths, then
content) and the device classes before anything is opened: an
acting device or a FIFO the system owns refuses with no open at
all, and /dev/null is opened once, by the write itself.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from helpers import make_run_record, seed_run

from dataprune.cli.app import cli

_TABLE = "orders"
_UID = "model.test.orders"


def _record_opens(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Spy on every os.open in this process; returns the opened paths, in order."""
    opened: list[str] = []
    real_open = os.open

    def spy(path, *args, **kwargs):
        opened.append(os.fspath(path) if not isinstance(path, int) else f"fd:{path}")
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(os, "open", spy)
    return opened


def _seed_store(tmp_path: Path) -> Path:
    store = tmp_path / "store.db"
    seed_run(store, make_run_record(["ok_col"], table=_TABLE, run_id="run_opens", discovered=3))
    return store


def _export_args(store: Path, output: str) -> list[str]:
    return ["runs", "export", "--store", str(store), "--latest", "--output", output]


def _scan_args(tmp_path: Path, output: str) -> list[str]:
    manifest = {
        "metadata": {"dbt_schema_version": "https://schemas.getdbt.com/dbt/manifest/v12.json"},
        "nodes": {
            _UID: {
                "unique_id": _UID,
                "name": _TABLE,
                "resource_type": "model",
                "relation_name": "db.sch.orders",
                "package_name": "test",
                "schema": "analytics",
                "database": "prod",
                "alias": _TABLE,
                "columns": {"ok": {"name": "ok", "data_type": "INT"}},
                "depends_on": {"nodes": []},
                "compiled_code": "select 1",
            },
        },
        "child_map": {},
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return [
        "scan",
        "--adapter",
        "dbt",
        "--table",
        _TABLE,
        "--adapter-option",
        f"manifest={tmp_path / 'manifest.json'}",
        "--no-notify",
        "--store",
        str(tmp_path / "scan-store.db"),
        "--output",
        output,
    ]


def _stand_in_device_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    import dataprune.core.file_output as file_output

    devices = tmp_path / "stand-in-dev"
    devices.mkdir()
    monkeypatch.setattr(file_output, "_DEVICE_DIRECTORY", str(devices))
    monkeypatch.setattr(file_output, "_KERNEL_TREES", ())
    monkeypatch.setattr(file_output, "_ORDINARY_DIRECTORIES", ())
    monkeypatch.setattr(file_output, "_system_filesystems", set)
    return devices


@pytest.mark.skipif(not Path("/dev/mem").exists(), reason="needs /dev/mem")
@pytest.mark.parametrize("command", ["export", "scan"])
def test_acting_device_refuses_with_no_open(tmp_path: Path, cli_runner, monkeypatch, command):
    """--output /dev/mem refuses by class, and nothing ever opens it."""
    args = (
        _export_args(_seed_store(tmp_path), "/dev/mem")
        if command == "export"
        else _scan_args(tmp_path, "/dev/mem")
    )
    opened = _record_opens(monkeypatch)
    result = cli_runner.invoke(cli, args)
    monkeypatch.undo()
    assert result.exit_code != 0, result.stderr
    assert "character device that is not a terminal" in result.stderr
    assert "/dev/mem" not in opened


@pytest.mark.parametrize("command", ["export", "scan"])
def test_system_fifo_refuses_with_no_open(tmp_path: Path, cli_runner, monkeypatch, command):
    """A FIFO the system owns refuses, and nothing ever opens it."""
    store = _seed_store(tmp_path) if command == "export" else None
    devices = _stand_in_device_directory(tmp_path, monkeypatch)
    control = devices / "initctl"
    os.mkfifo(control)
    args = (
        _export_args(store, str(control))
        if store is not None
        else _scan_args(tmp_path, str(control))
    )
    reader = os.open(control, os.O_RDONLY | os.O_NONBLOCK)
    try:
        opened = _record_opens(monkeypatch)
        result = cli_runner.invoke(cli, args)
    finally:
        os.close(reader)
    assert result.exit_code != 0, result.stderr
    assert "refusing to write to a FIFO or socket in a system directory" in result.stderr
    assert str(control) not in opened


@pytest.mark.skipif(not Path("/dev/null").exists(), reason="needs /dev/null")
@pytest.mark.parametrize("command", ["export", "scan"])
def test_dev_null_is_opened_once_by_the_write(tmp_path: Path, cli_runner, monkeypatch, command):
    """--output /dev/null writes, opened once by the write and never by a check."""
    args = (
        _export_args(_seed_store(tmp_path), "/dev/null")
        if command == "export"
        else _scan_args(tmp_path, "/dev/null")
    )
    opened = _record_opens(monkeypatch)
    result = cli_runner.invoke(cli, args)
    monkeypatch.undo()
    assert result.exit_code == 0, result.stderr
    assert opened.count("/dev/null") == 1, opened


@pytest.mark.requires_nonroot
@pytest.mark.parametrize("command", ["export", "scan"])
def test_unsearchable_output_path_prints_the_refusal(tmp_path: Path, cli_runner, command):
    """An --output this user may not reach prints the refusal line, not a raw error."""
    locked = tmp_path / "locked"
    locked.mkdir()
    target = locked / ("export.jsonl" if command == "export" else "report.md")
    args = (
        _export_args(_seed_store(tmp_path), str(target))
        if command == "export"
        else _scan_args(tmp_path, str(target))
    )
    locked.chmod(0)
    try:
        result = cli_runner.invoke(cli, args)
    finally:
        locked.chmod(0o700)
    assert result.exit_code != 0, result.stderr
    assert "cannot judge the output path (Permission denied)" in result.stderr, result.stderr
