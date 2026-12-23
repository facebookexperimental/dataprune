# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Unreadable paths warn or fail closed; they never crash or misread as absent."""

from __future__ import annotations

from pathlib import Path

import pytest
from strict_cli_runner import StrictCliRunner

from dataprune.cli.app import cli
from dataprune.cli.config import probe_path

CONFIG = """\
adapter: {type: duckdb}
table: synthetic_wide_table
circuit_breaker:
  max_prune_fraction: 0.5
"""


@pytest.fixture
def locked_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    blocked = tmp_path / "locked"
    blocked.mkdir()
    blocked.chmod(0o000)
    try:
        yield blocked
    finally:
        blocked.chmod(0o700)


@pytest.mark.requires_nonroot
def test_probe_path_settles_found_absent_and_error(tmp_path: Path) -> None:
    present = tmp_path / "here.txt"
    present.write_text("x")
    assert probe_path(present) == (True, None)
    assert probe_path(tmp_path / "missing.txt") == (False, None)
    blocked = tmp_path / "locked"
    blocked.mkdir()
    blocked.chmod(0o000)
    try:
        found, err = probe_path(blocked / "x.txt")
    finally:
        blocked.chmod(0o700)
    assert found is False
    assert isinstance(err, OSError)


@pytest.mark.requires_nonroot
def test_scan_warns_instead_of_crashing_on_unreadable_paths(
    locked_dir: Path, tmp_path: Path
) -> None:
    (tmp_path / "dataprune.yml").write_text(CONFIG + 'store:\n  path: "locked/rec.db"\n')
    result = StrictCliRunner().invoke(cli, ["scan", "--no-notify"])
    # The unwritable store fails the scan at open, before the scan runs.
    assert result.exit_code == 1, result.output
    assert "could not be opened" in result.output


@pytest.mark.requires_nonroot
def test_evidence_store_in_unreadable_dir_fails_closed(locked_dir: Path, tmp_path: Path) -> None:
    (tmp_path / "dataprune.yml").write_text(CONFIG + 'store:\n  path: "locked/rec.db"\n')
    result = StrictCliRunner().invoke(cli, ["evidence", "--table", "synthetic_wide_table"])
    assert result.exit_code == 1, result.output
    assert "could not be opened" in result.output
    assert isinstance(result.exception, SystemExit)


@pytest.mark.requires_nonroot
def test_scan_uncheckable_config_fails_closed(locked_dir: Path, tmp_path: Path) -> None:
    (tmp_path / "dataprune.yml").symlink_to(locked_dir / "real.yml")
    result = StrictCliRunner().invoke(
        cli,
        ["scan", "--adapter", "duckdb", "--no-notify", "--max-prune-fraction", "0.5"],
    )
    assert result.exit_code == 2, result.output
    assert "could not be opened" in result.output
    assert isinstance(result.exception, SystemExit)


def test_scan_broken_symlink_config_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "dataprune.yml").symlink_to(tmp_path / "gone.yml")
    result = StrictCliRunner().invoke(
        cli,
        ["scan", "--adapter", "duckdb", "--no-notify", "--max-prune-fraction", "0.5"],
    )
    assert result.exit_code == 2, result.output
    assert "could not be opened" in result.output


def test_evidence_broken_symlink_store_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "dataprune.yml").write_text(CONFIG + 'store:\n  path: "rec.db"\n')
    (tmp_path / "rec.db").symlink_to(tmp_path / "gone.db")
    result = StrictCliRunner().invoke(cli, ["evidence", "--table", "synthetic_wide_table"])
    assert result.exit_code == 1, result.output
    assert "could not be opened" in result.output


def test_scan_ignores_uncheckable_example_when_config_present(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "dataprune.yml").write_text(CONFIG)
    (tmp_path / "dataprune.yml.example").symlink_to(tmp_path / "gone.yml")
    result = StrictCliRunner().invoke(cli, ["scan", "--no-notify"])
    assert result.exit_code == 0, result.output


@pytest.mark.requires_nonroot
def test_scan_store_parent_uncreatable_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "dataprune.yml").write_text(CONFIG + 'store:\n  path: "ro/sub/rec.db"\n')
    ro = tmp_path / "ro"
    ro.mkdir()
    ro.chmod(0o555)
    try:
        result = StrictCliRunner().invoke(cli, ["scan", "--no-notify"])
    finally:
        ro.chmod(0o755)
    assert result.exit_code == 1, result.output
    assert "could not be opened" in result.output
    assert isinstance(result.exception, SystemExit)


@pytest.mark.requires_nonroot
def test_config_in_unsearchable_directory_names_permission_denied(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An explicit --config in a mode-000 directory: could not be opened, exit 2.

    On the base this fails only under Python 3.14, where
    Path.exists() returns False on EACCES and the message
    says the config file was not found.
    """
    monkeypatch.chdir(tmp_path)
    locked = tmp_path / "locked"
    locked.mkdir()
    (locked / "dataprune.yml").write_text(CONFIG)
    locked.chmod(0o000)
    try:
        result = StrictCliRunner().invoke(
            cli, ["scan", "--adapter", "duckdb", "--config", "locked/dataprune.yml", "--no-notify"]
        )
    finally:
        locked.chmod(0o700)
    assert result.exit_code == 2, result.output
    assert "could not be opened: Permission denied" in result.output
    assert "not found" not in result.output


def test_config_dangling_symlink_names_broken_symlink(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An explicit --config that is a dangling symlink: could not be opened, exit 2."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "link.yml").symlink_to("missing.yml")
    result = StrictCliRunner().invoke(
        cli, ["scan", "--adapter", "duckdb", "--config", "link.yml", "--no-notify"]
    )
    assert result.exit_code == 2, result.output
    assert "could not be opened: broken symlink" in result.output


def test_config_under_a_file_still_says_not_found(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An explicit --config under a regular file still reads as not found."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "notadir").write_text("now a file\n")
    result = StrictCliRunner().invoke(
        cli, ["scan", "--adapter", "duckdb", "--config", "notadir/x.yml", "--no-notify"]
    )
    assert result.exit_code == 2, result.output
    assert "Config file not found" in result.output


@pytest.mark.requires_nonroot
def test_unreadable_config_flag_gets_shared_error_shape(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    """An unreadable --config exits 2 with the shared config-error shape, never a raw errno."""
    import stat

    monkeypatch.chdir(tmp_path)
    cfg = tmp_path / "u.yml"
    cfg.write_text(CONFIG, encoding="utf-8")
    cfg.chmod(0o000)
    try:
        result = cli_runner.invoke(
            cli, ["scan", "--adapter", "duckdb", "--no-notify", "--config", str(cfg)]
        )
    finally:
        cfg.chmod(stat.S_IRUSR | stat.S_IWUSR)
    assert result.exit_code == 2, result.stdout
    assert result.stdout == ""
    assert "could not be opened" in result.stderr
    assert "Permission denied" in result.stderr
    assert "[Errno" not in result.stderr
    assert "could not be parsed" not in result.stderr


@pytest.mark.requires_nonroot
def test_unreadable_store_gets_own_message_not_click_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    """An existing unreadable store exits 1 with the store's own message."""
    import stat

    from helpers import make_run_record, seed_run

    monkeypatch.chdir(tmp_path)
    store = tmp_path / "store.db"
    seed_run(store, make_run_record(prunable=["a"], table="t"))
    store.chmod(0o000)
    try:
        result = cli_runner.invoke(
            cli,
            ["approve", "--table", "t", "--column", "a", "--reason", "x", "--store", str(store)],
        )
    finally:
        store.chmod(stat.S_IRUSR | stat.S_IWUSR)
    assert result.exit_code == 1, result.stdout
    assert "could not be opened" in result.stderr
    assert "Invalid value" not in result.stderr
    assert "not readable" not in result.stderr
