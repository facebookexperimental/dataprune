# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""A store-less scan reads keep decisions from ./dataprune.db.

The decision commands default to ``dataprune.db`` in the
working directory, so a scan with no store resolved reads
that store's keep decisions read-only and records nothing
to it. An unreadable default store refuses the scan before
any table runs. With no default store, the scan is
unchanged and prints no note.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

from dataprune.cli.app import cli

COLUMN = "attr_dxql_old_150"
NOTE = "Keep and reject decisions: read from dataprune.db (read-only); this scan records nothing to it."


def _config(tmp_path: Path) -> Path:
    cfg = tmp_path / "config.yml"
    cfg.write_text(
        "circuit_breaker:\n  max_prune_fraction: 1.0\nlineage_guard:\n  enabled: false\n",
        encoding="utf-8",
    )
    return cfg


def _scan_args(cfg: Path, *extra: str) -> list[str]:
    return ["scan", "--adapter", "duckdb", "--config", str(cfg), "--no-notify", *extra]


def _scan(cli_runner, cfg: Path, *extra: str):
    return cli_runner.invoke(cli, _scan_args(cfg, *extra))


def _kept_section(stdout: str) -> str:
    marker = "Kept on request"
    start = stdout.find(marker)
    assert start >= 0, stdout
    rest = stdout[start:]
    end = rest.find("\n\n", len(marker))
    return rest if end < 0 else rest[:end]


def test_storeless_scan_keeps_column_from_default_store(
    tmp_path: Path, monkeypatch, cli_runner
) -> None:
    """Keep in the default store, scan with no store: the column stays kept."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("DATAPRUNE_STORE", raising=False)
    cfg = _config(tmp_path)
    first = _scan(cli_runner, cfg, "--store", "dataprune.db")
    assert first.exit_code == 0, first.output
    kept = cli_runner.invoke(
        cli,
        [
            "hold",
            "add",
            "--table",
            "synthetic_wide_table",
            "--column",
            COLUMN,
            "--reason",
            "needed for report",
            "--store",
            "dataprune.db",
        ],
    )
    assert kept.exit_code == 0, kept.output
    second = cli_runner.invoke(cli, _scan_args(cfg))
    assert second.exit_code == 0, second.output
    assert NOTE in second.stderr
    assert COLUMN in _kept_section(second.stdout)
    prunable_start = second.stdout.find("Prunable")
    assert COLUMN not in second.stdout[prunable_start : second.stdout.find("Kept on request")]


def test_storeless_scan_refuses_keep_decision_under_old_spelling(
    tmp_path: Path, monkeypatch, cli_runner
) -> None:
    """A keep row under an old spelling refuses the store-less scan, no report."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("DATAPRUNE_STORE", raising=False)
    cfg = _config(tmp_path)
    first = _scan(cli_runner, cfg, "--store", "dataprune.db")
    assert first.exit_code == 0, first.output
    kept = cli_runner.invoke(
        cli,
        [
            "hold",
            "add",
            "--table",
            "synthetic_wide_table",
            "--column",
            COLUMN,
            "--reason",
            "needed for report",
        ],
    )
    assert kept.exit_code == 0, kept.output
    conn = sqlite3.connect(tmp_path / "dataprune.db")
    try:
        conn.execute(
            "UPDATE recommendations SET table_name='main.synthetic_wide_table' WHERE column_name=?",
            (COLUMN,),
        )
        conn.commit()
    finally:
        conn.close()
    report = tmp_path / "report.md"
    result = cli_runner.invoke(cli, _scan_args(cfg, "--output", str(report)))
    assert result.exit_code == 1, result.output
    assert "old spellings" in result.stderr + result.stdout
    assert "dataprune.db" in result.stderr + result.stdout
    assert not report.exists()


def test_storeless_scan_refuses_dangling_default_store_symlink(
    tmp_path: Path, monkeypatch, cli_runner
) -> None:
    """A dangling ./dataprune.db symlink refuses the store-less scan, no report."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("DATAPRUNE_STORE", raising=False)
    cfg = _config(tmp_path)
    (tmp_path / "share").mkdir()
    first = _scan(cli_runner, cfg, "--store", "share/real.db")
    assert first.exit_code == 0, first.output
    (tmp_path / "dataprune.db").symlink_to("share/real.db")
    kept = cli_runner.invoke(
        cli,
        [
            "hold",
            "add",
            "--table",
            "synthetic_wide_table",
            "--column",
            COLUMN,
            "--reason",
            "needed for report",
        ],
    )
    assert kept.exit_code == 0, kept.output
    (tmp_path / "share").rename(tmp_path / "share_gone")
    report = tmp_path / "report.md"
    result = cli_runner.invoke(cli, _scan_args(cfg, "--output", str(report)))
    assert result.exit_code == 1, result.output
    assert "broken symlink" in result.stderr
    assert "Refusing: the default store dataprune.db exists" in result.stderr
    assert not report.exists()


def test_storeless_scan_refuses_unreadable_default_store(
    tmp_path: Path, monkeypatch, cli_runner
) -> None:
    """A garbage ./dataprune.db refuses the store-less scan in one line."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("DATAPRUNE_STORE", raising=False)
    (tmp_path / "dataprune.db").write_bytes(b"not a store at all")
    result = cli_runner.invoke(cli, _scan_args(_config(tmp_path)))
    assert result.exit_code == 1, result.output
    assert result.exception is None or isinstance(result.exception, SystemExit)
    assert "could not be read" in result.stderr
    assert "Prunable" not in result.stdout


def test_storeless_scan_with_empty_default_store_reads_no_decisions(
    tmp_path: Path, monkeypatch, cli_runner
) -> None:
    """A 0-byte ./dataprune.db holds no decisions: the scan runs and says so."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("DATAPRUNE_STORE", raising=False)
    (tmp_path / "dataprune.db").write_bytes(b"")
    report = tmp_path / "report.md"
    result = cli_runner.invoke(cli, _scan_args(_config(tmp_path), "--output", str(report)))
    assert result.exit_code == 0, result.output
    assert (
        "Keep and reject decisions: dataprune.db is empty; there are no decisions to read."
        in result.stderr
    )
    assert report.exists()
    assert (tmp_path / "dataprune.db").stat().st_size == 0


def test_storeless_scan_without_default_store_prints_no_note(
    tmp_path: Path, monkeypatch, cli_runner
) -> None:
    """No ./dataprune.db: the scan is unchanged and prints no note."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("DATAPRUNE_STORE", raising=False)
    result = cli_runner.invoke(cli, _scan_args(_config(tmp_path)))
    assert result.exit_code == 0, result.output
    assert NOTE not in result.stderr
    assert not (tmp_path / "dataprune.db").exists()


def _seed_default_store_rejection(tmp_path: Path, cli_runner, cfg: Path) -> None:
    first = _scan(cli_runner, cfg, "--store", "dataprune.db")
    assert first.exit_code == 0, first.output
    rejected = cli_runner.invoke(
        cli,
        [
            "reject",
            "--table",
            "synthetic_wide_table",
            "--column",
            COLUMN,
            "--reason",
            "staying",
            "--store",
            "dataprune.db",
        ],
    )
    assert rejected.exit_code == 0, rejected.output


def test_storeless_scan_lists_default_store_rejection(
    tmp_path: Path, monkeypatch, cli_runner
) -> None:
    """Rejection in the default store, scan with no store: listed rejected, out of Prunable."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("DATAPRUNE_STORE", raising=False)
    cfg = _config(tmp_path)
    _seed_default_store_rejection(tmp_path, cli_runner, cfg)
    report = tmp_path / "report.md"
    result = cli_runner.invoke(cli, _scan_args(cfg, "--output", str(report)))
    assert result.exit_code == 0, result.output
    assert (
        "Keep and reject decisions: read from dataprune.db (read-only); "
        "this scan records nothing to it." in result.stderr
    )
    text = report.read_text(encoding="utf-8")
    assert f"| {COLUMN} | rejected until" in text
    prunable = text.split("## Prunable Columns", 1)[1].split("## ", 1)[0]
    assert COLUMN not in prunable


def test_storeless_evidence_shows_default_store_rejection(
    tmp_path: Path, monkeypatch, cli_runner
) -> None:
    """Rejection in the default store, evidence with no store: shows the rejection."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("DATAPRUNE_STORE", raising=False)
    cfg = _config(tmp_path)
    _seed_default_store_rejection(tmp_path, cli_runner, cfg)
    shown = cli_runner.invoke(
        cli,
        [
            "evidence",
            "--table",
            "synthetic_wide_table",
            "--column",
            COLUMN,
            "--fresh",
            "--config",
            str(cfg),
        ],
    )
    assert shown.exit_code == 0, shown.output
    assert "reject" in (shown.stdout + shown.stderr).lower()
