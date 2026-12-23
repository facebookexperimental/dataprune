# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""A rescan must show snooze expiry for live rejections and keep-alives."""

from __future__ import annotations

import json
import re
from pathlib import Path

from helpers import deny_notify
from rich.console import Console
from strict_cli_runner import StrictCliRunner

from dataprune.cli.app import cli
from dataprune.core.evidence import generate_markdown_report, render_funnel_console
from dataprune.core.models import KeptOnRequestColumn, PipelineResult

TABLE = "synthetic_wide_table"

CONFIG = """\
adapter: {type: duckdb}
table: synthetic_wide_table
keep_alive_guard:
  enabled: true
cleanup_list_guard:
  enabled: true
  columns: []
usage_guard:
  max_queries: 2
  window_days: 30
recency_guard:
  min_age_days: 90
lineage_guard:
  enabled: true
critical_guard:
  protected_columns: [user_id, account_id, id]
  protected_patterns: [".*_id$", ".*pii.*", ".*password.*", ".*secret.*"]
pii_guard:
  enabled: true
circuit_breaker:
  enabled: true
  max_prune_fraction: 1.0
notification:
  type: stdout
"""


def _scan(tmp_path: Path, monkeypatch, track_name: str, output: str | None = None):
    cfg = tmp_path / "demo.yml"
    cfg.write_text(CONFIG)
    track = tmp_path / track_name
    store = tmp_path / "rec.db"

    deny_notify(monkeypatch)
    args = [
        "scan",
        "--config",
        str(cfg),
        "--no-notify",
        "--store",
        str(store),
    ]
    if output is not None:
        args += ["--output", output]
    result = StrictCliRunner().invoke(cli, args)
    assert result.exit_code == 0, f"scan failed: {result.output}\n{result.exception}"
    exported = StrictCliRunner().invoke(
        cli,
        [
            "runs",
            "export",
            "--latest",
            "--store",
            str(store),
            "--output",
            str(track),
        ],
    )
    assert exported.exit_code == 0, exported.output
    return track, store, result


def test_rescan_shows_snooze_expiry_in_console_and_report(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATAPRUNE_ACTOR", "expiry_tester")
    track, store, _ = _scan(tmp_path, monkeypatch, "track1.jsonl")
    lines = [ln for ln in track.read_text().splitlines() if ln.strip()]
    rec = json.loads(lines[-1])
    rejected_col, held_col = rec["prunable"][:2]
    runner = StrictCliRunner()
    rejected = runner.invoke(
        cli,
        [
            "reject",
            "--table",
            TABLE,
            "--column",
            rejected_col,
            "--reason",
            "used",
            "--store",
            str(store),
        ],
    )
    assert rejected.exit_code == 0, rejected.output
    match = re.search(r"expires_at=(\S+)", rejected.output)
    assert match, f"reject must print its expiry: {rejected.output}"
    reject_expiry = match.group(1)
    hold_expiry = "2999-01-01"
    kept_on_request = runner.invoke(
        cli,
        [
            "hold",
            "add",
            "--table",
            TABLE,
            "--column",
            held_col,
            "--reason",
            "hold",
            "--expires-at",
            hold_expiry,
            "--store",
            str(store),
        ],
    )
    assert kept_on_request.exit_code == 0, kept_on_request.output

    report = tmp_path / "report.md"
    _, _, rescan = _scan(tmp_path, monkeypatch, "track2.jsonl", output=str(report))
    assert rejected_col in rescan.output and reject_expiry in rescan.output
    assert held_col in rescan.output and hold_expiry in rescan.output
    report_text = report.read_text()
    assert rejected_col in report_text and reject_expiry in report_text
    assert held_col in report_text and hold_expiry in report_text


def test_kept_on_request_columns_render_no_expiry(tmp_path: Path, capsys):
    result = PipelineResult(
        table=TABLE,
        total_columns=1,
        kept_on_request=[KeptOnRequestColumn(name="tags", source="rejection", expires_at=None)],
    )
    console = Console(emoji=False)
    for part in render_funnel_console(result):
        console.print(part)
    assert "tags" in capsys.readouterr().out
    assert "no expiry" in generate_markdown_report(result)


def test_markdown_kept_on_request_heading_and_why_column() -> None:
    """The markdown report names the Kept on request section and its Why column."""
    result = PipelineResult(
        table="t",
        total_columns=2,
        kept_on_request=[
            KeptOnRequestColumn(name="kept_col", source="keep-alive", expires_at="2099-06-01"),
            KeptOnRequestColumn(name="rejected_col", source="rejection", expires_at=None),
        ],
    )
    md = generate_markdown_report(result)
    assert "## Kept on request" in md
    assert "| Column | Why |" in md
    assert "| kept_col | keep-alive until 2099-06-01 |" in md
    assert "| rejected_col | rejected (no expiry) |" in md
