# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Output polish: breaker next step, folded tables, no reprs, help, holds.

- A circuit-breaker halt names the next step.
- Console tables fold long column names instead of truncating them.
- `hold list` prints readable rows, checklist Guard Evidence
  follows funnel order, refusal lists name columns readably, and the
  "until no expiry" / "legal from here: [...]" / "is not audit"
  wordings are gone.
- `-h` works on every command; emit/reopen help keeps its bullets;
  `evidence --column` shows only that column's holds; the scan header
  says adapter-provided holds may still apply; warnings use the
  adapter's display_name.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from rich.console import Console
from strict_cli_runner import StrictCliRunner

from dataprune.cli.app import cli


def _invoke(args: list[str]):
    return StrictCliRunner().invoke(cli, args)


def test_breaker_halt_names_next_step(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    result = _invoke(
        ["scan", "--adapter", "duckdb", "--no-notify", "--max-prune-fraction", "0.01"],
    )
    assert result.exit_code == 4, result.output
    assert "--max-prune-fraction" in result.output
    assert "circuit_breaker.max_prune_fraction" in result.output


def test_breaker_halt_wraps_in_repeated_invocations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The halt panel wraps with its remedy in every invocation in one process.

    The shared console must measure width from the stream it writes
    to on each render, not from the stream present when it was
    built: with a guard installed by an earlier test (or invocation),
    a later invocation must still capture its own wrapped panel.
    """
    from dataprune.cli.output import install_output_guard

    monkeypatch.chdir(tmp_path)
    install_output_guard()
    args = ["scan", "--adapter", "duckdb", "--no-notify", "--max-prune-fraction", "0.01"]
    first = _invoke(args)
    second = _invoke(args)
    for result in (first, second):
        assert result.exit_code == 4, result.output
        assert "--max-prune-fraction" in result.output
        assert "circuit_breaker.max_prune_fraction" in result.output


def test_console_remeasures_width_when_columns_changes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One console follows COLUMNS at every render, not at construction.

    The shared console clears Rich's construction-time snapshot, so
    changing COLUMNS must change both ``console.width`` and the width
    of a panel rendered by the same console. If Rich renames the
    snapshot attributes, the width stays frozen at 80 and this fails,
    instead of the bug returning silently.
    """
    import io

    from rich.panel import Panel

    from dataprune.cli.output import _SanitizingConsole

    plain = Console(file=io.StringIO())
    assert hasattr(plain, "_width") and hasattr(plain, "_height"), (
        "Rich Console no longer stores _width/_height at construction; "
        "the shared console cannot clear the frozen COLUMNS/LINES snapshot"
    )
    monkeypatch.setenv("COLUMNS", "80")
    buffer = io.StringIO()
    console = _SanitizingConsole(file=buffer, emoji=False, markup=False, highlight=False)
    assert console.width == 80
    console.print(Panel("hello"))
    monkeypatch.setenv("COLUMNS", "200")
    assert console.width == 200
    console.print(Panel("hello"))
    lines = buffer.getvalue().splitlines()
    assert len(lines) == 6
    assert all(len(line) == 80 for line in lines[:3])
    assert all(len(line) == 200 for line in lines[3:])


def test_console_keeps_explicit_width(monkeypatch: pytest.MonkeyPatch) -> None:
    """An explicit width wins over COLUMNS; the height still re-measures."""
    import io

    from dataprune.cli.output import _SanitizingConsole

    monkeypatch.setenv("COLUMNS", "80")
    monkeypatch.setenv("LINES", "30")
    console = _SanitizingConsole(file=io.StringIO(), width=120)
    assert console.width == 120
    assert console.height == 30
    monkeypatch.setenv("COLUMNS", "200")
    monkeypatch.setenv("LINES", "10")
    assert console.width == 120
    assert console.height == 10


def test_console_keeps_explicit_height(monkeypatch: pytest.MonkeyPatch) -> None:
    """An explicit height wins over LINES; the width still re-measures."""
    import io

    from dataprune.cli.output import _SanitizingConsole

    monkeypatch.setenv("COLUMNS", "80")
    monkeypatch.setenv("LINES", "30")
    console = _SanitizingConsole(file=io.StringIO(), height=40)
    assert console.width == 80
    assert console.height == 40
    monkeypatch.setenv("COLUMNS", "200")
    monkeypatch.setenv("LINES", "10")
    assert console.width == 200
    assert console.height == 40


def test_console_without_snapshot_attributes_prints_without_raising(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A console built without _width/_height must not raise, and must print.

    The shared console is built at import time, so raising on a Rich
    that stores its size snapshot under different names would crash
    every CLI invocation. This stand-in removes the snapshot after
    the real Rich construction and supplies the size another way,
    mimicking such a Rich: construction (the import-time path) must
    degrade gracefully, and printing must still work.
    """
    import io

    from rich.console import ConsoleDimensions

    from dataprune.cli.output import _SanitizingConsole

    original_init = Console.__init__

    def _no_snapshot_init(self, *args, **kwargs) -> None:
        original_init(self, *args, **kwargs)
        self.__dict__.pop("_width", None)
        self.__dict__.pop("_height", None)

    monkeypatch.setattr(Console, "__init__", _no_snapshot_init)
    monkeypatch.setattr(Console, "size", property(lambda self: ConsoleDimensions(80, 25)))
    buffer = io.StringIO()
    console = _SanitizingConsole(file=buffer, emoji=False, markup=False, highlight=False)
    assert not hasattr(console, "_width") and not hasattr(console, "_height")
    console.print("hello")
    assert "hello" in buffer.getvalue()


def test_console_tables_fold_long_column_names(monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    from dataprune.core.evidence import render_funnel_console
    from dataprune.core.models import (
        ColumnMetadata,
        EvidenceCard,
        FunnelStage,
        PipelineResult,
        Verdict,
    )

    monkeypatch.setenv("COLUMNS", "80")
    long_name = "a_very_long_column_name_that_must_not_be_truncated_at_eighty_columns_xyz"
    card = EvidenceCard(
        column=ColumnMetadata(
            name=long_name,
            table="t",
            query_count=0,
            created_date="2020-01-01",
            data_type="VARCHAR",
            owner="team",
        ),
        verdict=Verdict.PRUNE,
    )
    result = PipelineResult(
        table="t",
        total_columns=1,
        funnel=[FunnelStage(name="discovered", count=1, columns=[long_name])],
        evidence_cards=[card],
        prunable=[long_name],
    )
    console = Console(emoji=False)
    for part in render_funnel_console(result):
        console.print(part)
    out = capsys.readouterr().out
    assert "…" not in out
    # Folded across lines: strip borders and whitespace to rejoin the
    # fragments (only table chrome sits between a cell's folded lines).
    import re

    assert long_name in re.sub(r"[^A-Za-z0-9_]", "", out)


def test_checklist_guard_evidence_follows_funnel_order(tmp_path: Path) -> None:
    from helpers import make_run_record

    from dataprune.core.emit import emit as emit_record

    rec = make_run_record(
        ["col_a"],
        funnel={"final_prunable": 1, "usage_passed": 1, "discovered": 2},
    )
    output = emit_record(rec, rec.to_dict(), "markdown", approved_columns=["col_a"])
    assert "## Guard Evidence (from funnel)" in output
    assert "Funnel: {" not in output
    assert output.index("- discovered: 2") < output.index("- usage_passed: 1")
    assert output.index("- usage_passed: 1") < output.index("- final_prunable: 1")


def test_refusal_lists_columns_readably(tmp_path: Path) -> None:
    from helpers import make_run_record

    from dataprune.core.emit import emit as emit_record

    rec = make_run_record(["b_col", "a_col"])
    markdown = emit_record(rec, rec.to_dict(), "markdown", approved_columns=[])
    # Approval-blocked markdown renders the review checklist, whose
    # withheld sections list one column per line (the comma-joined
    # form belongs to the blocked page, which the checklist replaces).
    assert "- `a_col`" in markdown
    assert "- `b_col`" in markdown
    assert "['a_col'" not in markdown
    assert "&#91;" not in markdown
    ddl = emit_record(rec, rec.to_dict(), "ddl", approved_columns=[])
    assert "a_col, b_col" in ddl
    assert "['a_col'" not in ddl


def test_reopen_on_undecided_column_lists_actions_readably(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from store_harness import SqliteStore

    monkeypatch.chdir(tmp_path)
    store = tmp_path / "rec.db"
    with SqliteStore(str(store)) as db:
        db.propose("duckdb", "t", "c", schema_fingerprint="fp", run_id="run1")
    result = _invoke(
        ["reopen", "--table", "t", "--column", "c", "--reason", "recheck", "--store", str(store)],
    )
    assert result.exit_code == 1, result.output
    assert "legal from here: approve, keep_alive, lift, reject" in result.output
    assert "['approve'" not in result.output


def test_hold_without_expiry_says_with_no_expiry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from store_harness import SqliteStore

    monkeypatch.chdir(tmp_path)
    store = tmp_path / "rec.db"
    with SqliteStore(str(store)) as db:
        db.propose("duckdb", "t", "c", schema_fingerprint="fp", run_id="run1")
        db.decide("duckdb", "t", "c", actor="u", action="keep_alive", reason="hold")
        db.decide("duckdb", "t", "c", actor="v", action="reject", reason="snooze")
    reopened = _invoke(
        ["reopen", "--table", "t", "--column", "c", "--reason", "over", "--store", str(store)],
    )
    assert reopened.exit_code == 0, reopened.output
    assert "with no expiry" in reopened.output
    assert "until no expiry" not in reopened.output


def test_unsigned_decision_wording_is_auditable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    bare = _invoke(["hold", "add", "--table", "t", "--column", "c"])
    assert bare.exit_code == 2, bare.output
    assert "Missing option '--reason'" in bare.output


def test_hold_remove_without_reason_wording_is_auditable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from store_harness import SqliteStore

    monkeypatch.chdir(tmp_path)
    store = tmp_path / "rec.db"
    with SqliteStore(str(store)) as db:
        db.propose("duckdb", "t", "c", schema_fingerprint="fp", run_id="run1")
        db.decide("duckdb", "t", "c", actor="u", action="keep_alive", reason="hold")
    removed = _invoke(
        ["hold", "remove", "--table", "t", "--column", "c", "--store", str(store)],
    )
    assert removed.exit_code == 2, removed.output
    assert "Missing option '--reason'" in removed.output


@pytest.mark.parametrize(
    "args",
    [
        ["-h"],
        ["scan", "-h"],
        ["approve", "-h"],
        ["reject", "-h"],
        ["reopen", "-h"],
        ["history", "-h"],
        ["emit", "-h"],
        ["checklist", "-h"],
        ["evidence", "-h"],
        ["list-adapters", "-h"],
    ],
)
def test_every_command_accepts_h(args: list[str]) -> None:
    result = _invoke(args)
    assert result.exit_code == 0, result.output
    assert "Usage:" in result.output


def test_scan_and_evidence_help_state_option_sources() -> None:
    # Help wraps at terminal width, so compare whitespace-normalized text.
    scan_help = _invoke(["scan", "--help"])
    assert scan_help.exit_code == 0, scan_help.output
    scan_text = " ".join(scan_help.output.split())
    assert "adapters that declare their options refuse unknown keys" in scan_text
    assert "adapters that take no options refuse the flag" in scan_text
    assert "the rest ignore keys they do not use" in scan_text
    assert "each adapter accepts only the keys it declares" not in scan_text
    assert "consume the keys they understand" not in scan_text
    evidence_help = _invoke(["evidence", "--help"])
    assert evidence_help.exit_code == 0, evidence_help.output
    evidence_text = " ".join(evidence_help.output.split())
    assert "Read stored evidence and keep-alive decisions" in evidence_text


def test_emit_and_reopen_help_keep_bullet_and_example_formatting() -> None:
    emit_help = _invoke(["emit", "--help"])
    assert emit_help.exit_code == 0, emit_help.output
    assert "- halted run → emits nothing but clear explanation" in emit_help.output
    reopen_help = _invoke(["reopen", "--help"])
    assert reopen_help.exit_code == 0, reopen_help.output
    assert "Example:\n    dataprune reopen --table" in reopen_help.output


def test_evidence_column_shows_only_that_columns_holds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from store_harness import SqliteStore

    from dataprune.adapters.duckdb_adapter import DuckDBAdapter

    monkeypatch.chdir(tmp_path)
    adapter = DuckDBAdapter(table_name="synthetic_wide_table", num_columns=500, seed=42)
    names = adapter.get_all_columns("synthetic_wide_table")
    held_name, other_name = names[0].name, names[1].name
    with SqliteStore(tmp_path / "dataprune.db") as db:
        db.propose(
            "duckdb", "synthetic_wide_table", held_name, schema_fingerprint="fp", run_id="run1"
        )
        db.decide(
            "duckdb",
            "synthetic_wide_table",
            held_name,
            actor="tester",
            action="keep_alive",
            reason="hold",
        )
    result = _invoke(
        [
            "evidence",
            "--table",
            "synthetic_wide_table",
            "--column",
            other_name,
            "--max-prune-fraction",
            "0.5",
        ],
    )
    assert result.exit_code == 0, result.output
    assert held_name not in result.output
