# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Every emit refusal prints to stderr, with stdout empty.

Cleanup-list never refuses terminal-active names: it escapes them
in the snippet and emits normally, so its per-column cases pin
the exit-0 payload instead.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from helpers import seed_run
from store_harness import SqliteStore

from dataprune.cli.app import cli
from dataprune.core.models import (
    ColumnMetadata,
    EvidenceCard,
    FunnelStage,
    PipelineResult,
    Verdict,
)
from dataprune.core.runs import RunRecord


def _seed_store(
    tmp_path: Path,
    *,
    halted: bool = False,
    halt_reason: str | None = None,
    not_evaluated: list[str] | None = None,
    adapter: str = "duckdb",
    decide: bool = True,
    columns: list[str] | None = None,
) -> Path:
    cols = columns if columns is not None else ["a"]
    store_path = tmp_path / "store.db"
    record = RunRecord(
        run_id="run1",
        recorded_at="2026-09-10T00:00:00+00:00",
        table="t",
        adapter=adapter,
        funnel={"discovered": len(cols), "final_prunable": len(cols)},
        prunable=list(cols),
        halted=halted,
        halt_reason=halt_reason,
        warnings={},
        not_evaluated=not_evaluated or [],
    )
    seed_run(store_path, record)
    store = SqliteStore(store_path)
    try:
        for col in cols:
            store.propose(adapter, "t", col, schema_fingerprint="fp", run_id="run1")
            if decide:
                store.decide(adapter, "t", col, actor="u", action="approve", reason="ok")
    finally:
        store.close()
    return store_path


def _seed_refusal_store(tmp_path: Path, kind: str) -> Path:
    """A store whose record refuses emit for the named reason, and nothing else."""
    if kind == "halted":
        return _seed_store(tmp_path, halted=True, halt_reason="circuit breaker tripped")
    if kind == "unevaluated-guard":
        return _seed_store(tmp_path, not_evaluated=["lineage"])
    if kind == "approval-blocked":
        return _seed_store(tmp_path, decide=False)
    if kind == "withheld-only":
        store_path = _seed_store(tmp_path, decide=False)
        store = SqliteStore(store_path)
        try:
            store.decide("duckdb", "t", "a", actor="u", action="keep_alive", reason="x")
        finally:
            store.close()
        return store_path
    if kind == "unknown-adapter":
        return _seed_store(tmp_path, adapter="ghost-plugin")
    raise AssertionError(f"unknown refusal kind {kind!r}")


@pytest.mark.parametrize("output_format", ["ddl", "cleanup-list"])
@pytest.mark.parametrize(
    "kind, fragment",
    [
        ("halted", "Refusing to emit removal instructions"),
        ("unevaluated-guard", "guards not evaluated"),
        ("approval-blocked", "pending human approval"),
        ("withheld-only", "withheld by live holds"),
        ("unknown-adapter", "is not installed"),
    ],
)
def test_every_refusal_prints_to_stderr(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cli_runner,
    kind: str,
    fragment: str,
    output_format: str,
) -> None:
    monkeypatch.chdir(tmp_path)
    store_path = _seed_refusal_store(tmp_path, kind)
    result = cli_runner.invoke(cli, ["emit", "--format", output_format, "--store", str(store_path)])
    assert result.exit_code == 1, result.stdout
    assert result.stdout == ""
    assert fragment in result.stderr
    assert "Traceback" not in result.stderr


HOSTILE_COLUMN = "evil\u202ecol"


@pytest.mark.parametrize("output_format", ["ddl", "cleanup-list"])
@pytest.mark.parametrize(
    "kind, columns",
    [
        ("refused-only", [HOSTILE_COLUMN]),
        ("refused-beside-drop", ["ok_col", HOSTILE_COLUMN]),
    ],
)
def test_per_column_refusal_lines_print_to_stderr(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cli_runner,
    kind: str,
    columns: list[str],
    output_format: str,
) -> None:
    monkeypatch.chdir(tmp_path)
    store_path = _seed_store(tmp_path, columns=columns)
    result = cli_runner.invoke(cli, ["emit", "--format", output_format, "--store", str(store_path)])
    if output_format == "cleanup-list":
        # Cleanup-list never refuses terminal-active names: the
        # snippet escapes them, so the emit succeeds with the
        # payload on stdout and nothing on stderr.
        assert result.exit_code == 0, result.output
        assert result.stderr == ""
        assert "evil\\u202ecol" in result.stdout
        if kind == "refused-beside-drop":
            assert "ok_col" in result.stdout
        return
    assert result.exit_code == 1, result.output
    assert "Refusing to emit a DROP" in result.stderr
    assert "Traceback" not in result.stderr
    if kind == "refused-only":
        assert result.stdout == ""
    else:
        # Exactly the passing statement plus the informational
        # header lines: the refusal line itself is on stderr.
        assert result.stdout == (
            "-- SYNTHETIC demo data — generated in memory, not read from any "
            "database; do not apply it to a real table.\n"
            "-- Run: run1, recorded_at: 2026-09-10T00:00:00+00:00\n"
            'ALTER TABLE "t" DROP COLUMN "ok_col";\n'
        )


def _breaker_store(tmp_path: Path, *, enabled: bool, extra_metadata: dict | None = None) -> Path:
    """Store whose record carries only the breaker's guard metadata."""
    result = PipelineResult(
        table="t",
        total_columns=1,
        funnel=[FunnelStage(name="discovered", count=1, columns=["a"])],
        evidence_cards=[
            EvidenceCard(
                column=ColumnMetadata(
                    name="a",
                    table="t",
                    query_count=0,
                    created_date="2020-01-01",
                    data_type="VARCHAR",
                ),
                verdict=Verdict.PRUNE,
                checks=[],
            )
        ],
        prunable=["a"],
        kept=[],
        needs_review=[],
        halted=False,
        guard_metadata={
            "circuit_breaker": {
                "enabled": enabled,
                "evaluated": False,
                "tripped": False,
                "prunable_count": 1,
                "total_columns": 1,
                "threshold": 0.2,
            },
            **(extra_metadata or {}),
        },
    )
    record = RunRecord.from_result(result, run_id="run1", adapter="duckdb")
    store_path = tmp_path / "store.db"
    seed_run(store_path, record)
    store = SqliteStore(store_path)
    try:
        store.propose("duckdb", "t", "a", schema_fingerprint="fp", run_id="run1")
        store.decide("duckdb", "t", "a", actor="u", action="approve", reason="ok")
    finally:
        store.close()
    return store_path


def test_emit_and_checklist_proceed_with_disabled_breaker(tmp_path, monkeypatch, cli_runner):
    """A breaker disabled in config records not applicable: emit runs, warned."""
    monkeypatch.chdir(tmp_path)
    store_path = _breaker_store(tmp_path, enabled=False)
    result = cli_runner.invoke(cli, ["emit", "--format", "ddl", "--store", str(store_path)])
    assert result.exit_code == 0, result.stderr
    assert 'DROP COLUMN "a"' in result.stdout
    # The warning travels with the DDL as a comment and names the
    # config choice, not a missing capability. It is plain text:
    # the DDL comment carries no backticks around the config key.
    assert "circuit breaker was disabled in config" in result.stdout
    assert "circuit_breaker.enabled: false" in result.stdout
    assert "`circuit_breaker" not in result.stdout
    assert "had no capability" not in result.stdout
    checklist = cli_runner.invoke(cli, ["checklist", "--store", str(store_path)])
    assert checklist.exit_code == 0, checklist.stderr
    assert "circuit breaker was disabled in config" in checklist.stdout
    # The checklist sink escapes markdown, so the plain-text key
    # prints cleanly with no HTML entity for a backtick.
    assert "circuit_breaker.enabled: false" in checklist.stdout
    assert "&#96;" not in checklist.stdout


def test_emit_warning_names_breaker_and_capability_guards_separately(
    tmp_path, monkeypatch, cli_runner
):
    """Breaker and capability guards each get their own warning sentence."""
    monkeypatch.chdir(tmp_path)
    store_path = _breaker_store(
        tmp_path,
        enabled=False,
        extra_metadata={"cleanup_list": {"enabled": True, "evaluated": False, "applicable": False}},
    )
    result = cli_runner.invoke(cli, ["emit", "--format", "ddl", "--store", str(store_path)])
    assert result.exit_code == 0, result.stderr
    assert "circuit breaker was disabled in config" in result.stdout
    assert "guards not applicable to this run" in result.stdout
    assert "cleanup_list" in result.stdout
    assert "had no capability" in result.stdout


def test_emit_and_checklist_refuse_with_enabled_unevaluated_breaker(
    tmp_path, monkeypatch, cli_runner
):
    """An enabled breaker that did not evaluate still refuses emit."""
    monkeypatch.chdir(tmp_path)
    store_path = _breaker_store(tmp_path, enabled=True)
    result = cli_runner.invoke(cli, ["emit", "--format", "ddl", "--store", str(store_path)])
    assert result.exit_code == 1, result.stdout
    assert result.stdout == ""
    assert "circuit_breaker" in result.stderr
    checklist = cli_runner.invoke(cli, ["checklist", "--store", str(store_path)])
    assert checklist.exit_code == 1, checklist.stdout


def test_plain_emit_without_skips_is_byte_exact(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """No recorded-adapter skip, no extra DDL line."""
    monkeypatch.chdir(tmp_path)
    store_path = _seed_store(tmp_path)
    result = cli_runner.invoke(cli, ["emit", "--format", "ddl", "--store", str(store_path)])
    assert result.exit_code == 0, result.stdout + result.stderr
    assert result.stdout == (
        "-- SYNTHETIC demo data — generated in memory, not read from any "
        "database; do not apply it to a real table.\n"
        "-- Run: run1, recorded_at: 2026-09-10T00:00:00+00:00\n"
        'ALTER TABLE "t" DROP COLUMN "a";\n'
    )
