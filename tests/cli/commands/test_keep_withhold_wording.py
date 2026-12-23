# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""KEEP-withheld columns get the real reason and the reopen override."""

from __future__ import annotations

import shlex
from pathlib import Path

import pytest
from helpers import make_run_record
from store_harness import SqliteStore
from strict_cli_runner import StrictCliRunner

from dataprune.cli.app import cli
from dataprune.core.emit import emit as emit_record
from dataprune.core.runs import RunRecord


def _record(prunable: list[str]) -> RunRecord:
    return make_run_record(prunable)


def _seed(store_path: Path, prunable: list[str]) -> None:
    from helpers import seed_run

    # Seed first: seeding re-proposes, so the decisions must come after.
    seed_run(store_path, _record(prunable))


def _store_with_keep(path: Path, emitted: list[str], pending: list[str]) -> Path:
    store = SqliteStore(path)
    try:
        for name in [*emitted, *pending]:
            store.propose("duckdb", "t", name, schema_fingerprint="fp", run_id="run1")
        for name in emitted:
            store.decide("duckdb", "t", name, actor="u", action="approve", reason="ok")
            store.decide("duckdb", "t", name, actor="u", action="emit", reason="emitted ddl")
        if emitted:
            store.record_observation(
                "duckdb",
                "t",
                {name: "INT" for name in [*emitted, *pending]},
                schema_fingerprint="fp",
                run_id="run2",
                verdicts=dict.fromkeys(emitted, "keep"),
            )
    finally:
        store.close()
    return path


def _store_with_current_keep(path: Path, emitted: list[str], pending: list[str]) -> Path:
    """Store where the KEEP verdict comes from the record's own run.

    The force guidance is offered for a current record; this is the
    setup for tests about the guidance's wording and quoting, not
    about staleness.
    """
    store = SqliteStore(path)
    try:
        for name in [*emitted, *pending]:
            store.propose("duckdb", "t", name, schema_fingerprint="fp", run_id="run1")
        for name in emitted:
            store.decide("duckdb", "t", name, actor="u", action="approve", reason="ok")
            store.decide("duckdb", "t", name, actor="u", action="emit", reason="emitted ddl")
        if emitted:
            store.record_observation(
                "duckdb",
                "t",
                {name: "INT" for name in [*emitted, *pending]},
                schema_fingerprint="fp",
                run_id="run1",
                verdicts=dict.fromkeys(emitted, "keep"),
            )
    finally:
        store.close()
    return path


def test_emit_names_keep_verdict_and_reopen(tmp_path: Path, cli_runner):
    store_path = tmp_path / "rec.db"
    _seed(store_path, ["x"])
    store_path = _store_with_keep(tmp_path / "rec.db", ["x"], [])
    result = cli_runner.invoke(
        cli,
        [
            "emit",
            "--format",
            "ddl",
            "--store",
            str(store_path),
        ],
    )
    assert result.exit_code != 0
    # Stderr only: a refusal prints to stderr with stdout empty.
    assert result.stdout == ""
    assert (
        "-- Cannot emit removal instructions: 1 column(s) withheld because "
        "the latest scan verdict is KEEP: x. For table t, run run1. "
        "Columns x have a KEEP verdict from a newer scan than this record: "
        "rescan and re-approve instead of forcing an override on this stale "
        "record. Refusing to emit.\n"
    ) in result.stderr


def test_emit_mixed_pending_and_keep_names_both(tmp_path: Path, cli_runner):
    store_path = tmp_path / "rec.db"
    _seed(store_path, ["x", "y"])
    store_path = _store_with_keep(tmp_path / "rec.db", ["x"], ["y"])
    result = cli_runner.invoke(
        cli,
        [
            "emit",
            "--format",
            "ddl",
            "--store",
            str(store_path),
        ],
    )
    assert result.exit_code != 0
    # Stderr only: a refusal prints to stderr with stdout empty.
    assert result.stdout == ""
    assert (
        "-- Cannot emit removal instructions: 1 column(s) pending human "
        "approval: y. 1 column(s) withheld because the latest scan "
        "verdict is KEEP: x. For table t, run run1, only recommendations "
        "in APPROVED state emit (already-EMITTED columns print only "
        "with `emit --include-emitted`) — proposed columns are "
        "withheld. Run "
        "`dataprune approve --table t --column '<name>' --reason '<why>' "
        f"--store {shlex.quote(str(store_path))}` first. Columns x have a KEEP "
        "verdict from a newer scan than this record: rescan and re-approve "
        "instead of forcing an override on this stale record. Refusing to emit.\n"
    ) in result.stderr


def test_emit_proposed_keep_withholds_force_for_newer_verdict(tmp_path: Path):
    store_path = tmp_path / "rec.db"
    _seed(store_path, ["x"])
    store = SqliteStore(store_path)
    try:
        store.propose("duckdb", "t", "x", schema_fingerprint="fp", run_id="run1")
        store.decide("duckdb", "t", "x", actor="u", action="approve", reason="ok")
        store.record_observation(
            "duckdb",
            "t",
            {"x": "INT"},
            schema_fingerprint="fp",
            run_id="run2",
            verdicts={"x": "keep"},
        )
    finally:
        store.close()
    result = StrictCliRunner().invoke(
        cli,
        [
            "emit",
            "--format",
            "ddl",
            "--store",
            str(store_path),
        ],
    )
    assert result.exit_code != 0
    assert "latest scan verdict is KEEP" in result.output
    assert "approve --force" not in result.output
    assert "rescan" in result.output
    assert "dataprune reopen" not in result.output


def test_emit_reopened_emitted_withholds_force_for_newer_verdict(tmp_path: Path):
    store_path = tmp_path / "rec.db"
    _seed(store_path, ["x"])
    store = SqliteStore(store_path)
    try:
        store.propose("duckdb", "t", "x", schema_fingerprint="fp", run_id="run1")
        store.decide("duckdb", "t", "x", actor="u", action="approve", reason="ok")
        store.decide("duckdb", "t", "x", actor="u", action="emit", reason="emitted ddl")
        store.record_observation(
            "duckdb",
            "t",
            {"x": "INT"},
            schema_fingerprint="fp",
            run_id="run2",
            verdicts={"x": "keep"},
        )
        store.decide("duckdb", "t", "x", actor="u", action="reopen", reason="retry")
    finally:
        store.close()
    result = StrictCliRunner().invoke(
        cli,
        [
            "emit",
            "--format",
            "ddl",
            "--store",
            str(store_path),
        ],
    )
    assert result.exit_code != 0
    assert "approve --force" not in result.output
    assert "rescan" in result.output
    assert "dataprune reopen" not in result.output


def test_checklist_refuses_superseded_when_newer_scan_kept_a_column(tmp_path: Path):
    store_path = tmp_path / "rec.db"
    _seed(store_path, ["x", "y", "z"])
    store = SqliteStore(store_path)
    try:
        for name in ["x", "y", "z"]:
            store.propose("duckdb", "t", name, schema_fingerprint="fp", run_id="run1")
        store.decide("duckdb", "t", "x", actor="u", action="approve", reason="ok")
        store.decide("duckdb", "t", "x", actor="u", action="emit", reason="emitted ddl")
        store.decide("duckdb", "t", "z", actor="u", action="approve", reason="ok")
        store.record_observation(
            "duckdb",
            "t",
            {"x": "INT", "y": "INT", "z": "INT"},
            schema_fingerprint="fp",
            run_id="run2",
            verdicts={"x": "keep"},
        )
    finally:
        store.close()
    result = StrictCliRunner().invoke(
        cli,
        ["checklist", "--store", str(store_path)],
    )
    # The newer observation also stamps the approved column, so the
    # checklist refuses the superseded record instead of splitting it.
    assert result.exit_code == 1, result.output
    assert "run2" in result.output
    assert "approve --force" not in result.output


def test_emit_rejected_keep_full_sentence(tmp_path: Path, cli_runner):
    store_path = tmp_path / "rec.db"
    _seed(store_path, ["x"])
    store = SqliteStore(store_path)
    try:
        store.propose("duckdb", "t", "x", schema_fingerprint="fp", run_id="run1")
        store.decide("duckdb", "t", "x", actor="u", action="reject", reason="no")
        store.record_observation(
            "duckdb",
            "t",
            {"x": "INT"},
            schema_fingerprint="fp",
            run_id="run2",
            verdicts={"x": "keep"},
        )
    finally:
        store.close()
    result = cli_runner.invoke(
        cli,
        [
            "emit",
            "--format",
            "ddl",
            "--store",
            str(store_path),
        ],
    )
    assert result.exit_code != 0
    # Stderr only: a refusal prints to stderr with stdout empty.
    assert result.stdout == ""
    assert (
        "-- Cannot emit removal instructions: 1 column(s) withheld because "
        "the latest scan verdict is KEEP: x. For table t, run run1. "
        "Columns x have a KEEP verdict from a newer scan than this record: "
        "rescan and re-approve instead of forcing an override on this stale "
        "record. Refusing to emit.\n"
    ) in result.stderr


def test_emit_approved_state_full_sentence():
    rec = _record(["x"])
    output = emit_record(
        rec,
        rec.to_dict(),
        "ddl",
        approved_columns=[],
        keep_verdict_columns=["x"],
        column_states={"x": "APPROVED"},
    )
    assert output == (
        "-- Cannot emit removal instructions: 1 column(s) withheld because "
        "the latest scan verdict is KEEP: x. For table t, run run1. "
        "Columns x are APPROVED or EMITTED: run `dataprune reopen "
        "--table t --column '<name>' --reason '<why>'`, then `dataprune approve "
        "--force --table t --column '<name>' --reason '<why>'` to override the "
        "KEEP verdict. Refusing to emit.\n"
    )


def test_emit_emitted_state_full_sentence():
    rec = _record(["x"])
    output = emit_record(
        rec,
        rec.to_dict(),
        "ddl",
        approved_columns=[],
        keep_verdict_columns=["x"],
        column_states={"x": "EMITTED"},
    )
    assert output == (
        "-- Cannot emit removal instructions: 1 column(s) withheld because "
        "the latest scan verdict is KEEP: x. For table t, run run1. "
        "Columns x are APPROVED or EMITTED: run `dataprune reopen "
        "--table t --column '<name>' --reason '<why>'`, then `dataprune approve "
        "--force --table t --column '<name>' --reason '<why>'` to override the "
        "KEEP verdict. Refusing to emit.\n"
    )


def test_emit_proposed_state_full_sentence():
    rec = _record(["x"])
    output = emit_record(
        rec,
        rec.to_dict(),
        "ddl",
        approved_columns=[],
        keep_verdict_columns=["x"],
        column_states={"x": "PROPOSED"},
    )
    assert output == (
        "-- Cannot emit removal instructions: 1 column(s) withheld because "
        "the latest scan verdict is KEEP: x. For table t, run run1. "
        "Columns x are PROPOSED or REJECTED: run `dataprune approve "
        "--force --table t --column '<name>' --reason '<why>'` to override the "
        "KEEP verdict. Refusing to emit.\n"
    )


def test_emit_unknown_state_full_sentence():
    rec = _record(["x"])
    output = emit_record(
        rec,
        rec.to_dict(),
        "ddl",
        approved_columns=[],
        keep_verdict_columns=["x"],
    )
    assert output == (
        "-- Cannot emit removal instructions: 1 column(s) withheld because "
        "the latest scan verdict is KEEP: x. For table t, run run1. "
        "Columns x have a KEEP verdict: run `dataprune approve --force "
        "--table t --column '<name>' --reason '<why>'` (after `dataprune reopen "
        "--table t --column '<name>' --reason '<why>'` if the column is APPROVED "
        "or EMITTED) to override the KEEP verdict. Refusing to emit.\n"
    )


def _emit_ddl(store_path: Path):
    return StrictCliRunner().invoke(
        cli,
        [
            "emit",
            "--format",
            "ddl",
            "--store",
            str(store_path),
        ],
    )


def test_emit_hint_follows_latest_generation_keep(tmp_path: Path, cli_runner):
    store_path = tmp_path / "rec.db"
    _seed(store_path, ["x"])
    store = SqliteStore(store_path)
    try:
        store.propose("duckdb", "t", "x", schema_fingerprint="fp1", run_id="run1")
        store.decide("duckdb", "t", "x", actor="u", action="approve", reason="ok")
        store.record_observation(
            "duckdb", "t", {"x": "INT"}, schema_fingerprint="fp1", run_id="run2"
        )
        store.record_observation(
            "duckdb",
            "t",
            {"x": "INT"},
            schema_fingerprint="fp2",
            run_id="run3",
            verdicts={"x": "keep"},
        )
    finally:
        store.close()
    result = cli_runner.invoke(
        cli,
        [
            "emit",
            "--format",
            "ddl",
            "--store",
            str(store_path),
        ],
    )
    assert result.exit_code != 0
    # The schema change also reset the approval: that notice rides
    # stderr, as does the refusal, with stdout empty.
    assert "1 approvals were reset by a schema change — re-approve: x" in result.stderr
    assert result.stdout == ""
    assert (
        "-- Cannot emit removal instructions: 1 column(s) withheld because "
        "the latest scan verdict is KEEP: x. For table t, run run1. "
        "Columns x have a KEEP verdict from a newer scan than this record: "
        "rescan and re-approve instead of forcing an override on this stale "
        "record. Refusing to emit.\n"
    ) in result.stderr


def test_emit_hint_follows_latest_generation_cleared(tmp_path: Path):
    store_path = tmp_path / "rec.db"
    _seed(store_path, ["x"])
    store = SqliteStore(store_path)
    try:
        store.propose("duckdb", "t", "x", schema_fingerprint="fp1", run_id="run1")
        store.decide("duckdb", "t", "x", actor="u", action="approve", reason="ok")
        store.record_observation(
            "duckdb",
            "t",
            {"x": "INT"},
            schema_fingerprint="fp1",
            run_id="run2",
            verdicts={"x": "keep"},
        )
        store.record_observation(
            "duckdb", "t", {"x": "INT"}, schema_fingerprint="fp2", run_id="run3"
        )
    finally:
        store.close()
    result = _emit_ddl(store_path)
    assert result.exit_code != 0
    assert "pending human approval" in result.output
    assert "KEEP" not in result.output


def test_emit_second_generation_supersedes_emitted(tmp_path: Path, cli_runner):
    store_path = tmp_path / "rec.db"
    _seed(store_path, ["x"])
    store = SqliteStore(store_path)
    try:
        store.propose("duckdb", "t", "x", schema_fingerprint="fp1", run_id="run1")
        store.decide("duckdb", "t", "x", actor="u", action="approve", reason="ok")
        store.decide("duckdb", "t", "x", actor="u", action="emit", reason="emitted ddl")
        store.record_observation(
            "duckdb",
            "t",
            {"x": "INT"},
            schema_fingerprint="fp1",
            run_id="run2",
            verdicts={"x": "keep"},
        )
        store.record_observation(
            "duckdb",
            "t",
            {"x": "INT"},
            schema_fingerprint="fp2",
            run_id="run3",
            verdicts={"x": "keep"},
        )
    finally:
        store.close()
    result = cli_runner.invoke(
        cli,
        [
            "emit",
            "--format",
            "ddl",
            "--store",
            str(store_path),
        ],
    )
    assert result.exit_code != 0
    # Stderr only: a refusal prints to stderr with stdout empty.
    assert result.stdout == ""
    assert (
        "-- Cannot emit removal instructions: 1 column(s) withheld because "
        "the latest scan verdict is KEEP: x. For table t, run run1. "
        "Columns x have a KEEP verdict from a newer scan than this record: "
        "rescan and re-approve instead of forcing an override on this stale "
        "record. Refusing to emit.\n"
    ) in result.stderr


def _checklist_with_keep_guidance(guidance: str) -> str:
    return (
        "# Removal Review Checklist — t\n"
        "\n"
        "> **SYNTHETIC demo data — generated in memory, not read from any database; "
        "do not apply it to a real table.**\n"
        "\n"
        "**Run ID:** run1\n"
        "**Recorded at:** 2026-09-10T00:00:00+00:00\n"
        "**Table:** t\n"
        "**Adapter:** duckdb\n"
        "**Prunable columns:** 2\n"
        "**Approved columns:** 1\n"
        "**Not applicable:** none\n"
        "\n"
        "DataPrune never deletes — it emits instructions a human executes.\n"
        "\n"
        "## Columns to Review\n"
        "\n"
        "- [ ] `ok`\n"
        "\n"
        "## Withheld: Latest Verdict KEEP\n"
        "\n"
        "These columns were withheld because the latest scan verdict is KEEP:\n"
        "\n"
        "- `x`\n"
        "\n"
        f"{guidance}\n"
        "\n"
        "\n"
        "## Checklist Before DROP\n"
        "\n"
        "- [ ] Verified column has no downstream consumers — lineage guard "
        "was evaluated in this record\n"
        "- [ ] Confirmed with column owner\n"
        "- [ ] Checked no keep-alive hold protects it\n"
        "- [ ] Confirmed not already in cleanup config\n"
        "\n"
        "## Guard Evidence (from funnel)\n"
        "\n"
        "Funnel:\n"
        "\n"
        "- discovered: 2\n"
        "- final_prunable: 2\n"
    )


def _checklist_keep_bucket(states: dict[str, str] | None) -> str:
    rec = _record(["ok", "x"])
    return emit_record(
        rec,
        rec.to_dict(),
        "markdown",
        approved_columns=["ok"],
        keep_verdict_columns=["x"],
        column_states=states,
        store_path="rec.db",
    )


@pytest.mark.parametrize("state", ["PROPOSED", "REJECTED"])
def test_checklist_keep_direct_full_text(state: str):
    assert _checklist_keep_bucket({"x": state}) == _checklist_with_keep_guidance(
        "PROPOSED or REJECTED columns override the KEEP verdict with "
        "`dataprune approve --force --table t --column '<name>' "
        "--reason '<why>' --store rec.db`:\n"
        "- `x`"
    )


@pytest.mark.parametrize("state", ["APPROVED", "EMITTED"])
def test_checklist_keep_reopen_full_text(state: str):
    assert _checklist_keep_bucket({"x": state}) == _checklist_with_keep_guidance(
        "APPROVED or EMITTED columns run "
        "`dataprune reopen --table t --column '<name>' --reason '<why>' "
        "--store rec.db` first, then `dataprune approve --force --table t "
        "--column '<name>' --reason '<why>' --store rec.db` to override the "
        "KEEP verdict:\n"
        "- `x`"
    )


def test_checklist_keep_unknown_full_text():
    assert _checklist_keep_bucket(None) == _checklist_with_keep_guidance(
        "Override the KEEP verdict with `dataprune approve --force --table t "
        "--column '<name>' --reason '<why>' --store rec.db` (after `dataprune "
        "reopen --table t --column '<name>' --reason '<why>' --store rec.db` if "
        "the column is APPROVED or EMITTED):\n"
        "- `x`"
    )


def test_cleanup_list_blocked_keep_full_text():
    rec = _record(["ok", "x"])
    output = emit_record(
        rec,
        rec.to_dict(),
        "cleanup-list",
        approved_columns=[],
        keep_verdict_columns=["ok", "x"],
        column_states={"ok": "EMITTED", "x": "EMITTED"},
        store_path="rec.db",
    )
    assert output == (
        "Cannot emit removal instructions: 2 column(s) withheld because the "
        "latest scan verdict is KEEP: ok, x. For table t, run run1. "
        "Columns ok, x are APPROVED or EMITTED: run `dataprune reopen "
        "--table t --column '<name>' --reason '<why>' --store rec.db`, then "
        "`dataprune approve --force --table t --column '<name>' --reason '<why>' "
        "--store rec.db` to override the KEEP verdict. Refusing to emit.\n"
    )


def test_hints_quote_table_with_shell_chars(tmp_path: Path):
    from helpers import seed_run

    table = "t$(touch X)"
    data = _record(["x"]).to_dict()
    data["table"] = table
    store_path = tmp_path / "rec.db"
    seed_run(store_path, data)
    store = SqliteStore(store_path)
    try:
        store.propose("duckdb", table, "x", schema_fingerprint="fp", run_id="run1")
    finally:
        store.close()
    result = StrictCliRunner().invoke(
        cli,
        [
            "emit",
            "--format",
            "ddl",
            "--store",
            str(store_path),
        ],
    )
    assert result.exit_code != 0
    assert "--table 't$(touch X)'" in result.output


def test_hints_quote_store_with_space(tmp_path: Path):
    store_path = tmp_path / "my rec.db"
    _seed(store_path, ["x"])
    store_path = _store_with_current_keep(tmp_path / "my rec.db", ["x"], [])
    result = _emit_ddl(store_path)
    assert result.exit_code != 0
    assert f"--store {shlex.quote(str(store_path))}" in result.output


def test_checklist_keep_names_store(tmp_path: Path):
    store_path = tmp_path / "rec.db"
    _seed(store_path, ["ok", "x"])
    store = SqliteStore(store_path)
    try:
        for name in ["ok", "x"]:
            store.propose("duckdb", "t", name, schema_fingerprint="fp", run_id="run1")
        store.decide("duckdb", "t", "ok", actor="u", action="approve", reason="ok")
        store.decide("duckdb", "t", "x", actor="u", action="approve", reason="ok")
        store.decide("duckdb", "t", "x", actor="u", action="emit", reason="emitted ddl")
        store.record_observation(
            "duckdb",
            "t",
            {"ok": "INT", "x": "INT"},
            schema_fingerprint="fp",
            run_id="run1",
            verdicts={"x": "keep"},
        )
    finally:
        store.close()
    result = StrictCliRunner().invoke(
        cli,
        ["checklist", "--store", str(store_path)],
    )
    assert result.exit_code == 0, result.output
    assert f"--store {shlex.quote(str(store_path))}" in result.output


@pytest.mark.parametrize("fmt", ["ddl", "cleanup-list"])
def test_partial_output_labels_keep_columns(tmp_path: Path, fmt: str):
    store_path = tmp_path / "rec.db"
    _seed(store_path, ["ok", "x"])
    store = SqliteStore(store_path)
    try:
        for name in ["ok", "x"]:
            store.propose("duckdb", "t", name, schema_fingerprint="fp", run_id="run1")
        store.decide("duckdb", "t", "ok", actor="u", action="approve", reason="ok")
        store.decide("duckdb", "t", "x", actor="u", action="approve", reason="ok")
        store.decide("duckdb", "t", "x", actor="u", action="emit", reason="emitted ddl")
        store.record_observation(
            "duckdb",
            "t",
            {"ok": "INT", "x": "INT"},
            schema_fingerprint="fp",
            run_id="run1",
            verdicts={"x": "keep"},
        )
    finally:
        store.close()
    result = StrictCliRunner().invoke(
        cli,
        [
            "emit",
            "--format",
            fmt,
            "--store",
            str(store_path),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "Withheld, latest scan verdict KEEP: x" in result.output
    assert "pending approval" not in result.output


def test_checklist_refuses_superseded_proposed_keep(tmp_path: Path):
    store_path = tmp_path / "rec.db"
    _seed(store_path, ["x", "z"])
    store = SqliteStore(store_path)
    try:
        for name in ["x", "z"]:
            store.propose("duckdb", "t", name, schema_fingerprint="fp", run_id="run1")
        store.decide("duckdb", "t", "x", actor="u", action="approve", reason="ok")
        store.decide("duckdb", "t", "z", actor="u", action="approve", reason="ok")
        store.record_observation(
            "duckdb",
            "t",
            {"x": "INT", "z": "INT"},
            schema_fingerprint="fp",
            run_id="run2",
            verdicts={"x": "keep"},
        )
    finally:
        store.close()
    result = StrictCliRunner().invoke(
        cli,
        ["checklist", "--store", str(store_path)],
    )
    assert result.exit_code == 1, result.output
    assert "run2" in result.output
    assert "approve --force" not in result.output
