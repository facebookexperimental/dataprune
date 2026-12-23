# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Review lifecycle state: holds gate approve and emit, revocations and
absences are visible, rescans report new versus unchanged counts.

All behaviour is reached through the CLI (scan / approve / keep-alive /
emit / checklist / history) or the store methods the pipeline calls directly.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import replace
from pathlib import Path

import pytest
from helpers import _future_expiry, _past_expiry, insert_lapsed_rejection, make_run_record
from sqlglot import exp, parse, parse_one
from store_harness import SqliteStore
from strict_cli_runner import StrictCliRunner

from dataprune.cli.app import cli
from dataprune.cli.commands.scan import _append_report_notes, _print_scan_note
from dataprune.core.keep_alive.holds import lift_hint
from dataprune.core.recommendations import (
    DecisionAction,
    IllegalTransitionError,
    RecommendationState,
)
from dataprune.core.runs import RunRecord

TABLE = "orders"
UID = "model.test.orders"


def _write_manifest(tmp_path: Path, columns: dict[str, str] | None = None) -> Path:
    cols = (
        columns
        if columns is not None
        else {
            "amount": "DECIMAL",
            "status": "VARCHAR",
            "customer_id": "BIGINT",
        }
    )
    manifest = {
        "metadata": {
            "dbt_schema_version": "https://schemas.getdbt.com/dbt/manifest/v12.json",
            "adapter_type": "duckdb",
        },
        "nodes": {
            "model.test.orders": {
                "unique_id": "model.test.orders",
                "name": "orders",
                "resource_type": "model",
                "relation_name": "db.sch.orders",
                "package_name": "test",
                "schema": "analytics",
                "database": "prod",
                "alias": "orders",
                "columns": {n: {"name": n, "data_type": d} for n, d in cols.items()},
                "depends_on": {"nodes": []},
                "compiled_code": "select 1",
            },
        },
        "child_map": {},
    }
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    return path


def _scan(
    tmp_path: Path,
    manifest: Path,
    store: Path,
    report: Path | None = None,
    track_store: Path | None = None,
):
    args = [
        "scan",
        "--adapter",
        "dbt",
        "--table",
        TABLE,
        "--adapter-option",
        f"manifest={str(manifest)}",
        "--no-notify",
        "--store",
        str(store),
    ]
    if report is not None:
        args += ["--output", str(report)]
    result = StrictCliRunner().invoke(cli, args)
    assert result.exit_code == 0, f"scan failed: {result.output}\n{result.exception}"
    if track_store is not None:
        exported = StrictCliRunner().invoke(
            cli,
            [
                "runs",
                "export",
                "--latest",
                "--store",
                str(store),
                "--output",
                str(track_store),
            ],
        )
        assert exported.exit_code == 0, exported.output
    return result


def _invoke(args: list[str]):
    return StrictCliRunner().invoke(cli, args)


def _clean_record(prunable: list[str], run_id: str = "run_lifecycle") -> RunRecord:
    # A real scan resolves the relation from the manifest and
    # records that manifest; synthetic records carry both so emit
    # can confirm dbt builds the model.
    manifest = Path.cwd() / "manifest.json"
    if not manifest.is_file():
        manifest = _write_manifest(Path.cwd())
    return make_run_record(
        prunable,
        run_id=run_id,
        table=UID,
        adapter="dbt",
        discovered=3,
        relation_name="prod.analytics.orders",
        adapter_data={"manifest": str(manifest), "adapter_type": "duckdb"},
    )


def _scan_run_id(store: Path, column: str = "amount") -> str:
    """Run id of the scan that last observed `column` in the store."""
    with SqliteStore(store) as db:
        rec = db.get("dbt", UID, column)
        assert rec is not None and rec.last_seen_run_id
        return rec.last_seen_run_id


def _last_track_record(track: Path) -> dict:
    lines = [ln for ln in track.read_text().splitlines() if ln.strip()]
    return json.loads(lines[-1])


def _parse_ddl_identifiers(output: str) -> list[str]:
    names = []
    for line in output.splitlines():
        if not line.strip() or line.startswith("--"):
            continue
        parsed = parse_one(line, read="duckdb")
        names.extend(node.name for node in parsed.find_all(exp.Identifier))
    return names


# --- live keep-alive holds gate approve and emit ---


def test_approve_over_live_keep_alive_decision_refuses_without_force(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.chdir(tmp_path)
    expiry = _future_expiry()
    store = tmp_path / "rec.db"
    _scan(tmp_path, _write_manifest(tmp_path), store)
    kept_on_request = _invoke(
        [
            "hold",
            "add",
            "--table",
            UID,
            "--column",
            "amount",
            "--reason",
            "hold",
            "--expires-at",
            expiry,
            "--store",
            str(store),
        ],
    )
    assert kept_on_request.exit_code == 0, kept_on_request.output

    refused = _invoke(
        ["approve", "--table", UID, "--column", "amount", "--reason", "x", "--store", str(store)],
    )
    assert refused.exit_code != 0
    assert "keep-alive hold" in refused.output
    assert "hold" in refused.output
    assert expiry in refused.output
    assert "--force" in refused.output
    assert "emit still withholds" in refused.output
    with SqliteStore(store) as db:
        rec = db.get("dbt", UID, "amount")
        assert rec is not None and rec.state == RecommendationState.REJECTED

    forced = _invoke(
        [
            "approve",
            "--table",
            UID,
            "--column",
            "amount",
            "--reason",
            "x",
            "--store",
            str(store),
            "--force",
        ],
    )
    assert forced.exit_code == 0, forced.output
    assert "keep-alive hold" in forced.output


def test_reject_does_not_cancel_live_keep_alive_hold(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.chdir(tmp_path)
    store = tmp_path / "rec.db"
    _scan(tmp_path, _write_manifest(tmp_path), store)
    kept_on_request = _invoke(
        [
            "hold",
            "add",
            "--table",
            UID,
            "--column",
            "amount",
            "--reason",
            "hold",
            "--store",
            str(store),
        ],
    )
    assert kept_on_request.exit_code == 0, kept_on_request.output
    rejected = _invoke(
        [
            "reject",
            "--table",
            UID,
            "--column",
            "amount",
            "--reason",
            "agree, keep",
            "--store",
            str(store),
        ],
    )
    assert rejected.exit_code == 0, rejected.output

    refused = _invoke(
        ["approve", "--table", UID, "--column", "amount", "--reason", "x", "--store", str(store)],
    )
    assert refused.exit_code != 0, refused.output
    assert "keep-alive hold" in refused.output

    emitted = _invoke(
        ["emit", "--format", "ddl", "--store", str(store)],
    )
    assert "DROP COLUMN" not in emitted.output
    assert "Withheld" in emitted.output


def test_scan_absent_line_escapes_column_name(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(tmp_path)
    store = tmp_path / "rec.db"
    report = tmp_path / "r.md"
    evil = "a\nb"
    _scan(tmp_path, _write_manifest(tmp_path, {"ok": "INT", evil: "INT"}), store, report=report)
    out = _scan(tmp_path, _write_manifest(tmp_path, {"ok": "INT"}), store, report=report)
    # Wrapping is off in tests (conftest), so a forged line would start
    # exactly here; the escaped column stays on one logical line.
    assert "a\\nb" in out.output
    assert not any(ln.startswith("b not in latest scan") for ln in out.output.splitlines())
    text = report.read_text()
    assert "a\\\\nb" in text
    assert "\n- b " not in text


def test_scan_note_sinks_escape_markup_and_separators(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    # Rich markup cannot reach these sinks through a scan (the results
    # table rejects it first), so exercise them directly.
    # Must not raise MarkupError; markup shows as literal text.
    _print_scan_note("a\n[/x]b not in latest scan")
    out = capsys.readouterr().err
    assert "a\\n[/x]b" in out
    assert out.count("\n") == 1
    report = tmp_path / "r.md"
    report.write_text("# scan\n")
    _append_report_notes(
        report,
        [("Columns not in latest scan", ["a\n[/x]b absent"])],
        report_text="# scan\n",
    )
    text = report.read_text()
    assert "- a\\\\n&#91;/x]b absent\n" in text


def test_checklist_withheld_lines_follow_superseded_banner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.chdir(tmp_path)
    store = tmp_path / "rec.db"
    _scan(tmp_path, _write_manifest(tmp_path), store)
    with SqliteStore(store) as db:
        db.decide("dbt", UID, "amount", actor="u", action="keep_alive", reason="hold")
        db.decide("dbt", UID, "status", actor="u", action="approve", reason="ok")
    scan_run = _scan_run_id(store)
    # Seed a newer run so the requested run is superseded (banner).
    # It keeps the same columns, so the older run's columns do not
    # read as absent in the newer run.
    from helpers import seed_run

    seed_run(
        store,
        replace(
            _clean_record([]),
            run_id="run_new",
            kept=["amount", "status", "customer_id"],
        ),
    )
    shown = _invoke(
        [
            "checklist",
            "--run-id",
            scan_run,
            "--store",
            str(store),
        ],
    )
    assert shown.exit_code == 0, shown.output
    banner_at = shown.output.find("superseded")
    held_at = shown.output.find("Withheld")
    assert banner_at != -1 and held_at != -1
    assert banner_at < held_at


def test_emitted_absent_column_reported_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(tmp_path)
    store = tmp_path / "rec.db"
    _scan(tmp_path, _write_manifest(tmp_path), store)
    approved = _invoke(
        [
            "approve",
            "--table",
            UID,
            "--column",
            "amount",
            "--reason",
            "ok",
            "--store",
            str(store),
        ],
    )
    assert approved.exit_code == 0, approved.output
    emitted = _invoke(
        ["emit", "--format", "ddl", "--store", str(store)],
    )
    assert emitted.exit_code == 0, emitted.output
    # Drop amount for real; customer_id stays merely proposed and absent.
    slim = {"status": "VARCHAR"}
    first = _scan(tmp_path, _write_manifest(tmp_path, slim), store)
    flat_first = first.output
    assert "treated as removed" in flat_first
    assert "withheld until it reappears" in flat_first
    second = _scan(tmp_path, _write_manifest(tmp_path, slim), store)
    flat_second = second.output
    assert "treated as removed" not in flat_second
    assert "withheld until it reappears" in flat_second


def test_approve_force_help_mentions_holds():
    shown = _invoke(["approve", "--help"])
    assert shown.exit_code == 0, shown.output
    lines = shown.output.splitlines()
    start = next(i for i, ln in enumerate(lines) if "--force" in ln)
    entry = [lines[start]]
    for ln in lines[start + 1 :]:
        if ln.startswith("  --"):
            break
        entry.append(ln)
    assert "hold" in " ".join(entry)


def test_approve_refusal_escapes_column_identity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(tmp_path)
    store = tmp_path / "re\nc.db"
    _scan(tmp_path, _write_manifest(tmp_path, {"ok": "INT", "a\nb": "INT"}), store)
    with SqliteStore(store) as db:
        db.decide("dbt", UID, "a\nb", actor="u", action="keep_alive", reason="hold")
    refused = _invoke(
        ["approve", "--table", UID, "--column", "a\nb", "--reason", "x", "--store", str(store)],
    )
    assert refused.exit_code != 0
    flat = refused.output
    # A terminal-active name is refused before any gate, with the
    # revealed name shown and the raw name never printed.
    assert "Refusing to approve" in flat
    assert "a\\nb" in flat
    assert "dbt.model.test.orders.a\nb" not in flat
    forced = _invoke(
        [
            "approve",
            "--table",
            UID,
            "--column",
            "a\nb",
            "--reason",
            "x",
            "--store",
            str(store),
            "--force",
        ],
    )
    assert forced.exit_code != 0, forced.output
    assert "Refusing to approve" in forced.output


def test_scan_report_notes_escape_inline_html(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(tmp_path)
    store = tmp_path / "rec.db"
    report = tmp_path / "r.md"
    _scan(tmp_path, _write_manifest(tmp_path, {"ok": "INT", "x<img>": "INT"}), store, report=report)
    _scan(tmp_path, _write_manifest(tmp_path, {"ok": "INT"}), store, report=report)
    text = report.read_text()
    assert "x&lt;img>" in text
    assert "<img" not in text


def test_approve_refusal_escapes_actor_control_characters(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.chdir(tmp_path)
    store = tmp_path / "rec.db"
    _scan(tmp_path, _write_manifest(tmp_path), store)
    with SqliteStore(store) as db:
        db.decide("dbt", UID, "amount", actor="u\x1b[2J", action="keep_alive", reason="hold")
    refused = _invoke(
        ["approve", "--table", UID, "--column", "amount", "--reason", "x", "--store", str(store)],
    )
    assert refused.exit_code != 0
    assert "\x1b" not in refused.output
    assert "\\u001b" in refused.output


def test_emit_withholds_live_hold_after_rescan_and_forced_approve(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.chdir(tmp_path)
    store = tmp_path / "rec.db"
    manifest = _write_manifest(tmp_path)
    _scan(tmp_path, manifest, store)
    assert (
        _invoke(
            [
                "hold",
                "add",
                "--table",
                UID,
                "--column",
                "amount",
                "--reason",
                "hold",
                "--expires-at",
                _future_expiry(),
                "--store",
                str(store),
            ],
        ).exit_code
        == 0
    )
    # Rescan sees the hold: the verdict is now keep, yet --force still approves.
    rescanned = _scan(tmp_path, manifest, store)
    assert "amount" in rescanned.output
    assert (
        _invoke(
            [
                "approve",
                "--table",
                UID,
                "--column",
                "amount",
                "--reason",
                "x",
                "--store",
                str(store),
                "--force",
            ],
        ).exit_code
        == 0
    )
    emitted = _invoke(
        [
            "emit",
            "--format",
            "ddl",
            "--store",
            str(store),
        ],
    )
    assert 'DROP COLUMN "amount"' not in emitted.output
    assert "amount" in emitted.output
    with SqliteStore(store) as db:
        rec = db.get("dbt", UID, "amount")
        assert rec is not None and rec.state == RecommendationState.APPROVED


def test_checklist_withholds_live_hold(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(tmp_path)
    store = tmp_path / "rec.db"
    _scan(tmp_path, _write_manifest(tmp_path), store)
    assert (
        _invoke(
            [
                "hold",
                "add",
                "--table",
                UID,
                "--column",
                "amount",
                "--reason",
                "hold",
                "--expires-at",
                _future_expiry(),
                "--store",
                str(store),
            ],
        ).exit_code
        == 0
    )
    assert (
        _invoke(
            [
                "approve",
                "--table",
                UID,
                "--column",
                "amount",
                "--reason",
                "x",
                "--store",
                str(store),
                "--force",
            ],
        ).exit_code
        == 0
    )
    assert (
        _invoke(
            [
                "approve",
                "--table",
                UID,
                "--column",
                "status",
                "--reason",
                "ok",
                "--store",
                str(store),
            ],
        ).exit_code
        == 0
    )
    shown = _invoke(
        ["checklist", "--store", str(store)],
    )
    assert shown.exit_code == 0, shown.output
    assert "`status`" in shown.output
    assert "Withheld amount:" in shown.output
    assert "Withheld Pending Approval" not in shown.output


def test_held_reason_with_markup_does_not_crash_emit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.chdir(tmp_path)
    store = tmp_path / "rec.db"
    _scan(tmp_path, _write_manifest(tmp_path), store)
    # Recorded via the store: the hold reason is untrusted text.
    with SqliteStore(store) as db:
        db.decide(
            "dbt",
            UID,
            "amount",
            actor="u",
            action="keep_alive",
            reason="hold [/x] me",
            expires_at=_future_expiry(),
        )
    assert (
        _invoke(
            [
                "approve",
                "--table",
                UID,
                "--column",
                "amount",
                "--reason",
                "x",
                "--store",
                str(store),
                "--force",
            ],
        ).exit_code
        == 0
    )
    assert (
        _invoke(
            [
                "approve",
                "--table",
                UID,
                "--column",
                "status",
                "--reason",
                "ok",
                "--store",
                str(store),
            ],
        ).exit_code
        == 0
    )
    emitted = _invoke(
        [
            "emit",
            "--format",
            "ddl",
            "--store",
            str(store),
        ],
    )
    assert emitted.exit_code == 0, emitted.output
    assert 'DROP COLUMN "status"' in emitted.output
    assert 'DROP COLUMN "amount"' not in emitted.output
    assert "Withheld amount:" in emitted.output
    with SqliteStore(store) as db:
        rec = db.get("dbt", UID, "amount")
        assert rec is not None and rec.state == RecommendationState.APPROVED


def test_newline_in_hold_cannot_break_emit_comment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(tmp_path)
    store = tmp_path / "rec.db"
    _scan(tmp_path, _write_manifest(tmp_path), store)
    evil_actor = 'u\nALTER UID "orders" DROP COLUMN "id";'
    evil_reason = 'hold\nDROP COLUMN "id";'
    with SqliteStore(store) as db:
        db.decide("dbt", UID, "amount", actor=evil_actor, action="keep_alive", reason=evil_reason)
        db.decide("dbt", UID, "status", actor="u", action="keep_alive", reason="hold")
    for col, args in (
        ("amount", ["--force"]),
        ("status", ["--force"]),
        ("customer_id", []),
    ):
        assert (
            _invoke(
                [
                    "approve",
                    "--table",
                    UID,
                    "--column",
                    col,
                    "--reason",
                    "x",
                    "--store",
                    str(store),
                    *args,
                ],
            ).exit_code
            == 0
        )
    emitted = _invoke(
        ["emit", "--format", "ddl", "--store", str(store)],
    )
    assert emitted.exit_code == 0, emitted.output
    assert 'DROP COLUMN "customer_id"' in emitted.output
    for line in emitted.output.splitlines():
        if line.strip():
            assert line.startswith("ALTER TABLE") or line.startswith("-- "), line
    names = _parse_ddl_identifiers(emitted.output)
    # sqlglot yields identifiers innermost-first: orders, analytics, prod.
    assert names == ["orders", "analytics", "prod", "customer_id"]
    assert "id" not in names
    assert "\\nALTER" in emitted.output

    cfg = _invoke(
        [
            "emit",
            "--format",
            "cleanup-list",
            "--store",
            str(store),
            "--include-emitted",
        ],
    )
    assert cfg.exit_code == 0, cfg.output
    # Kept on request lines print after the snippet, so parse the first JSON value
    # instead of assuming the payload is the tail of the output.
    rest = cfg.output[cfg.output.find("{") :]
    data, end = json.JSONDecoder().raw_decode(rest)
    assert data["index"] == ["customer_id"]
    for line in cfg.output[: cfg.output.find("{")].splitlines():
        assert line.startswith("#"), line
    for line in rest[end:].splitlines():
        if line.strip():
            assert line.startswith("#"), line

    shown = _invoke(
        ["checklist", "--store", str(store)],
    )
    assert shown.exit_code == 0, shown.output
    assert "`customer_id`" in shown.output
    assert "`amount`" not in shown.output
    assert "`status`" not in shown.output
    assert "`id`" not in shown.output
    withheld = [ln for ln in shown.output.splitlines() if ln.lstrip("> ").startswith("Withheld ")]
    assert len(withheld) == 2


@pytest.mark.parametrize("sep", ["\u2028", "\u2029", "\r"])
def test_separator_in_hold_fields_cannot_forge_output(tmp_path, monkeypatch, sep, cli_runner):
    # Separators other than \n must not forge checklist items, extra
    # statements, or output lines. U+2028/U+2029 split rendered lines;
    # \r splits console output lines.
    monkeypatch.chdir(tmp_path)
    table = f"t{sep}bl"
    held_col = f"h{sep}ld"
    store_path = tmp_path / "rec.db"
    from helpers import seed_run

    # A neutral adapter: the test exercises output escaping, and a
    # dbt run under a hostile spelling without a manifest must
    # refuse (its canonical form cannot be established).
    rec = replace(_clean_record([held_col, "ok_col"]), table=table, run_id="run1", adapter="duckdb")
    # Seed first: seeding re-proposes, so the decisions must come after.
    seed_run(store_path, rec)
    store = SqliteStore(store_path)
    try:
        store.record_observation(
            "duckdb",
            table,
            {held_col: "INT", "ok_col": "INT"},
            schema_fingerprint="fp",
            run_id="run1",
            relation_name="prod.analytics.orders",
        )
        store.decide(
            "duckdb",
            table,
            held_col,
            # The actor is interpolated raw (the reason is repr'd), so a
            # separator here forges output lines when escaping misses it.
            actor=f'a{sep}ALTER UID "t" DROP COLUMN "id";{sep}- [ ] id{sep}```',
            action="keep_alive",
            reason="hold",
        )
        store.decide("duckdb", table, "ok_col", actor="u", action="approve", reason="ok")
    finally:
        store.close()
    common = ["--store", str(store_path)]
    ddl = cli_runner.invoke(cli, ["emit", "--format", "ddl", *common])
    assert ddl.exit_code == 0, ddl.stdout + ddl.stderr
    statements = parse(ddl.stdout, read="duckdb")
    assert len(statements) == 1
    names = {identifier.name for identifier in statements[0].find_all(exp.Identifier)}
    assert "id" not in names
    assert "ok_col" in names
    cfg = cli_runner.invoke(cli, ["emit", "--format", "cleanup-list", *common, "--include-emitted"])
    assert cfg.exit_code == 0, cfg.stdout + cfg.stderr
    # Kept on request lines print after the snippet; parse the first JSON value.
    data, _ = json.JSONDecoder().raw_decode(cfg.stdout[cfg.stdout.find("{") :])
    assert data["index"] == ["ok_col"]
    shown = cli_runner.invoke(cli, ["checklist", *common])
    assert shown.exit_code == 0, shown.stdout + shown.stderr
    lines = shown.stdout.splitlines()
    assert not any(ln.strip() == "- [ ] id" for ln in lines)
    assert not any(ln.strip() == "```" for ln in lines)
    assert [ln for ln in lines if ln.lstrip("> ").startswith("Withheld ")] == [
        ln for ln in lines if "Withheld " in ln
    ]
    escaped = sep.encode("unicode_escape").decode("ascii")
    assert sum(ln.count("Withheld ") for ln in lines) == 1
    assert escaped in shown.stdout


def test_emit_refuses_ansi_column(tmp_path):
    # A terminal-active name is refused before recording: no DROP
    # prints, and nothing is recorded for it.
    from helpers import seed_run

    column = _clean_record(["a\x1b[1mb"]).prunable[0]
    store = tmp_path / "rec.db"
    # Seed first: seeding re-proposes, so the decisions must come after.
    seed_run(store, _clean_record([column]))
    db = SqliteStore(store)
    try:
        db.propose(
            "dbt",
            UID,
            column,
            schema_fingerprint="fp",
            run_id="run_lifecycle",
            relation_name="prod.analytics.orders",
        )
        db.decide("dbt", UID, column, actor="u", action="approve", reason="ok")
    finally:
        db.close()
    emitted = _invoke(
        ["emit", "--format", "ddl", "--store", str(store)],
    )
    assert emitted.exit_code == 1, emitted.output
    assert "a\x1b[1mb" not in emitted.output
    assert "Refusing to emit a DROP" in emitted.output


def test_withheld_only_emit_names_holds_and_exits_nonzero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.chdir(tmp_path)
    store = tmp_path / "rec.db"
    _scan(tmp_path, _write_manifest(tmp_path), store)
    # Seed a newer run with amount prunable: the scan's own record
    # routes amount to review, so the kept_on_request summary needs the prunable
    # record the file used to carry. The seeded run needs a fresh id:
    # a second attempt with the scan's run id would not re-apply
    # (the refresh ledger is per key).
    from helpers import seed_run

    seed_run(store, _clean_record(["amount"], run_id="run_seeded"))
    assert (
        _invoke(
            [
                "hold",
                "add",
                "--table",
                UID,
                "--column",
                "amount",
                "--reason",
                "hold",
                "--expires-at",
                _future_expiry(),
                "--store",
                str(store),
            ],
        ).exit_code
        == 0
    )
    assert (
        _invoke(
            [
                "approve",
                "--table",
                UID,
                "--column",
                "amount",
                "--reason",
                "x",
                "--store",
                str(store),
                "--force",
            ],
        ).exit_code
        == 0
    )
    emitted = _invoke(
        ["emit", "--format", "ddl", "--store", str(store)],
    )
    assert emitted.exit_code != 0
    assert "1 withheld by live holds" in emitted.output
    assert "clean record" not in emitted.output
    assert 'DROP COLUMN "amount"' not in emitted.output

    shown = _invoke(
        ["checklist", "--store", str(store)],
    )
    assert shown.exit_code != 0
    assert "1 withheld by live holds" in shown.output
    assert "clean record" not in shown.output


# --- emit never invents approvals ---


def test_emit_never_emits_unapproved_review_columns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.chdir(tmp_path)
    track = tmp_path / "track.jsonl"
    store = tmp_path / "rec.db"
    _scan(tmp_path, _write_manifest(tmp_path), store, track_store=track)
    rec = _last_track_record(track)
    assert rec["prunable"] == []
    assert {"amount", "status"} <= set(rec["needs_review"])
    with SqliteStore(store) as db:
        db.decide("dbt", UID, "amount", actor="u", action="keep_alive", reason="hold")

    emitted = _invoke(["emit", "--format", "ddl", "--store", str(store)])
    assert emitted.exit_code != 0, emitted.output
    assert "DROP COLUMN" not in emitted.output.upper()
    assert "amount" in emitted.output

    shown = _invoke(["checklist", "--store", str(store)])
    assert shown.exit_code == 0, shown.output
    # The store-backed checklist always renders the review section
    # (empty here: nothing is prunable, everything waits for review).
    assert "## Columns to Review" in shown.output
    # No approval is invented: the held column is shown as withheld.
    assert "Withheld amount" in shown.output
    assert "amount" in shown.output


# --- keep-alive holds survive schema changes ---


def test_keep_alive_carries_into_new_generation_after_schema_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.chdir(tmp_path)
    store = tmp_path / "rec.db"
    manifest = _write_manifest(tmp_path)
    _scan(tmp_path, manifest, store)
    expiry = _future_expiry()
    assert (
        _invoke(
            [
                "hold",
                "add",
                "--table",
                UID,
                "--column",
                "amount",
                "--reason",
                "hold",
                "--expires-at",
                expiry,
                "--store",
                str(store),
            ],
        ).exit_code
        == 0
    )

    _write_manifest(
        tmp_path,
        {"amount": "DECIMAL", "status": "VARCHAR", "customer_id": "BIGINT", "extra": "VARCHAR"},
    )
    _scan(tmp_path, manifest, store)
    with SqliteStore(store) as db:
        rec = db.get("dbt", UID, "amount")
        assert rec is not None
        assert rec.generation == 1
        assert rec.state == RecommendationState.REJECTED
        assert rec.events[-1].action == DecisionAction.KEEP_ALIVE
        assert rec.events[-1].actor == "system"
        assert rec.events[-1].reason.startswith("carried from gen 0: ")
        assert "'hold'" in (rec.events[-1].reason or "")
        assert rec.events[-1].expires_at == expiry

    refused = _invoke(
        ["approve", "--table", UID, "--column", "amount", "--reason", "x", "--store", str(store)],
    )
    assert refused.exit_code != 0
    assert "keep-alive hold" in refused.output
    assert (
        _invoke(
            [
                "approve",
                "--table",
                UID,
                "--column",
                "amount",
                "--reason",
                "x",
                "--store",
                str(store),
                "--force",
            ],
        ).exit_code
        == 0
    )

    emitted = _invoke(
        [
            "emit",
            "--format",
            "ddl",
            "--store",
            str(store),
        ],
    )
    assert 'DROP COLUMN "amount"' not in emitted.output
    with SqliteStore(store) as db:
        rec = db.get("dbt", UID, "amount")
        assert rec is not None and rec.state == RecommendationState.APPROVED


def test_second_carry_keeps_original_hold_marker(tmp_path: Path):
    store = SqliteStore(tmp_path / "rec.db")
    try:
        store.record_observation(
            "duckdb", "t", {"a": "INT"}, schema_fingerprint="fp1", run_id="run1"
        )
        store.decide("duckdb", "t", "a", actor="u", action="keep_alive", reason="hold")
        first_ts = store.get("duckdb", "t", "a").events[-1].recorded_at
        store.record_observation(
            "duckdb", "t", {"a": "INT"}, schema_fingerprint="fp2", run_id="run2"
        )
        store.record_observation(
            "duckdb", "t", {"a": "INT"}, schema_fingerprint="fp3", run_id="run3"
        )
        rec = store.get("duckdb", "t", "a")
        assert rec is not None and rec.generation == 2
        event = rec.events[-1]
        assert event.action == DecisionAction.KEEP_ALIVE
        assert event.actor == "system"
        assert event.reason == f"carried from gen 1: u 'hold' ({first_ts})"
    finally:
        store.close()


def test_carry_is_atomic_when_event_write_fails(tmp_path: Path):
    store = SqliteStore(tmp_path / "rec.db")
    try:
        store.record_observation(
            "duckdb", "t", {"a": "INT"}, schema_fingerprint="fp1", run_id="run1"
        )
        store.decide("duckdb", "t", "a", actor="u", action="keep_alive", reason="hold")

        real_conn = store._conn

        class _FlakyConnection:
            def __init__(self, conn):
                self._c = conn

            def execute(self, sql, params=()):
                if (
                    isinstance(sql, str)
                    and sql.startswith("INSERT INTO decision_events")
                    and params
                    and params[3] == "keep_alive"
                    and params[5] == "proposed"
                ):
                    raise sqlite3.OperationalError("simulated lock between carry writes")
                return self._c.execute(sql, params)

            def __getattr__(self, name):
                return getattr(self._c, name)

        store._conn = _FlakyConnection(real_conn)
        try:
            with pytest.raises(sqlite3.OperationalError, match="simulated lock"):
                store.record_observation(
                    "duckdb", "t", {"a": "INT"}, schema_fingerprint="fp2", run_id="run2"
                )
        finally:
            store._conn = real_conn

        rec = store.get("duckdb", "t", "a")
        assert rec is not None and rec.generation == 0
        assert rec.state == RecommendationState.REJECTED
        # The connection is still usable after the rollback.
        recs = store.record_observation(
            "duckdb", "t", {"a": "INT"}, schema_fingerprint="fp2", run_id="run2"
        )
        assert recs[0].generation == 1
        assert recs[0].state == RecommendationState.REJECTED
    finally:
        store.close()


def test_hold_add_after_carry_rekeeps_as_second_event(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.chdir(tmp_path)
    store = tmp_path / "rec.db"
    manifest = _write_manifest(tmp_path)
    _scan(tmp_path, manifest, store)
    assert (
        _invoke(
            [
                "hold",
                "add",
                "--table",
                UID,
                "--column",
                "amount",
                "--reason",
                "hold",
                "--store",
                str(store),
            ],
        ).exit_code
        == 0
    )
    _write_manifest(
        tmp_path,
        {"amount": "DECIMAL", "status": "VARCHAR", "customer_id": "BIGINT", "extra": "VARCHAR"},
    )
    _scan(tmp_path, manifest, store)
    assert (
        _invoke(
            [
                "hold",
                "add",
                "--table",
                UID,
                "--column",
                "amount",
                "--reason",
                "hold",
                "--store",
                str(store),
            ],
        ).exit_code
        == 0
    )
    with SqliteStore(store, read_only=True) as db:
        rec = db.get("dbt", UID, "amount")
        assert rec is not None
        # The carried hold re-keeps as a second event.
        assert [e.action for e in rec.events].count(DecisionAction.KEEP_ALIVE) == 2


# --- reopen lifts only holds out of rejected ---


def test_reopen_out_of_approved_keeps_hold(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(tmp_path)
    store = tmp_path / "rec.db"
    _scan(tmp_path, _write_manifest(tmp_path), store)
    with SqliteStore(store) as db:
        db.decide("dbt", UID, "amount", actor="u", action="keep_alive", reason="hold")
    assert (
        _invoke(
            [
                "approve",
                "--table",
                UID,
                "--column",
                "amount",
                "--reason",
                "x",
                "--store",
                str(store),
                "--force",
            ],
        ).exit_code
        == 0
    )
    assert (
        _invoke(
            [
                "reopen",
                "--table",
                UID,
                "--column",
                "amount",
                "--reason",
                "undo approve",
                "--store",
                str(store),
            ],
        ).exit_code
        == 0
    )
    refused = _invoke(
        ["approve", "--table", UID, "--column", "amount", "--reason", "x", "--store", str(store)],
    )
    assert refused.exit_code != 0
    assert "keep-alive hold" in refused.output


def test_reopen_out_of_rejected_lifts_hold(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(tmp_path)
    store = tmp_path / "rec.db"
    _scan(tmp_path, _write_manifest(tmp_path), store)
    with SqliteStore(store) as db:
        db.decide("dbt", UID, "amount", actor="u", action="keep_alive", reason="hold")
    reopened = _invoke(
        [
            "reopen",
            "--table",
            UID,
            "--column",
            "amount",
            "--reason",
            "hold over",
            "--store",
            str(store),
        ],
    )
    assert reopened.exit_code == 0, reopened.output
    assert "lifted hold by u" in reopened.output
    approved = _invoke(
        [
            "approve",
            "--table",
            UID,
            "--column",
            "amount",
            "--reason",
            "ok",
            "--store",
            str(store),
        ],
    )
    assert approved.exit_code == 0, approved.output


def test_reopen_after_reject_keeps_earlier_hold(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # keep-alive(A) -> reject(B) -> reopen(B): the reopen undoes the
    # reject, not the hold, so A's hold survives and the reopen says so.
    monkeypatch.chdir(tmp_path)
    store = tmp_path / "rec.db"
    _scan(tmp_path, _write_manifest(tmp_path), store)
    with SqliteStore(store) as db:
        db.decide("dbt", UID, "amount", actor="u", action="keep_alive", reason="hold")
    assert (
        _invoke(
            [
                "reject",
                "--table",
                UID,
                "--column",
                "amount",
                "--reason",
                "agree, keep",
                "--store",
                str(store),
            ],
        ).exit_code
        == 0
    )
    reopened = _invoke(
        [
            "reopen",
            "--table",
            UID,
            "--column",
            "amount",
            "--reason",
            "snooze over",
            "--store",
            str(store),
        ],
    )
    assert reopened.exit_code == 0, reopened.output
    flat = reopened.output
    assert "Note: live keep-alive hold by u with no expiry remains." in flat
    assert "dataprune hold remove" in flat
    assert "--store" in flat

    refused = _invoke(
        ["approve", "--table", UID, "--column", "amount", "--reason", "x", "--store", str(store)],
    )
    assert refused.exit_code != 0, refused.output
    assert "keep-alive hold" in refused.output

    emitted = _invoke(
        ["emit", "--format", "ddl", "--store", str(store)],
    )
    assert "DROP COLUMN" not in emitted.output
    assert "Withheld" in emitted.output


def test_expired_reject_under_live_hold_stays_held(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(tmp_path)
    store = tmp_path / "rec.db"
    _scan(tmp_path, _write_manifest(tmp_path), store)
    with SqliteStore(store) as db:
        db.decide("dbt", UID, "amount", actor="u", action="keep_alive", reason="hold")
    with SqliteStore(store) as db:
        insert_lapsed_rejection(
            db, "dbt", UID, "amount", _past_expiry(), actor="u", reason="snooze"
        )
    out = _scan(tmp_path, _write_manifest(tmp_path), store)
    assert "back to review" not in out.output
    assert "live keep-alive hold" in out.output
    with SqliteStore(store) as db:
        rec = db.get("dbt", UID, "amount")
        assert rec is not None and rec.state == RecommendationState.REJECTED
    refused = _invoke(
        ["approve", "--table", UID, "--column", "amount", "--reason", "x", "--store", str(store)],
    )
    assert refused.exit_code != 0, refused.output


def test_hold_remove_with_store_lifts_decision_hold(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.chdir(tmp_path)
    store = tmp_path / "rec.db"
    _scan(tmp_path, _write_manifest(tmp_path), store)
    assert (
        _invoke(
            [
                "hold",
                "add",
                "--table",
                UID,
                "--column",
                "amount",
                "--reason",
                "hold",
                "--store",
                str(store),
            ],
        ).exit_code
        == 0
    )
    assert (
        _invoke(
            [
                "reject",
                "--table",
                UID,
                "--column",
                "amount",
                "--reason",
                "agree, keep",
                "--store",
                str(store),
            ],
        ).exit_code
        == 0
    )
    lifted = _invoke(
        [
            "hold",
            "remove",
            "--table",
            UID,
            "--column",
            "amount",
            "--store",
            str(store),
            "--reason",
            "hold over",
        ],
    )
    assert lifted.exit_code == 0, lifted.output
    with SqliteStore(store) as db:
        rec = db.get("dbt", UID, "amount")
        # The lift ends the hold, not the live reject snooze underneath.
        assert rec is not None and rec.state == RecommendationState.REJECTED
        assert rec.events[-1].action == DecisionAction.LIFT
        assert rec.events[-1].reason == "hold over"
    approved = _invoke(
        [
            "approve",
            "--table",
            UID,
            "--column",
            "amount",
            "--reason",
            "ok",
            "--store",
            str(store),
        ],
    )
    assert approved.exit_code == 0, approved.output
    emitted = _invoke(
        ["emit", "--format", "ddl", "--store", str(store)],
    )
    assert 'DROP COLUMN "amount"' in emitted.output
    shown = _invoke(
        ["history", "--table", UID, "--column", "amount", "--store", str(store)],
    )
    assert shown.exit_code == 0, shown.output
    assert "lift" in shown.output
    assert "hold over" in shown.output


def test_reopen_hold_note_escapes_owner(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(tmp_path)
    store = tmp_path / "rec.db"
    _scan(tmp_path, _write_manifest(tmp_path), store)
    with SqliteStore(store) as db:
        db.decide("dbt", UID, "amount", actor="u\n[/x]", action="keep_alive", reason="hold")
        db.decide(
            "dbt",
            UID,
            "amount",
            actor="v",
            action="reject",
            reason="snooze",
            expires_at=_future_expiry(),
        )
    reopened = _invoke(
        [
            "reopen",
            "--table",
            UID,
            "--column",
            "amount",
            "--reason",
            "snooze over",
            "--store",
            str(store),
        ],
    )
    assert reopened.exit_code == 0, reopened.output
    flat = reopened.output
    assert "Note: live keep-alive hold by u\\n[/x] with no expiry remains." in flat


def test_decision_error_escapes_column_identity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(tmp_path)
    store = tmp_path / "rec.db"
    _scan(tmp_path, _write_manifest(tmp_path, {"ok": "INT", "a[/x]\nb": "INT"}), store)
    # Reopen from PROPOSED is illegal: the error echoes the identity escaped.
    refused = _invoke(
        [
            "reopen",
            "--table",
            UID,
            "--column",
            "a[/x]\nb",
            "--reason",
            "x",
            "--store",
            str(store),
        ],
    )
    assert refused.exit_code != 0
    flat = refused.output
    assert "dbt.model.test.orders.a[/x]\\nb" in flat
    assert "\x1b" not in flat


def test_live_reject_prints_no_held_note(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # The held note fires only for an expired reject under a hold.
    monkeypatch.chdir(tmp_path)
    store = tmp_path / "rec.db"
    _scan(tmp_path, _write_manifest(tmp_path), store)
    with SqliteStore(store) as db:
        db.decide("dbt", UID, "amount", actor="u", action="keep_alive", reason="hold")
    assert (
        _invoke(
            [
                "reject",
                "--table",
                UID,
                "--column",
                "amount",
                "--reason",
                "snooze",
                "--expires-at",
                _future_expiry(),
                "--store",
                str(store),
            ],
        ).exit_code
        == 0
    )
    out = _scan(tmp_path, _write_manifest(tmp_path), store)
    assert "but a live keep-alive hold" not in out.output
    with SqliteStore(store) as db:
        rec = db.get("dbt", UID, "amount")
        assert rec is not None and rec.state == RecommendationState.REJECTED


def test_hold_pointers_escape_markup_in_identity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # A column named a[/x] must not crash the hold notes through Rich
    # markup (the scan table rejects it first, so observe directly).
    monkeypatch.chdir(tmp_path)
    evil = "a[/x]"
    store = tmp_path / "rec.db"
    with SqliteStore(store) as db:
        db.record_observation("dbt", UID, {evil: "INT"}, schema_fingerprint="fp", run_id="run1")
        db.decide("dbt", UID, evil, actor="u\n[/x]", action="keep_alive", reason="hold")
    refused = _invoke(
        ["approve", "--table", UID, "--column", evil, "--reason", "x", "--store", str(store)],
    )
    assert refused.exit_code != 0
    assert "Refusing to approve" in refused.output
    assert "dataprune hold remove" in refused.output
    assert "--store" in refused.output
    assert evil in refused.output
    assert "keep-alive hold by u\\n[/x]" in refused.output
    forced = _invoke(
        [
            "approve",
            "--table",
            UID,
            "--column",
            evil,
            "--reason",
            "x",
            "--store",
            str(store),
            "--force",
        ],
    )
    assert forced.exit_code == 0, forced.output
    assert "Warning: approving" in forced.output
    assert evil in forced.output


def test_reopen_note_escapes_markup_in_identity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(tmp_path)
    evil = "a[/x]"
    store = tmp_path / "rec.db"
    with SqliteStore(store) as db:
        db.record_observation("dbt", UID, {evil: "INT"}, schema_fingerprint="fp", run_id="run1")
        db.decide("dbt", UID, evil, actor="u", action="keep_alive", reason="hold")
        db.decide(
            "dbt",
            UID,
            evil,
            actor="v",
            action="reject",
            reason="snooze",
            expires_at=_future_expiry(),
        )
    reopened = _invoke(
        [
            "reopen",
            "--table",
            UID,
            "--column",
            evil,
            "--reason",
            "snooze over",
            "--store",
            str(store),
        ],
    )
    assert reopened.exit_code == 0, reopened.output
    assert "live keep-alive hold" in reopened.output
    assert "dataprune hold remove" in reopened.output


def test_hold_remove_messages_escape_markup_in_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.chdir(tmp_path)
    evil = "a[/x]"
    store = tmp_path / "rec.db"
    with SqliteStore(store) as db:
        db.record_observation("dbt", UID, {evil: "INT"}, schema_fingerprint="fp", run_id="run1")
        db.decide("dbt", UID, evil, actor="u", action="keep_alive", reason="hold")
    lifted = _invoke(
        [
            "hold",
            "remove",
            "--table",
            UID,
            "--column",
            evil,
            "--store",
            str(store),
            "--reason",
            "hold over",
        ],
    )
    assert lifted.exit_code == 0, lifted.output
    assert "lift recorded" in lifted.output


def test_hold_remove_hint_escapes_fields():
    hint = lift_hint("t", "a[/x]b", "/s")
    assert "\n" not in hint
    # Markup stays literal (the hint renders inside Text).
    assert "a[/x]b" in hint
    placeholder = lift_hint("t", "a\n[/x]b", "/s")
    assert "<COLUMN>" in placeholder
    assert "\n" not in placeholder


def test_hold_remove_on_approved_warns_about_forced_approval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.chdir(tmp_path)
    store = tmp_path / "rec.db"
    _scan(tmp_path, _write_manifest(tmp_path), store)
    with SqliteStore(store) as db:
        db.decide("dbt", UID, "amount", actor="u", action="keep_alive", reason="hold")
    forced = _invoke(
        [
            "approve",
            "--table",
            UID,
            "--column",
            "amount",
            "--reason",
            "x",
            "--store",
            str(store),
            "--force",
        ],
    )
    assert forced.exit_code == 0, forced.output
    lifted = _invoke(
        [
            "hold",
            "remove",
            "--table",
            UID,
            "--column",
            "amount",
            "--store",
            str(store),
            "--reason",
            "hold over",
        ],
    )
    assert lifted.exit_code == 0, lifted.output
    flat = lifted.output
    assert "forced approval" in flat
    assert "will be emitted on the next emit" in flat
    with SqliteStore(store) as db:
        rec = db.get("dbt", UID, "amount")
        assert rec is not None and rec.state == RecommendationState.APPROVED


def test_hold_remove_direct_hold_returns_to_review(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # No reject underneath: lifting the hold returns the column to review.
    monkeypatch.chdir(tmp_path)
    store = tmp_path / "rec.db"
    _scan(tmp_path, _write_manifest(tmp_path), store)
    with SqliteStore(store) as db:
        db.decide("dbt", UID, "amount", actor="u", action="keep_alive", reason="hold")
    lifted = _invoke(
        [
            "hold",
            "remove",
            "--table",
            UID,
            "--column",
            "amount",
            "--store",
            str(store),
            "--reason",
            "hold over",
        ],
    )
    assert lifted.exit_code == 0, lifted.output
    with SqliteStore(store) as db:
        rec = db.get("dbt", UID, "amount")
        assert rec is not None and rec.state == RecommendationState.PROPOSED


def test_hold_remove_points_to_rescan_on_keep_verdict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.chdir(tmp_path)
    store = tmp_path / "rec.db"
    with SqliteStore(store) as db:
        db.record_observation(
            "dbt",
            UID,
            {"amount": "INT"},
            schema_fingerprint="fp",
            run_id="run1",
            verdicts={"amount": "keep"},
        )
        db.decide("dbt", UID, "amount", actor="u", action="keep_alive", reason="hold")
    lifted = _invoke(
        [
            "hold",
            "remove",
            "--table",
            UID,
            "--column",
            "amount",
            "--store",
            str(store),
            "--reason",
            "hold over",
        ],
    )
    assert lifted.exit_code == 0, lifted.output
    assert "scan verdict is KEEP" in lifted.output
    assert "approve needs --force and emit withholds until then" in lifted.output
    assert "forced approval stands" not in lifted.output


def test_hold_remove_wrong_adapter_is_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(tmp_path)
    store = tmp_path / "rec.db"
    _scan(tmp_path, _write_manifest(tmp_path), store)
    with SqliteStore(store) as db:
        db.decide("dbt", UID, "amount", actor="u", action="keep_alive", reason="hold")
    refused = _invoke(
        [
            "hold",
            "remove",
            "--table",
            UID,
            "--column",
            "amount",
            "--store",
            str(store),
            "--adapter",
            "nope",
            "--reason",
            "hold over",
        ],
    )
    assert refused.exit_code != 0
    assert "no recommendation" in refused.output


def test_hold_remove_emitted_is_refused(tmp_path: Path):
    store = tmp_path / "rec.db"
    with SqliteStore(store) as db:
        db.record_observation("dbt", UID, {"amount": "INT"}, schema_fingerprint="fp", run_id="run1")
        db.decide("dbt", UID, "amount", actor="u", action="approve", reason="ok")
        db.decide("dbt", UID, "amount", actor="u", action="emit", reason="out")
        with pytest.raises(IllegalTransitionError):
            db.decide("dbt", UID, "amount", actor="u", action="lift", reason="late")


def test_expired_reject_note_names_original_owner(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(tmp_path)
    store = tmp_path / "rec.db"
    manifest = _write_manifest(tmp_path)
    _scan(tmp_path, manifest, store)
    with SqliteStore(store) as db:
        db.decide("dbt", UID, "amount", actor="u", action="keep_alive", reason="hold")
    _write_manifest(
        tmp_path,
        {"amount": "DECIMAL", "status": "VARCHAR", "customer_id": "BIGINT", "extra": "VARCHAR"},
    )
    _scan(tmp_path, manifest, store)
    with SqliteStore(store) as db:
        insert_lapsed_rejection(
            db, "dbt", UID, "amount", _past_expiry(), actor="u", reason="snooze"
        )
    out = _scan(tmp_path, manifest, store)
    flat = out.output
    assert "hold by u with no expiry" in flat
    assert "by system" not in flat


def test_reopen_help_points_to_lift():
    shown = _invoke(["reopen", "--help"])
    assert shown.exit_code == 0, shown.output
    assert "dataprune hold remove" in shown.output


def _lift_hold(store: Path, column: str = "amount") -> None:
    lifted = _invoke(
        [
            "hold",
            "remove",
            "--table",
            UID,
            "--column",
            column,
            "--store",
            str(store),
            "--reason",
            "hold over",
        ],
    )
    assert lifted.exit_code == 0, lifted.output


_DECISION_COMMANDS = ("approve", "reject", "hold-add", "reopen", "hold-remove")

_RECORD_SNIPPETS = {
    "approve": "approve recorded for",
    "reject": "reject recorded for",
    "hold-add": "keep_alive recorded for",
    "reopen": "reopen recorded for",
    "hold-remove": "Lifted hold by",
}


def _decide_with_reason(command: str, store: Path, column: str, reason: str):
    """Run one decision command; reject/hold-remove need a prior decision."""
    base = ["--table", UID, "--column", column]
    if command == "approve":
        return _invoke(["approve", *base, "--reason", reason, "--store", str(store)])
    if command == "reject":
        return _invoke(["reject", *base, "--reason", reason, "--store", str(store)])
    if command == "hold-add":
        return _invoke(["hold", "add", *base, "--reason", reason, "--store", str(store)])
    if command == "reopen":
        arranged = _invoke(["reject", *base, "--reason", "snooze", "--store", str(store)])
        assert arranged.exit_code == 0, arranged.output
        return _invoke(["reopen", *base, "--reason", reason, "--store", str(store)])
    if command == "hold-remove":
        with SqliteStore(store) as db:
            db.decide("dbt", UID, column, actor="u", action="keep_alive", reason="hold")
        return _invoke(["hold", "remove", *base, "--store", str(store), "--reason", reason])
    raise AssertionError(f"unknown command {command}")


@pytest.mark.parametrize("command", _DECISION_COMMANDS)
def test_hostile_reason_does_not_crash_recorded_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: str
):
    monkeypatch.chdir(tmp_path)
    store = tmp_path / "rec.db"
    _scan(tmp_path, _write_manifest(tmp_path), store)
    result = _decide_with_reason(command, store, "amount", "see [/x]")
    assert result.exit_code == 0, result.output
    assert _RECORD_SNIPPETS[command] in result.output


@pytest.mark.parametrize("command", _DECISION_COMMANDS)
def test_hostile_actor_does_not_crash_recorded_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: str
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATAPRUNE_ACTOR", "[/x]")
    store = tmp_path / "rec.db"
    _scan(tmp_path, _write_manifest(tmp_path), store)
    result = _decide_with_reason(command, store, "amount", "plain reason")
    assert result.exit_code == 0, result.output
    assert _RECORD_SNIPPETS[command] in result.output


@pytest.mark.parametrize("command", _DECISION_COMMANDS)
def test_hostile_column_does_not_crash_decision_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: str
):
    # The recommendation is proposed via API: a CLI scan of a [/x]
    # column crashes in scan output, a separate sink. All five
    # commands escape the identity in their recorded line.
    monkeypatch.chdir(tmp_path)
    store = tmp_path / "rec.db"
    evil = "a[/x]"
    with SqliteStore(store) as db:
        db.propose("dbt", UID, evil, schema_fingerprint="fp", run_id="run1")
    result = _decide_with_reason(command, store, evil, "plain reason")
    assert result.exit_code == 0, result.output
    assert _RECORD_SNIPPETS[command] in result.output


def test_hold_remove_hint_shell_quotes_fields(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(tmp_path)
    store = tmp_path / "rec.db"
    evil = "a b;$(id)"
    with SqliteStore(store) as db:
        db.propose("dbt", UID, evil, schema_fingerprint="fp", run_id="run1")
        db.decide("dbt", UID, evil, actor="u", action="keep_alive", reason="hold")
        db.decide("dbt", UID, evil, actor="u", action="approve", reason="x", force=True)
    reopened = _invoke(
        ["reopen", "--table", UID, "--column", evil, "--reason", "undo", "--store", str(store)],
    )
    assert reopened.exit_code == 0, reopened.output
    assert f"--column '{evil}'" in reopened.output


@pytest.mark.parametrize("command", ["approve", "remove", "history"])
def test_missing_store_escapes_hostile_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: str
):
    monkeypatch.chdir(tmp_path)
    missing = tmp_path / "nope\n[x].db"
    if command == "approve":
        args = [
            "approve",
            "--table",
            UID,
            "--column",
            "amount",
            "--reason",
            "x",
            "--store",
            str(missing),
        ]
    elif command == "remove":
        args = [
            "hold",
            "remove",
            "--table",
            UID,
            "--column",
            "amount",
            "--store",
            str(missing),
            "--reason",
            "hold over",
        ]
    else:
        args = ["history", "-t", UID, "-c", "amount", "--store", str(missing)]
    result = _invoke(args)
    assert result.exit_code == 2
    text = result.output
    assert "not found" in text
    # Control chars are escaped to visible sequences, not printed raw.
    assert "nope\\n[x].db" in text


@pytest.mark.parametrize("kind", ["dir", "junk"])
def test_hold_remove_with_unusable_store_exits_1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
):
    monkeypatch.chdir(tmp_path)
    bad = tmp_path / ("d\n[x]" if kind == "dir" else "junk.db")
    if kind == "dir":
        bad.mkdir()
    else:
        bad.write_text("not a database")
    result = _invoke(
        [
            "hold",
            "remove",
            "--table",
            UID,
            "--column",
            "amount",
            "--store",
            str(bad),
            "--reason",
            "hold over",
        ],
    )
    assert result.exit_code == 1
    flat = result.output
    assert "could not be opened" in flat
    assert isinstance(result.exception, SystemExit)
    if kind == "dir":
        assert "d\\n[x]" in result.output


def test_hold_remove_skips_forced_warning_under_keep_verdict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.chdir(tmp_path)
    store = tmp_path / "rec.db"
    with SqliteStore(store) as db:
        db.record_observation(
            "dbt",
            UID,
            {"amount": "INT"},
            schema_fingerprint="fp",
            run_id="run1",
            verdicts={"amount": "keep"},
        )
        db.decide("dbt", UID, "amount", actor="u", action="keep_alive", reason="hold")
    forced = _invoke(
        [
            "approve",
            "--table",
            UID,
            "--column",
            "amount",
            "--reason",
            "x",
            "--store",
            str(store),
            "--force",
        ],
    )
    assert forced.exit_code == 0, forced.output
    lifted = _invoke(
        [
            "hold",
            "remove",
            "--table",
            UID,
            "--column",
            "amount",
            "--store",
            str(store),
            "--reason",
            "hold over",
        ],
    )
    assert lifted.exit_code == 0, lifted.output
    assert "will be emitted" not in lifted.output
    assert "forced approval stands" in lifted.output
    assert "once a rescan clears the KEEP verdict" in lifted.output
    assert "approve needs --force" not in lifted.output


def test_hold_remove_names_superseded_reject(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATAPRUNE_ACTOR", "brenda")
    store = tmp_path / "rec.db"
    _scan(tmp_path, _write_manifest(tmp_path), store)
    expiry = _future_expiry()
    assert (
        _invoke(
            [
                "reject",
                "--table",
                UID,
                "--column",
                "amount",
                "--reason",
                "snooze it",
                "--expires-at",
                expiry,
                "--store",
                str(store),
                "--adapter",
                "dbt",
            ],
        ).exit_code
        == 0
    )
    with SqliteStore(store) as db:
        db.decide("dbt", UID, "amount", actor="u", action="keep_alive", reason="hold")
    lifted = _invoke(
        [
            "hold",
            "remove",
            "--table",
            UID,
            "--column",
            "amount",
            "--store",
            str(store),
            "--reason",
            "hold over",
        ],
    )
    assert lifted.exit_code == 0, lifted.output
    text = lifted.output
    assert "earlier rejection" in text
    assert "brenda" in text
    assert "snooze it" in text
    assert expiry in text


def test_hold_remove_names_reject_superseded_before_extended_hold(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # REJ -> KA -> KA2 (extended hold) -> lift: the reject was disposed
    # by the first hold, so the lift still names it.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATAPRUNE_ACTOR", "brenda")
    store = tmp_path / "rec.db"
    _scan(tmp_path, _write_manifest(tmp_path), store)
    assert (
        _invoke(
            [
                "reject",
                "--table",
                UID,
                "--column",
                "amount",
                "--reason",
                "snooze it",
                "--expires-at",
                _future_expiry(),
                "--store",
                str(store),
            ],
        ).exit_code
        == 0
    )
    with SqliteStore(store) as db:
        db.decide("dbt", UID, "amount", actor="u", action="keep_alive", reason="hold")
        db.decide(
            "dbt",
            UID,
            "amount",
            actor="u",
            action="keep_alive",
            reason="hold extended",
            expires_at=_future_expiry(days=30),
        )
    lifted = _invoke(
        [
            "hold",
            "remove",
            "--table",
            UID,
            "--column",
            "amount",
            "--store",
            str(store),
            "--reason",
            "hold over",
        ],
    )
    assert lifted.exit_code == 0, lifted.output
    assert "earlier rejection" in lifted.output
    assert "brenda" in lifted.output


def test_hold_remove_superseded_note_escapes_hostile_fields(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # The note prints after the LIFT commits: unescaped, it would crash.
    monkeypatch.chdir(tmp_path)
    store = tmp_path / "rec.db"
    _scan(tmp_path, _write_manifest(tmp_path), store)
    monkeypatch.setenv("DATAPRUNE_ACTOR", "b[/x]")
    assert (
        _invoke(
            [
                "reject",
                "--table",
                UID,
                "--column",
                "amount",
                "--reason",
                "sno[/x]oze",
                "--expires-at",
                _future_expiry(),
                "--store",
                str(store),
            ],
        ).exit_code
        == 0
    )
    with SqliteStore(store) as db:
        db.decide("dbt", UID, "amount", actor="u", action="keep_alive", reason="hold")
    lifted = _invoke(
        [
            "hold",
            "remove",
            "--table",
            UID,
            "--column",
            "amount",
            "--store",
            str(store),
            "--reason",
            "hold over",
        ],
    )
    assert lifted.exit_code == 0, lifted.output
    assert "b[/x]'s earlier rejection" in lifted.output
    assert "sno[/x]oze" in lifted.output


def test_hold_remove_silent_on_superseded_expired_reject(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # An already-expired reject was never superseded while live: no note.
    monkeypatch.chdir(tmp_path)
    store = tmp_path / "rec.db"
    _scan(tmp_path, _write_manifest(tmp_path), store)
    with SqliteStore(store) as db:
        insert_lapsed_rejection(
            db, "dbt", UID, "amount", _past_expiry(), actor="u", reason="snooze"
        )
    with SqliteStore(store) as db:
        db.decide("dbt", UID, "amount", actor="u", action="keep_alive", reason="hold")
    lifted = _invoke(
        [
            "hold",
            "remove",
            "--table",
            UID,
            "--column",
            "amount",
            "--store",
            str(store),
            "--reason",
            "hold over",
        ],
    )
    assert lifted.exit_code == 0, lifted.output
    # The announce line prints the store path (which contains the tmpdir
    # name), so pin the absence of the superseded-reject note itself.
    assert "was superseded by this hold" not in lifted.output


def test_hold_remove_prints_no_warning_without_forced_approval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # Negative: a plain lift over a prune verdict warns about nothing.
    monkeypatch.chdir(tmp_path)
    store = tmp_path / "rec.db"
    _scan(tmp_path, _write_manifest(tmp_path), store)
    with SqliteStore(store) as db:
        db.decide("dbt", UID, "amount", actor="u", action="keep_alive", reason="hold")
    lifted = _invoke(
        [
            "hold",
            "remove",
            "--table",
            UID,
            "--column",
            "amount",
            "--store",
            str(store),
            "--reason",
            "hold over",
        ],
    )
    assert lifted.exit_code == 0, lifted.output
    assert "will be emitted" not in lifted.output
    assert "rescan to refresh" not in lifted.output


def test_hold_remove_names_hostile_owner_and_skips_lifter_note(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATAPRUNE_ACTOR", "u[x]\x1b")
    store = tmp_path / "rec.db"
    _scan(tmp_path, _write_manifest(tmp_path), store)
    with SqliteStore(store) as db:
        db.decide("dbt", UID, "amount", actor="u[x]\x1b", action="keep_alive", reason="hold")
    lifted = _invoke(
        [
            "hold",
            "remove",
            "--table",
            UID,
            "--column",
            "amount",
            "--store",
            str(store),
            "--reason",
            "hold over",
        ],
    )
    assert lifted.exit_code == 0, lifted.output
    assert "Lifted hold by u[x]\\u001b" in lifted.output
    assert "are lifting a hold placed by" not in lifted.output
    assert "\x1b" not in lifted.output


def test_hold_remove_names_hostile_lifter(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATAPRUNE_ACTOR", "v[x]\x1b")
    store = tmp_path / "rec.db"
    _scan(tmp_path, _write_manifest(tmp_path), store)
    with SqliteStore(store) as db:
        db.decide("dbt", UID, "amount", actor="u", action="keep_alive", reason="hold")
    lifted = _invoke(
        [
            "hold",
            "remove",
            "--table",
            UID,
            "--column",
            "amount",
            "--store",
            str(store),
            "--reason",
            "hold over",
        ],
    )
    assert lifted.exit_code == 0, lifted.output
    assert "you (v[x]\\u001b) are lifting a hold placed by u" in lifted.output
    assert "\x1b" not in lifted.output


def test_hold_remove_names_carried_owner_not_system(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.chdir(tmp_path)
    store = tmp_path / "rec.db"
    with SqliteStore(store) as db:
        db.record_observation(
            "dbt", UID, {"amount": "INT"}, schema_fingerprint="fp1", run_id="run1"
        )
        db.decide("dbt", UID, "amount", actor="orig", action="keep_alive", reason="hold")
        db.record_observation(
            "dbt", UID, {"amount": "INT"}, schema_fingerprint="fp2", run_id="run2"
        )
    lifted = _invoke(
        [
            "hold",
            "remove",
            "--table",
            UID,
            "--column",
            "amount",
            "--store",
            str(store),
            "--reason",
            "hold over",
        ],
    )
    assert lifted.exit_code == 0, lifted.output
    assert "Lifted hold by orig" in lifted.output


@pytest.mark.parametrize("actor", ["tags[a]\x1b", "a[/x]\x1b", "[bold]x[/bold]\x1b"])
def test_reopen_lifted_hold_reports_hostile_owner_literally(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, actor: str
):
    # No holds file: reopen ends the decision hold and names its owner.
    monkeypatch.chdir(tmp_path)
    store = tmp_path / "rec.db"
    _scan(tmp_path, _write_manifest(tmp_path), store)
    with SqliteStore(store) as db:
        db.decide("dbt", UID, "amount", actor=actor, action="keep_alive", reason="hold")
    reopened = _invoke(
        [
            "reopen",
            "--table",
            UID,
            "--column",
            "amount",
            "--reason",
            "undo",
            "--store",
            str(store),
        ],
    )
    assert reopened.exit_code == 0, reopened.output
    shown = actor.replace("\x1b", "\\u001b")
    assert f"Reopen lifted hold by {shown}." in reopened.output
    assert "\x1b" not in reopened.output


def test_hold_remove_over_expired_reject_returns_to_review(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.chdir(tmp_path)
    store = tmp_path / "rec.db"
    _scan(tmp_path, _write_manifest(tmp_path), store)
    with SqliteStore(store) as db:
        db.decide("dbt", UID, "amount", actor="u", action="keep_alive", reason="hold")
    with SqliteStore(store) as db:
        insert_lapsed_rejection(
            db, "dbt", UID, "amount", _past_expiry(), actor="u", reason="snooze"
        )
    _lift_hold(store)
    with SqliteStore(store) as db:
        rec = db.get("dbt", UID, "amount")
        assert rec is not None and rec.state == RecommendationState.PROPOSED


def test_reject_then_keepalive_then_lift_returns_to_review(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # A keep-alive supersedes an older reject (operative_reject), so the
    # lift leaves nothing behind: explicit ordering, kept PROPOSED.
    monkeypatch.chdir(tmp_path)
    store = tmp_path / "rec.db"
    _scan(tmp_path, _write_manifest(tmp_path), store)
    assert (
        _invoke(
            [
                "reject",
                "--table",
                UID,
                "--column",
                "amount",
                "--reason",
                "snooze",
                "--expires-at",
                _future_expiry(),
                "--store",
                str(store),
            ],
        ).exit_code
        == 0
    )
    with SqliteStore(store) as db:
        db.decide("dbt", UID, "amount", actor="u", action="keep_alive", reason="hold")
    _lift_hold(store)
    with SqliteStore(store) as db:
        rec = db.get("dbt", UID, "amount")
        assert rec is not None and rec.state == RecommendationState.PROPOSED


def test_hold_remove_keepalive_lift_after_reject_returns_to_review(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # KA -> REJ -> lift keeps the reject, but a second keep-alive
    # supersedes it, so the second lift returns to review.
    monkeypatch.chdir(tmp_path)
    store = tmp_path / "rec.db"
    _scan(tmp_path, _write_manifest(tmp_path), store)
    with SqliteStore(store) as db:
        db.decide("dbt", UID, "amount", actor="u", action="keep_alive", reason="hold")
    assert (
        _invoke(
            [
                "reject",
                "--table",
                UID,
                "--column",
                "amount",
                "--reason",
                "snooze",
                "--expires-at",
                _future_expiry(),
                "--store",
                str(store),
            ],
        ).exit_code
        == 0
    )
    _lift_hold(store)
    with SqliteStore(store) as db:
        db.decide("dbt", UID, "amount", actor="u", action="keep_alive", reason="hold again")
        rec = db.get("dbt", UID, "amount")
        assert rec is not None and rec.state == RecommendationState.REJECTED
    _lift_hold(store)
    with SqliteStore(store) as db:
        rec = db.get("dbt", UID, "amount")
        assert rec is not None and rec.state == RecommendationState.PROPOSED


def test_reject_expiry_fires_after_lift(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(tmp_path)
    store = tmp_path / "rec.db"
    _scan(tmp_path, _write_manifest(tmp_path), store)
    with SqliteStore(store) as db:
        db.decide("dbt", UID, "amount", actor="u", action="keep_alive", reason="hold")
    assert (
        _invoke(
            [
                "reject",
                "--table",
                UID,
                "--column",
                "amount",
                "--reason",
                "snooze",
                "--expires-at",
                _future_expiry(),
                "--store",
                str(store),
            ],
        ).exit_code
        == 0
    )
    _lift_hold(store)
    with SqliteStore(store) as db:
        rec = db.get("dbt", UID, "amount")
        assert rec is not None and rec.state == RecommendationState.REJECTED
    # Time passes: age the reject past expiry, then rescan.
    conn = sqlite3.connect(store)
    try:
        conn.execute(
            "UPDATE decision_events SET expires_at = ? WHERE action = 'reject'",
            (_past_expiry(),),
        )
        conn.commit()
    finally:
        conn.close()
    out = _scan(tmp_path, _write_manifest(tmp_path), store)
    assert "back to review" in out.output
    with SqliteStore(store) as db:
        rec = db.get("dbt", UID, "amount")
        assert rec is not None and rec.state == RecommendationState.PROPOSED


# --- scan revocations are visible ---


def test_scan_revoking_approval_prints_and_reports_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.chdir(tmp_path)
    store = tmp_path / "rec.db"
    report = tmp_path / "report.md"
    _scan(tmp_path, _write_manifest(tmp_path), store, report=report)

    # A store hold makes the next scan record a keep verdict, revoking the approval.
    with SqliteStore(store) as db:
        db.decide("dbt", UID, "amount", actor="u", action="keep_alive", reason="hold")
    assert (
        _invoke(
            [
                "approve",
                "--table",
                UID,
                "--column",
                "amount",
                "--reason",
                "ok",
                "--store",
                str(store),
                "--force",
            ],
        ).exit_code
        == 0
    )
    rescanned = _scan(tmp_path, _write_manifest(tmp_path), store, report=report)
    assert "Approval revoked for amount:" in rescanned.output
    assert "verdict changed review -> keep" in rescanned.output
    assert "Approval revoked for amount:" in report.read_text()
    with SqliteStore(store) as db:
        rec = db.get("dbt", UID, "amount")
        assert rec is not None and rec.state == RecommendationState.PROPOSED
        assert rec.events[-1].action == DecisionAction.PROPOSE


def test_rescan_keeps_column_on_decision_hold(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # Only the canonical decision can keep the column after a forced approve.
    monkeypatch.chdir(tmp_path)
    store = tmp_path / "rec.db"
    manifest = _write_manifest(tmp_path)
    _scan(tmp_path, manifest, store)
    assert (
        _invoke(
            [
                "hold",
                "add",
                "--table",
                UID,
                "--column",
                "amount",
                "--reason",
                "hold",
                "--store",
                str(store),
            ],
        ).exit_code
        == 0
    )
    assert not (tmp_path / "holds.json").exists()
    assert (
        _invoke(
            [
                "approve",
                "--table",
                UID,
                "--column",
                "amount",
                "--reason",
                "x",
                "--store",
                str(store),
                "--force",
            ],
        ).exit_code
        == 0
    )
    rescanned = _scan(tmp_path, manifest, store)
    assert "Approval revoked for amount:" in rescanned.output
    with SqliteStore(store) as db:
        rec = db.get("dbt", UID, "amount")
        assert rec is not None and rec.scan_verdict == "keep"


def test_schema_change_resetting_approval_prints_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.chdir(tmp_path)
    store = tmp_path / "rec.db"
    report = tmp_path / "report.md"
    manifest = _write_manifest(tmp_path)
    _scan(tmp_path, manifest, store, report=report)
    assert (
        _invoke(
            [
                "approve",
                "--table",
                UID,
                "--column",
                "amount",
                "--reason",
                "ok",
                "--store",
                str(store),
            ],
        ).exit_code
        == 0
    )

    _write_manifest(
        tmp_path,
        {"amount": "DECIMAL", "status": "VARCHAR", "customer_id": "BIGINT", "extra": "VARCHAR"},
    )
    rescanned = _scan(tmp_path, manifest, store, report=report)
    assert "Approval reset for amount:" in rescanned.output
    assert "generation 0 -> 1" in rescanned.output
    assert "Approval reset for amount:" in report.read_text()
    with SqliteStore(store) as db:
        rec = db.get("dbt", UID, "amount")
        assert rec is not None and rec.state == RecommendationState.PROPOSED


# --- absent columns are flagged and blocked ---


def test_absent_column_flagged_blocked_and_reappears(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.chdir(tmp_path)
    store = tmp_path / "rec.db"
    report = tmp_path / "report.md"
    _scan(tmp_path, _write_manifest(tmp_path), store, report=report)
    assert (
        _invoke(
            [
                "approve",
                "--table",
                UID,
                "--column",
                "amount",
                "--reason",
                "ok",
                "--store",
                str(store),
            ],
        ).exit_code
        == 0
    )

    # Rename the column away: rescan the same store without it.
    rescanned = _scan(
        tmp_path,
        _write_manifest(tmp_path, {"renamed_amount": "DECIMAL", "status": "VARCHAR"}),
        store,
        report=report,
    )
    assert "not in latest scan" in rescanned.output
    assert "amount" in rescanned.output
    assert "not in latest scan" in report.read_text()

    shown = _invoke(["history", "--table", UID, "--column", "amount", "--store", str(store)])
    assert shown.exit_code == 0, shown.output
    assert "not in latest scan" in shown.output

    refused = _invoke(
        ["approve", "--table", UID, "--column", "amount", "--reason", "x", "--store", str(store)],
    )
    assert refused.exit_code != 0
    assert "not in latest scan" in refused.output

    emitted = _invoke(
        [
            "emit",
            "--format",
            "ddl",
            "--store",
            str(store),
        ],
    )
    assert 'DROP COLUMN "amount"' not in emitted.output
    with SqliteStore(store) as db:
        rec = db.get("dbt", UID, "amount")
        assert rec is not None and rec.state == RecommendationState.APPROVED

    # Reappearance clears the flag: the column starts a new generation
    # and is approvable again.
    _scan(tmp_path, _write_manifest(tmp_path), store)
    approved = _invoke(
        [
            "approve",
            "--table",
            UID,
            "--column",
            "amount",
            "--reason",
            "ok",
            "--store",
            str(store),
        ],
    )
    assert approved.exit_code == 0, approved.output


def test_absent_column_cannot_be_approved_at_store_level(tmp_path: Path):
    store = SqliteStore(tmp_path / "rec.db")
    try:
        store.record_observation(
            "duckdb",
            "t",
            {"a": "INT", "b": "INT"},
            schema_fingerprint="fp1",
            run_id="run1",
        )
        store.record_observation(
            "duckdb",
            "t",
            {"b": "INT"},
            schema_fingerprint="fp2",
            run_id="run2",
        )
        rec = store.get("duckdb", "t", "a")
        assert rec is not None and rec.absent_since_run_id == "run2"
        with pytest.raises(IllegalTransitionError, match="not in latest scan"):
            store.decide("duckdb", "t", "a", actor="u", action="approve", reason="x")
    finally:
        store.close()


def test_empty_run_id_absence_clears_on_reappearance(tmp_path: Path):
    store = SqliteStore(tmp_path / "rec.db")
    try:
        store.record_observation(
            "duckdb",
            "t",
            {"a": "INT", "b": "INT"},
            schema_fingerprint="fp1",
            run_id="r1",
        )
        with pytest.raises(ValueError, match="non-blank"):
            store.record_observation(
                "duckdb", "t", {"a": "INT"}, schema_fingerprint="fp1", run_id=""
            )
        assert store.get("duckdb", "t", "b").absent_since_run_id is None
        store.record_observation("duckdb", "t", {"a": "INT"}, schema_fingerprint="fp1", run_id="r2")
        # Reappearance under r3: a new generation, marker cleared.
        store.record_observation(
            "duckdb",
            "t",
            {"a": "INT", "b": "INT"},
            schema_fingerprint="fp1",
            run_id="r3",
        )
        rec = store.get("duckdb", "t", "b")
        assert rec is not None
        assert rec.generation == 1
        assert rec.absent_since_run_id is None
        # Absence under r4 is recorded again: the empty marker is gone.
        store.record_observation("duckdb", "t", {"a": "INT"}, schema_fingerprint="fp1", run_id="r4")
        rec = store.get("duckdb", "t", "b")
        assert rec is not None and rec.absent_since_run_id == "r4"
        with pytest.raises(IllegalTransitionError, match="not in latest scan"):
            store.decide("duckdb", "t", "b", actor="u", action="approve", reason="x")
    finally:
        store.close()


def test_failed_reappearance_propose_keeps_absence_marker(tmp_path: Path):
    import dataprune.services.recommendation_proposals as proposals_mod

    store = SqliteStore(tmp_path / "rec.db")
    try:
        store.record_observation(
            "duckdb", "t", {"a": "INT"}, schema_fingerprint="fp1", run_id="run1"
        )
        store.decide("duckdb", "t", "a", actor="u", action="approve", reason="ok")
        store.record_observation("duckdb", "t", {}, schema_fingerprint="fp1", run_id="run2")
        assert store.get("duckdb", "t", "a").absent_since_run_id == "run2"

        orig_hold = proposals_mod.live_keep_alive_hold

        def _failing_hold(rec, **kwargs):
            raise sqlite3.OperationalError("simulated read failure")

        proposals_mod.live_keep_alive_hold = _failing_hold
        try:
            with pytest.raises(sqlite3.OperationalError, match="simulated read failure"):
                store.record_observation(
                    "duckdb", "t", {"a": "INT"}, schema_fingerprint="fp1", run_id="run3"
                )
        finally:
            proposals_mod.live_keep_alive_hold = orig_hold

        # A later table's commit must not save the rolled-back DELETE.
        store.record_observation(
            "duckdb", "other", {"b": "INT"}, schema_fingerprint="fp1", run_id="run4"
        )
        rec = store.get("duckdb", "t", "a")
        assert rec is not None and rec.absent_since_run_id == "run2"
        assert "a" not in store.approved_columns("duckdb", "t")
    finally:
        store.close()


def test_emitted_absent_column_described_as_removed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.chdir(tmp_path)
    store = tmp_path / "rec.db"
    _scan(tmp_path, _write_manifest(tmp_path), store)
    assert (
        _invoke(
            [
                "approve",
                "--table",
                UID,
                "--column",
                "amount",
                "--reason",
                "ok",
                "--store",
                str(store),
            ],
        ).exit_code
        == 0
    )
    first = _invoke(
        ["emit", "--format", "ddl", "--store", str(store)],
    )
    assert first.exit_code == 0, first.output
    assert 'DROP COLUMN "amount"' in first.output

    rescanned = _scan(
        tmp_path,
        _write_manifest(tmp_path, {"renamed_amount": "DECIMAL", "status": "VARCHAR"}),
        store,
    )
    assert "treated as removed" in rescanned.output
    # Emit only emits the latest run, so the older run's "treated as
    # removed" phrasing is pinned by the rescan output above, not by
    # a second emit.


# --- rescans report new versus unchanged counts ---


def test_rescan_prints_new_vs_unchanged_counts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(tmp_path)
    store = tmp_path / "rec.db"
    manifest = _write_manifest(tmp_path)
    first = _scan(tmp_path, manifest, store)
    assert "3 new, 0 unchanged" in first.output
    second = _scan(tmp_path, manifest, store)
    assert "0 new, 3 unchanged" in second.output
    _write_manifest(
        tmp_path,
        {"amount": "DECIMAL", "status": "VARCHAR", "customer_id": "BIGINT", "extra": "VARCHAR"},
    )
    # Adding a column changes the whole-table fingerprint, so every
    # column starts a new generation.
    third = _scan(tmp_path, manifest, store)
    assert "4 new, 0 unchanged" in third.output
    fourth = _scan(tmp_path, manifest, store)
    assert "0 new, 4 unchanged" in fourth.output


# --- hold scope and expiry ---


def test_expired_hold_allows_approve_and_emit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(tmp_path)
    store = tmp_path / "rec.db"
    _scan(tmp_path, _write_manifest(tmp_path), store)
    # A hold recorded live that has since lapsed: the CLI refuses an
    # already-past expiry, so the lapsed hold is inserted the way it
    # would have looked after lapsing.
    from helpers import insert_lapsed_keep_alive_hold

    with SqliteStore(store) as db:
        insert_lapsed_keep_alive_hold(db, "dbt", UID, "amount", reason="hold")
    approved = _invoke(
        [
            "approve",
            "--table",
            UID,
            "--column",
            "amount",
            "--reason",
            "ok",
            "--store",
            str(store),
        ],
    )
    assert approved.exit_code == 0, approved.output
    emitted = _invoke(
        ["emit", "--format", "ddl", "--store", str(store)],
    )
    assert emitted.exit_code == 0, emitted.output
    assert 'DROP COLUMN "amount"' in emitted.output
    with SqliteStore(store) as db:
        rec = db.get("dbt", UID, "amount")
        assert rec is not None and rec.state == RecommendationState.EMITTED


def test_other_table_hold_does_not_block(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(tmp_path)
    store = tmp_path / "rec.db"
    manifest = _write_manifest(tmp_path)
    _scan(tmp_path, manifest, store)
    # A hold on another table never blocks this table's approval or emit.
    cfg = tmp_path / "cfg.yml"
    cfg.write_text(f"adapter:\n  type: dbt\n  manifest: {manifest}\n")
    with SqliteStore(store) as db:
        db.propose("dbt", "other_table", "amount", schema_fingerprint="fp", run_id="run1")
        db.decide("dbt", "other_table", "amount", actor="u", action="keep_alive", reason="hold")
    approved = _invoke(
        [
            "approve",
            "--table",
            UID,
            "--column",
            "amount",
            "--reason",
            "ok",
            "--store",
            str(store),
            "--config",
            str(cfg),
        ],
    )
    assert approved.exit_code == 0, approved.output
    emitted = _invoke(
        ["emit", "--format", "ddl", "--store", str(store), "--config", str(cfg)],
    )
    assert emitted.exit_code == 0, emitted.output
    assert 'DROP COLUMN "amount"' in emitted.output


def test_recorded_line_escapes_actor_control_characters(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATAPRUNE_ACTOR", "u\nv\x1b")
    store = tmp_path / "rec.db"
    _scan(tmp_path, _write_manifest(tmp_path), store)
    result = _invoke(
        ["approve", "--table", UID, "--column", "amount", "--reason", "x", "--store", str(store)]
    )
    assert result.exit_code == 0, result.output
    assert "approve recorded for" in result.output
    assert "actor=u\\nv\\u001b" in result.output


def test_hold_add_line_escapes_table_and_column(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(tmp_path)
    store = tmp_path / "rec.db"
    table = "or[/x]\nders"
    with SqliteStore(store) as db:
        # duckdb has no canonicalization hook, so the hostile table
        # flows through exactly as typed, exercising the escaping.
        db.propose("duckdb", table, "amo\n[/x]unt", schema_fingerprint="fp", run_id="run1")
    result = _invoke(
        [
            "hold",
            "add",
            "--table",
            table,
            "--column",
            "amo\n[/x]unt",
            "--reason",
            "hold",
            "--store",
            str(store),
        ]
    )
    assert result.exit_code == 0, result.output
    text = result.output
    assert "or[/x]\\nders.amo\\n[/x]unt" in text


def test_hold_remove_hint_shell_quotes_store_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(tmp_path)
    store = tmp_path / "my store.db"
    with SqliteStore(store) as db:
        db.propose("dbt", UID, "amount", schema_fingerprint="fp", run_id="run1")
        db.decide("dbt", UID, "amount", actor="u", action="keep_alive", reason="hold")
        db.decide("dbt", UID, "amount", actor="u", action="approve", reason="x", force=True)
    reopened = _invoke(
        [
            "reopen",
            "--table",
            UID,
            "--column",
            "amount",
            "--reason",
            "undo",
            "--store",
            str(store),
        ],
    )
    assert reopened.exit_code == 0, reopened.output
    assert f"--store '{store}'" in reopened.output


def test_unusable_store_escapes_hostile_name(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(tmp_path)
    bad = tmp_path / "ju\nnk.db"
    bad.write_text("not a database")
    result = _invoke(
        ["approve", "--table", UID, "--column", "amount", "--reason", "x", "--store", str(bad)]
    )
    assert result.exit_code == 1
    assert "could not be opened" in result.output
    assert "ju\\nnk.db" in result.output
    assert isinstance(result.exception, SystemExit)


@pytest.mark.requires_nonroot
def test_uncheckable_store_escapes_hostile_name(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # A store under an unsearchable dir reaches the probe-path error
    # branch (not the open): the hostile name must still be escaped.
    # Anchored to the path slot: the OSError text reprs its own copy.
    monkeypatch.chdir(tmp_path)
    locked = tmp_path / "locked"
    locked.mkdir()
    locked.chmod(0o000)
    try:
        bad = locked / "ju[/x]\nnk.db"
        result = _invoke(
            [
                "approve",
                "--table",
                UID,
                "--column",
                "amount",
                "--reason",
                "x",
                "--store",
                str(bad),
            ]
        )
    finally:
        locked.chmod(0o700)
    assert result.exit_code == 1
    expected = str(bad).replace("\n", "\\n")
    assert f"Store at {expected} could not be opened:" in result.output
    assert isinstance(result.exception, SystemExit)
