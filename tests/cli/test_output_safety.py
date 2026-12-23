# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""End-to-end output safety: hostile names never reach a terminal raw.

Hostile cases are strict-xfail until the commit that covers their
surface; the healthy corpus pins byte-identical output for names
that must stay unchanged.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from hostile_scan_adapter import HostileAdapter
from output_safety_harness import (
    assert_no_markup_sequences,
    assert_no_raw_dangerous,
    assert_no_refuse_chars,
    cli_captured,
    hostile_env,
    run_subprocess,
    run_subprocess_pty,
    seed_approved_store,
    subprocess_env,
    write_import_plugin_dist_info,
    write_plugin_dist_info,
    write_scan_config,
)

from dataprune.adapters import ADAPTER_REGISTRY
from dataprune.cli.app import cli

HOSTILE = {
    "esc-csi": "x\x1b[2K\x1b[1Ay",
    "osc52": "c\x1b]52;c;cm0gLXJmIH4=\x07ol",
    "osc8": "x\x1b]8;;http://example.invalid\x07y",
    "c1": "x\x9by",
    "cr": "x\rDROP TABLE prod",
    "lf": "x\nDROP TABLE prod",
    "rlo": "evil\u202ecol",
    "lri": "x\u2066y",
    "zwsp": "x\u200by",
    "bom": "x\ufeffy",
    "soft-hyphen": "x\u00ady",
    "hangul-filler": "x\u115fy",
    "interlinear": "x\ufff9y",
    "tag-char": "x\U000e0067y",
    "isolate": "x\u206ay",
    "alm": "evil\u061ccol",
}

BIDI_HIDDEN = ["rlo", "lri", "zwsp", "bom", "soft-hyphen", "hangul-filler", "interlinear"]


REFUSE_KINDS = ["esc-csi", "osc52", "osc8", "c1", "cr", "lf", "rlo", "lri", "isolate"]
REVEAL_KINDS = ["zwsp", "bom", "soft-hyphen", "hangul-filler", "interlinear", "alm"]


def _state_of(store: Path, column: str, table: str = "t"):
    from store_harness import SqliteStore

    db = SqliteStore(store)
    try:
        rec = db.get("duckdb", table, column)
        return rec.state if rec is not None else None
    finally:
        db.close()


@pytest.mark.parametrize("kind", REFUSE_KINDS)
def test_emit_ddl_refuses_terminal_active_names_cli(tmp_path: Path, cli_runner, kind: str):
    from dataprune.core.recommendations import RecommendationState

    name = HOSTILE[kind]
    store = seed_approved_store(tmp_path, [name])
    result = cli_runner.invoke(cli, ["emit", "--format", "ddl", "--store", str(store)])
    out, err = cli_captured(result)
    assert result.exit_code == 1, out + err
    assert out == ""
    assert_no_raw_dangerous(out)
    assert_no_raw_dangerous(err)
    assert name not in out
    assert name not in err
    assert "Refusing to emit a DROP" in err
    assert _state_of(store, name) == RecommendationState.APPROVED


@pytest.mark.parametrize("kind", REFUSE_KINDS)
def test_emit_ddl_refuses_terminal_active_names_subprocess(tmp_path: Path, kind: str):
    name = HOSTILE[kind]
    store = seed_approved_store(tmp_path, [name])
    code, out, err = run_subprocess(["emit", "--format", "ddl", "--store", str(store)], tmp_path)
    assert code == 1, out + err
    assert out == ""
    assert_no_raw_dangerous(out)
    assert_no_raw_dangerous(err)
    assert name not in out
    assert name not in err
    assert "Refusing to emit a DROP" in err


@pytest.mark.parametrize("kind", REVEAL_KINDS)
def test_emit_ddl_reveals_hidden_names_cli(tmp_path: Path, cli_runner, kind: str):
    from dataprune.core.text import reveal_text

    name = HOSTILE[kind]
    store = seed_approved_store(tmp_path, [name])
    result = cli_runner.invoke(cli, ["emit", "--format", "ddl", "--store", str(store)])
    out, err = cli_captured(result)
    assert result.exit_code == 0, out + err
    assert_no_refuse_chars(out)
    assert_no_refuse_chars(err)
    assert f'DROP COLUMN "{name}"' in out
    assert reveal_text(name) in out
    assert f"Column: {reveal_text(name)}" in out


@pytest.mark.parametrize("kind", ["rlo", "osc52"])
def test_emit_ddl_refused_table_records_nothing_cli(tmp_path: Path, cli_runner, kind: str):
    store = seed_approved_store(tmp_path, ["ok_col"], table=HOSTILE[kind])
    result = cli_runner.invoke(cli, ["emit", "--format", "ddl", "--store", str(store)])
    out, err = cli_captured(result)
    assert result.exit_code == 1, out + err
    assert "DROP COLUMN" not in out
    assert_no_raw_dangerous(out)
    assert_no_raw_dangerous(err)


def test_emit_ddl_refused_rerun_is_idempotent(tmp_path: Path, cli_runner):
    from dataprune.core.recommendations import RecommendationState

    refused = HOSTILE["rlo"]
    store = seed_approved_store(tmp_path, ["ok_col", refused])
    args = ["emit", "--format", "ddl", "--store", str(store)]
    first = cli_runner.invoke(cli, args)
    out, err = cli_captured(first)
    assert first.exit_code == 1, out + err
    assert 'DROP COLUMN "ok_col"' in out
    assert _state_of(store, "ok_col") == RecommendationState.EMITTED
    assert _state_of(store, refused) == RecommendationState.APPROVED
    second = cli_runner.invoke(cli, args)
    out2, err2 = cli_captured(second)
    assert second.exit_code == 1, out2 + err2
    assert 'DROP COLUMN "ok_col"' not in out2
    assert _state_of(store, "ok_col") == RecommendationState.EMITTED
    assert _state_of(store, refused) == RecommendationState.APPROVED


@pytest.mark.parametrize("kind", BIDI_HIDDEN)
def test_checklist_no_raw_dangerous(tmp_path: Path, cli_runner, kind: str):
    store = seed_approved_store(tmp_path, [HOSTILE[kind]])
    result = cli_runner.invoke(cli, ["checklist", "--store", str(store)])
    out, err = cli_captured(result)
    assert_no_raw_dangerous(out)
    assert_no_raw_dangerous(err)


@pytest.mark.parametrize("kind", BIDI_HIDDEN)
def test_cleanup_list_no_raw_dangerous(tmp_path: Path, cli_runner, kind: str):
    """Cleanup-list JSON is ASCII-escaped and comments escape controls: already safe."""

    store = seed_approved_store(tmp_path, [HOSTILE[kind]])
    result = cli_runner.invoke(cli, ["emit", "--format", "cleanup-list", "--store", str(store)])
    out, err = cli_captured(result)
    assert_no_raw_dangerous(out)
    assert_no_raw_dangerous(err)
    payload = json.loads(out[out.find("{") :])
    assert HOSTILE[kind] in payload["index"]


@pytest.mark.parametrize("kind", BIDI_HIDDEN)
def test_hold_list_no_raw_dangerous(tmp_path: Path, cli_runner, kind: str):
    from store_harness import SqliteStore

    store = tmp_path / "rec.db"
    with SqliteStore(store) as db:
        db.propose("duckdb", "t", HOSTILE[kind], schema_fingerprint="fp", run_id="r1")
        db.decide("duckdb", "t", HOSTILE[kind], actor="u", action="keep_alive", reason="x")
    result = cli_runner.invoke(cli, ["hold", "list", "--store", str(store)])
    assert result.exit_code == 0, result.stdout + result.stderr
    out, err = cli_captured(result)
    assert_no_raw_dangerous(out)
    assert_no_raw_dangerous(err)


@pytest.mark.parametrize("kind", BIDI_HIDDEN)
def test_runs_list_no_raw_dangerous(tmp_path: Path, cli_runner, kind: str):
    store = seed_approved_store(tmp_path, ["ok_col"], table=HOSTILE[kind])
    result = cli_runner.invoke(cli, ["runs", "list", "--store", str(store)])
    out, err = cli_captured(result)
    assert_no_raw_dangerous(out)
    assert_no_raw_dangerous(err)


def test_approve_no_raw_dangerous(tmp_path: Path, cli_runner):
    from helpers import make_run_record, seed_run
    from store_harness import SqliteStore

    name = HOSTILE["rlo"]
    record = make_run_record(
        prunable=[name],
        table="t",
        run_id="r1",
        funnel={"discovered": 1, "final_prunable": 1},
    )
    store_path = tmp_path / "rec.db"
    seed_run(store_path, record)
    store = SqliteStore(store_path)
    try:
        store.propose("duckdb", "t", name, schema_fingerprint="fp", run_id="r1")
    finally:
        store.close()
    result = cli_runner.invoke(
        cli,
        ["approve", "--table", "t", "--column", name, "--reason", "ok", "--store", str(store_path)],
    )
    out, err = cli_captured(result)
    assert_no_raw_dangerous(out)
    assert_no_raw_dangerous(err)


def test_healthy_emit_ddl_prints_names_verbatim(tmp_path: Path, cli_runner):
    flag = "\U0001f3f4\U000e0067\U000e0062\U000e0065\U000e006e\U000e0067\U000e007f"
    columns = ["sales_v2", "na\u00efve_\u5217", f"flag_{flag}", "Revenue $ (USD)"]
    store = seed_approved_store(tmp_path, columns)
    result = cli_runner.invoke(cli, ["emit", "--format", "ddl", "--store", str(store)])
    assert result.exit_code == 0, result.stdout + result.stderr
    for col in columns:
        assert f'DROP COLUMN "{col}"' in result.stdout


def test_healthy_emit_ddl_subprocess_prints_names_verbatim(tmp_path: Path):
    store = seed_approved_store(tmp_path, ["sales_v2", "na\u00efve_\u5217"])
    code, out, _err = run_subprocess(["emit", "--format", "ddl", "--store", str(store)], tmp_path)
    assert code == 0, out
    assert 'DROP COLUMN "sales_v2"' in out
    assert 'DROP COLUMN "na\u00efve_\u5217"' in out


# --- Scan through the fixture plugin adapter -------------------------------

MARKUP = {
    "link": "x[link=https://example.invalid]click[/link]y",
    "conceal": "x[conceal]hid[/conceal]y",
    "bold-red": "x[bold red]y",
}


def _register_hostile(monkeypatch) -> None:
    monkeypatch.setitem(ADAPTER_REGISTRY, "hostile", HostileAdapter)


def _run_scan_cli(cli_runner, cfg: Path, store: Path, table: str):
    return cli_runner.invoke(
        cli,
        ["scan", "--table", table, "--config", str(cfg), "--store", str(store)],
    )


@pytest.mark.parametrize("kind", BIDI_HIDDEN)
def test_scan_funnel_no_raw_dangerous_cli(tmp_path: Path, cli_runner, monkeypatch, kind: str):
    _register_hostile(monkeypatch)
    monkeypatch.setenv("HOSTILE_COLUMN", HOSTILE[kind])
    cfg = write_scan_config(tmp_path)
    result = _run_scan_cli(cli_runner, cfg, tmp_path / "s.db", "t")
    out, err = cli_captured(result)
    assert_no_raw_dangerous(out)
    assert_no_raw_dangerous(err)
    assert HOSTILE[kind] not in out


def test_scan_report_file_no_raw_dangerous(tmp_path: Path, cli_runner, monkeypatch):
    _register_hostile(monkeypatch)
    monkeypatch.setenv("HOSTILE_COLUMN", HOSTILE["rlo"])
    monkeypatch.setenv("HOSTILE_TABLE", HOSTILE["rlo"])
    cfg = write_scan_config(tmp_path)
    report = tmp_path / "report.md"
    result = cli_runner.invoke(
        cli,
        [
            "scan",
            "--table",
            HOSTILE["rlo"],
            "--config",
            str(cfg),
            "--store",
            str(tmp_path / "s.db"),
            "--output",
            str(report),
        ],
    )
    assert result.exit_code == 0, cli_captured(result)[0] + cli_captured(result)[1]
    assert report.exists()
    assert_no_raw_dangerous(report.read_text(encoding="utf-8"))
    assert HOSTILE["rlo"] not in report.read_text(encoding="utf-8")


@pytest.mark.parametrize("kind", BIDI_HIDDEN)
def test_scan_summary_no_raw_dangerous_cli(tmp_path: Path, cli_runner, monkeypatch, kind: str):
    _register_hostile(monkeypatch)
    monkeypatch.setenv("HOSTILE_TABLE", HOSTILE[kind])
    cfg = write_scan_config(tmp_path)
    result = _run_scan_cli(cli_runner, cfg, tmp_path / "s.db", HOSTILE[kind])
    out, err = cli_captured(result)
    assert_no_raw_dangerous(out)
    assert_no_raw_dangerous(err)
    assert HOSTILE[kind] not in out


@pytest.mark.parametrize("kind", BIDI_HIDDEN)
def test_scan_tag_warnings_no_raw_dangerous_cli(tmp_path: Path, cli_runner, monkeypatch, kind: str):
    _register_hostile(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOSTILE_COLUMN", "plaincol")
    cfg = write_scan_config(tmp_path)
    result = cli_runner.invoke(
        cli,
        [
            "scan",
            "--table",
            "t",
            "--config",
            str(cfg),
            "--store",
            str(tmp_path / "s.db"),
        ],
    )
    out, err = cli_captured(result)
    assert_no_raw_dangerous(out)
    assert_no_raw_dangerous(err)
    assert HOSTILE[kind] not in out


@pytest.mark.parametrize("kind", ["rlo", "zwsp"])
def test_scan_skipped_tables_no_raw_dangerous_cli(
    tmp_path: Path, cli_runner, monkeypatch, kind: str
):
    _register_hostile(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOSTILE_TABLE", HOSTILE[kind])
    monkeypatch.setenv("HOSTILE_COLUMN", "plaincol")
    cfg = write_scan_config(tmp_path)
    args = [
        "scan",
        "--table",
        HOSTILE[kind],
        "--config",
        str(cfg),
        "--store",
        str(tmp_path / "s.db"),
        "--run-id",
        "r1",
    ]
    assert cli_runner.invoke(cli, args).exit_code == 0
    result = cli_runner.invoke(cli, args)
    out, err = cli_captured(result)
    assert "skipped" in out.lower()
    assert_no_raw_dangerous(out)
    assert_no_raw_dangerous(err)
    assert HOSTILE[kind] not in out


@pytest.mark.parametrize("kind", ["rlo", "esc-csi"])
def test_scan_funnel_no_raw_dangerous_subprocess(tmp_path: Path, kind: str):
    """The funnel already escapes ESC; RLO stays raw until source flagging."""
    plugin_dir = write_plugin_dist_info(tmp_path / "plugin")
    cfg = write_scan_config(tmp_path)
    _, out, err = run_subprocess(
        ["scan", "--table", "t", "--config", str(cfg), "--store", str(tmp_path / "s.db")],
        tmp_path,
        extra_env=hostile_env("t", HOSTILE[kind]),
        extra_path=[plugin_dir],
    )
    assert_no_raw_dangerous(out)
    assert_no_raw_dangerous(err)
    assert HOSTILE[kind] not in out


@pytest.mark.parametrize("kind", ["rlo", "esc-csi"])
def test_scan_summary_no_raw_dangerous_subprocess(tmp_path: Path, kind: str):
    plugin_dir = write_plugin_dist_info(tmp_path / "plugin")
    cfg = write_scan_config(tmp_path)
    _, out, err = run_subprocess(
        [
            "scan",
            "--table",
            HOSTILE[kind],
            "--config",
            str(cfg),
            "--store",
            str(tmp_path / "s.db"),
        ],
        tmp_path,
        extra_env=hostile_env(HOSTILE[kind], "plaincol"),
        extra_path=[plugin_dir],
    )
    assert_no_raw_dangerous(out)
    assert_no_raw_dangerous(err)
    assert HOSTILE[kind] not in out


@pytest.mark.parametrize("mode", ["raise", "warn", "log"])
def test_scan_stderr_paths_no_raw_dangerous_subprocess(tmp_path: Path, mode: str):
    plugin_dir = write_plugin_dist_info(tmp_path / "plugin")
    cfg = write_scan_config(tmp_path)
    _, out, err = run_subprocess(
        ["scan", "--table", "t", "--config", str(cfg), "--store", str(tmp_path / "s.db")],
        tmp_path,
        extra_env=hostile_env("t", HOSTILE["rlo"], mode=mode),
        extra_path=[plugin_dir],
    )
    assert_no_raw_dangerous(out)
    assert_no_raw_dangerous(err)
    assert HOSTILE["rlo"] not in out
    assert HOSTILE["rlo"] not in err


def test_plugin_import_time_output_is_guarded_subprocess(tmp_path: Path):
    """A plugin's import-time print/warning comes out escaped in a subprocess.

    Discovery imports the plugin after the entry point installs
    the guard, before ``dataprune.cli.app`` is imported.
    """
    plugin_dir = write_import_plugin_dist_info(tmp_path / "plugin")
    code, out, err = run_subprocess(["list-adapters"], tmp_path, extra_path=[plugin_dir])
    assert code == 0, out + err
    assert_no_raw_dangerous(out)
    assert_no_raw_dangerous(err)
    assert "evil\\u202ecol" in out
    assert "\\u001b" in err


# --- Chat payloads ----------------------------------------------------------


def _chat_result(table: str, columns: list[str], halt: str | None):
    from dataprune.core.models import PipelineResult

    return PipelineResult(
        table=table,
        total_columns=len(columns),
        prunable=columns,
        kept=[],
        needs_review=columns,
        halted=halt is not None,
        halt_reason=halt,
    )


def _posted_payload(monkeypatch, notifier):
    import sys
    import types
    from unittest.mock import MagicMock

    calls: list[dict] = []

    def fake_post(url, json=None, timeout=None, **kwargs):
        calls.append(json or {})
        response = MagicMock()
        response.status_code = 200
        return response

    dummy = types.ModuleType("requests")
    dummy.post = fake_post  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "requests", dummy)
    notifier.notify(_chat_result("t", [HOSTILE["rlo"]], HOSTILE["osc52"]))
    assert calls, "notifier posted nothing"
    return calls[0]


def test_slack_payload_no_raw_dangerous(monkeypatch):
    from dataprune.notifiers.builtins import SlackNotifier

    payload = _posted_payload(monkeypatch, SlackNotifier("https://hooks.example/x"))
    assert_no_raw_dangerous(payload["text"])
    assert HOSTILE["rlo"] not in payload["text"]
    assert HOSTILE["osc52"] not in payload["text"]
    assert "evil\\u202ecol" in payload["text"]
    assert "\\u001b" in payload["text"]


def test_google_chat_payload_no_raw_dangerous(monkeypatch):
    from dataprune.notifiers.builtins import GChatNotifier

    payload = _posted_payload(monkeypatch, GChatNotifier("https://chat.example/x"))
    text = json.dumps(payload, ensure_ascii=False)
    assert_no_raw_dangerous(text)
    assert HOSTILE["rlo"] not in text
    assert HOSTILE["osc52"] not in text
    assert "evil\\u202ecol" in payload["text"]
    assert "\\u001b" in payload["text"]


# --- Hints ------------------------------------------------------------------


def test_rekey_dry_run_command_no_raw_dangerous(tmp_path: Path, cli_runner, monkeypatch):
    import json as json_mod

    monkeypatch.chdir(tmp_path)
    nodes = {
        "model.demo.customers": {
            "unique_id": "model.demo.customers",
            "name": "customers",
            "resource_type": "model",
            "package_name": "demo",
            "path": "customers.sql",
            "original_file_path": "models/customers.sql",
            "database": "db",
            "schema": "demo",
            "alias": "customers",
            "relation_name": "db.demo.customers",
            "columns": {},
        }
    }
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json_mod.dumps(
            {
                "metadata": {
                    "dbt_schema_version": "https://schemas.getdbt.com/dbt/manifest/v12.json"
                },
                "nodes": nodes,
                "child_map": {},
            }
        ),
        encoding="utf-8",
    )
    cfg = tmp_path / "cfg.yml"
    cfg.write_text(f"adapter:\n  type: dbt\n  manifest: {manifest}\n", encoding="utf-8")
    from store_harness import SqliteStore

    store = tmp_path / "rec.db"
    with SqliteStore(store) as db:
        db.propose(
            "dbt",
            f"model.demo.evil{HOSTILE['rlo']}",
            "cold",
            schema_fingerprint="fp",
            run_id="run1",
        )
        db.decide(
            "dbt",
            f"model.demo.evil{HOSTILE['rlo']}",
            "cold",
            actor="u",
            action="keep_alive",
            reason="hold",
        )
    result = cli_runner.invoke(
        cli,
        [
            "hold",
            "rekey",
            "--config",
            str(cfg),
            "--adapter",
            "dbt",
            "--store",
            str(store),
            "--dry-run",
        ],
    )
    out, err = cli_captured(result)
    assert result.exit_code == 0, out + err
    assert_no_raw_dangerous(out)
    assert_no_raw_dangerous(err)
    # A stale key no table matches prints no mapping command:
    # the exact-name note still names the table safely.
    assert "dataprune hold rekey" not in out
    assert "<canonical>" not in out
    assert "evil\\u202e" in out


# --- Rich markup --------------------------------------------------------------


@pytest.mark.parametrize("kind", list(MARKUP))
def test_scan_markup_payloads_no_sequences_pty(tmp_path: Path, kind: str):
    plugin_dir = write_plugin_dist_info(tmp_path / "plugin")
    cfg = write_scan_config(tmp_path)
    code, out = run_subprocess_pty(
        ["scan", "--table", "t", "--config", str(cfg), "--store", str(tmp_path / "s.db")],
        tmp_path,
        extra_env=hostile_env("t", MARKUP[kind]),
        extra_path=[plugin_dir],
    )
    assert code == 0, out
    # Styling must be active (a real terminal), or the no-sequence
    # assertion would pass vacuously.
    assert "\x1b[" in out, "pty output carries no styling: not a terminal"
    assert_no_markup_sequences(out)


@pytest.mark.parametrize("kind", list(MARKUP))
def test_scan_markup_table_no_sequences_pty(tmp_path: Path, kind: str):
    plugin_dir = write_plugin_dist_info(tmp_path / "plugin")
    cfg = write_scan_config(tmp_path)
    code, out = run_subprocess_pty(
        [
            "scan",
            "--table",
            MARKUP[kind],
            "--config",
            str(cfg),
            "--store",
            str(tmp_path / "s.db"),
        ],
        tmp_path,
        extra_env=hostile_env(MARKUP[kind], "plaincol"),
        extra_path=[plugin_dir],
    )
    assert code == 0, out
    assert "\x1b[" in out, "pty output carries no styling: not a terminal"
    assert_no_markup_sequences(out)


# --- Surrogates ---------------------------------------------------------------


def test_scan_table_surrogate_refused_cleanly_subprocess(tmp_path: Path):
    plugin_dir = write_plugin_dist_info(tmp_path / "plugin")
    code, out, err = run_subprocess(
        ["scan", "--table", "t\udcff", "--config", str(write_scan_config(tmp_path))],
        tmp_path,
        extra_env=hostile_env("t", "plaincol"),
        extra_path=[plugin_dir],
    )
    assert code != 0
    assert "Traceback" not in err
    assert_no_raw_dangerous(out)
    assert_no_raw_dangerous(err)


def test_approve_surrogate_actor_refused_cleanly_subprocess(tmp_path: Path):
    """A surrogate actor already fails cleanly, naming the actor: pinned."""
    from helpers import make_run_record, seed_run
    from store_harness import SqliteStore

    record = make_run_record(
        prunable=["ok_col"],
        table="t",
        run_id="r1",
        funnel={"discovered": 1, "final_prunable": 1},
    )
    store_path = tmp_path / "rec.db"
    seed_run(store_path, record)
    store = SqliteStore(store_path)
    try:
        store.propose("duckdb", "t", "ok_col", schema_fingerprint="fp", run_id="r1")
    finally:
        store.close()
    code, out, err = run_subprocess(
        [
            "approve",
            "--table",
            "t",
            "--column",
            "ok_col",
            "--reason",
            "ok",
            "--store",
            str(store_path),
        ],
        tmp_path,
        extra_env={"DATAPRUNE_ACTOR": "bob\udcff"},
    )
    assert code != 0
    assert "Traceback" not in out + err
    assert "actor" in (out + err).lower(), "refusal names the actor boundary"
    assert_no_raw_dangerous(out)
    assert_no_raw_dangerous(err)


def test_hold_import_surrogate_tag_key_refused_cleanly_subprocess(tmp_path: Path):
    import json as json_mod

    hold_file = tmp_path / "holds.json"
    hold_file.write_bytes(
        json_mod.dumps(
            {"__format__": 2, "t.bad\udcffcol": [{"tag": "keep", "reason": "hold"}]}
        ).encode("utf-8")
    )
    code, out, err = run_subprocess(
        ["hold", "import", str(hold_file)],
        tmp_path,
    )
    assert code != 0
    assert "Traceback" not in out + err
    assert_no_raw_dangerous(out)
    assert_no_raw_dangerous(err)


def test_non_utf8_store_path_still_works_subprocess(tmp_path: Path):
    import os as os_mod

    store = tmp_path / "rec\udcff.db"
    cfg = tmp_path / "duckdb.yml"
    cfg.write_text(
        "adapter: {type: duckdb}\ncircuit_breaker: {max_prune_fraction: 1.0}\n",
        encoding="utf-8",
    )
    code, out, err = run_subprocess(
        [
            "scan",
            "--table",
            "synthetic_wide_table",
            "--config",
            str(cfg),
            "--store",
            str(store),
            "--no-notify",
        ],
        tmp_path,
    )
    assert code == 0, out + err
    assert os_mod.path.exists(os_mod.fsencode(str(store)))


# --- Approve dead end ---------------------------------------------------------


def test_approve_force_on_refuse_name_is_refused(tmp_path: Path, cli_runner):
    from helpers import make_run_record, seed_run
    from store_harness import SqliteStore

    name = HOSTILE["osc52"]
    record = make_run_record(
        prunable=[name],
        table="t",
        run_id="r1",
        funnel={"discovered": 1, "final_prunable": 1},
    )
    store_path = tmp_path / "rec.db"
    seed_run(store_path, record)
    store = SqliteStore(store_path)
    try:
        store.propose("duckdb", "t", name, schema_fingerprint="fp", run_id="r1")
    finally:
        store.close()
    result = cli_runner.invoke(
        cli,
        [
            "approve",
            "--table",
            "t",
            "--column",
            name,
            "--reason",
            "ok",
            "--force",
            "--store",
            str(store_path),
        ],
    )
    out, err = cli_captured(result)
    assert result.exit_code != 0
    assert_no_raw_dangerous(out)
    assert_no_raw_dangerous(err)
    assert name not in out


# --- Other commands printing names --------------------------------------------


@pytest.mark.parametrize("kind", BIDI_HIDDEN)
def test_decide_reject_reopen_no_raw_dangerous(tmp_path: Path, cli_runner, kind: str):
    from helpers import make_run_record, seed_run
    from store_harness import SqliteStore

    name = HOSTILE[kind]
    record = make_run_record(
        prunable=[name],
        table="t",
        run_id="r1",
        funnel={"discovered": 1, "final_prunable": 1},
    )
    store_path = tmp_path / "rec.db"
    seed_run(store_path, record)
    store = SqliteStore(store_path)
    try:
        store.propose("duckdb", "t", name, schema_fingerprint="fp", run_id="r1")
    finally:
        store.close()
    for command in ("reject", "reopen"):
        result = cli_runner.invoke(
            cli,
            [
                command,
                "--table",
                "t",
                "--column",
                name,
                "--reason",
                "ok",
                "--store",
                str(store_path),
            ],
        )
        out, err = cli_captured(result)
        assert_no_raw_dangerous(out)
        assert_no_raw_dangerous(err)


@pytest.mark.parametrize("kind", BIDI_HIDDEN)
def test_history_no_raw_dangerous(tmp_path: Path, cli_runner, kind: str):
    store = seed_approved_store(tmp_path, [HOSTILE[kind]])
    result = cli_runner.invoke(
        cli, ["history", "--table", "t", "--column", HOSTILE[kind], "--store", str(store)]
    )
    out, err = cli_captured(result)
    assert_no_raw_dangerous(out)
    assert_no_raw_dangerous(err)


@pytest.mark.parametrize("kind", BIDI_HIDDEN)
def test_evidence_no_raw_dangerous(tmp_path: Path, cli_runner, monkeypatch, kind: str):
    _register_hostile(monkeypatch)
    monkeypatch.setenv("HOSTILE_COLUMN", HOSTILE[kind])
    cfg = write_scan_config(tmp_path)
    result = cli_runner.invoke(
        cli,
        [
            "evidence",
            "--table",
            "t",
            "--config",
            str(cfg),
            "--store",
            str(tmp_path / "s.db"),
        ],
    )
    out, err = cli_captured(result)
    assert_no_raw_dangerous(out)
    assert_no_raw_dangerous(err)
    assert HOSTILE[kind] not in out


def test_config_show_no_raw_dangerous(tmp_path: Path, cli_runner):
    """Config show prints values JSON-escaped: already safe, pinned."""
    import json as json_mod

    cfg = tmp_path / "cfg.yml"
    cfg.write_text(
        "adapter:\n  type: duckdb\n"
        f"critical_guard:\n  protected_columns: [{json_mod.dumps(HOSTILE['rlo'])}]\n",
        encoding="utf-8",
    )
    result = cli_runner.invoke(cli, ["config", "show", "--config", str(cfg)])
    out, err = cli_captured(result)
    assert result.exit_code == 0, out + err
    assert_no_raw_dangerous(out)
    assert_no_raw_dangerous(err)
    assert "evil\\u202ecol" in out


# --- Broader healthy corpus ---------------------------------------------------

HEALTHY_EXTRA = [
    "heart_\u2764\ufe0f",
    "warn_\u26a0\ufe0f",
    "rainbow_\U0001f3f3\ufe0f\u200d\U0001f308",
    "england_\U0001f3f4\U000e0067\U000e0062\U000e0065\U000e006e\U000e0067\U000e007f",
    "persian_\u0645\u06cc\u200c\u062e\u0648\u0627\u0647\u0645",
    "arabic_\u0627\u0644\u0633\u0644\u0627\u0645\u200e",
    "japanese_a\u3000b",
    "mongolian_a\u180eb",
    "win_C:\\Users\\data\\file.txt",
    "regex_\\d+\\.csv",
    "bracket_[x]",
    "long_" + "x" * 90,
]


@pytest.mark.parametrize("name", HEALTHY_EXTRA)
def test_healthy_names_byte_identical_cli(tmp_path: Path, cli_runner, name: str):
    # DDL prints the exact identifier, so byte identity — not the
    # display-surface no-raw check — is the assertion here: the DROP
    # line for a valid flag sequence, or a name holding the Mongolian
    # vowel separator (HIDDEN, so a revealed comment names it above
    # the DROP), stays byte-identical.
    store = seed_approved_store(tmp_path, [name])
    result = cli_runner.invoke(cli, ["emit", "--format", "ddl", "--store", str(store)])
    assert result.exit_code == 0, result.stdout + result.stderr
    assert name in result.stdout


def test_healthy_closed_pipe_no_traceback(tmp_path: Path):
    import subprocess
    import sys

    # Far more DDL than a pipe buffer holds, in statement lines
    # under the atomic-write limit, so a write must follow the
    # close: one short line could finish before the reader closes.
    columns = [f"col_{index:03d}_" + "x" * 2000 for index in range(100)]
    assert sum(len(column) for column in columns) > 64 * 1024
    store = seed_approved_store(tmp_path, columns)
    proc = subprocess.Popen(
        [sys.executable, "-m", "dataprune", "emit", "--format", "ddl", "--store", str(store)],
        cwd=tmp_path,
        env=subprocess_env(),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert proc.stdout is not None
    ddl_line = b""
    while True:
        line = proc.stdout.readline()
        if not line or line.startswith(b"ALTER TABLE"):
            ddl_line = line
            break
    proc.stdout.close()
    returncode = proc.wait(timeout=60)
    err = b""
    if proc.stderr is not None:
        err = proc.stderr.read()
        proc.stderr.close()
    assert ddl_line.startswith(b'ALTER TABLE "t" DROP COLUMN "col_000_'), ddl_line
    assert returncode == 1, err
    assert b"output could not be printed (Broken pipe)" in err
    assert b"Traceback" not in err


def test_healthy_lang_c_emit(tmp_path: Path):
    store = seed_approved_store(tmp_path, ["na\u00efve_\u5217"])
    code, out, err = run_subprocess(
        ["emit", "--format", "ddl", "--store", str(store)], tmp_path, lang_c=True
    )
    assert code == 0, out + err
    assert "na\u00efve_\u5217" in out
