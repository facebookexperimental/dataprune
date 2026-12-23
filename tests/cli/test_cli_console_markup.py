# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""CLI console output renders user data literally, never as markup."""

from __future__ import annotations

import json
import shutil
import sqlite3
import tempfile
from pathlib import Path

import pytest
from helpers import HOSTILE_MARKUP, _sections, _shown, fixture_path

from dataprune.adapters.protocols import Known, SourceValue
from dataprune.cli.app import cli


def _shown_repr(name: str) -> str:
    """Rendered form inside !r fields: repr shows ESC as backslash-x1b."""
    return name.replace("\x1b", "\\x1b")


DBT_FIXTURE = fixture_path("dbt_manifest.json")

SECTION_MARKERS = [
    "DataPrune Scan Results",
    "HALTED",
    "Funnel Report",
    "Kept on request",
    "Guard Warnings",
    "Prunable Columns",
    "Needs Review Columns",
    "Summary:",
]


def _hostile_manifest(
    tmp_path: Path,
    *,
    column: str | None = None,
    table: str | None = None,
    generated_at: str | None = None,
) -> Path:
    manifest = json.loads(DBT_FIXTURE.read_text())
    node = manifest["nodes"]["model.jaffle_shop.orders"]
    if column is not None:
        first = next(iter(node["columns"]))
        node["columns"][column] = node["columns"].pop(first)
    if table is not None:
        node["unique_id"] = table
        node["name"] = table.rsplit(".", 1)[-1]
        node["alias"] = node["name"]
        manifest["nodes"][table] = manifest["nodes"].pop("model.jaffle_shop.orders")
    if generated_at is not None:
        manifest["metadata"]["generated_at"] = generated_at
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    return path


@pytest.mark.parametrize("name", ["tags[a]", "a[/x]", "[bold]x[/bold]"])
def test_dbt_scan_hostile_column_renders_literally(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner, name: str
) -> None:
    monkeypatch.chdir(tmp_path)
    manifest = _hostile_manifest(tmp_path, column=name)
    result = cli_runner.invoke(
        cli,
        [
            "scan",
            "--adapter",
            "dbt",
            "--table",
            "model.jaffle_shop.orders",
            "--adapter-option",
            f"manifest={str(manifest)}",
            "--no-notify",
        ],
    )
    assert result.exit_code == 0, result.stdout
    parts = _sections(result.stdout, SECTION_MARKERS)
    assert _shown(name) in parts["Funnel Report"]
    tables = parts.get("Prunable Columns", "") + parts.get("Needs Review Columns", "")
    assert _shown(name) in tables
    assert "\x1b" not in result.stdout


@pytest.mark.parametrize("name", HOSTILE_MARKUP)
def test_dbt_scan_hostile_table_renders_literally(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner, name: str
) -> None:
    monkeypatch.chdir(tmp_path)
    table = f"model.jaffle_shop.ord{name}ers"
    manifest = _hostile_manifest(tmp_path, table=table)
    result = cli_runner.invoke(
        cli,
        [
            "scan",
            "--adapter",
            "dbt",
            "--table",
            table,
            "--adapter-option",
            f"manifest={str(manifest)}",
            "--no-notify",
        ],
    )
    assert result.exit_code == 0, result.stdout
    assert f"table={_shown(table)}" in result.stdout
    assert f"Table: {_shown(table)}" in result.stdout
    assert "\x1b" not in result.stdout


@pytest.mark.parametrize("name", HOSTILE_MARKUP)
def test_dbt_scan_hostile_manifest_metadata_renders_literally(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner, name: str
) -> None:
    monkeypatch.chdir(tmp_path)
    meta_dir = tmp_path / f"m{name}"
    meta_dir.mkdir(parents=True)
    manifest = json.loads(DBT_FIXTURE.read_text())
    manifest["metadata"]["generated_at"] = f"never{name}"
    path = meta_dir / "manifest.json"
    path.write_text(json.dumps(manifest))
    result = cli_runner.invoke(
        cli,
        [
            "scan",
            "--adapter",
            "dbt",
            "--table",
            "model.jaffle_shop.orders",
            "--adapter-option",
            f"manifest={str(path)}",
            "--no-notify",
        ],
    )
    assert result.exit_code == 0, result.stdout
    assert _shown(str(path)) in result.stdout
    assert f"never{_shown(name)}" in result.stdout
    assert "\x1b" not in result.stdout


@pytest.mark.parametrize("name", HOSTILE_MARKUP)
def test_scan_unknown_table_reports_hostile_name_literally(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner, name: str
) -> None:
    monkeypatch.chdir(tmp_path)
    result = cli_runner.invoke(
        cli,
        [
            "scan",
            "--adapter",
            "dbt",
            "--table",
            name,
            "--adapter-option",
            f"manifest={str(DBT_FIXTURE)}",
            "--no-notify",
        ],
    )
    assert result.exit_code == 1, result.stdout
    assert isinstance(result.exception, SystemExit)
    assert f"table={_shown(name)}" in result.stdout
    assert f"table '{_shown(name)}'" in result.stderr
    assert (result.stdout + result.stderr).count(_shown(name)) >= 3
    assert "\x1b" not in result.stdout + result.stderr


@pytest.mark.parametrize("name", HOSTILE_MARKUP)
def test_scan_unknown_adapter_reports_hostile_name_literally(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner, name: str
) -> None:
    monkeypatch.chdir(tmp_path)
    result = cli_runner.invoke(cli, ["scan", "--adapter", name, "--no-notify"])
    assert result.exit_code == 2, result.stdout
    assert isinstance(result.exception, SystemExit)
    assert _shown(name) in result.stderr
    assert "duckdb" in result.stderr
    assert "\x1b" not in result.stdout + result.stderr


@pytest.mark.parametrize("name", HOSTILE_MARKUP)
def test_scan_bad_adapter_option_masks_hostile_pair(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner, name: str
) -> None:
    """A malformed bare option token masks entirely, never echoing user input.

    Old: the hostile pair echoed literally (escaped).
    New: the whole token prints as '****'.
    """
    monkeypatch.chdir(tmp_path)
    result = cli_runner.invoke(
        cli, ["scan", "--adapter", "duckdb", "--adapter-option", name, "--no-notify"]
    )
    assert result.exit_code == 2, result.stdout
    assert isinstance(result.exception, SystemExit)
    assert "Bad --adapter-option '****'" in result.stderr
    assert _shown_repr(name) not in result.stderr
    assert "\x1b" not in result.stderr


def test_scan_guard_adapter_option_reports_hostile_key_literally(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    monkeypatch.chdir(tmp_path)
    result = cli_runner.invoke(
        cli,
        [
            "scan",
            "--adapter",
            "duckdb",
            "--adapter-option",
            "lineage_guard.enabled[/x]=true",
            "--no-notify",
            "--max-prune-fraction",
            "0.5",
        ],
    )
    assert result.exit_code == 0, result.stdout
    assert "lineage_guard.enabled[/x]" in result.stderr


@pytest.mark.parametrize("name", HOSTILE_MARKUP)
def test_scan_missing_config_reports_hostile_path_literally(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner, name: str
) -> None:
    monkeypatch.chdir(tmp_path)
    result = cli_runner.invoke(cli, ["scan", "--config", f"{name}.yml", "--no-notify"])
    assert result.exit_code == 2, result.stdout
    assert isinstance(result.exception, SystemExit)
    assert f"{_shown(name)}.yml" in result.stderr
    assert "\x1b" not in result.stdout + result.stderr


def test_scan_missing_config_renders_trailing_backslash_literally(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    monkeypatch.chdir(tmp_path)
    result = cli_runner.invoke(cli, ["scan", "--config", "cfg\\", "--no-notify"])
    assert result.exit_code == 2, result.stdout
    assert "Config file not found: cfg\\" in result.stderr
    assert "cfg\\\\" not in result.stderr


@pytest.mark.parametrize("name", HOSTILE_MARKUP)
def test_scan_unparsable_config_reports_hostile_path_literally(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner, name: str
) -> None:
    monkeypatch.chdir(tmp_path)
    cfg_file = tmp_path / f"{name}.yml"
    cfg_file.parent.mkdir(parents=True, exist_ok=True)
    cfg_file.write_text("adapter: [unclosed\n")
    result = cli_runner.invoke(cli, ["scan", "--config", f"{name}.yml", "--no-notify"])
    assert result.exit_code == 2, result.stdout
    assert isinstance(result.exception, SystemExit)
    assert f"{_shown(name)}.yml" in result.stderr
    assert "could not be parsed" in result.stderr
    assert "\\n" not in result.stderr
    assert "\x1b" not in result.stdout + result.stderr


@pytest.mark.parametrize("name", HOSTILE_MARKUP)
def test_evidence_unknown_column_reports_hostile_name_literally(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner, name: str
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "dataprune.yml").write_text(
        "adapter: {type: duckdb}\ntable: synthetic_wide_table\n"
        "circuit_breaker:\n  max_prune_fraction: 0.5\n"
    )
    result = cli_runner.invoke(
        cli, ["evidence", "--table", "synthetic_wide_table", "--column", name]
    )
    assert result.exit_code == 1, result.stdout
    assert isinstance(result.exception, SystemExit)
    assert _shown(name) in result.stderr
    assert "\x1b" not in result.stderr


@pytest.mark.parametrize("name", HOSTILE_MARKUP)
def test_scan_unknown_notification_type_reports_hostile_value_literally(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner, name: str
) -> None:
    monkeypatch.chdir(tmp_path)
    # json.dumps double-quotes the value so YAML accepts the control char.
    (tmp_path / "dataprune.yml").write_text(
        "adapter: {type: duckdb}\ntable: synthetic_wide_table\n"
        "circuit_breaker:\n  max_prune_fraction: 0.5\n"
        f"notification:\n  type: {json.dumps(name)}\n"
    )
    result = cli_runner.invoke(cli, ["scan"])
    assert result.exit_code == 2, result.stdout
    assert isinstance(result.exception, SystemExit)
    # The notifier quotes the bad type, so this pins the repr form.
    assert _shown_repr(name) in result.stderr
    assert "\x1b" not in result.stdout + result.stderr


@pytest.mark.parametrize("name", HOSTILE_MARKUP)
def test_scan_notification_config_error_reports_hostile_detail_literally(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner, name: str
) -> None:
    import dataprune.cli.commands.scan as scan_mod

    monkeypatch.chdir(tmp_path)
    (tmp_path / "dataprune.yml").write_text(
        "adapter: {type: duckdb}\ntable: synthetic_wide_table\n"
        "circuit_breaker:\n  max_prune_fraction: 0.5\n"
        "notification:\n  type: stdout\n"
    )

    def _boom(config):
        raise RuntimeError(f"boom{name}")

    monkeypatch.setattr(scan_mod, "get_notifier", _boom)
    result = cli_runner.invoke(cli, ["scan"])
    assert result.exit_code == 2, result.stdout
    assert isinstance(result.exception, SystemExit)
    assert "Notification config could not be used:" in result.stderr
    assert f"boom{_shown(name)}" in result.stderr
    assert "\x1b" not in result.stdout + result.stderr + result.stderr


@pytest.mark.parametrize("name", HOSTILE_MARKUP)
def test_scan_schema_warning_reports_hostile_detail_literally(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner, name: str
) -> None:
    from dataprune.adapters.dbt_adapter import DbtAdapter

    monkeypatch.chdir(tmp_path)
    manifest = _hostile_manifest(tmp_path)
    monkeypatch.setattr(DbtAdapter, "get_schema_warnings", lambda self: {"drift": f"warn{name}"})
    result = cli_runner.invoke(
        cli,
        [
            "scan",
            "--adapter",
            "dbt",
            "--table",
            "model.jaffle_shop.orders",
            "--adapter-option",
            f"manifest={str(manifest)}",
            "--no-notify",
        ],
    )
    assert result.exit_code == 0, result.stdout
    assert f"Warning: warn{_shown(name)}" in result.stderr
    assert "\x1b" not in result.stdout + result.stderr


@pytest.mark.parametrize("name", HOSTILE_MARKUP)
def test_scan_notify_failure_reports_hostile_table_literally(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner, name: str
) -> None:
    import dataprune.cli.commands.scan as scan_mod

    monkeypatch.chdir(tmp_path)
    table = f"model.jaffle_shop.ord{name}ers"
    manifest = _hostile_manifest(tmp_path, table=table)

    def _boom(result, config, due, remedy_args=None):
        raise RuntimeError(f"boom{name}")

    monkeypatch.setattr(scan_mod, "notify_all", _boom)
    result = cli_runner.invoke(
        cli,
        [
            "scan",
            "--adapter",
            "dbt",
            "--table",
            table,
            "--adapter-option",
            f"manifest={str(manifest)}",
        ],
    )
    assert result.exit_code == 3, result.stdout
    assert _shown(table) in result.stderr
    assert f"boom{_shown(name)}" in result.stderr
    assert "\x1b" not in result.stdout + result.stderr + result.stderr


def test_emit_stderr_status_escapes_control_characters(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    monkeypatch.chdir(tmp_path)
    # A missing store whose path carries a control character: the
    # "Store not found" status must escape it on stderr.
    result = cli_runner.invoke(
        cli,
        [
            "emit",
            "--format",
            "ddl",
            "--store",
            "x\ny.db",
        ],
    )
    assert result.exit_code == 2, result.stdout
    assert "x\\ny.db" in result.stderr
    assert "x\ny.db" not in result.stderr


_APPROVED_CONFIG = (
    "adapter: {type: duckdb}\ntable: synthetic_wide_table\n"
    "circuit_breaker:\n  max_prune_fraction: 0.5\n"
    "store:\n  path: rec.db\n"
)

# Cache for _approved_column: the scan is deterministic, so run it once
# per worker and copy its store for each caller. The per-caller approve
# still runs, so each caller gets its own decision event (actor, reason,
# timestamp) on top of identical scan state.
_SCAN_CACHE: tuple[Path, str] | None = None


def _approved_column(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner, reason: str
) -> tuple[str, str]:
    global _SCAN_CACHE
    if _SCAN_CACHE is None:
        scan_dir = Path(tempfile.mkdtemp(prefix="dataprune-approved-scan-"))
        monkeypatch.chdir(scan_dir)
        monkeypatch.setenv("DATAPRUNE_ACTOR", "tester")
        (scan_dir / "dataprune.yml").write_text(_APPROVED_CONFIG)
        scanned = cli_runner.invoke(cli, ["scan", "--no-notify"])
        assert scanned.exit_code == 0, scanned.stdout
        from store_harness import SqliteStore

        with SqliteStore(scan_dir / "rec.db") as store:
            stored = store.latest_run("duckdb", "synthetic_wide_table")
        assert stored is not None
        _SCAN_CACHE = (scan_dir, stored.record.prunable[0])
    scan_dir, column = _SCAN_CACHE
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATAPRUNE_ACTOR", "tester")
    (tmp_path / "dataprune.yml").write_text(_APPROVED_CONFIG)
    for name in ("rec.db",):
        src = scan_dir / name
        if src.exists():
            shutil.copyfile(src, tmp_path / name)
    decided = cli_runner.invoke(
        cli,
        [
            "approve",
            "--table",
            "synthetic_wide_table",
            "--column",
            column,
            "--reason",
            reason,
            "--store",
            "rec.db",
        ],
    )
    assert decided.exit_code == 0, decided.stdout
    return column, decided.stdout


@pytest.mark.parametrize("name", HOSTILE_MARKUP)
def test_decision_messages_report_hostile_reason_literally(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner, name: str
) -> None:
    column, _ = _approved_column(tmp_path, monkeypatch, cli_runner, "seed")
    monkeypatch.setenv("DATAPRUNE_ACTOR", f"actor{name}")
    # The column itself stays markup-only: a terminal-active name
    # is refused before any gate, so the decision message never
    # prints for it. The reason and actor still carry the payload.
    safe = name.replace("\x1b", "")
    conn = sqlite3.connect(tmp_path / "rec.db")
    conn.execute(
        "UPDATE recommendations SET column_name = ? WHERE column_name = ?",
        (safe, column),
    )
    conn.execute("DELETE FROM decision_events")
    conn.commit()
    conn.close()
    decided = cli_runner.invoke(
        cli,
        [
            "approve",
            "--table",
            "synthetic_wide_table",
            "--column",
            safe,
            "--reason",
            f"why{name}",
            "--store",
            "rec.db",
        ],
    )
    assert decided.exit_code == 0, decided.stdout
    shown = _shown(name)
    assert f"duckdb.synthetic_wide_table.{safe}" in decided.stdout
    assert f"actor{shown}" in decided.stdout
    assert f"why{_shown_repr(name)}" in decided.stdout
    assert "\x1b" not in decided.stdout


@pytest.mark.parametrize("name", HOSTILE_MARKUP)
def test_history_reports_hostile_store_data_literally(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner, name: str
) -> None:
    column, _ = _approved_column(tmp_path, monkeypatch, cli_runner, f"why{name}")
    conn = sqlite3.connect(tmp_path / "rec.db")
    conn.execute(
        "UPDATE recommendations SET adapter = ?, table_name = ?, column_name = ?"
        " WHERE column_name = ?",
        (f"ad{name}", f"t{name}", name, column),
    )
    conn.execute("UPDATE decision_events SET actor = ?, reason = ?", (f"actor{name}", f"why{name}"))
    conn.execute("UPDATE decision_events SET expires_at = ?", (f"exp{name}",))
    conn.execute("UPDATE decision_events SET recorded_at = ?", (f"ts{name}",))
    conn.execute(
        "UPDATE column_presence SET adapter = ?, table_name = ?, column_name = ?,"
        " absent_since_run_id = ? WHERE column_name = ?",
        (f"ad{name}", f"t{name}", name, f"run{name}", column),
    )
    conn.execute(
        "INSERT OR IGNORE INTO column_presence (adapter, table_name, column_name, absent_since_run_id)"
        " VALUES (?, ?, ?, ?)",
        (f"ad{name}", f"t{name}", name, f"run{name}"),
    )
    conn.commit()
    conn.close()
    result = cli_runner.invoke(cli, ["history", "--table", f"t{name}", "--store", "rec.db"])
    assert result.exit_code == 0, result.stdout
    shown = _shown(name)
    for token in (
        f"ad{shown}",
        f"t{shown}",
        shown,
        f"actor{shown}",
        f"why{_shown_repr(name)}",
        f"exp{shown}",
        f"run{shown}",
        f"ts{shown}",
    ):
        assert token in result.stdout
    assert "\x1b" not in result.stdout


@pytest.mark.parametrize("name", HOSTILE_MARKUP)
def test_history_no_recommendations_reports_hostile_table_literally(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner, name: str
) -> None:
    from store_harness import SqliteStore

    monkeypatch.chdir(tmp_path)
    SqliteStore(tmp_path / "rec.db").close()
    result = cli_runner.invoke(cli, ["history", "--table", name, "--store", "rec.db"])
    assert result.exit_code == 0, result.stdout
    assert _shown(name) in result.stdout
    assert "\x1b" not in result.stdout


def test_discovery_and_factory_warnings_report_hostile_text_literally(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    import warnings

    import dataprune.cli.app as cli_mod
    from dataprune.adapters.discovery import AdapterDiscoveryWarning

    def _warn_plugin():
        warnings.warn(
            "Ignoring adapter entry point 'pl[/x]ug': bad api",
            AdapterDiscoveryWarning,
            stacklevel=2,
        )

    monkeypatch.setattr(cli_mod, "register_discovered_adapters", _warn_plugin)
    cli_mod._register_discovered_adapters()
    captured = capsys.readouterr()
    assert "pl[/x]ug" in captured.err
    assert "pl[/x]ug" not in captured.out

    def _warn_factory(**kwargs):
        warnings.warn("owner config client init failed: x[/x] down", stacklevel=2)
        return object()

    cli_mod._call_adapter_factory(_warn_factory)
    out = capsys.readouterr().out
    assert "x[/x]" in out


def test_list_adapters_reports_hostile_plugin_name_literally(
    monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    from dataprune.adapters import ADAPTER_REGISTRY
    from dataprune.adapters.duckdb_adapter import DuckDBAdapter

    monkeypatch.setitem(ADAPTER_REGISTRY, "pl[/x]ug", DuckDBAdapter)
    result = cli_runner.invoke(cli, ["list-adapters"])
    assert result.exit_code == 0, result.stdout
    assert "pl[/x]ug" in result.stdout


@pytest.mark.parametrize(
    "fn",
    ["store_line", "manifest_age", "rejection_suffix", "adapter_row", "lift_hint"],
)
def test_pure_helpers_escape_hostile_text(fn: str) -> None:
    from dataprune.adapters.dbt_adapter import _manifest_age_line
    from dataprune.adapters.duckdb_adapter import DuckDBAdapter
    from dataprune.cli.commands.list_adapters import _adapter_list_row
    from dataprune.cli.commands.scan import _store_line
    from dataprune.cli.output import rejection_suffix
    from dataprune.core.keep_alive.holds import lift_hint

    if fn == "store_line":
        assert "a[/x].db" in _store_line("S", True, "a[/x].db", "config").plain
        assert "x\\ny" in _store_line("S", True, "x\ny.db", "config").plain
    elif fn == "manifest_age":
        assert "never[/x]" in _manifest_age_line("never[/x]")
        assert "never\\nx" in _manifest_age_line("never\nx")
    elif fn == "rejection_suffix":
        from dataprune.adapters.discovery import REJECTED_ENTRY_POINTS

        REJECTED_ENTRY_POINTS["n[/x]"] = "bad[/x]"
        try:
            suffix = rejection_suffix("n[/x]", REJECTED_ENTRY_POINTS)
            assert "n[/x]" in suffix
            assert "bad[/x]" in suffix
        finally:
            del REJECTED_ENTRY_POINTS["n[/x]"]
        REJECTED_ENTRY_POINTS["n\ny"] = "bad\ny"
        try:
            suffix = rejection_suffix("n\ny", REJECTED_ENTRY_POINTS)
            assert "n\\ny" in suffix
            assert "bad\\ny" in suffix
        finally:
            del REJECTED_ENTRY_POINTS["n\ny"]
    elif fn == "lift_hint":
        hint = lift_hint("t[/x]", "c[/x]", "s[/x]")
        assert "'t[/x]'" in hint
        assert "'c[/x]'" in hint
        assert "'s[/x]'" in hint
        placeholder = lift_hint("t\nx", "c\nx", "s")
        assert "<TABLE>" in placeholder
        assert "<COLUMN>" in placeholder
        assert "\n" not in placeholder
    else:
        assert "n[/x]" in _adapter_list_row("n[/x]", DuckDBAdapter).plain
        assert "x\\ny" in _adapter_list_row("x\ny", DuckDBAdapter).plain


def test_refuse_unreadable_config_escapes_hostile_error(capsys) -> None:
    from dataprune.cli.config import _refuse_unreadable_config

    with pytest.raises(SystemExit):
        _refuse_unreadable_config(Path("a[/x]\ny.yml"), OSError("x\ny"))
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "a[/x]\\ny.yml" in captured.err
    assert "x\\ny" in captured.err


@pytest.mark.parametrize("name", HOSTILE_MARKUP)
def test_scan_invalid_duckdb_table_reports_name_literally(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner, name: str
) -> None:
    monkeypatch.chdir(tmp_path)
    result = cli_runner.invoke(
        cli, ["scan", "--adapter", "duckdb", "--table", f"tags{name}", "--no-notify"]
    )
    assert result.exit_code == 1, result.stdout
    assert isinstance(result.exception, SystemExit)
    # The adapter quotes the bad identifier, so this pins the repr form.
    assert f"tags{_shown_repr(name)}" in result.stderr
    assert "\x1b" not in result.stdout + result.stderr


def test_scan_run_paths_escape_control_characters(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "dataprune.yml").write_text(
        "adapter: {type: duckdb}\ntable: synthetic_wide_table\ncircuit_breaker:\n  max_prune_fraction: 0.5\n"
    )
    result = cli_runner.invoke(
        cli,
        [
            "scan",
            "--no-notify",
            "--output",
            "x[bold]\ny.md",
            "--store",
            "x[bold]\ny.db",
        ],
    )
    assert result.exit_code == 0, result.stdout
    assert "Report written to x[bold]\\ny.md" in result.stdout
    assert "to x[bold]\\ny.db" in result.stdout
    assert "Store: x[bold]\\ny.db" in result.stdout
    assert "\x1b" not in result.stdout


def test_scan_config_label_escapes_control_characters(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "x[bold]\ny.yml").write_text(
        "adapter: {type: duckdb}\ntable: synthetic_wide_table\ncircuit_breaker:\n  max_prune_fraction: 0.5\n"
    )
    result = cli_runner.invoke(cli, ["scan", "--no-notify", "--config", "x[bold]\ny.yml"])
    assert result.exit_code == 0, result.stdout
    assert "Config: x[bold]\\ny.yml" in result.stdout
    assert "\x1b" not in result.stdout


@pytest.mark.requires_nonroot
def test_scan_store_probe_error_escapes_control_characters(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "dataprune.yml").write_text(
        "adapter: {type: duckdb}\ntable: synthetic_wide_table\ncircuit_breaker:\n  max_prune_fraction: 0.5\n"
    )
    locked = tmp_path / "locked"
    locked.mkdir()
    locked.chmod(0o000)
    try:
        result = cli_runner.invoke(cli, ["scan", "--no-notify", "--store", "locked/x\ny.db"])
    finally:
        locked.chmod(0o700)
    assert result.exit_code == 1, result.stdout
    assert "Store at locked/x\\ny.db" in result.stderr
    assert "Permission denied: 'locked/x\\ny.db'" in result.stderr


@pytest.mark.requires_nonroot
def test_scan_store_probe_error_reports_hostile_name_literally(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "dataprune.yml").write_text(
        "adapter: {type: duckdb}\ntable: synthetic_wide_table\ncircuit_breaker:\n  max_prune_fraction: 0.5\n"
    )
    locked = tmp_path / "locked"
    locked.mkdir()
    locked.chmod(0o000)
    try:
        result = cli_runner.invoke(cli, ["scan", "--no-notify", "--store", "locked/a[/x].db"])
    finally:
        locked.chmod(0o700)
    assert result.exit_code == 1, result.stdout
    assert "locked/a[/x].db" in result.stderr


@pytest.mark.requires_nonroot
def test_scan_locked_markup_store_fails_literally(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "dataprune.yml").write_text(
        "adapter: {type: duckdb}\ntable: synthetic_wide_table\ncircuit_breaker:\n  max_prune_fraction: 0.5\n"
    )
    locked = tmp_path / "locked"
    locked.mkdir()
    locked.chmod(0o000)
    try:
        result = cli_runner.invoke(cli, ["scan", "--no-notify", "--store", "locked/tr[/x].db"])
    finally:
        locked.chmod(0o700)
    # An unwritable store fails the scan at open; the hostile path
    # prints literally, with no ANSI escapes.
    assert result.exit_code == 1, result.stdout
    assert "locked/tr[/x].db" in result.stderr
    assert "\\x1b" not in result.stderr


@pytest.mark.parametrize("name", HOSTILE_MARKUP)
def test_scan_failure_reports_hostile_table_literally(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner, name: str
) -> None:
    # The scan fails before recording (the table is not in the manifest),
    # so the hostile table must print literally in the failure lines.
    monkeypatch.chdir(tmp_path)
    table = f"model.jaffle_shop.ord{name}ers"
    manifest = _hostile_manifest(tmp_path, table="model.jaffle_shop.orders")
    result = cli_runner.invoke(
        cli,
        [
            "scan",
            "--adapter",
            "dbt",
            "--table",
            table,
            "--adapter-option",
            f"manifest={str(manifest)}",
            "--no-notify",
            "--store",
            "rec.db",
        ],
    )
    assert result.exit_code == 1, result.stdout
    line = next(
        log_line
        for log_line in result.stderr.splitlines()
        if log_line.startswith("Pipeline failed for table")
    )
    shown = _shown(name)
    assert f"ord{shown}ers" in line
    assert "\x1b" not in result.stdout + result.stderr


def test_scan_broken_link_store_escapes_control_characters(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "dataprune.yml").write_text(
        "adapter: {type: duckdb}\ntable: synthetic_wide_table\ncircuit_breaker:\n  max_prune_fraction: 0.5\n"
    )
    (tmp_path / "x[bold]\\ny.db").symlink_to(tmp_path / "gone.db")
    result = cli_runner.invoke(
        cli,
        [
            "scan",
            "--no-notify",
            "--store",
            "x[bold]\\ny.db",
        ],
    )
    # The broken-symlink store fails at open; its path prints literally.
    assert result.exit_code == 1, result.stdout
    assert "Store at x[bold]\\ny.db could not be opened:" in result.stderr
    assert "broken symlink: x[bold]\\ny.db" in result.stderr
    assert "\x1b" not in result.stdout + result.stderr


@pytest.mark.parametrize("name", HOSTILE_MARKUP)
def test_scan_broken_link_rec_store_reports_hostile_name_literally(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner, name: str
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "dataprune.yml").write_text(
        "adapter: {type: duckdb}\ntable: synthetic_wide_table\ncircuit_breaker:\n  max_prune_fraction: 0.5\n"
    )
    link = tmp_path / f"li{name}nk.db"
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(tmp_path / "gone.db")
    result = cli_runner.invoke(cli, ["scan", "--no-notify", "--store", f"li{name}nk.db"])
    assert result.exit_code == 1, result.stdout
    shown = _shown(name)
    assert f"Store at li{shown}nk.db could not be opened:" in result.stderr
    assert f"broken symlink: li{shown}nk.db" in result.stderr
    assert "\x1b" not in result.stdout + result.stderr


def test_scan_propose_failure_reports_hostile_error_literally(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    from dataprune.services.recommendations import RecommendationService

    monkeypatch.chdir(tmp_path)
    (tmp_path / "dataprune.yml").write_text(
        "adapter: {type: duckdb}\ntable: synthetic_wide_table\ncircuit_breaker:\n  max_prune_fraction: 0.5\n"
        "store:\n  path: rec.db\n"
    )

    def _boom(self, *args, **kwargs):
        raise RuntimeError("propose[/x] failed")

    monkeypatch.setattr(RecommendationService, "apply_proposals", _boom)
    result = cli_runner.invoke(cli, ["scan", "--no-notify"])
    assert result.exit_code == 1, result.stdout
    assert "propose[/x] failed" in result.stderr


def test_scan_propose_failure_escapes_control_characters(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    from dataprune.services.recommendations import RecommendationService

    monkeypatch.chdir(tmp_path)
    (tmp_path / "dataprune.yml").write_text(
        "adapter: {type: duckdb}\ntable: synthetic_wide_table\ncircuit_breaker:\n  max_prune_fraction: 0.5\n"
        "store:\n  path: rec.db\n"
    )

    def _boom(self, *args, **kwargs):
        raise RuntimeError("x\ny")

    monkeypatch.setattr(RecommendationService, "apply_proposals", _boom)
    result = cli_runner.invoke(cli, ["scan", "--no-notify"])
    assert result.exit_code == 1, result.stdout
    assert "x\\ny" in result.stderr


@pytest.mark.parametrize("name", HOSTILE_MARKUP)
def test_scan_propose_failure_reports_hostile_table_literally(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner, name: str
) -> None:
    from dataprune.services.recommendations import RecommendationService

    monkeypatch.chdir(tmp_path)
    table = f"model.jaffle_shop.ord{name}ers"
    manifest = _hostile_manifest(tmp_path, table=table)

    def _boom(self, *args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(RecommendationService, "apply_proposals", _boom)
    result = cli_runner.invoke(
        cli,
        [
            "scan",
            "--adapter",
            "dbt",
            "--table",
            table,
            "--adapter-option",
            f"manifest={str(manifest)}",
            "--no-notify",
            "--store",
            "rec.db",
        ],
    )
    assert result.exit_code == 1, result.stdout
    line = next(
        log_line
        for log_line in result.stderr.splitlines()
        if log_line.startswith("Failed to propose recommendations")
    )
    assert f"ord{_shown(name)}ers" in line
    assert "\x1b" not in result.stdout + result.stderr


def test_evidence_missing_table_store_reports_hostile_name_literally(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    from store_harness import SqliteStore

    monkeypatch.chdir(tmp_path)
    (tmp_path / "dataprune.yml").write_text(
        "adapter: {type: duckdb}\ntable: synthetic_wide_table\ncircuit_breaker:\n  max_prune_fraction: 0.5\n"
    )
    store_path = tmp_path / "a[/x].db"
    SqliteStore(store_path).close()
    conn = sqlite3.connect(store_path)
    conn.execute("DROP TABLE column_presence")
    conn.commit()
    conn.close()
    result = cli_runner.invoke(
        cli, ["evidence", "--table", "synthetic_wide_table", "--store", "a[/x].db"]
    )
    assert result.exit_code == 1, result.stdout
    assert "a[/x].db" in result.stderr


def test_evidence_missing_table_store_escapes_control_characters(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    from store_harness import SqliteStore

    monkeypatch.chdir(tmp_path)
    (tmp_path / "dataprune.yml").write_text(
        "adapter: {type: duckdb}\ntable: synthetic_wide_table\ncircuit_breaker:\n  max_prune_fraction: 0.5\n"
    )
    store_path = tmp_path / "x\ny.db"
    SqliteStore(store_path).close()
    conn = sqlite3.connect(store_path)
    conn.execute("DROP TABLE column_presence")
    conn.commit()
    conn.close()
    result = cli_runner.invoke(
        cli, ["evidence", "--table", "synthetic_wide_table", "--store", "x\ny.db"]
    )
    assert result.exit_code == 1, result.stdout
    assert "x\\ny" in result.stderr
    assert "x\\ny.db is a damaged DataPrune store (missing: table column_presence)" in result.stderr


@pytest.mark.parametrize("name", HOSTILE_MARKUP)
def test_evidence_unknown_column_reports_hostile_table_literally(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner, name: str
) -> None:
    monkeypatch.chdir(tmp_path)
    table = f"model.jaffle_shop.ord{name}ers"
    manifest = _hostile_manifest(tmp_path, table=table)
    result = cli_runner.invoke(
        cli,
        [
            "evidence",
            "--table",
            table,
            "--adapter",
            "dbt",
            "--adapter-option",
            f"manifest={str(manifest)}",
            "--column",
            "nosuchcolumn",
        ],
    )
    assert result.exit_code == 1, result.stdout
    assert isinstance(result.exception, SystemExit)
    assert _shown(table) in result.stderr
    assert f"in table '{_shown(table)}'." in result.stderr
    assert "\x1b" not in result.stderr


def test_evidence_garbage_store_escapes_control_characters(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "dataprune.yml").write_text(
        "adapter: {type: duckdb}\ntable: synthetic_wide_table\ncircuit_breaker:\n  max_prune_fraction: 0.5\n"
    )
    (tmp_path / "x\ny.db").write_text("not sqlite")
    result = cli_runner.invoke(
        cli, ["evidence", "--table", "synthetic_wide_table", "--store", "x\ny.db"]
    )
    assert result.exit_code == 1, result.stdout
    assert "x\\ny" in result.stderr


def test_discovery_and_factory_warnings_escape_control_characters(capsys) -> None:
    import warnings

    import dataprune.cli.app as cli_mod
    from dataprune.adapters.discovery import AdapterDiscoveryWarning

    def _warn_plugin():
        warnings.warn(
            "Ignoring adapter entry point 'p': x\ny", AdapterDiscoveryWarning, stacklevel=2
        )

    import unittest.mock as mock

    with mock.patch.object(cli_mod, "register_discovered_adapters", _warn_plugin):
        cli_mod._register_discovered_adapters()
    captured = capsys.readouterr()
    assert "x\\ny" in captured.err
    assert "x\ny" not in captured.out

    def _warn_factory(**kwargs):
        warnings.warn("client init failed: x\ny", stacklevel=2)
        return object()

    cli_mod._call_adapter_factory(_warn_factory)
    assert "x\\ny" in capsys.readouterr().out


def test_list_adapters_escapes_control_characters(
    monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    from dataprune.adapters import ADAPTER_REGISTRY
    from dataprune.adapters.duckdb_adapter import DuckDBAdapter

    monkeypatch.setitem(ADAPTER_REGISTRY, "pl\nug", DuckDBAdapter)
    result = cli_runner.invoke(cli, ["list-adapters"])
    assert result.exit_code == 0, result.stdout
    assert "pl\\nug" in result.stdout


def test_scan_guard_adapter_option_escapes_control_characters(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    monkeypatch.chdir(tmp_path)
    result = cli_runner.invoke(
        cli,
        [
            "scan",
            "--adapter",
            "duckdb",
            "--adapter-option",
            "lineage_guard.x\ny=true",
            "--no-notify",
            "--max-prune-fraction",
            "0.5",
        ],
    )
    assert result.exit_code == 0, result.stdout
    assert "x\\ny" in result.stderr


@pytest.mark.parametrize("name", HOSTILE_MARKUP)
def test_dbt_partial_catalog_warning_reports_hostile_column_literally(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner, name: str
) -> None:
    monkeypatch.chdir(tmp_path)
    column = f"tags{name}"
    manifest = {
        "metadata": {"dbt_schema_version": "https://schemas.getdbt.com/dbt/manifest/v12.json"},
        "nodes": {
            "model.test.orders": {
                "unique_id": "model.test.orders",
                "name": "orders",
                "resource_type": "model",
                "columns": {"a": {"name": "a"}, column: {"name": column}},
                "depends_on": {"nodes": []},
                "compiled_code": "select a, tags from t",
            },
        },
        "child_map": {},
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    catalog = {
        "metadata": {"dbt_schema_version": "https://schemas.getdbt.com/dbt/catalog/v1.json"},
        "nodes": {
            "model.test.orders": {
                "columns": {"a": {"type": "VARCHAR", "index": 1}},
                "stats": {},
            },
        },
    }
    catalog_path = tmp_path / "catalog.json"
    catalog_path.write_text(json.dumps(catalog))
    result = cli_runner.invoke(
        cli,
        [
            "scan",
            "--adapter",
            "dbt",
            "--table",
            "orders",
            "--adapter-option",
            f"manifest={str(manifest_path)}",
            "--adapter-option",
            f"catalog={str(catalog_path)}",
            "--no-notify",
        ],
    )
    assert result.exit_code == 0, result.stdout
    # The adapter embeds the column list repr'd, so this pins the repr form.
    assert f"tags{_shown_repr(name)}" in result.stderr
    assert "\x1b" not in result.stdout + result.stderr + result.stderr


@pytest.mark.parametrize("name", HOSTILE_MARKUP)
def test_scan_failing_plugin_adapter_reports_hostile_name_literally(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner, name: str
) -> None:
    from dataprune.adapters import ADAPTER_REGISTRY

    class _Boom:
        def __init__(self, table_name: str):
            raise RuntimeError(f"boom{name}")

    key = f"pl{name}ug"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(ADAPTER_REGISTRY, key, _Boom)
    result = cli_runner.invoke(cli, ["scan", "--adapter", key, "--table", "t", "--no-notify"])
    assert result.exit_code == 1, result.stdout
    assert isinstance(result.exception, SystemExit)
    assert _shown(key) in result.stderr
    assert f"boom{_shown(name)}" in result.stderr
    assert "\x1b" not in result.stdout + result.stderr


@pytest.mark.parametrize("name", HOSTILE_MARKUP)
def test_scan_lineage_plugin_warning_reports_hostile_name_literally(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner, name: str
) -> None:
    from dataprune.adapters import ADAPTER_REGISTRY

    class _LineageStub:
        def __init__(self, table_name: str):
            self.table_name = table_name

        def get_downstream_consumers(self, table: str, column: str) -> SourceValue[list[str]]:
            return Known([])

    key = f"lin{name}e"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(ADAPTER_REGISTRY, key, _LineageStub)
    result = cli_runner.invoke(cli, ["scan", "--adapter", key, "--table", "t", "--no-notify"])
    assert result.exit_code == 1, result.stdout
    assert f"adapter '{_shown(key)}' implements lineage" in result.stderr
    assert f"adapter={_shown(key)}" in result.stdout
    assert "\x1b" not in result.stdout + result.stderr


@pytest.mark.parametrize("name", HOSTILE_MARKUP)
def test_example_config_warning_escapes_hostile_adapter_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner, name: str
) -> None:
    """A hostile adapter value in dataprune.yml.example reaches the terminal escaped."""
    hostile = f"evil{name}"
    # YAML double-quoted escapes: the file carries \e, the loader decodes ESC.
    yaml_escaped = hostile.replace("\x1b", "\\e")
    (tmp_path / "dataprune.yml.example").write_text(f'adapter: {{type: "{yaml_escaped}"}}\n')
    monkeypatch.chdir(tmp_path)
    result = cli_runner.invoke(
        cli,
        ["scan", "--adapter", "duckdb", "--no-notify", "--max-prune-fraction", "1.0"],
    )
    assert result.exit_code == 0, result.stdout
    assert f"it is a {_shown(hostile)}-tuned demo config" in result.stderr
    assert "\x1b" not in result.stdout + result.stderr


def test_example_config_warning_fires_when_flag_overrides_adapter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    """The example-config warning fires when --adapter overrides the example's adapter."""
    (tmp_path / "dataprune.yml.example").write_text("adapter: {type: snowflake}\n")
    monkeypatch.chdir(tmp_path)
    result = cli_runner.invoke(
        cli,
        ["scan", "--adapter", "duckdb", "--no-notify", "--max-prune-fraction", "1.0"],
    )
    assert result.exit_code == 0, result.stdout
    assert "Warning: dataprune.yml.example was auto-loaded" in result.stderr
    assert "Snowflake-tuned demo config" in result.stderr


@pytest.mark.parametrize("name", HOSTILE_MARKUP)
def test_scan_described_adapter_reports_hostile_version_literally(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner, name: str
) -> None:
    from dataprune.adapters import ADAPTER_REGISTRY

    class _DescribedStub:
        def __init__(self, table_name: str):
            self.table_name = table_name

        def describe(self) -> dict:
            return {
                "manifest_path": "m.json",
                "manifest_schema_version": f"v{name}",
                "node_count": 1,
            }

        @classmethod
        def scan_source_lines(cls, described):
            # Render through the dbt default: the escaping lives there,
            # and a hook-less described adapter prints nothing.
            from dataprune.adapters.dbt_adapter import default_scan_source_lines

            return default_scan_source_lines(described)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(ADAPTER_REGISTRY, "describedstub", _DescribedStub)
    result = cli_runner.invoke(
        cli, ["scan", "--adapter", "describedstub", "--table", "t", "--no-notify"]
    )
    assert f"v{_shown(name)}" in result.stdout
    assert "\x1b" not in result.stdout


@pytest.mark.parametrize("name", HOSTILE_MARKUP)
def test_scan_unknown_adapter_reports_hostile_registry_key_literally(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner, name: str
) -> None:
    from dataprune.adapters import ADAPTER_REGISTRY
    from dataprune.adapters.duckdb_adapter import DuckDBAdapter

    key = f"ke{name}y"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(ADAPTER_REGISTRY, key, DuckDBAdapter)
    result = cli_runner.invoke(cli, ["scan", "--adapter", "nosuchadapter", "--no-notify"])
    assert result.exit_code == 2, result.stdout
    assert _shown(key) in result.stderr
    assert "\x1b" not in result.stdout + result.stderr


@pytest.mark.parametrize("name", HOSTILE_MARKUP)
def test_list_adapters_unknown_reports_hostile_names_literally(
    monkeypatch: pytest.MonkeyPatch, cli_runner, name: str
) -> None:
    from dataprune.adapters import ADAPTER_REGISTRY
    from dataprune.adapters.duckdb_adapter import DuckDBAdapter

    plain = cli_runner.invoke(cli, ["list-adapters", "--adapter", "nosuch"])
    assert plain.exit_code == 2, plain.stdout
    assert "duckdb" in plain.stderr
    key = f"ke{name}y"
    monkeypatch.setitem(ADAPTER_REGISTRY, key, DuckDBAdapter)
    result = cli_runner.invoke(cli, ["list-adapters", "--adapter", name])
    assert result.exit_code == 2, result.stdout
    assert _shown(name) in result.stderr
    assert _shown(key) in result.stderr
    assert "duckdb" in result.stderr
    assert "\x1b" not in result.stdout + result.stderr


def _hostile_keep_rec(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner, name: str
) -> None:
    """Approved rec renamed hostile, verdict KEEP with a hostile blocker."""
    column, _ = _approved_column(tmp_path, monkeypatch, cli_runner, "why")
    conn = sqlite3.connect(tmp_path / "rec.db")
    conn.execute(
        "UPDATE recommendations SET column_name = ?, scan_verdict = 'keep',"
        " scan_verdict_blockers = ? WHERE column_name = ?",
        (name, json.dumps([f"own{name}er"]), column),
    )
    conn.commit()
    conn.close()


@pytest.mark.parametrize("name", ["tags[a]", "a[/x]", "[bold]x[/bold]"])
def test_approve_keep_verdict_reports_hostile_identity_literally(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner, name: str
) -> None:
    _hostile_keep_rec(tmp_path, monkeypatch, cli_runner, name)
    refused = cli_runner.invoke(
        cli,
        [
            "approve",
            "--table",
            "synthetic_wide_table",
            "--column",
            name,
            "--reason",
            "again",
            "--store",
            "rec.db",
        ],
    )
    assert refused.exit_code == 1, refused.stdout
    shown = _shown(name)
    assert "Refusing to approve" in refused.stderr
    assert f"duckdb.synthetic_wide_table.{shown}" in refused.stderr
    assert f"own{shown}er" in refused.stderr
    assert "\x1b" not in refused.stderr
    forced = cli_runner.invoke(
        cli,
        [
            "approve",
            "--table",
            "synthetic_wide_table",
            "--column",
            name,
            "--reason",
            "again",
            "--store",
            "rec.db",
            "--force",
        ],
    )
    # Re-approving an approved rec fails after the warning; the warning
    # itself must still render the hostile identity literally.
    assert forced.exit_code == 1, forced.stdout
    assert "Warning: approving" in forced.stderr
    assert f"duckdb.synthetic_wide_table.{shown}" in forced.stderr
    assert "\x1b" not in forced.stdout + forced.stderr


@pytest.mark.parametrize("name", HOSTILE_MARKUP)
def test_decision_error_reports_hostile_identity_literally(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner, name: str
) -> None:
    from store_harness import SqliteStore

    monkeypatch.chdir(tmp_path)
    SqliteStore(tmp_path / "rec.db").close()
    result = cli_runner.invoke(
        cli,
        [
            "approve",
            "--table",
            "t",
            "--column",
            name,
            "--reason",
            "r",
            "--store",
            "rec.db",
        ],
    )
    assert result.exit_code == 1, result.stdout
    # The empty store has no table at all, so the message names the table,
    # not the hostile column; markup still renders through Text.
    assert "No recommendation for table 't'" in result.stderr
    assert "\x1b" not in result.stderr


@pytest.mark.parametrize("name", HOSTILE_MARKUP)
def test_decision_multi_adapter_error_reports_hostile_identity_literally(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner, name: str
) -> None:
    from store_harness import SqliteStore

    monkeypatch.chdir(tmp_path)
    store = tmp_path / "rec.db"
    with SqliteStore(store) as db:
        db.propose("duckdb", "t", f"c{name}", schema_fingerprint="fp", run_id="run1")
        db.propose("dbt", "t", f"c{name}", schema_fingerprint="fp", run_id="run1")
    result = cli_runner.invoke(
        cli,
        ["approve", "--table", "t", "--column", f"c{name}", "--reason", "r", "--store", "rec.db"],
    )
    assert result.exit_code == 1, result.stdout
    assert f"column c{_shown(name)} in table t" in result.stderr
    assert "\x1b" not in result.stderr


@pytest.mark.requires_nonroot
@pytest.mark.parametrize("name", HOSTILE_MARKUP)
def test_store_path_errors_report_hostile_path_literally(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner, name: str
) -> None:
    monkeypatch.chdir(tmp_path)
    shown = _shown(name)

    def _check(argv: list[str], token: str, code: int = 1) -> None:
        result = cli_runner.invoke(cli, argv)
        assert result.exit_code == code, result.stdout
        assert token in result.stderr
        assert "\x1b" not in result.stderr

    missing = f"mi{name}ssing.db"
    _check(
        ["approve", "--table", "t", "--column", "c", "--reason", "r", "--store", missing],
        f"Store not found: mi{shown}ssing.db",
        code=2,
    )
    _check(
        ["history", "--table", "t", "--store", missing],
        f"Store not found: mi{shown}ssing.db",
        code=2,
    )
    _check(
        [
            "hold",
            "remove",
            "--table",
            "t",
            "--column",
            "c",
            "--reason",
            "r",
            "--store",
            missing,
        ],
        f"Store not found: mi{shown}ssing.db",
        code=2,
    )
    locked = tmp_path / "locked"
    locked.mkdir()
    locked.chmod(0o000)
    try:
        bad = f"locked/ba{name}d.db"
        token = f"Store at locked/ba{shown}d.db could not be opened:"
        _check(
            ["approve", "--table", "t", "--column", "c", "--reason", "r", "--store", bad],
            token,
        )
        _check(["history", "--table", "t", "--store", bad], token)
        _check(
            [
                "hold",
                "remove",
                "--table",
                "t",
                "--column",
                "c",
                "--reason",
                "r",
                "--store",
                bad,
            ],
            token,
        )
    finally:
        locked.chmod(0o700)
    # A broken symlink reports through the OSError message (not the
    # quoted filename), so the error slot pins the raw-escaped form.
    link = tmp_path / f"li{name}nk.db"
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(tmp_path / "gone.db")
    token = f"broken symlink: li{shown}nk.db"
    _check(
        ["approve", "--table", "t", "--column", "c", "--reason", "r", "--store", f"li{name}nk.db"],
        token,
    )
    _check(["history", "--table", "t", "--store", f"li{name}nk.db"], token)
    _check(
        [
            "hold",
            "remove",
            "--table",
            "t",
            "--column",
            "c",
            "--reason",
            "r",
            "--store",
            f"li{name}nk.db",
        ],
        token,
    )


@pytest.mark.parametrize("name", HOSTILE_MARKUP)
def test_scan_garbage_store_reports_hostile_name_literally(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner, name: str
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "dataprune.yml").write_text(
        "adapter: {type: duckdb}\ntable: synthetic_wide_table\n"
        "circuit_breaker:\n  max_prune_fraction: 0.5\n"
    )
    garbage = tmp_path / f"st{name}.db"
    garbage.parent.mkdir(parents=True, exist_ok=True)
    garbage.write_text("not sqlite")
    result = cli_runner.invoke(cli, ["scan", "--no-notify", "--store", f"st{name}.db"])
    assert result.exit_code == 1, result.stdout
    assert f"st{_shown(name)}.db" in result.stderr
    assert "\x1b" not in result.stderr


@pytest.mark.parametrize("name", HOSTILE_MARKUP)
def test_hold_remove_note_reports_superseded_rejection_literally(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner, name: str
) -> None:
    from datetime import date, timedelta

    from store_harness import SqliteStore

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATAPRUNE_ACTOR", "lifter")
    store = tmp_path / "rec.db"
    with SqliteStore(store) as db:
        db.propose("duckdb", "t", "c", schema_fingerprint="fp", run_id="run1")
        db.decide(
            "duckdb",
            "t",
            "c",
            actor=f"rej{name}",
            action="reject",
            reason=f"no{name}",
            expires_at=(date.today() + timedelta(days=365)).isoformat(),
        )
        db.decide("duckdb", "t", "c", actor="holder", action="keep_alive", reason="hold")
    result = cli_runner.invoke(
        cli,
        [
            "hold",
            "remove",
            "--table",
            "t",
            "--column",
            "c",
            "--store",
            "rec.db",
            "--reason",
            "over",
        ],
    )
    assert result.exit_code == 0, result.stdout
    shown = _shown(name)
    assert f"rej{shown}" in result.stdout
    assert f"no{shown}" in result.stdout
    assert "\x1b" not in result.stdout


@pytest.mark.parametrize("name", HOSTILE_MARKUP)
def test_hold_remove_multi_adapter_error_reports_hostile_names_literally(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner, name: str
) -> None:
    from store_harness import SqliteStore

    monkeypatch.chdir(tmp_path)
    store = tmp_path / "rec.db"
    with SqliteStore(store) as db:
        db.propose("duckdb", "t", f"c{name}", schema_fingerprint="fp", run_id="run1")
        db.propose(f"ad{name}", "t", f"c{name}", schema_fingerprint="fp", run_id="run1")
    result = cli_runner.invoke(
        cli,
        [
            "hold",
            "remove",
            "--table",
            "t",
            "--column",
            f"c{name}",
            "--store",
            "rec.db",
            "--reason",
            "r",
        ],
    )
    assert result.exit_code == 2, result.stdout
    # Candidates print escaped and comma-joined, never repr'd.
    assert f"column c{_shown(name)} in table t" in result.stderr
    assert f"ad{_shown(name)}" in result.stderr
    assert "\x1b" not in result.stderr


@pytest.mark.parametrize("name", HOSTILE_MARKUP)
def test_hold_remove_missing_rec_reports_hostile_identity_literally(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner, name: str
) -> None:
    from store_harness import SqliteStore

    monkeypatch.chdir(tmp_path)
    SqliteStore(tmp_path / "rec.db").close()
    result = cli_runner.invoke(
        cli,
        [
            "hold",
            "remove",
            "--table",
            "t",
            "--column",
            name,
            "--adapter",
            f"ad{name}",
            "--store",
            "rec.db",
            "--reason",
            "r",
        ],
    )
    assert result.exit_code == 1, result.stdout
    # The empty store has no table at all, so the message names the table
    # (the hostile adapter/column names are not echoed); markup still
    # renders through Text.
    assert "No recommendation for table 't'" in result.stderr
    assert "\x1b" not in result.stderr


def test_scan_revocation_note_reports_hostile_column_literally(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATAPRUNE_ACTOR", "tester")
    column = "col[/x]b"
    manifest = _hostile_manifest(tmp_path, column=column)
    scan_args = [
        "scan",
        "--adapter",
        "dbt",
        "--table",
        "model.jaffle_shop.orders",
        "--adapter-option",
        f"manifest={str(manifest)}",
        "--no-notify",
        "--store",
        "rec.db",
    ]
    from store_harness import SqliteStore

    first = cli_runner.invoke(cli, scan_args)
    assert first.exit_code == 0, first.stdout
    with SqliteStore(tmp_path / "rec.db") as db:
        db.decide(
            "dbt", "model.jaffle_shop.orders", column, actor="u", action="keep_alive", reason="hold"
        )
    approved = cli_runner.invoke(
        cli,
        [
            "approve",
            "--table",
            "model.jaffle_shop.orders",
            "--column",
            column,
            "--reason",
            "ok",
            "--store",
            "rec.db",
            "--force",
        ],
    )
    assert approved.exit_code == 0, approved.stdout
    rescanned = cli_runner.invoke(cli, scan_args)
    assert rescanned.exit_code == 0, rescanned.stdout
    assert f"Approval revoked for {_shown(column)}:" in rescanned.stderr
    assert "\x1b" not in rescanned.stdout + rescanned.stderr


@pytest.mark.parametrize("name", HOSTILE_MARKUP)
def test_scan_lineage_reason_escapes_hostile_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner, name: str
) -> None:
    """A hostile lineage-guard reason from a plugin reaches the terminal escaped."""
    from dataprune.adapters import ADAPTER_REGISTRY

    reason = f"reason{name}"

    class _PlugLineage:
        adapter_api_version = 1
        lineage_guard_default = (True, reason)

        def __init__(self, table_name="", **kwargs):
            self.table_name = table_name

        def get_all_columns(self, table):
            from dataprune.adapters.protocols import SchemaColumn

            return [SchemaColumn(name="c_dead", kind=Known("native"))]

        def get_column_usage(self, table, window_days):
            return []

        @classmethod
        def from_options(cls, options, table_name=""):
            return cls(table_name=table_name)

    monkeypatch.setitem(ADAPTER_REGISTRY, "pluglineage", _PlugLineage)
    monkeypatch.chdir(tmp_path)
    result = cli_runner.invoke(
        cli,
        [
            "scan",
            "--adapter",
            "pluglineage",
            "--table",
            "t1",
            "--no-notify",
            "--max-prune-fraction",
            "1.0",
        ],
    )
    assert result.exit_code == 0, result.stdout
    assert f"lineage guard enabled — {_shown(reason)}" in result.stdout
    assert "\x1b" not in result.stdout


def test_scan_manifest_flag_rejected(tmp_path, monkeypatch, cli_runner):
    """--manifest/--catalog are gone; the generic flag is --adapter-option."""
    monkeypatch.chdir(tmp_path)
    # Click's exact "No such option" phrasing differs between 8.1
    # and 8.2; assert the exit code and the option name only.
    result = cli_runner.invoke(
        cli, ["scan", "--adapter", "dbt", "--manifest", "x.json", "--no-notify"]
    )
    assert result.exit_code == 2
    assert "--manifest" in result.stderr
    result = cli_runner.invoke(
        cli, ["scan", "--adapter", "dbt", "--catalog", "x.json", "--no-notify"]
    )
    assert result.exit_code == 2
    assert "--catalog" in result.stderr


def test_evidence_manifest_flag_rejected(tmp_path, monkeypatch, cli_runner):
    """`evidence --manifest` is gone; the generic flag is --adapter-option."""
    # Pins the removal of the `--manifest` alias.
    monkeypatch.chdir(tmp_path)
    result = cli_runner.invoke(
        cli, ["evidence", "--table", "t", "--adapter", "dbt", "--manifest", "x.json"]
    )
    assert result.exit_code == 2
    assert "--manifest" in result.stderr
