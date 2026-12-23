# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""One store resolver for every command.

Precedence everywhere: flag (``--store``, alias
``--store``), then ``DATAPRUNE_STORE``, then
``recommendations.path`` from the config (only when
``recommendations.enabled``), then that command's default. Each test
here exercises resolution (env/config), so it fails if a command
bypasses the resolver.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from helpers import make_approved_store, make_run_record
from store_harness import SqliteStore

from dataprune.cli.app import cli


def _seed_store(path: Path) -> None:
    with SqliteStore(str(path)) as db:
        db.propose("duckdb", "orders", "fax_number", schema_fingerprint="fp", run_id="run1")
        db.propose("duckdb", "orders", "legacy_promo_flag", schema_fingerprint="fp", run_id="run1")


def _config_with_store(store: Path) -> str:
    # No table: scan uses its default table (synthetic_wide_table).
    return f"adapter: {{type: duckdb}}\nstore:\n  path: {store}\n"


def _proposals(store: Path, table: str) -> list:
    with SqliteStore(str(store)) as db:
        return db.list(table=table)


def _scan_args() -> list[str]:
    return [
        "scan",
        "--adapter",
        "duckdb",
        "--no-notify",
        "--max-prune-fraction",
        "1",
    ]


def _seed_run(path: Path, store_path: Path | None = None) -> None:
    """Seed the run record into the store (rec.db by default)."""
    from helpers import seed_run

    record = make_run_record(["a"], table="t", run_id="run1")
    seed_run(store_path or path / "rec.db", record)


# --- scan ---


def test_scan_uses_env_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner) -> None:
    monkeypatch.chdir(tmp_path)
    store = tmp_path / "env.db"
    monkeypatch.setenv("DATAPRUNE_STORE", str(store))
    out = cli_runner.invoke(cli, _scan_args())
    assert out.exit_code == 0, out.stdout + out.stderr
    assert f"Store: {store} (environment; will be created)" in out.stdout
    assert _proposals(store, "synthetic_wide_table")


def test_scan_uses_config_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    monkeypatch.chdir(tmp_path)
    store = tmp_path / "cfg.db"
    (tmp_path / "dataprune.yml").write_text(_config_with_store(store), encoding="utf-8")
    out = cli_runner.invoke(cli, _scan_args())
    assert out.exit_code == 0, out.stdout + out.stderr
    assert f"Store: {store} (config: dataprune.yml; will be created)" in out.stdout
    assert _proposals(store, "synthetic_wide_table")


def test_scan_expands_tilde_store_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    # A leading ~/ expands to the home directory on every layer, so a
    # pasted ~/… works and nothing ever creates a literal ./~ store.
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    (tmp_path / "dataprune.yml").write_text(
        "adapter: {type: duckdb}\nstore:\n  path: ~/cfg.db\n", encoding="utf-8"
    )
    out = cli_runner.invoke(cli, _scan_args() + ["--store", "~/flag.db"])
    assert out.exit_code == 0, out.stdout + out.stderr
    assert "Store: ~/flag.db (flag; will be created)" in out.stdout
    assert _proposals(tmp_path / "flag.db", "synthetic_wide_table")
    assert not (tmp_path / "~").exists()


def test_scan_expands_tilde_store_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATAPRUNE_STORE", "~/env.db")
    out = cli_runner.invoke(cli, _scan_args())
    assert out.exit_code == 0, out.stdout + out.stderr
    assert "Store: ~/env.db (environment; will be created)" in out.stdout
    assert _proposals(tmp_path / "env.db", "synthetic_wide_table")
    assert not (tmp_path / "~").exists()


def test_scan_expands_tilde_store_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    (tmp_path / "dataprune.yml").write_text(
        "adapter: {type: duckdb}\nstore:\n  path: ~/cfg.db\n", encoding="utf-8"
    )
    out = cli_runner.invoke(cli, _scan_args())
    assert out.exit_code == 0, out.stdout + out.stderr
    assert "Store: ~/cfg.db (config: dataprune.yml; will be created)" in out.stdout
    assert _proposals(tmp_path / "cfg.db", "synthetic_wide_table")
    assert not (tmp_path / "~").exists()


def test_scan_refuses_tilde_user_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    # A path naming another user's home is refused, never created.
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    out = cli_runner.invoke(cli, _scan_args() + ["--store", "~other/db.db"])
    assert out.exit_code != 0, out.stdout + out.stderr
    assert "another user's home" in out.stdout + out.stderr
    assert not (tmp_path / "~other").exists()
    assert not (tmp_path / "~").exists()


def test_scan_flag_beats_env_and_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    monkeypatch.chdir(tmp_path)
    flag_store, env_store, cfg_store = (tmp_path / n for n in ("flag.db", "env.db", "cfg.db"))
    monkeypatch.setenv("DATAPRUNE_STORE", str(env_store))
    (tmp_path / "dataprune.yml").write_text(_config_with_store(cfg_store), encoding="utf-8")
    out = cli_runner.invoke(cli, _scan_args() + ["--store", str(flag_store)])
    assert out.exit_code == 0, out.stdout + out.stderr
    assert f"Store: {flag_store} (flag; will be created)" in out.stdout
    assert _proposals(flag_store, "synthetic_wide_table")
    assert not env_store.exists() and not cfg_store.exists()


def test_scan_env_beats_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner) -> None:
    monkeypatch.chdir(tmp_path)
    env_store, cfg_store = tmp_path / "env.db", tmp_path / "cfg.db"
    monkeypatch.setenv("DATAPRUNE_STORE", str(env_store))
    (tmp_path / "dataprune.yml").write_text(_config_with_store(cfg_store), encoding="utf-8")
    out = cli_runner.invoke(cli, _scan_args())
    assert out.exit_code == 0, out.stdout + out.stderr
    assert f"Store: {env_store} (environment; will be created)" in out.stdout
    assert not cfg_store.exists()


def test_scan_ignores_config_without_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    monkeypatch.chdir(tmp_path)
    store = tmp_path / "cfg.db"
    (tmp_path / "dataprune.yml").write_text(
        "adapter: {type: duckdb}\ntable: orders\n",
        encoding="utf-8",
    )
    out = cli_runner.invoke(cli, _scan_args())
    assert out.exit_code == 0, out.stdout + out.stderr
    assert "Store: not enabled" in out.stdout
    assert not store.exists()


def test_scan_with_nothing_resolved_proposes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    monkeypatch.chdir(tmp_path)
    out = cli_runner.invoke(cli, _scan_args())
    assert out.exit_code == 0, out.stdout + out.stderr
    assert "Store: not enabled" in out.stdout
    assert not (tmp_path / "dataprune.db").exists()


def test_scan_accepts_store_alias(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    monkeypatch.chdir(tmp_path)
    store = tmp_path / "alias.db"
    out = cli_runner.invoke(cli, _scan_args() + ["--store", str(store)])
    assert out.exit_code == 0, out.stdout + out.stderr
    assert f"Store: {store} (flag; will be created)" in out.stdout
    assert _proposals(store, "synthetic_wide_table")


# --- emit ---


def test_emit_uses_env_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner) -> None:
    monkeypatch.chdir(tmp_path)
    _seed_run(tmp_path)
    store = make_approved_store(tmp_path, table="t", column="a")
    monkeypatch.setenv("DATAPRUNE_STORE", str(store))
    out = cli_runner.invoke(cli, ["emit", "--format", "ddl"])
    assert out.exit_code == 0, out.stdout + out.stderr
    assert "DROP COLUMN" in out.stdout
    assert f"Store: {store} (environment)" in out.stderr


def test_emit_uses_config_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    monkeypatch.chdir(tmp_path)
    _seed_run(tmp_path)
    store = make_approved_store(tmp_path, table="t", column="a")
    (tmp_path / "dataprune.yml").write_text(_config_with_store(store), encoding="utf-8")
    out = cli_runner.invoke(cli, ["emit", "--format", "ddl"])
    assert out.exit_code == 0, out.stdout + out.stderr
    assert "DROP COLUMN" in out.stdout
    assert f"Store: {store} (config: dataprune.yml)" in out.stderr


def test_emit_flag_beats_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner) -> None:
    monkeypatch.chdir(tmp_path)
    _seed_run(tmp_path)
    flag_store = make_approved_store(tmp_path, table="t", column="a")
    env_store = tmp_path / "env.db"
    _seed_store(env_store)
    monkeypatch.setenv("DATAPRUNE_STORE", str(env_store))
    out = cli_runner.invoke(
        cli,
        [
            "emit",
            "--format",
            "ddl",
            "--store",
            str(flag_store),
        ],
    )
    assert out.exit_code == 0, out.stdout + out.stderr
    assert "DROP COLUMN" in out.stdout
    assert "Store:" not in out.stderr


def test_emit_refuses_with_no_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    monkeypatch.chdir(tmp_path)
    out = cli_runner.invoke(cli, ["emit", "--format", "ddl"])
    assert out.exit_code == 2, out.stdout + out.stderr
    assert out.stdout == ""
    assert "emit requires a store" in out.stderr


def test_emit_include_emitted_uses_resolved_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    monkeypatch.chdir(tmp_path)
    out = cli_runner.invoke(
        cli,
        ["emit", "--format", "ddl", "--include-emitted"],
    )
    assert out.exit_code == 2, out.stdout + out.stderr
    assert "--include-emitted requires a store" in out.stderr
    _seed_run(tmp_path)
    store = make_approved_store(tmp_path, table="t", column="a")
    monkeypatch.setenv("DATAPRUNE_STORE", str(store))
    out = cli_runner.invoke(
        cli,
        ["emit", "--format", "ddl", "--include-emitted"],
    )
    assert out.exit_code == 0, out.stdout + out.stderr


def test_emit_accepts_store_alias(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    monkeypatch.chdir(tmp_path)
    _seed_run(tmp_path)
    store = make_approved_store(tmp_path, table="t", column="a")
    out = cli_runner.invoke(
        cli,
        ["emit", "--format", "ddl", "--store", str(store)],
    )
    assert out.exit_code == 0, out.stdout + out.stderr
    assert "DROP COLUMN" in out.stdout


# --- checklist ---


def test_checklist_uses_env_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    monkeypatch.chdir(tmp_path)
    _seed_run(tmp_path)
    store = make_approved_store(tmp_path, table="t", column="a")
    monkeypatch.setenv("DATAPRUNE_STORE", str(store))
    out = cli_runner.invoke(cli, ["checklist"])
    assert out.exit_code == 0, out.stdout + out.stderr
    assert "## Withheld Pending Approval" not in out.stdout
    assert f"Store: {store} (environment)" in out.stderr


def test_checklist_uses_config_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    monkeypatch.chdir(tmp_path)
    _seed_run(tmp_path)
    store = make_approved_store(tmp_path, table="t", column="a")
    (tmp_path / "dataprune.yml").write_text(_config_with_store(store), encoding="utf-8")
    out = cli_runner.invoke(cli, ["checklist"])
    assert out.exit_code == 0, out.stdout + out.stderr
    assert "## Withheld Pending Approval" not in out.stdout
    assert f"Store: {store} (config: dataprune.yml)" in out.stderr


def test_checklist_accepts_store_alias(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    monkeypatch.chdir(tmp_path)
    _seed_run(tmp_path)
    store = make_approved_store(tmp_path, table="t", column="a")
    out = cli_runner.invoke(cli, ["checklist", "--store", str(store)])
    assert out.exit_code == 0, out.stdout + out.stderr
    assert "## Withheld Pending Approval" not in out.stdout


# --- evidence ---


def test_evidence_uses_env_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    monkeypatch.chdir(tmp_path)
    store = tmp_path / "env.db"
    _seed_store(store)
    monkeypatch.setenv("DATAPRUNE_STORE", str(store))
    out = cli_runner.invoke(
        cli, ["evidence", "--table", "synthetic_wide_table", "--max-prune-fraction", "1"]
    )
    assert out.exit_code == 0, out.stdout + out.stderr
    assert f"Store: {store} (environment;" in out.stdout


def test_evidence_accepts_store_alias(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    monkeypatch.chdir(tmp_path)
    store = tmp_path / "alias.db"
    out = cli_runner.invoke(
        cli,
        [
            "evidence",
            "--table",
            "synthetic_wide_table",
            "--store",
            str(store),
            "--max-prune-fraction",
            "1",
        ],
    )
    assert out.exit_code == 0, out.stdout + out.stderr
    assert f"Store: {store} (flag;" in out.stdout


# --- decision / read commands: aliases, blank env ---


def test_approve_accepts_store_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    monkeypatch.chdir(tmp_path)
    store = tmp_path / "recs.db"
    _seed_store(store)
    out = cli_runner.invoke(
        cli,
        [
            "approve",
            "--table",
            "orders",
            "--column",
            "fax_number",
            "--reason",
            "unused",
            "--store",
            str(store),
        ],
    )
    assert out.exit_code == 0, out.stdout + out.stderr
    assert f"store={store} (flag)" in out.stdout


def test_history_accepts_store_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    monkeypatch.chdir(tmp_path)
    store = tmp_path / "recs.db"
    _seed_store(store)
    out = cli_runner.invoke(
        cli,
        [
            "history",
            "--table",
            "orders",
            "--column",
            "fax_number",
            "--store",
            str(store),
        ],
    )
    assert out.exit_code == 0, out.stdout + out.stderr
    assert f"Store: {store} (flag)" in out.stdout


def test_hold_remove_accepts_store_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    monkeypatch.chdir(tmp_path)
    store = tmp_path / "recs.db"
    _seed_store(store)
    kept_on_request = cli_runner.invoke(
        cli,
        [
            "hold",
            "add",
            "--table",
            "orders",
            "--column",
            "fax_number",
            "--reason",
            "legal hold",
            "--store",
            str(store),
        ],
    )
    assert kept_on_request.exit_code == 0, kept_on_request.stdout + kept_on_request.stderr
    removed = cli_runner.invoke(
        cli,
        [
            "hold",
            "remove",
            "--table",
            "orders",
            "--column",
            "fax_number",
            "--reason",
            "hold over",
            "--store",
            str(store),
        ],
    )
    assert removed.exit_code == 0, removed.stdout + removed.stderr
    with SqliteStore(str(store)) as db:
        rec = db.get("duckdb", "orders", "fax_number")
        assert rec is not None and rec.state.value == "proposed"


@pytest.mark.parametrize("blank", ["", "   "])
def test_blank_env_is_unset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner, blank: str
) -> None:
    monkeypatch.chdir(tmp_path)
    store = tmp_path / "cfg.db"
    _seed_store(store)
    (tmp_path / "dataprune.yml").write_text(_config_with_store(store), encoding="utf-8")
    monkeypatch.setenv("DATAPRUNE_STORE", blank)
    out = cli_runner.invoke(
        cli, ["approve", "--table", "orders", "--column", "fax_number", "--reason", "unused"]
    )
    assert out.exit_code == 0, out.stdout + out.stderr
    assert f"Store: {store} (config: dataprune.yml)" in out.stdout


# --- split-store prevention: one env store for scan, approve, emit ---


def test_flagless_scan_approve_emit_share_env_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATAPRUNE_ACTOR", "tester")
    store = tmp_path / "shared.db"
    monkeypatch.setenv("DATAPRUNE_STORE", str(store))
    # One store: the flagless scan uses the env store, shared with approve/emit.
    scanned = cli_runner.invoke(cli, _scan_args())
    assert scanned.exit_code == 0, scanned.stdout + scanned.stderr
    prunes = [
        r for r in _proposals(store, "synthetic_wide_table") if (r.scan_verdict or "") == "prune"
    ]
    assert prunes
    approved = cli_runner.invoke(
        cli,
        [
            "approve",
            "--table",
            "synthetic_wide_table",
            "--column",
            prunes[0].column,
            "--reason",
            "unused",
        ],
    )
    assert approved.exit_code == 0, approved.stdout + approved.stderr
    assert f"store={store} (environment)" in approved.stdout
    # Emit's half uses a clean record: the synthetic scan's record
    # carries unevaluated guards, so emit refuses it by design.
    _seed_run(tmp_path, store_path=store)
    with SqliteStore(str(store)) as db:
        db.propose("duckdb", "t", "a", schema_fingerprint="fp", run_id="run1")
    clean_approved = cli_runner.invoke(
        cli, ["approve", "--table", "t", "--column", "a", "--reason", "unused"]
    )
    assert clean_approved.exit_code == 0, clean_approved.stdout + clean_approved.stderr
    emitted = cli_runner.invoke(cli, ["emit", "--format", "ddl", "--table", "t"])
    assert emitted.exit_code == 0, emitted.stdout + emitted.stderr
    assert "DROP COLUMN" in emitted.stdout
    assert '"a"' in emitted.stdout
    assert f"Store: {store} (environment)" in emitted.stderr
    assert not (tmp_path / "dataprune.db").exists()


# --- hold add: no store means a hold without a recorded decision, even with env/config ---


def test_old_flag_beside_new_flag_is_unknown_option(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    monkeypatch.chdir(tmp_path)
    first, second = tmp_path / "a.db", tmp_path / "b.db"
    _seed_store(first)
    _seed_store(second)
    out = cli_runner.invoke(
        cli,
        [
            "approve",
            "--table",
            "orders",
            "--column",
            "fax_number",
            "--reason",
            "unused",
            "--store",
            str(first),
            "--recommendation-store",
            str(second),
        ],
    )
    assert out.exit_code == 2, out.stdout + out.stderr
    assert "No such option" in out.stdout + out.stderr
    for store in (first, second):
        with SqliteStore(str(store)) as db:
            rec = db.get("duckdb", "orders", "fax_number")
            assert rec is not None and rec.state.value == "proposed"


def test_same_store_given_twice_is_fine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    monkeypatch.chdir(tmp_path)
    store = tmp_path / "recs.db"
    _seed_store(store)
    out = cli_runner.invoke(
        cli,
        [
            "approve",
            "--table",
            "orders",
            "--column",
            "fax_number",
            "--reason",
            "unused",
            "--store",
            str(store),
            "--store",
            str(store),
        ],
    )
    assert out.exit_code == 0, out.stdout + out.stderr
    assert f"store={store} (flag)" in out.stdout


@pytest.mark.parametrize("blank", ["", "   "])
def test_blank_flag_falls_through_to_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner, blank: str
) -> None:
    monkeypatch.chdir(tmp_path)
    store = tmp_path / "env.db"
    _seed_store(store)
    monkeypatch.setenv("DATAPRUNE_STORE", str(store))
    out = cli_runner.invoke(
        cli,
        [
            "approve",
            "--table",
            "orders",
            "--column",
            "fax_number",
            "--reason",
            "unused",
            "--store",
            blank,
        ],
    )
    assert out.exit_code == 0, out.stdout + out.stderr
    assert f"Store: {store} (environment)" in out.stdout


@pytest.mark.parametrize("blank", ["", "   "])
def test_blank_flag_falls_through_to_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner, blank: str
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("DATAPRUNE_STORE", raising=False)
    out = cli_runner.invoke(
        cli,
        [
            "approve",
            "--table",
            "orders",
            "--column",
            "fax_number",
            "--reason",
            "unused",
            "--store",
            blank,
        ],
    )
    assert out.exit_code == 2, out.stdout + out.stderr
    assert "Store: dataprune.db (default)" in out.stdout


def test_flag_does_not_beat_malformed_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    monkeypatch.chdir(tmp_path)
    store = tmp_path / "recs.db"
    _seed_store(store)
    (tmp_path / "dataprune.yml").write_text("store: [unclosed\n", encoding="utf-8")
    out = cli_runner.invoke(
        cli,
        [
            "approve",
            "--table",
            "orders",
            "--column",
            "fax_number",
            "--reason",
            "unused",
            "--store",
            str(store),
        ],
    )
    assert out.exit_code == 2, out.stdout + out.stderr
    assert "could not be parsed" in out.stdout + out.stderr
    assert "Traceback" not in out.stdout + out.stderr
    with SqliteStore(str(store)) as db:
        rec = db.get("duckdb", "orders", "fax_number")
        assert rec is not None and rec.state.value == "proposed"
