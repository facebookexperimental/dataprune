# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Decision commands resolve their store from the config when --store is absent.

Precedence: --store, then DATAPRUNE_STORE, then
``recommendations.path`` from the config (explicit --config, else the
auto-loaded dataprune.yml / dataprune.yml.example, exactly as scan
loads it) — only when ``recommendations.enabled`` is true, the same
condition scan uses — then dataprune.db. Each command prints
where its store path came from, and every success line names the
store it wrote to.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from strict_cli_runner import StrictCliRunner

from dataprune.cli.app import cli


def _invoke(args: list[str]):
    return StrictCliRunner().invoke(cli, args)


def _seed_store(path: Path):
    from store_harness import SqliteStore

    with SqliteStore(str(path)) as db:
        db.propose("duckdb", "orders", "fax_number", schema_fingerprint="fp", run_id="run1")
        db.propose("duckdb", "orders", "legacy_promo_flag", schema_fingerprint="fp", run_id="run1")


def _config_with_store(store: Path) -> str:
    return f"adapter: {{type: duckdb}}\ntable: orders\nstore:\n  path: {store}\n"


def _state(store: Path, column: str) -> str:
    from store_harness import SqliteStore

    with SqliteStore(str(store)) as db:
        rec = db.get("duckdb", "orders", column)
        assert rec is not None
        return rec.state.value


def test_approve_uses_explicit_config_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    store = tmp_path / "custom" / "recs.db"
    store.parent.mkdir()
    _seed_store(store)
    cfg = tmp_path / "my.yml"
    cfg.write_text(_config_with_store(store), encoding="utf-8")
    result = _invoke(
        [
            "approve",
            "--table",
            "orders",
            "--column",
            "fax_number",
            "--reason",
            "unused",
            "--config",
            str(cfg),
        ],
    )
    assert result.exit_code == 0, result.output
    assert f"Store: {store} (config: {cfg})" in result.output
    assert _state(store, "fax_number") == "approved"


def test_approve_uses_autoloaded_config_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    store = tmp_path / "recs.db"
    _seed_store(store)
    (tmp_path / "dataprune.yml").write_text(_config_with_store(store), encoding="utf-8")
    result = _invoke(
        ["approve", "--table", "orders", "--column", "fax_number", "--reason", "unused"],
    )
    assert result.exit_code == 0, result.output
    assert f"Store: {store} (config: dataprune.yml)" in result.output


def test_store_flag_beats_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    config_store = tmp_path / "config.db"
    flag_store = tmp_path / "flag.db"
    _seed_store(config_store)
    _seed_store(flag_store)
    cfg = tmp_path / "my.yml"
    cfg.write_text(_config_with_store(config_store), encoding="utf-8")
    result = _invoke(
        [
            "approve",
            "--table",
            "orders",
            "--column",
            "fax_number",
            "--reason",
            "unused",
            "--config",
            str(cfg),
            "--store",
            str(flag_store),
        ],
    )
    assert result.exit_code == 0, result.output
    assert f"Store: {flag_store} (flag)" in result.output
    assert _state(flag_store, "fax_number") == "approved"
    assert _state(config_store, "fax_number") == "proposed"


def test_env_store_beats_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    config_store = tmp_path / "config.db"
    env_store = tmp_path / "env.db"
    _seed_store(config_store)
    _seed_store(env_store)
    monkeypatch.setenv("DATAPRUNE_STORE", str(env_store))
    cfg = tmp_path / "my.yml"
    cfg.write_text(_config_with_store(config_store), encoding="utf-8")
    result = _invoke(
        [
            "approve",
            "--table",
            "orders",
            "--column",
            "fax_number",
            "--reason",
            "unused",
            "--config",
            str(cfg),
        ],
    )
    assert result.exit_code == 0, result.output
    assert f"Store: {env_store} (environment)" in result.output


def test_reject_and_history_use_config_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    store = tmp_path / "recs.db"
    _seed_store(store)
    cfg = tmp_path / "my.yml"
    cfg.write_text(_config_with_store(store), encoding="utf-8")
    rejected = _invoke(
        [
            "reject",
            "--table",
            "orders",
            "--column",
            "fax_number",
            "--reason",
            "backfill",
            "--config",
            str(cfg),
        ],
    )
    assert rejected.exit_code == 0, rejected.output
    assert f"Store: {store} (config:" in rejected.output
    history = _invoke(
        ["history", "--table", "orders", "--column", "fax_number", "--config", str(cfg)],
    )
    assert history.exit_code == 0, history.output
    assert f"Store: {store} (config:" in history.output
    assert "rejected" in history.output.lower()


def test_reopen_and_keep_use_config_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    store = tmp_path / "recs.db"
    _seed_store(store)
    cfg = tmp_path / "my.yml"
    cfg.write_text(_config_with_store(store), encoding="utf-8")
    approved = _invoke(
        [
            "approve",
            "--table",
            "orders",
            "--column",
            "fax_number",
            "--reason",
            "unused",
            "--config",
            str(cfg),
        ],
    )
    assert approved.exit_code == 0, approved.output
    reopened = _invoke(
        [
            "reopen",
            "--table",
            "orders",
            "--column",
            "fax_number",
            "--reason",
            "recheck",
            "--config",
            str(cfg),
        ],
    )
    assert reopened.exit_code == 0, reopened.output
    assert _state(store, "fax_number") == "proposed"
    kept_on_request = _invoke(
        [
            "hold",
            "add",
            "--table",
            "orders",
            "--column",
            "legacy_promo_flag",
            "--reason",
            "legal hold",
            "--config",
            str(cfg),
        ],
    )
    assert kept_on_request.exit_code == 0, kept_on_request.output
    assert _state(store, "legacy_promo_flag") == "rejected"


def test_hold_remove_with_config_store_lifts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    store = tmp_path / "recs.db"
    _seed_store(store)
    cfg = tmp_path / "my.yml"
    cfg.write_text(_config_with_store(store), encoding="utf-8")
    kept_on_request = _invoke(
        [
            "hold",
            "add",
            "--table",
            "orders",
            "--column",
            "fax_number",
            "--reason",
            "legal hold",
            "--config",
            str(cfg),
        ],
    )
    assert kept_on_request.exit_code == 0, kept_on_request.output
    removed = _invoke(
        [
            "hold",
            "remove",
            "--table",
            "orders",
            "--column",
            "fax_number",
            "--reason",
            "hold over",
            "--config",
            str(cfg),
        ],
    )
    assert removed.exit_code == 0, removed.output
    assert _state(store, "fax_number") == "proposed"


def test_config_without_store_path_falls_back_to_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "dataprune.yml").write_text(
        "adapter: {type: duckdb}\ntable: orders\n", encoding="utf-8"
    )
    result = _invoke(
        ["approve", "--table", "orders", "--column", "fax_number", "--reason", "unused"],
    )
    assert result.exit_code == 2, result.output
    assert "Store: dataprune.db (default)" in result.output
    assert "Store not found" in result.output


def test_config_without_store_falls_back_to_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No store: block means no config store — the default applies."""
    monkeypatch.chdir(tmp_path)
    store = tmp_path / "recs.db"
    _seed_store(store)
    cfg = tmp_path / "my.yml"
    cfg.write_text("adapter: {type: duckdb}\ntable: orders\n", encoding="utf-8")
    result = _invoke(
        [
            "approve",
            "--table",
            "orders",
            "--column",
            "fax_number",
            "--reason",
            "unused",
            "--config",
            str(cfg),
        ],
    )
    assert result.exit_code == 2, result.output
    assert "Store: dataprune.db (default)" in result.output
    assert _state(store, "fax_number") == "proposed"


@pytest.mark.parametrize(
    "source",
    ["flag", "environment", "config", "default"],
)
def test_success_line_names_store_and_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source: str
) -> None:
    monkeypatch.chdir(tmp_path)
    store = tmp_path / "recs.db"
    _seed_store(store)
    args: list[str] = [
        "approve",
        "--table",
        "orders",
        "--column",
        "fax_number",
        "--reason",
        "unused",
    ]
    if source == "flag":
        args += ["--store", str(store)]
        label = f"store={store} (flag)"
    elif source == "environment":
        monkeypatch.setenv("DATAPRUNE_STORE", str(store))
        label = f"store={store} (environment)"
    elif source == "config":
        cfg = tmp_path / "my.yml"
        cfg.write_text(_config_with_store(store), encoding="utf-8")
        args += ["--config", str(cfg)]
        label = f"store={store} (config: {cfg})"
    else:
        # The default store is dataprune.db in the cwd.
        store = tmp_path / "dataprune.db"
        _seed_store(store)
        label = "store=dataprune.db (default)"
    result = _invoke(args)
    assert result.exit_code == 0, result.output
    assert label in result.output


def test_hold_remove_success_line_names_config_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A lift from a config-resolved store labels the success line
    with the config source, not (flag)."""
    monkeypatch.chdir(tmp_path)
    store = tmp_path / "recs.db"
    _seed_store(store)
    cfg = tmp_path / "my.yml"
    cfg.write_text(_config_with_store(store), encoding="utf-8")
    kept_on_request = _invoke(
        [
            "hold",
            "add",
            "--table",
            "orders",
            "--column",
            "fax_number",
            "--reason",
            "legal hold",
            "--config",
            str(cfg),
        ],
    )
    assert kept_on_request.exit_code == 0, kept_on_request.output
    lifted = _invoke(
        [
            "hold",
            "remove",
            "--table",
            "orders",
            "--column",
            "fax_number",
            "--reason",
            "hold over",
            "--config",
            str(cfg),
        ],
    )
    assert lifted.exit_code == 0, lifted.output
    assert "lift recorded for duckdb.orders.fax_number" in lifted.output
    assert f"store={store} (config: {cfg})" in lifted.output
    assert f"store={store} (flag)" not in lifted.output


def test_hold_remove_success_line_names_environment_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A lift from an env-resolved store labels the success line
    with the environment source, not (flag)."""
    monkeypatch.chdir(tmp_path)
    store = tmp_path / "env.db"
    _seed_store(store)
    kept_on_request = _invoke(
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
    assert kept_on_request.exit_code == 0, kept_on_request.output
    monkeypatch.setenv("DATAPRUNE_STORE", str(store))
    lifted = _invoke(
        [
            "hold",
            "remove",
            "--table",
            "orders",
            "--column",
            "fax_number",
            "--reason",
            "hold over",
        ],
    )
    assert lifted.exit_code == 0, lifted.output
    assert "lift recorded for duckdb.orders.fax_number" in lifted.output
    assert f"store={store} (environment)" in lifted.output
    assert f"store={store} (flag)" not in lifted.output
