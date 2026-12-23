# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Offline commands resolve options the same way as scans.

Covers approve and hold add canonicalizing with the database
and schema from a profile, the config block applying only for the
matching adapter, flags beating env, emit and checklist matching
holds with the same defaults, and the no-`--adapter` path of
`hold add` not changing.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest
from helpers import make_run_record, seed_run
from store_harness import SqliteStore

from dataprune.adapters import ADAPTER_REGISTRY
from dataprune.adapters.databricks import DatabricksAdapter
from dataprune.adapters.options import ConnectionProfile, OptionSpec, ResolvedOptions
from dataprune.adapters.snowflake import SnowflakeAdapter
from dataprune.cli.app import cli
from dataprune.cli.config import (
    apply_lineage_guard_default,
    offline_adapter_options,
    offline_options_for,
    resolve_adapter_options,
)
from dataprune.core.config import DataPruneConfig
from dataprune.core.recommendations import RecommendationState
from dataprune.core.runs import compute_evidence_fingerprint, evidence_config_values

DB = "PROF_DB"
SCH = "PROF_SCH"
TABLE = "T"
FQN = f"{DB}.{SCH}.{TABLE}"
COLUMN = "col_a"
SECRET = "s3cr3t-value"

_PROFILE = {"database": DB, "schema": SCH, "account": "ACCT", "user": "u", "password": SECRET}


def _reader(name: str) -> ConnectionProfile:
    if name != "prof":
        raise AssertionError(f"unexpected profile read: {name!r}")
    return ConnectionProfile(name, "~/.snowflake/connections.toml", _PROFILE)


@pytest.fixture
def _snowflake_reader(monkeypatch):
    monkeypatch.setattr(
        SnowflakeAdapter, "read_connection_profile", classmethod(lambda cls, name: _reader(name))
    )
    for var in (
        "SNOWFLAKE_DATABASE",
        "SNOWFLAKE_SCHEMA",
        "SNOWFLAKE_DEFAULT_CONNECTION_NAME",
        "SNOWFLAKE_ACCOUNT",
        "SNOWFLAKE_USER",
        "SNOWFLAKE_PASSWORD",
    ):
        monkeypatch.delenv(var, raising=False)
    yield


def _cfg(**adapter_kwargs) -> DataPruneConfig:
    return DataPruneConfig(adapter={"type": "snowflake", **adapter_kwargs})


def test_offline_adapter_options_accepts_connection() -> None:
    assert offline_adapter_options("approve", ("connection=prof",)) == {"connection": "prof"}
    assert offline_adapter_options("approve", ("database=DB", "schema=SCH", "connection=prof")) == {
        "database": "DB",
        "schema": "SCH",
        "connection": "prof",
    }
    with pytest.raises(Exception, match="only database=, schema= and connection= apply"):
        offline_adapter_options("approve", ("warehouse=WH",))


def test_offline_adapter_options_accepts_declared_matcher_inputs(monkeypatch) -> None:
    """An adapter's declared matcher inputs (either spelling) apply offline."""
    import dataprune.cli.config as config_mod
    from dataprune.adapters.options import OptionSpec

    specs = (
        OptionSpec(key="alias_file", matcher_input=True),
        OptionSpec(key="catalog", matcher_input=True, offline_key="database"),
    )
    monkeypatch.setattr(config_mod, "adapter_option_specs", lambda name: specs)
    assert offline_adapter_options("approve", ("alias_file=a.yml",), adapter_name="fake") == {
        "alias_file": "a.yml"
    }
    assert offline_adapter_options("approve", ("database=DB",), adapter_name="fake") == {
        "database": "DB"
    }
    with pytest.raises(Exception, match="offline options apply to approve"):
        offline_adapter_options("approve", ("warehouse=WH",), adapter_name="fake")


def test_matcher_options_resolve_declared_inputs_either_spelling(monkeypatch) -> None:
    """A matcher's declared inputs resolve from either option spelling."""
    import dataprune.core.keep_alive.holds as holds_mod
    from dataprune.adapters.options import OptionSpec
    from dataprune.core.keep_alive.holds import matcher_options_for_adapter

    specs = (
        OptionSpec(key="alias_file", matcher_input=True),
        OptionSpec(key="catalog", matcher_input=True, offline_key="database"),
    )
    monkeypatch.setattr(holds_mod, "adapter_option_specs", lambda name: specs)
    assert matcher_options_for_adapter("fake", {"alias_file": "a.yml", "database": "DB"}) == {
        "alias_file": "a.yml",
        "database": "DB",
    }
    assert matcher_options_for_adapter("fake", {"unrelated": "x"}) is None


def test_offline_precedence(_snowflake_reader, monkeypatch) -> None:
    cfg = _cfg(connection="prof")
    # Profile only.
    assert offline_options_for(
        "snowflake", flags={}, cfg=cfg, config_label="dataprune.yml", explicit_adapter=True
    ) == {
        "database": DB,
        "schema": SCH,
    }
    # Config beats profile.
    cfg = _cfg(connection="prof", database="CFG_DB")
    assert offline_options_for(
        "snowflake", flags={}, cfg=cfg, config_label="dataprune.yml", explicit_adapter=True
    ) == {
        "database": "CFG_DB",
        "schema": SCH,
    }
    # Env beats config.
    monkeypatch.setenv("SNOWFLAKE_DATABASE", "ENV_DB")
    assert offline_options_for(
        "snowflake", flags={}, cfg=cfg, config_label="dataprune.yml", explicit_adapter=True
    ) == {
        "database": "ENV_DB",
        "schema": SCH,
    }
    # Flag beats env.
    assert offline_options_for(
        "snowflake",
        flags={"database": "FLAG_DB"},
        cfg=cfg,
        config_label="dataprune.yml",
        explicit_adapter=True,
    ) == {"database": "FLAG_DB", "schema": SCH}
    # Nothing anywhere: present None, no fallback.
    monkeypatch.delenv("SNOWFLAKE_DATABASE")
    cfg = _cfg()
    assert offline_options_for(
        "snowflake", flags={}, cfg=cfg, config_label="dataprune.yml", explicit_adapter=True
    ) == {
        "database": None,
        "schema": None,
    }


def test_offline_config_block_only_for_matching_adapter(_snowflake_reader) -> None:
    cfg = _cfg(connection="prof", database="CFG_DB")
    # The block types snowflake; a duckdb command gets nothing from it.
    assert (
        offline_options_for(
            "duckdb", flags={}, cfg=cfg, config_label="dataprune.yml", explicit_adapter=True
        )
        == {}
    )


def test_offline_untyped_block_needs_explicit_adapter(_snowflake_reader) -> None:
    # An untyped block applies only when --adapter names the adapter.
    cfg = DataPruneConfig(adapter={"connection": "prof", "database": "CFG_DB"})
    assert offline_options_for(
        "snowflake", flags={}, cfg=cfg, config_label="dataprune.yml", explicit_adapter=True
    ) == {"database": "CFG_DB", "schema": SCH}
    assert offline_options_for(
        "snowflake", flags={}, cfg=cfg, config_label="dataprune.yml", explicit_adapter=False
    ) == {"database": None, "schema": None}


def _seed(store_path: Path) -> None:
    record = make_run_record(
        ["col_a"],
        table=FQN,
        adapter="snowflake",
        run_id="run1",
    )
    seed_run(store_path, record)


def _write_config(tmp_path: Path, block: str) -> Path:
    cfg_path = tmp_path / "dataprune.yml"
    cfg_path.write_text(
        f"adapter:\n{block}\nstore:\n  path: {tmp_path / 'dataprune.db'}\n",
        encoding="utf-8",
    )
    return cfg_path


def test_approve_canonicalizes_with_profile_defaults(
    tmp_path: Path, monkeypatch, _snowflake_reader, cli_runner
) -> None:
    monkeypatch.chdir(tmp_path)
    store_path = tmp_path / "dataprune.db"
    _seed(store_path)
    cfg_path = _write_config(tmp_path, "  type: snowflake\n  connection: prof")
    result = cli_runner.invoke(
        cli,
        [
            "approve",
            "--table",
            TABLE,
            "--column",
            COLUMN,
            "--adapter",
            "snowflake",
            "--store",
            str(store_path),
            "--config",
            str(cfg_path),
            "--reason",
            "retired",
        ],
    )
    assert result.exit_code == 0, result.stdout + result.stderr
    store = SqliteStore(store_path, read_only=True)
    try:
        rec = store.get("snowflake", FQN, COLUMN)
    finally:
        store.close()
    assert rec is not None
    assert rec.state == RecommendationState.APPROVED


def _events(store_path: Path) -> list:
    store = SqliteStore(store_path, read_only=True)
    try:
        return store.events("snowflake", FQN, COLUMN)
    finally:
        store.close()


def _refused_connection_option(cli_runner, args: list[str]) -> None:
    result = cli_runner.invoke(cli, args)
    assert result.exit_code == 2, result.output
    assert "--adapter-option connection= needs --adapter" in result.stderr


def test_approve_connection_option_without_adapter_is_refused(
    tmp_path: Path, monkeypatch, cli_runner
) -> None:
    monkeypatch.chdir(tmp_path)
    store_path = tmp_path / "dataprune.db"
    _seed(store_path)
    before = _events(store_path)
    _refused_connection_option(
        cli_runner,
        [
            "approve",
            "--table",
            TABLE,
            "--column",
            COLUMN,
            "--reason",
            "owner confirmed",
            "--store",
            str(store_path),
            "--adapter-option",
            "connection=prof",
        ],
    )
    assert _events(store_path) == before


def test_reject_connection_option_without_adapter_is_refused(
    tmp_path: Path, monkeypatch, cli_runner
) -> None:
    monkeypatch.chdir(tmp_path)
    store_path = tmp_path / "dataprune.db"
    _seed(store_path)
    before = _events(store_path)
    _refused_connection_option(
        cli_runner,
        [
            "reject",
            "--table",
            TABLE,
            "--column",
            COLUMN,
            "--reason",
            "still needed",
            "--store",
            str(store_path),
            "--adapter-option",
            "connection=prof",
        ],
    )
    assert _events(store_path) == before


def test_emit_ignores_stale_profile_name(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """Emit never reads profiles: a stale profile name cannot break it."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SNOWFLAKE_DEFAULT_CONNECTION_NAME", "missing-profile")
    store_path = tmp_path / "dataprune.db"
    _seed(store_path)
    with SqliteStore(store_path) as db:
        db.decide("snowflake", FQN, COLUMN, actor="u", action="approve", reason="ok")
        db.decide(
            "snowflake",
            FQN,
            COLUMN,
            actor="u",
            action="keep_alive",
            reason="hold",
            expires_at="2099-01-01",
        )
    cfg_path = _write_config(tmp_path, f"  type: snowflake\n  database: {DB}\n  schema: {SCH}")
    emit_out = cli_runner.invoke(
        cli, ["emit", "--format", "ddl", "--store", str(store_path), "--config", str(cfg_path)]
    )
    assert emit_out.exit_code == 1, emit_out.stdout + emit_out.stderr
    assert "Traceback" not in emit_out.stdout
    assert "Traceback" not in emit_out.stderr
    assert "missing-profile" not in emit_out.stdout
    assert "missing-profile" not in emit_out.stderr
    checklist_out = cli_runner.invoke(
        cli, ["checklist", "--store", str(store_path), "--config", str(cfg_path)]
    )
    assert f"> Withheld {COLUMN}:" in checklist_out.stdout


def test_databricks_offline_database_flag_maps_to_catalog() -> None:
    """Offline `database=` maps to the Databricks `catalog` spec."""
    # The flag key is the offline key; the spec key is catalog.
    cfg = DataPruneConfig(adapter={"type": "databricks"})
    assert offline_options_for(
        "databricks",
        flags={"database": "main", "schema": "demo"},
        cfg=cfg,
        config_label="dataprune.yml",
        explicit_adapter=True,
    ) == {"database": "main", "schema": "demo"}


def test_databricks_evidence_reuse_uses_offline_values(
    tmp_path: Path, monkeypatch, cli_runner
) -> None:
    """Evidence reuse canonicalizes with the offline values (catalog -> database)."""
    monkeypatch.chdir(tmp_path)
    for var in (
        "DATABRICKS_SERVER_HOSTNAME",
        "DATABRICKS_HTTP_PATH",
        "DATABRICKS_TOKEN",
        "DATABRICKS_CATALOG",
        "DATABRICKS_SCHEMA",
        "DATABRICKS_CONFIG_PROFILE",
        "DATABRICKS_CONFIG_FILE",
        "DATABRICKS_AUTH_TYPE",
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("DATABRICKS_SERVER_HOSTNAME", "example.cloud.databricks.com")
    monkeypatch.setenv("DATABRICKS_HTTP_PATH", "/sql/1.0/warehouses/abc123")
    monkeypatch.setenv("DATABRICKS_TOKEN", "tok")
    monkeypatch.setitem(ADAPTER_REGISTRY, "databricks", DatabricksAdapter)
    cfg = DataPruneConfig(adapter={"type": "databricks"}, table="T")
    # The lineage default applies before hashing, the way the scan and reuse do.
    cfg, _, _, _ = apply_lineage_guard_default(cfg, "databricks")
    resolved = resolve_adapter_options(
        "databricks",
        flags={"catalog": "CAT", "schema": "SCH"},
        cfg=cfg,
        config_label="dataprune.yml",
    )
    assert isinstance(resolved, ResolvedOptions)
    fingerprint = compute_evidence_fingerprint(
        adapter="databricks",
        table="cat.sch.t",
        adapter_options=resolved.fingerprint_values(),
        config_values=evidence_config_values(cfg.to_dict()),
    )
    record = make_run_record(
        ["col_a"],
        table="cat.sch.t",
        adapter="databricks",
        run_id="run1",
        recorded_at=datetime.now(UTC).isoformat(),
        evidence_fingerprint=fingerprint,
    )
    seed_run(tmp_path / "dataprune.db", record)
    cfg_path = tmp_path / "dataprune.yml"
    cfg_path.write_text(
        "adapter:\n  type: databricks\ntable: T\nstore:\n  path: dataprune.db\n", encoding="utf-8"
    )
    result = cli_runner.invoke(
        cli,
        [
            "evidence",
            "--table",
            "T",
            "--adapter",
            "databricks",
            "--config",
            str(cfg_path),
            "--adapter-option",
            "catalog=CAT",
            "--adapter-option",
            "schema=SCH",
        ],
    )
    assert result.exit_code == 0, result.stdout + result.stderr
    assert "Reused evidence" in result.stdout


def _refused_dbt_adapter_option(cli_runner, args: list[str]) -> None:
    result = cli_runner.invoke(cli, args)
    assert result.exit_code == 2, result.output
    assert "adapter 'dbt' does not accept --adapter-option (got: database)" in result.stderr
    assert "Valid:" not in result.output


def test_approve_dbt_adapter_option_is_refused(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """dbt options are scan-only: approve refuses them without listing them."""
    monkeypatch.chdir(tmp_path)
    store_path = tmp_path / "dataprune.db"
    _seed(store_path)
    before = _events(store_path)
    _refused_dbt_adapter_option(
        cli_runner,
        [
            "approve",
            "--adapter",
            "dbt",
            "--table",
            TABLE,
            "--column",
            COLUMN,
            "--reason",
            "owner confirmed",
            "--store",
            str(store_path),
            "--adapter-option",
            "database=X",
        ],
    )
    assert _events(store_path) == before


def test_reject_dbt_adapter_option_is_refused(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """dbt options are scan-only: reject refuses them without listing them."""
    monkeypatch.chdir(tmp_path)
    store_path = tmp_path / "dataprune.db"
    _seed(store_path)
    before = _events(store_path)
    _refused_dbt_adapter_option(
        cli_runner,
        [
            "reject",
            "--adapter",
            "dbt",
            "--table",
            TABLE,
            "--column",
            COLUMN,
            "--reason",
            "still needed",
            "--store",
            str(store_path),
            "--adapter-option",
            "database=X",
        ],
    )
    assert _events(store_path) == before


def test_hold_add_dbt_adapter_option_is_refused(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """dbt options are scan-only: hold add refuses them too."""
    monkeypatch.chdir(tmp_path)
    store_path = tmp_path / "dataprune.db"
    _seed(store_path)
    _refused_dbt_adapter_option(
        cli_runner,
        [
            "hold",
            "add",
            "--adapter",
            "dbt",
            "--table",
            TABLE,
            "--column",
            COLUMN,
            "--reason",
            "needed",
            "--store",
            str(store_path),
            "--adapter-option",
            "database=X",
        ],
    )
    assert not (tmp_path / "holds.json").exists()


class _FakeOfflineAdapter:
    """Spec adapter with an offline hook but no database spec."""

    option_specs = (OptionSpec(key="catalog"),)

    @classmethod
    def canonical_table_offline(cls, table, options=None):
        return table


def test_offline_undeclared_flag_for_accepting_adapter_is_unknown_option(
    tmp_path: Path, monkeypatch, cli_runner
) -> None:
    """An accepting adapter validates every flag: an undeclared one errors, unrecorded."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(ADAPTER_REGISTRY, "fake", _FakeOfflineAdapter)
    store_path = tmp_path / "dataprune.db"
    _seed(store_path)
    before = _events(store_path)
    result = cli_runner.invoke(
        cli,
        [
            "approve",
            "--adapter",
            "fake",
            "--table",
            TABLE,
            "--column",
            COLUMN,
            "--reason",
            "owner confirmed",
            "--store",
            str(store_path),
            "--adapter-option",
            "database=X",
        ],
    )
    assert result.exit_code == 2, result.stdout + result.stderr
    assert "Unknown" in result.stderr
    assert "option(s): database" in result.stderr
    assert _events(store_path) == before
