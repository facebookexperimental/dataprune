# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""The adapter block in dataprune.yml: type, connection, option overrides.

Covers the block shape (the string form is refused, a bool value is
refused), resolution through the composition root (block options reach
the adapter with source config; env beats config; flag beats env), the
refusal paths (secret, steering, a block typed for another adapter, an
adapter that takes no options), dbt reading the block under its flags,
and evidence reuse hashing the same resolved values as the scan.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import pytest
from helpers import TESTS_DIR
from store_harness import SqliteStore

from dataprune.adapters import ADAPTER_REGISTRY
from dataprune.adapters.databricks import DatabricksAdapter
from dataprune.adapters.options import (
    ConnectionProfile,
    OptionSpec,
    ResolvedOptions,
    resolve_options,
)
from dataprune.cli.app import build_adapter, cli
from dataprune.cli.config import (
    refuse_adapter_block_mismatch,
    resolve_adapter_options,
)
from dataprune.core.config import AdapterConfig, DataPruneConfig
from dataprune.core.models import ColumnMetadata, EvidenceCard, FunnelStage, PipelineResult, Verdict
from dataprune.core.runs import RunRecord, compute_evidence_fingerprint, evidence_config_values

ROOT = TESTS_DIR.parent
SECRET = "s3cr3t-value"

_FAKE_PROFILES = {
    "prof": {"warehouse": "PROF_WH", "password": SECRET, "database": "PROF_DB"},
}


def _fake_specs() -> tuple[OptionSpec, ...]:
    return (
        OptionSpec(key="connection", env=("FAKE_CONNECTION",), flag=True, config=True),
        OptionSpec(
            key="account",
            env=("FAKE_ACCOUNT",),
            profile_key="account",
            flag=True,
            config=False,
        ),
        OptionSpec(
            key="warehouse",
            env=("FAKE_WAREHOUSE",),
            profile_key="warehouse",
            flag=True,
            config=True,
        ),
        OptionSpec(
            key="database",
            env=("FAKE_DATABASE",),
            profile_key="database",
            flag=True,
            config=True,
        ),
        OptionSpec(
            key="password",
            env=("FAKE_PASSWORD",),
            profile_key="password",
            flag=False,
            config=False,
            secret=True,
        ),
    )


class _RecordingAdapter:
    """Spec adapter whose factory records the resolved options it receives."""

    option_specs = _fake_specs()
    seen: list[ResolvedOptions] = []

    def __init__(self, resolved: ResolvedOptions, table_name: str = "") -> None:
        self.resolved = resolved
        self.table_name = table_name

    @classmethod
    def from_options(cls, options, table_name: str = ""):
        if isinstance(options, ResolvedOptions):
            resolved = options
        else:
            resolved = resolve_options(
                cls.option_specs,
                adapter="Fake",
                flags=options,
                config={},
                environ=os.environ,
                read_profile=cls.read_connection_profile,
                config_label=None,
            )
        cls.seen.append(resolved)
        return cls(resolved, table_name)

    @classmethod
    def read_connection_profile(cls, name: str) -> ConnectionProfile:
        if name not in _FAKE_PROFILES:
            raise ValueError(f"No fake connection profile {name!r}")
        return ConnectionProfile(name, "fake profiles", _FAKE_PROFILES[name])


class _ExplodingSpecAdapter(_RecordingAdapter):
    """Spec adapter that must never be built: reuse resolves without it."""

    @classmethod
    def from_options(cls, options, table_name: str = ""):
        raise AssertionError("adapter must not be built in reuse mode")


@pytest.fixture
def _fake_env(monkeypatch):
    for var in (
        "FAKE_CONNECTION",
        "FAKE_ACCOUNT",
        "FAKE_WAREHOUSE",
        "FAKE_DATABASE",
        "FAKE_PASSWORD",
    ):
        monkeypatch.delenv(var, raising=False)
    yield


@pytest.fixture
def _recording(monkeypatch, _fake_env):
    monkeypatch.setitem(ADAPTER_REGISTRY, "fake", _RecordingAdapter)
    _RecordingAdapter.seen.clear()
    yield _RecordingAdapter


@pytest.fixture
def _exploding(monkeypatch, _fake_env):
    monkeypatch.setitem(ADAPTER_REGISTRY, "fake", _ExplodingSpecAdapter)
    yield _ExplodingSpecAdapter


def _cfg(**adapter_kwargs) -> DataPruneConfig:
    block = {"type": "fake", **adapter_kwargs}
    return DataPruneConfig(adapter=block, table="t1")


def test_string_form_refused_at_load(tmp_path: Path) -> None:
    cfg_path = tmp_path / "dataprune.yml"
    cfg_path.write_text("adapter: snowflake\n", encoding="utf-8")
    with pytest.raises(
        Exception,
        match=re.escape("write `adapter: {type: <name>}` (the string form is not supported)"),
    ):
        DataPruneConfig.from_yaml(cfg_path)


def test_bool_value_refused_at_load() -> None:
    with pytest.raises(Exception, match="warehouse: expected a string or an integer, got bool"):
        DataPruneConfig(adapter={"type": "fake", "warehouse": True})


def test_int_value_becomes_string() -> None:
    cfg = _cfg(warehouse=30)
    assert cfg.adapter.option_values() == {"warehouse": "30"}


def test_blank_values_dropped() -> None:
    cfg = _cfg(connection="  ", warehouse="  ")
    assert cfg.adapter.option_values() == {}


def test_block_options_reach_adapter_with_source_config(_recording) -> None:
    cfg = _cfg(warehouse="CFG_WH")
    _, _, options, cfg = build_adapter(cfg, "fake", (), config_label="dataprune.yml")
    assert len(_RecordingAdapter.seen) == 1
    resolved = _RecordingAdapter.seen[0]
    assert resolved["warehouse"] == "CFG_WH"
    assert resolved.origin("warehouse") == "dataprune.yml"
    assert resolved.source("warehouse") == "config"
    assert options == {"warehouse": "CFG_WH"}


def test_env_beats_config_and_flag_beats_env(_recording, monkeypatch) -> None:
    cfg = _cfg(warehouse="CFG_WH")
    monkeypatch.setenv("FAKE_WAREHOUSE", "ENV_WH")
    _, _, options, cfg = build_adapter(cfg, "fake", (), config_label="dataprune.yml")
    assert _RecordingAdapter.seen[0]["warehouse"] == "ENV_WH"
    assert _RecordingAdapter.seen[0].origin("warehouse") == "FAKE_WAREHOUSE"
    _, _, options, cfg = build_adapter(
        cfg, "fake", ("warehouse=FLAG_WH",), config_label="dataprune.yml"
    )
    assert _RecordingAdapter.seen[1]["warehouse"] == "FLAG_WH"
    assert _RecordingAdapter.seen[1].origin("warehouse") == "--adapter-option"
    assert options == {"warehouse": "FLAG_WH"}


def test_profile_value_reaches_adapter(_recording) -> None:
    cfg = _cfg(connection="prof")
    _, _, options, cfg = build_adapter(cfg, "fake", (), config_label="dataprune.yml")
    resolved = _RecordingAdapter.seen[0]
    assert resolved["warehouse"] == "PROF_WH"
    assert resolved.origin("warehouse") == "profile"
    assert resolved["database"] == "PROF_DB"
    # The fingerprint inputs exclude the profile name and the password.
    assert options == {"warehouse": "PROF_WH", "database": "PROF_DB"}


def test_secret_in_block_refused_without_value(
    tmp_path: Path, monkeypatch, _exploding, cli_runner
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "dataprune.yml").write_text(
        f"adapter:\n  type: fake\n  password: {SECRET}\ntable: t1\n", encoding="utf-8"
    )
    result = cli_runner.invoke(
        cli, ["scan", "--config", str(tmp_path / "dataprune.yml"), "--no-notify"]
    )
    assert result.exit_code == 1, result.output
    assert "password is a secret" in result.stderr
    assert SECRET not in result.stdout
    assert SECRET not in result.stderr


def test_secret_as_flag_refused_without_value(
    tmp_path: Path, monkeypatch, _exploding, cli_runner
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "dataprune.yml").write_text("adapter:\n  type: fake\ntable: t1\n", encoding="utf-8")
    result = cli_runner.invoke(
        cli,
        [
            "scan",
            "--config",
            str(tmp_path / "dataprune.yml"),
            "--no-notify",
            "--adapter-option",
            f"password={SECRET}",
        ],
    )
    assert result.exit_code == 1, result.output
    assert "password is a secret" in result.stderr
    assert SECRET not in result.stdout
    assert SECRET not in result.stderr


def test_steering_key_in_block_refused(tmp_path: Path, monkeypatch, _exploding, cli_runner) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "dataprune.yml").write_text(
        "adapter:\n  type: fake\n  account: ACCT\ntable: t1\n", encoding="utf-8"
    )
    result = cli_runner.invoke(
        cli, ["scan", "--config", str(tmp_path / "dataprune.yml"), "--no-notify"]
    )
    assert result.exit_code == 1, result.output
    assert "must not redirect credentials" in result.stderr


def test_mismatch_helper() -> None:
    cfg = _cfg(connection="prof")
    with pytest.raises(Exception, match="never apply to another adapter"):
        refuse_adapter_block_mismatch(adapter_flag="duckdb", cfg=cfg)
    # Same adapter: no refusal.
    refuse_adapter_block_mismatch(adapter_flag="fake", cfg=cfg)
    # A block that only sets the type is just overridden.
    refuse_adapter_block_mismatch(
        adapter_flag="duckdb", cfg=DataPruneConfig(adapter={"type": "fake"})
    )
    # No flag: nothing to refuse.
    refuse_adapter_block_mismatch(adapter_flag=None, cfg=cfg)


def test_mismatch_with_settings_is_exit_2(
    tmp_path: Path, monkeypatch, _exploding, cli_runner
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "dataprune.yml").write_text(
        "adapter:\n  type: fake\n  connection: prof\ntable: t1\n", encoding="utf-8"
    )
    result = cli_runner.invoke(
        cli,
        ["scan", "--adapter", "duckdb", "--config", str(tmp_path / "dataprune.yml"), "--no-notify"],
    )
    assert result.exit_code == 2, result.output
    assert "connection" in result.stderr
    assert "never apply to another adapter" in result.stderr


def test_duckdb_block_options_refused(tmp_path: Path, monkeypatch, cli_runner) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "dataprune.yml").write_text(
        "adapter:\n  type: duckdb\n  warehouse: WH\ntable: t1\n", encoding="utf-8"
    )
    result = cli_runner.invoke(
        cli, ["scan", "--config", str(tmp_path / "dataprune.yml"), "--no-notify"]
    )
    assert result.exit_code == 2, result.output
    assert "does not accept adapter options in the adapter block" in result.stderr
    assert "warehouse" in result.stderr


def test_dbt_gets_block_options_under_flags() -> None:
    manifest = str(ROOT / "tests" / "fixtures" / "dbt_manifest.json")
    cfg = DataPruneConfig(adapter={"type": "dbt", "manifest": manifest}, table="t1")
    adapter, _, options, cfg = build_adapter(cfg, "dbt", (), config_label="dataprune.yml")
    assert str(adapter.manifest_path) == manifest
    # Old: options was a plain dict (no specs). New: dbt declares
    # specs, so resolution returns ResolvedOptions; same values.
    assert dict(options) == {"manifest": manifest}


def test_dbt_flag_beats_block() -> None:
    manifest = str(ROOT / "tests" / "fixtures" / "dbt_manifest.json")
    cfg = DataPruneConfig(adapter={"type": "dbt", "manifest": manifest}, table="t1")
    merged = resolve_adapter_options(
        "dbt", flags={"manifest": "other/manifest.json"}, cfg=cfg, config_label="dataprune.yml"
    )
    # Old: merged was a plain dict (no specs). New: dbt declares
    # specs, so resolution returns ResolvedOptions; same values.
    assert dict(merged) == {"manifest": "other/manifest.json"}


def _fake_result() -> PipelineResult:
    card = EvidenceCard(
        column=ColumnMetadata(
            name="col_a",
            table="t1",
            query_count=0,
            created_date="2020-01-01",
            data_type="VARCHAR",
            column_kind="native",
        ),
        verdict=Verdict.PRUNE,
        checks=[],
        downstream_consumers=[],
        owner_team="team-alpha",
    )
    return PipelineResult(
        table="t1",
        total_columns=1,
        funnel=[FunnelStage(name="discovered", count=1, columns=["col_a"])],
        evidence_cards=[card],
        prunable=["col_a"],
        kept=[],
        needs_review=[],
    )


def _store_record(
    tmp_path: Path, cfg: DataPruneConfig, flags: dict[str, str] | None = None
) -> RunRecord:
    """Store a run fingerprinted the way the scan hashes it."""
    resolved = resolve_adapter_options(
        "fake", flags=flags or {}, cfg=cfg, config_label="dataprune.yml"
    )
    assert isinstance(resolved, ResolvedOptions)
    fingerprint = compute_evidence_fingerprint(
        adapter="fake",
        table="t1",
        adapter_options=resolved.fingerprint_values(),
        config_values=evidence_config_values(cfg.to_dict()),
    )
    rec = RunRecord.from_result(
        _fake_result(),
        run_id="run-fake-1",
        adapter="fake",
        evidence_fingerprint=fingerprint,
    )
    store = SqliteStore(tmp_path / "dataprune.db")
    try:
        stored = store.record_run(rec)
        store.save_evidence(stored)
    finally:
        store.close()
    return rec


_FAKE_REUSE_CONFIG = """\
adapter:
  type: fake
  warehouse: CFG_WH
table: t1
store:
  path: dataprune.db
"""


def _write_reuse_config(tmp_path: Path, warehouse: str = "CFG_WH") -> Path:
    cfg_path = tmp_path / "dataprune.yml"
    cfg_path.write_text(_FAKE_REUSE_CONFIG.replace("CFG_WH", warehouse), encoding="utf-8")
    return cfg_path


def test_reuse_with_identical_resolved_options_reuses(
    tmp_path: Path, monkeypatch, _exploding, cli_runner
) -> None:
    monkeypatch.chdir(tmp_path)
    cfg_path = _write_reuse_config(tmp_path)
    cfg = DataPruneConfig.from_yaml(cfg_path)
    _store_record(tmp_path, cfg)
    result = cli_runner.invoke(cli, ["evidence", "--table", "t1", "--config", str(cfg_path)])
    assert result.exit_code == 0, result.output
    assert "Reused evidence" in result.stdout
    assert "running a fresh scan" not in result.stderr


def test_reuse_with_changed_config_value_scans_fresh(
    tmp_path: Path, monkeypatch, _exploding, cli_runner
) -> None:
    monkeypatch.chdir(tmp_path)
    cfg_path = _write_reuse_config(tmp_path)
    cfg = DataPruneConfig.from_yaml(cfg_path)
    _store_record(tmp_path, cfg)
    # The block value changed: the stored fingerprint must not match.
    _write_reuse_config(tmp_path, warehouse="OTHER_WH")
    result = cli_runner.invoke(cli, ["evidence", "--table", "t1", "--config", str(cfg_path)])
    assert result.exit_code == 1, result.output
    assert "does not match" in result.stderr


def test_reuse_with_changed_password_still_reuses(
    tmp_path: Path, monkeypatch, _exploding, cli_runner
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FAKE_PASSWORD", "first-password")
    cfg_path = _write_reuse_config(tmp_path)
    cfg = DataPruneConfig.from_yaml(cfg_path)
    _store_record(tmp_path, cfg)
    monkeypatch.setenv("FAKE_PASSWORD", "changed-password")
    result = cli_runner.invoke(cli, ["evidence", "--table", "t1", "--config", str(cfg_path)])
    assert result.exit_code == 0, result.output
    assert "Reused evidence" in result.stdout
    assert "running a fresh scan" not in result.stderr


def test_reuse_with_changed_profile_value_scans_fresh(
    tmp_path: Path, monkeypatch, _exploding, cli_runner
) -> None:
    monkeypatch.chdir(tmp_path)
    cfg_path = tmp_path / "dataprune.yml"
    cfg_path.write_text(
        "adapter:\n  type: fake\n  connection: prof\ntable: t1\nstore:\n  path: dataprune.db\n",
        encoding="utf-8",
    )
    cfg = DataPruneConfig.from_yaml(cfg_path)
    _store_record(tmp_path, cfg)
    _FAKE_PROFILES["prof"] = {"warehouse": "CHANGED_WH", "password": SECRET, "database": "PROF_DB"}
    try:
        result = cli_runner.invoke(cli, ["evidence", "--table", "t1", "--config", str(cfg_path)])
    finally:
        _FAKE_PROFILES["prof"] = {
            "warehouse": "PROF_WH",
            "password": SECRET,
            "database": "PROF_DB",
        }
    assert result.exit_code == 1, result.output
    assert "does not match" in result.stderr


def test_adapter_config_model_fields() -> None:
    cfg = AdapterConfig(type="fake", connection="prof", warehouse="WH")
    assert cfg.option_values() == {"connection": "prof", "warehouse": "WH"}


def test_reuse_with_flags_and_changed_config_value_scans_fresh(
    tmp_path: Path, monkeypatch, _exploding, cli_runner
) -> None:
    """The fingerprint covers config values even when flags are present."""
    monkeypatch.chdir(tmp_path)
    cfg_path = _write_reuse_config(tmp_path)
    cfg = DataPruneConfig.from_yaml(cfg_path)
    _store_record(tmp_path, cfg, flags={"database": "FLAG_DB"})
    _write_reuse_config(tmp_path, warehouse="OTHER_WH")
    result = cli_runner.invoke(
        cli,
        [
            "evidence",
            "--table",
            "t1",
            "--config",
            str(cfg_path),
            "--adapter-option",
            "database=FLAG_DB",
        ],
    )
    assert result.exit_code == 1, result.output
    assert "does not match" in result.stderr


def test_untyped_block_applies_to_flag_adapter(
    tmp_path: Path, monkeypatch, _exploding, cli_runner
) -> None:
    """An untyped block with settings applies to the --adapter adapter (no mismatch)."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "dataprune.yml").write_text(
        "adapter:\n  connection: prof\ntable: t1\n", encoding="utf-8"
    )
    result = cli_runner.invoke(
        cli,
        ["scan", "--adapter", "fake", "--config", str(tmp_path / "dataprune.yml"), "--no-notify"],
    )
    # The mismatch refusal is exit 2; the exploding factory exits 1.
    assert result.exit_code == 1, result.output
    assert "never apply to another adapter" not in result.stderr


_LEAKED_TOKEN = "dapi-TESTTOKEN-123456789"


def _write_malformed_databrickscfg(home: Path) -> None:
    (home / ".databrickscfg").write_text(
        "[dev]\n"
        "host = https://example.cloud.databricks.com\n"
        "warehouse_id = abc123\n"
        f"bad line {_LEAKED_TOKEN}\n",
        encoding="utf-8",
    )


@pytest.fixture
def _databricks_registered(monkeypatch):
    monkeypatch.setitem(ADAPTER_REGISTRY, "databricks", DatabricksAdapter)
    yield


def test_scan_malformed_databricks_profile_is_clean(
    tmp_path: Path, monkeypatch, _databricks_registered, cli_runner
) -> None:
    """A malformed profile file fails the scan cleanly, never leaking the bad line."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("DATABRICKS_CONFIG_FILE", raising=False)
    _write_malformed_databrickscfg(tmp_path)
    result = cli_runner.invoke(
        cli,
        [
            "scan",
            "--adapter",
            "databricks",
            "--table",
            "c.s.t",
            "--no-notify",
            "--adapter-option",
            "connection=dev",
        ],
    )
    assert result.exit_code == 1, result.output
    assert "Traceback" not in result.stdout
    assert "Traceback" not in result.stderr
    assert _LEAKED_TOKEN not in result.stdout
    assert _LEAKED_TOKEN not in result.stderr
    assert "Could not parse" in result.stderr


def test_databricks_reader_never_chains_parse_error(tmp_path: Path, monkeypatch) -> None:
    """The reader's parse error never chains the configparser error (which echoes the line)."""
    from dataprune.adapters.databricks import DatabricksAdapterError

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("DATABRICKS_CONFIG_FILE", raising=False)
    _write_malformed_databrickscfg(tmp_path)
    with pytest.raises(DatabricksAdapterError) as caught:
        DatabricksAdapter.read_connection_profile("dev")
    assert caught.value.__cause__ is None
    assert _LEAKED_TOKEN not in str(caught.value)


def test_evidence_reuse_malformed_databricks_profile_is_clean(
    tmp_path: Path, monkeypatch, _databricks_registered, cli_runner
) -> None:
    """Evidence reuse catches profile-reader errors cleanly, never leaking the bad line."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("DATABRICKS_CONFIG_FILE", raising=False)
    _write_malformed_databrickscfg(tmp_path)
    result = cli_runner.invoke(
        cli,
        [
            "evidence",
            "--adapter",
            "databricks",
            "--table",
            "c.s.t",
            "--adapter-option",
            "connection=dev",
        ],
    )
    assert result.exit_code == 1, result.output
    assert "Traceback" not in result.stdout
    assert "Traceback" not in result.stderr
    assert _LEAKED_TOKEN not in result.stdout
    assert _LEAKED_TOKEN not in result.stderr
    assert "Could not parse" in result.stderr


def test_evidence_fallback_reads_profile_once(
    tmp_path: Path, monkeypatch, _exploding, cli_runner
) -> None:
    """Evidence falling back to a fresh scan reads the profile once, not twice."""
    monkeypatch.chdir(tmp_path)
    calls: list[str] = []
    real_reader = _ExplodingSpecAdapter.read_connection_profile

    def counting_reader(cls, name: str):
        calls.append(name)
        return real_reader(name)

    monkeypatch.setattr(
        _ExplodingSpecAdapter, "read_connection_profile", classmethod(counting_reader)
    )
    (tmp_path / "dataprune.yml").write_text(
        "adapter:\n  type: fake\n  connection: prof\ntable: t1\n", encoding="utf-8"
    )
    result = cli_runner.invoke(
        cli, ["evidence", "--table", "t1", "--config", str(tmp_path / "dataprune.yml")]
    )
    assert result.exit_code == 1, result.output
    assert calls == ["prof"]


def test_build_adapter_ignores_metaclass_factory(monkeypatch) -> None:
    """Building uses only factories in the class MRO, never the metaclass.

    A factory on the metaclass is callable on the class, so the
    stdlib check would call it. Detection reads the class MRO only,
    so the build falls back to direct construction, the factory is
    never called, and the class is left unchanged.
    """
    from dataprune.adapters.duckdb_adapter import DuckDBAdapter

    calls: list[str] = []

    class _FactoryMeta(type):
        def from_options(cls, options, table_name=""):
            calls.append("from_options")

    class _Bare(DuckDBAdapter, metaclass=_FactoryMeta):
        pass

    monkeypatch.setitem(ADAPTER_REGISTRY, "bare", _Bare)
    before = dict(vars(_Bare))
    cfg = DataPruneConfig(table="synthetic_wide_table")
    adapter, first_table, _, cfg = build_adapter(cfg, "bare", ())
    assert isinstance(adapter, _Bare)
    assert first_table == "synthetic_wide_table"
    assert calls == []
    assert dict(vars(_Bare)) == before


def test_build_adapter_type_error_inside_from_cli_refuses(monkeypatch) -> None:
    """A TypeError inside from_cli refuses instead of building bare.

    The factory accepts table_name and raises only when it is
    given one; retrying bare would build it with default settings
    and hide the failure, so the build must exit with the
    construction error, calling the factory once, with the table.
    """
    calls: list[str] = []

    class _BoomCli:
        def get_all_columns(self, table):
            return []

        def get_column_usage(self, table, window_days):
            return []

        @classmethod
        def from_cli(cls, table_name: str = ""):
            calls.append(table_name)
            if table_name:
                raise TypeError("boom inside from_cli")
            return cls()

    monkeypatch.setitem(ADAPTER_REGISTRY, "boomcli", _BoomCli)
    cfg = DataPruneConfig(table="t1")
    with pytest.raises(SystemExit) as excinfo:
        build_adapter(cfg, "boomcli", ())
    assert excinfo.value.code == 1
    assert calls == ["t1"]


def test_build_adapter_type_error_inside_init_refuses(monkeypatch) -> None:
    """A TypeError inside __init__ refuses instead of building bare.

    The constructor accepts table_name and raises only when it is
    given one; retrying bare would build it with default settings
    and hide the failure, so the build must exit with the
    construction error, calling the constructor once, with the table.
    """
    calls: list[str] = []

    class _BoomInit:
        def __init__(self, table_name: str = ""):
            calls.append(table_name)
            if table_name:
                raise TypeError("boom inside __init__")
            self.table_name = table_name

        def get_all_columns(self, table):
            return []

        def get_column_usage(self, table, window_days):
            return []

    monkeypatch.setitem(ADAPTER_REGISTRY, "boominit", _BoomInit)
    cfg = DataPruneConfig(table="t1")
    with pytest.raises(SystemExit) as excinfo:
        build_adapter(cfg, "boominit", ())
    assert excinfo.value.code == 1
    assert calls == ["t1"]


def test_build_adapter_builds_bare_when_signature_takes_no_table_name(
    monkeypatch,
) -> None:
    """A factory or constructor without table_name still builds bare."""
    cli_calls: list[str] = []
    init_calls: list[str] = []

    class _NoTableCli:
        def get_all_columns(self, table):
            return []

        def get_column_usage(self, table, window_days):
            return []

        @classmethod
        def from_cli(cls):
            cli_calls.append("called")
            return cls()

    class _NoTableInit:
        def __init__(self):
            init_calls.append("called")

        def get_all_columns(self, table):
            return []

        def get_column_usage(self, table, window_days):
            return []

    monkeypatch.setitem(ADAPTER_REGISTRY, "notablecli", _NoTableCli)
    monkeypatch.setitem(ADAPTER_REGISTRY, "notableinit", _NoTableInit)
    cfg = DataPruneConfig(table="t1")
    adapter, first_table, _, cfg = build_adapter(cfg, "notablecli", ())
    assert isinstance(adapter, _NoTableCli)
    assert first_table == "t1"
    assert cli_calls == ["called"]
    adapter, first_table, _, cfg = build_adapter(cfg, "notableinit", ())
    assert isinstance(adapter, _NoTableInit)
    assert first_table == "t1"
    assert init_calls == ["called"]
