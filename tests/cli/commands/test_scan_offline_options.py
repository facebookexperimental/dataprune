# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Scan canonicalizes with the adapter's offline options."""

from datetime import date

from store_harness import SqliteStore

from dataprune.adapters._registry import ADAPTER_REGISTRY
from dataprune.adapters.options import OptionSpec
from dataprune.adapters.protocols import ColumnReport, Known, SchemaColumn
from dataprune.cli.app import cli


class _Acme:
    adapter_api_version = 1
    declared_capabilities = {"column_kind": False, "lineage": False, "cleanup_list": False}
    option_specs = (OptionSpec(key="database", offline_key="database"),)

    def __init__(self, options=None, table_name=""):
        self.options, self.table_name = options, table_name

    @classmethod
    def from_options(cls, options, table_name=""):
        return cls(options, table_name)

    @classmethod
    def canonical_table_offline(cls, table, options=None):
        db = (options or {}).get("database") or "default_db"
        return table if "." in table else f"{db}.{table}".lower()

    def get_all_columns(self, table):
        return [SchemaColumn("cold"), SchemaColumn("hot")]

    def get_column_usage(self, table, window_days):
        return [
            ColumnReport(c, table, Known(0), created_on=Known(date(2020, 1, 1)))
            for c in ("cold", "hot")
        ]


class _Instance(_Acme):
    def canonical_table(self, table):
        return "instance.orders"


def _setup(tmp_path, monkeypatch, cls=_Acme, block=True):
    monkeypatch.setitem(ADAPTER_REGISTRY, "acme", cls)
    monkeypatch.chdir(tmp_path)
    cfg = tmp_path / "cfg.yml"
    cfg.write_text(
        "adapter:\n  type: acme\n"
        + ("  database: prod\n" if block else "")
        + "table: orders\ncircuit_breaker:\n  max_prune_fraction: 1.0\n"
    )
    return cfg, tmp_path / "s.db"


def _hold(store):
    """A store hold under the canonical table the options spell."""
    with SqliteStore(store) as db:
        db.propose("acme", "prod.orders", "cold", schema_fingerprint="fp", run_id="run0")
        db.decide("acme", "prod.orders", "cold", actor="u", action="keep_alive", reason="hold")


def _check(store, table="prod.orders"):
    with SqliteStore(store, read_only=True) as db:
        run = db.latest_run("acme", table)
    assert run is not None
    assert [item.name for item in run.record.kept_on_request] == ["cold"]


def test_scan_uses_config_offline_options(tmp_path, monkeypatch, cli_runner):
    """The config block's database canonicalizes the scan onto the held table."""
    cfg, store = _setup(tmp_path, monkeypatch)
    _hold(store)
    result = cli_runner.invoke(
        cli,
        [
            "scan",
            "--config",
            str(cfg),
            "--no-notify",
            "--store",
            str(store),
        ],
    )
    assert result.exit_code == 0, result.stdout + result.stderr
    _check(store)


def test_scan_uses_flag_offline_options(tmp_path, monkeypatch, cli_runner):
    """An --adapter-option database canonicalizes the scan onto the held table."""
    cfg, store = _setup(tmp_path, monkeypatch, block=False)
    _hold(store)
    result = cli_runner.invoke(
        cli,
        [
            "scan",
            "--config",
            str(cfg),
            "--adapter-option",
            "database=prod",
            "--no-notify",
            "--store",
            str(store),
        ],
    )
    assert result.exit_code == 0, result.stdout + result.stderr
    _check(store)


def test_evidence_fresh_scan_uses_offline_options(tmp_path, monkeypatch, cli_runner):
    """Evidence's fresh-scan fallback canonicalizes the same way and keeps the hold."""
    cfg, store = _setup(tmp_path, monkeypatch)
    _hold(store)
    result = cli_runner.invoke(
        cli,
        [
            "evidence",
            "--config",
            str(cfg),
            "--table",
            "orders",
            "--store",
            str(store),
        ],
    )
    assert result.exit_code == 0, result.stdout + result.stderr
    flat = " ".join((result.stdout + result.stderr).split())
    assert "Table: prod.orders" in flat, flat
    assert "keep_alive_passed │ 1 │ hot │" in flat, flat


def test_instance_canonical_table_unchanged(tmp_path, monkeypatch, cli_runner):
    """An adapter's instance canonical_table still decides the scanned table."""
    cfg, store = _setup(tmp_path, monkeypatch, _Instance)
    result = cli_runner.invoke(
        cli,
        [
            "scan",
            "--config",
            str(cfg),
            "--no-notify",
            "--store",
            str(store),
        ],
    )
    assert result.exit_code == 0, result.stdout + result.stderr
    with SqliteStore(store, read_only=True) as db:
        assert db.latest_run("acme", "instance.orders") is not None
