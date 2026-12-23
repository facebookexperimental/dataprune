# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Stale and old-spelling hooks see offline options in scans."""

from datetime import date

from store_harness import SqliteStore

from dataprune.adapters._registry import ADAPTER_REGISTRY
from dataprune.adapters.options import OptionSpec
from dataprune.adapters.protocols import ColumnReport, Known, SchemaColumn
from dataprune.cli.app import cli
from dataprune.core.tag_keys import encode_tag_key


class _Base:
    adapter_api_version = 1
    declared_capabilities = {"column_kind": False, "lineage": False, "cleanup_list": False}
    option_specs = (OptionSpec(key="catalog", offline_key="database"),)

    def __init__(self, options=None, table_name=""):
        self.options, self.table_name = options, table_name

    @classmethod
    def from_options(cls, options, table_name=""):
        return cls(options, table_name)

    def get_all_columns(self, table):
        return [SchemaColumn("cold"), SchemaColumn("hot")]

    def get_column_usage(self, table, window_days):
        return [
            ColumnReport(c, table, Known(0), created_on=Known(date(2020, 1, 1)))
            for c in ("cold", "hot")
        ]


class _Alias(_Base):
    @classmethod
    def table_aliases_offline(cls, table, options=None):
        db = (options or {}).get("database") or "default_db"
        return [f"{db}.legacy_orders"] if table == f"{db}.orders" else []

    @classmethod
    def canonical_table_offline(cls, table, options=None):
        db = (options or {}).get("database") or "default_db"
        if table == f"{db}.legacy_orders":
            return f"{db}.orders"
        return table


def _setup(tmp_path, monkeypatch, cls, hold=None, table="orders"):
    monkeypatch.setitem(ADAPTER_REGISTRY, "acme", cls)
    monkeypatch.chdir(tmp_path)
    cfg = tmp_path / "cfg.yml"
    cfg.write_text(
        f"adapter:\n  type: acme\n  catalog: prod\ntable: {table}\n"
        "circuit_breaker:\n  max_prune_fraction: 1.0\n"
    )
    data = {"__format__": 2}
    for held in [hold] if isinstance(hold, str) else hold or []:
        data[encode_tag_key(held, "cold")] = [
            {
                "tag": "keep",
                "reason": "hold",
                "actor": "x",
                "created_at": "2098-01-01T00:00:00+00:00",
                "expires_at": None,
            }
        ]
    return cfg, tmp_path / "s.db"


def scan_cli(cli_runner, cfg, store, *extra):
    return cli_runner.invoke(
        cli,
        [
            "scan",
            "--config",
            str(cfg),
            "--no-notify",
            "--store",
            str(store),
            *extra,
        ],
    )


def _flat(result) -> str:
    return " ".join((result.stdout + result.stderr).split())


REFUSAL = "Refusing: holds or decisions under old spellings of table prod.orders"


def test_evidence_spelling_set_sees_offline_options(tmp_path, monkeypatch, cli_runner):
    """Stored evidence refuses over a decision under a declared alias; rekey clears it."""
    cfg, store = _setup(tmp_path, monkeypatch, _Alias, table="prod.orders")
    assert scan_cli(cli_runner, cfg, store).exit_code == 0
    # A decision stored under the declared alias, as an older flow recorded it.
    with SqliteStore(store) as db:
        db.record_observation(
            "acme", "prod.legacy_orders", {"cold": "INT"}, schema_fingerprint="fp", run_id="run1"
        )
        db.decide(
            "acme", "prod.legacy_orders", "cold", actor="u", action="approve", reason="unused"
        )
    result = cli_runner.invoke(
        cli,
        [
            "evidence",
            "--config",
            str(cfg),
            "--table",
            "prod.orders",
            "--store",
            str(store),
        ],
    )
    assert result.exit_code == 1, result.stdout + result.stderr
    assert REFUSAL in _flat(result)
    assert "Approval prod.legacy_orders.cold" in _flat(result)
    moved = cli_runner.invoke(
        cli,
        [
            "hold",
            "rekey",
            "--config",
            str(cfg),
            "--table",
            "prod.orders",
            "--store",
            str(store),
        ],
    )
    assert moved.exit_code == 0, moved.stdout + moved.stderr
    assert "Approval prod.legacy_orders.cold -> prod.orders.cold" in _flat(moved)
    again = cli_runner.invoke(
        cli,
        [
            "evidence",
            "--config",
            str(cfg),
            "--table",
            "prod.orders",
            "--store",
            str(store),
        ],
    )
    assert again.exit_code == 0, again.stdout + again.stderr


def test_alias_set_consistency_with_approve(tmp_path, monkeypatch, cli_runner):
    """A same-named other key is not this table's: rekey lists nothing for it."""
    cfg, store = _setup(tmp_path, monkeypatch, _Alias, "staging.orders", table="prod.orders")
    with SqliteStore(store):
        pass
    dry = cli_runner.invoke(
        cli,
        [
            "hold",
            "rekey",
            "--config",
            str(cfg),
            "--table",
            "prod.orders",
            "--dry-run",
            "--store",
            str(store),
        ],
    )
    assert dry.exit_code == 0, dry.stdout + dry.stderr
    assert "staging.orders" not in dry.stdout + dry.stderr
