# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Schema types, never usage types, fingerprint columns."""

from datetime import date

import pytest
from store_harness import SqliteStore

from dataprune.adapters._contract import AdapterContractError, validate_columns_result
from dataprune.adapters._registry import ADAPTER_REGISTRY
from dataprune.adapters.protocols import ColumnReport, Failed, Known, SchemaColumn, Unknown
from dataprune.cli.app import cli
from dataprune.core.recommendations import RecommendationState, schema_fingerprint_for_table

TYPE = Known("INT")
USAGE = 0


class _Acme:
    adapter_api_version = 1
    declared_capabilities = {"cleanup_list": False}

    def __init__(self, options=None, table_name=""):
        pass

    @classmethod
    def from_options(cls, options, table_name=""):
        return cls()

    def get_all_columns(self, table):
        return [
            SchemaColumn("cold", kind=Known("native"), data_type=TYPE),
            SchemaColumn("hot", kind=Known("native"), data_type=Known("INT")),
        ]

    def get_column_usage(self, table, window_days):
        rows = [
            ColumnReport(
                "hot",
                table,
                Known(99),
                created_on=Known(date(2020, 1, 1)),
                data_type=Known("USAGE"),
            )
        ]
        if USAGE is not None:
            rows.append(
                ColumnReport(
                    "cold",
                    table,
                    Known(USAGE),
                    created_on=Known(date(2020, 1, 1)),
                    data_type=Known("USAGE"),
                )
            )
        return rows

    def get_downstream_consumers(self, table, column):
        return Known([])


def run(tmp_path, monkeypatch, cli_runner):
    global TYPE, USAGE
    TYPE, USAGE = Known("INT"), 0
    monkeypatch.setitem(ADAPTER_REGISTRY, "acme", _Acme)
    monkeypatch.chdir(tmp_path)
    cfg, store = tmp_path / "cfg.yml", tmp_path / "s.db"
    cfg.write_text(
        "adapter:\n  type: acme\ntable: t\ncircuit_breaker:\n  max_prune_fraction: 1.0\n"
    )

    def invoke(*args):
        return cli_runner.invoke(
            cli,
            [*args, "--config", str(cfg), "--store", str(store)],
        )

    return invoke, store


def test_schema_type_lifecycle(tmp_path, monkeypatch, cli_runner):
    """Unknown usage keeps the generation; a failed lookup skips; a Known change resets."""
    global TYPE, USAGE
    invoke, store = run(tmp_path, monkeypatch, cli_runner)
    assert invoke("scan", "--no-notify").exit_code == 0
    assert invoke("approve", "--table", "t", "--column", "cold", "--reason", "x").exit_code == 0
    with SqliteStore(store, read_only=True) as db:
        first = db.get("acme", "t", "cold")
    USAGE = None
    assert invoke("scan", "--no-notify").exit_code == 0
    with SqliteStore(store, read_only=True) as db:
        rec = db.get("acme", "t", "cold")
    assert (rec.generation, rec.state, rec.schema_fingerprint) == (
        first.generation,
        RecommendationState.APPROVED,
        first.schema_fingerprint,
    )
    emitted = invoke("emit", "--format", "ddl")
    assert "could not prove" in emitted.stderr
    USAGE, TYPE = 0, Failed("type lookup down")
    result = invoke("scan", "--no-notify")
    assert result.exit_code == 1 and "schema_types" in result.stdout + result.stderr
    with SqliteStore(store, read_only=True) as db:
        held = db.get("acme", "t", "cold")
    assert (held.generation, held.state) == (first.generation, RecommendationState.APPROVED)
    # Emit refuses the run whose recommendations step the failure skipped.
    refused = invoke("emit", "--format", "ddl")
    assert refused.exit_code == 1, refused.stdout + refused.stderr
    assert "has recommendations skipped" in refused.stderr
    assert "DROP" not in refused.stdout
    TYPE = Known("STRING")
    assert invoke("scan", "--no-notify").exit_code == 0
    with SqliteStore(store, read_only=True) as db:
        rec = db.get("acme", "t", "cold")
    assert rec.generation == 1 and rec.state == RecommendationState.PROPOSED


def test_unknown_names_only_and_contract(tmp_path, monkeypatch, cli_runner):
    """An adapter reporting no types gets a stable names-only fingerprint; usage types are ignored."""
    global TYPE
    invoke, store = run(tmp_path, monkeypatch, cli_runner)
    TYPE = Unknown("not reported")
    assert invoke("scan", "--no-notify").exit_code == 0
    with SqliteStore(store, read_only=True) as db:
        first = db.get("acme", "t", "cold")
    assert invoke("scan", "--no-notify").exit_code == 0
    with SqliteStore(store, read_only=True) as db:
        assert db.get("acme", "t", "cold").schema_fingerprint == first.schema_fingerprint
    assert first.schema_fingerprint == schema_fingerprint_for_table({"cold": None, "hot": "INT"})
    with pytest.raises(AdapterContractError, match="data_type"):
        validate_columns_result("acme", "t", [SchemaColumn("c", data_type=Known(3))])
    assert validate_columns_result("acme", "t", [SchemaColumn("c", data_type=Failed("x"))])


def test_duckdb_fingerprint_unchanged():
    """Fully typed DuckDB fingerprint matches base."""
    from dataprune.adapters.duckdb_adapter import DuckDBAdapter

    cols = DuckDBAdapter().get_all_columns("synthetic_wide_table")
    assert schema_fingerprint_for_table({c.name: c.data_type.value for c in cols}) == (
        "fa250b97f57562200405b01bea608475cdf36ac846f902b4b6bf6403fbe93221"
    )


def test_blank_schema_type_unknown():
    """Blank Known types validate and read unknown."""
    from dataprune.core.adapter_values import schema_type

    for value in (Known(""), Known("   ")):
        assert validate_columns_result("acme", "t", [SchemaColumn("c", data_type=value)])
        assert schema_type(value) is None


def test_one_failure_per_distinct_type_error():
    """A lookup that failed for many columns records its cause once, not per column."""
    from dataprune.core import pipeline as pipeline_mod

    failures = pipeline_mod._schema_type_failures(
        "t",
        [
            SchemaColumn("a", data_type=Failed("listing down")),
            SchemaColumn("b", data_type=Failed("listing down")),
            SchemaColumn("c", data_type=Failed("other error")),
            SchemaColumn("d", data_type=Known("INT")),
        ],
    )
    assert [(f.check, f.columns, f.cause) for f in failures] == [
        ("schema_types", ["a", "b"], "listing down"),
        ("schema_types", ["c"], "other error"),
    ]
