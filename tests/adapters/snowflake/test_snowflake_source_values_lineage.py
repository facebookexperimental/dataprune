# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Pin the Snowflake adapter's typed lineage and relation encodings.

Dependents are ``Known([...])``; a failed lookup is ``Failed`` with
today's text. The relation is ``Known(<canonical FQN>)``, and a bad
name still raises. Core's lineage view re-raises a ``Failed`` value
with the identical text.
"""

from __future__ import annotations

import json

import pytest
import snowflake_semantic_fake
import yaml
from snowflake_canned import TABLE, FakeScript
from snowflake_canned import make_adapter as _adapter

from dataprune.adapters import ADAPTER_REGISTRY
from dataprune.adapters._contract import LineageUnavailableError
from dataprune.adapters.protocols import (
    ColumnAge,
    ColumnReport,
    Failed,
    Known,
    RecencyCheckpoint,
    Unknown,
)
from dataprune.adapters.snowflake import SnowflakeAdapter, SnowflakeAdapterError
from dataprune.core.adapter_values import downstream_consumers
from dataprune.core.config import DataPruneConfig
from dataprune.core.pipeline import DataPrunePipeline

KEY = "\x1f".join(TABLE.split("."))


def _share_grant_rows():
    return [
        (None, "OWNERSHIP", "TABLE", "WIDE_EVENTS", "ROLE", "SYSADMIN", False, "SYSADMIN"),
        (None, "SELECT", "TABLE", "WIDE_EVENTS", "SHARE", "ANALYTICS_SHARE", False, "SYSADMIN"),
    ]


def _database_role_grant_rows():
    return [
        (None, "OWNERSHIP", "TABLE", "WIDE_EVENTS", "ROLE", "SYSADMIN", False, "SYSADMIN"),
        (
            None,
            "SELECT",
            "TABLE",
            "WIDE_EVENTS",
            "DATABASE_ROLE",
            "SHARE_READER",
            False,
            "SYSADMIN",
        ),
    ]


def test_dependents_from_dependency_rows_are_known():
    script = FakeScript(
        dependency_rows=[("OTHER_DB", "S1", "V1", "VIEW")],
    )
    adapter = _adapter(script)
    assert adapter.get_downstream_consumers(TABLE, "A") == Known(["OTHER_DB.S1.V1 (VIEW)"])


def test_dependents_from_view_text_are_known():
    script = FakeScript(
        view_rows=[("DEMO", "V2", "select a from demo.wide_events")],
    )
    adapter = _adapter(script)
    assert adapter.get_downstream_consumers(TABLE, "A") == Known(["DATAPRUNE_DEMO.DEMO.V2 (VIEW)"])


def test_no_dependents_is_known_empty():
    adapter = _adapter(FakeScript())
    assert adapter.get_downstream_consumers(TABLE, "A") == Known([])
    assert adapter.get_downstream_consumers(TABLE, "B") == Known([])


def test_column_not_in_table_is_failed_with_exact_text():
    adapter = _adapter(FakeScript())
    assert adapter.get_downstream_consumers(TABLE, "no_such_column") == Failed(
        "Column 'no_such_column' is not in table 'DATAPRUNE_DEMO.DEMO.WIDE_EVENTS'"
    )


def test_unparseable_dependents_read_is_failed():
    script = FakeScript(dependency_rows=[(None, "S1", "V1", "VIEW")])
    adapter = _adapter(script)
    assert adapter.get_downstream_consumers(TABLE, "A") == Failed(
        "OBJECT_DEPENDENCIES returned an unparseable row; dependents unknown"
    )


def test_shared_table_is_unknown_with_exact_text():
    adapter = _adapter(FakeScript(grant_rows=_share_grant_rows()))
    assert adapter.get_downstream_consumers(TABLE, "A") == Unknown(
        "table DATAPRUNE_DEMO.DEMO.WIDE_EVENTS is granted to a share; "
        "consumer reads are invisible to this account — "
        "consumer-side dependents are invisible to this account"
    )


def test_relation_is_known_canonical_fqn():
    adapter = _adapter(FakeScript())
    assert adapter.get_relation_name(TABLE) == Known("DATAPRUNE_DEMO.DEMO.WIDE_EVENTS")


def test_relation_bad_name_still_raises():
    adapter = _adapter(FakeScript())
    with pytest.raises(SnowflakeAdapterError):
        adapter.get_relation_name("A.B.C.D")


def test_core_view_reraises_failed_with_identical_text():
    adapter = _adapter(FakeScript(dependency_rows=[(None, "S1", "V1", "VIEW")]))
    with pytest.raises(
        LineageUnavailableError,
        match="OBJECT_DEPENDENCIES returned an unparseable row; dependents unknown",
    ):
        downstream_consumers(adapter, TABLE, "A", "snowflake")


def test_shared_table_database_role_grant_is_unknown():
    adapter = _adapter(FakeScript(grant_rows=_database_role_grant_rows()))
    assert adapter.get_downstream_consumers(TABLE, "A") == Unknown(
        "table DATAPRUNE_DEMO.DEMO.WIDE_EVENTS is granted to database role "
        "SHARE_READER, which may itself be granted to a share; "
        "consumer reads may hide — "
        "consumer-side dependents are invisible to this account"
    )


class _KnownZeroUsage:
    """Known zero usage with a vacuous age proof: only lineage keeps a column."""

    def __init__(self, columns):
        self.columns = columns

    def get_column_usage(self, table, window_days):
        return [ColumnReport(name=c, table=table, query_count=Known(0)) for c in self.columns]

    def get_recency_checkpoint_columns(self, table, min_age_days):
        return RecencyCheckpoint(columns=Known({c: Known(ColumnAge(True)) for c in self.columns}))


def _pipeline_config():
    config = DataPruneConfig(table=TABLE, adapter={"type": "snowflake"})
    config.usage_guard.max_queries = 2
    config.usage_guard.window_days = 30
    config.recency_guard.min_age_days = 0
    config.lineage_guard.enabled = True
    config.critical_guard.protected_columns = []
    config.critical_guard.protected_patterns = []
    config.pii_guard.enabled = False
    config.cleanup_list_guard.enabled = False
    config.circuit_breaker.max_prune_fraction = 1.0
    return config


def _semantic_adapter(monkeypatch, tmp_path, scenario):
    scenario_path = tmp_path / "scenario.json"
    scenario_path.write_text(json.dumps(scenario), encoding="utf-8")
    monkeypatch.setenv("FAKE_SF_SCENARIO", str(scenario_path))
    monkeypatch.delenv("FAKE_SF_SHOW_STRICT", raising=False)
    return SnowflakeAdapter(
        table_name=TABLE, connection=snowflake_semantic_fake.connect(), max_concurrency=1
    )


def _shared_table_scenario():
    return {
        "tables": {
            KEY: {
                "type": "BASE TABLE",
                "columns": [["A", "TEXT"], ["B", "NUMBER"]],
                "created_days_ago": 400,
                "shared_out": True,
            }
        },
    }


def test_shared_table_pipeline_keeps_without_lineage_failure(monkeypatch, tmp_path):
    adapter = _semantic_adapter(monkeypatch, tmp_path, _shared_table_scenario())
    pipeline = DataPrunePipeline(
        usage_provider=_KnownZeroUsage(["A", "B"]),
        schema_provider=adapter,
        lineage_provider=adapter,
        owner_provider=None,
        keep_alive_provider=None,
        cleanup_list_provider=None,
        config=_pipeline_config(),
    )
    result = pipeline.run(TABLE)
    assert result.data_source_failures == []
    assert sorted(result.kept) == ["A", "B"]
    unknown = adapter.get_downstream_consumers(TABLE, "A")
    assert isinstance(unknown, Unknown)
    for card in result.evidence_cards:
        check = next(c for c in card.checks if c.guard == "lineage")
        assert check.reason == f"lineage unavailable — not prunable ({unknown.reason})"


class _CliSnowflake(SnowflakeAdapter):
    """Snowflake adapter wired to the semantic fake, for CLI-level tests."""

    # Capability declarations read own-class only; mirror the
    # production adapter's declaration on this subclass.
    declared_capabilities = dict(SnowflakeAdapter.declared_capabilities)

    @classmethod
    def driver_available(cls) -> bool:
        return True

    def _connect(self):
        return self._session.connect(lambda: snowflake_semantic_fake.connect(), lambda conn: None)


def test_shared_table_scan_unchanged(tmp_path, monkeypatch, cli_runner):
    """A shared-table scan exits 0 with no failures, before and after."""
    from dataprune.cli.app import cli

    monkeypatch.setitem(ADAPTER_REGISTRY, "clisf", _CliSnowflake)
    monkeypatch.setenv("SNOWFLAKE_ACCOUNT", "acct")
    monkeypatch.setenv("SNOWFLAKE_USER", "user")
    monkeypatch.setenv("SNOWFLAKE_PASSWORD", "pass")
    monkeypatch.setenv("SNOWFLAKE_DATABASE", "DATAPRUNE_DEMO")
    monkeypatch.setenv("SNOWFLAKE_SCHEMA", "DEMO")
    scenario_path = tmp_path / "scenario.json"
    scenario_path.write_text(json.dumps(_shared_table_scenario()), encoding="utf-8")
    monkeypatch.setenv("FAKE_SF_SCENARIO", str(scenario_path))
    monkeypatch.delenv("FAKE_SF_SHOW_STRICT", raising=False)
    monkeypatch.chdir(tmp_path)
    config_path = tmp_path / "dataprune.yml"
    config_path.write_text(
        yaml.safe_dump({"adapter": {"type": "clisf"}, "tables": [{"name": TABLE}]}),
        encoding="utf-8",
    )
    store = tmp_path / "rec.db"
    out = cli_runner.invoke(
        cli, ["scan", "--no-notify", "--config", str(config_path), "--store", str(store)]
    )
    assert out.exit_code == 0, out.stdout
    track = tmp_path / "runs.jsonl"
    exported = cli_runner.invoke(
        cli, ["runs", "export", "--latest", "--store", str(store), "--output", str(track)]
    )
    assert exported.exit_code == 0, exported.stdout
    rec = json.loads(track.read_text(encoding="utf-8").splitlines()[-1])
    assert rec["data_source_failures"] == []
