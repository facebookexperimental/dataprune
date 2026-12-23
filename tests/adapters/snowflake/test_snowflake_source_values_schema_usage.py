# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Pin the Snowflake adapter's typed schema-kind and usage-row encodings.

Schema kinds are ``Known("native"/"derived")``, or ``Failed`` when the
``IS_DYNAMIC`` flag cannot be read. Usage rows are ``ColumnReport`` with
a ``Known`` count (0 for a column missing from the history), no
``data_type``, and ``created_on`` left unreported. Core's mappers read
them back as today's legacy encodings.
"""

from __future__ import annotations

import json

import pytest
from snowflake_canned import FQN, TABLE, FakeConnection, FakeScript
from snowflake_canned import make_adapter as _adapter

from dataprune.adapters.protocols import NOT_REPORTED, Failed, Known, Unknown
from dataprune.adapters.snowflake import SnowflakeAdapter
from dataprune.core.adapter_values import schema_kind, usage_rows


def test_schema_kind_base_table_is_known_native():
    adapter = _adapter(FakeScript(table_type="BASE TABLE"))
    kinds = [col.kind for col in adapter.get_all_columns(TABLE)]
    assert kinds
    assert all(kind == Known("native") for kind in kinds)


@pytest.mark.parametrize("table_type", ["MATERIALIZED VIEW", "EXTERNAL TABLE"])
def test_schema_kind_materialized_and_external_are_known_derived(table_type):
    adapter = _adapter(FakeScript(table_type=table_type))
    kinds = [col.kind for col in adapter.get_all_columns(TABLE)]
    assert kinds
    assert all(kind == Known("derived") for kind in kinds)


def test_schema_kind_dynamic_table_is_known_derived():
    adapter = _adapter(FakeScript(is_dynamic="YES"))
    kinds = [col.kind for col in adapter.get_all_columns(TABLE)]
    assert kinds
    assert all(kind == Known("derived") for kind in kinds)


@pytest.mark.parametrize("flag", [None, "MAYBE"], ids=["null", "unrecognised"])
def test_schema_kind_unreadable_dynamic_is_failed(flag):
    adapter = _adapter(FakeScript(is_dynamic=flag))
    kinds = [col.kind for col in adapter.get_all_columns(TABLE)]
    assert kinds
    assert all(kind == Failed("the IS_DYNAMIC flag could not be read") for kind in kinds)
    assert "the IS_DYNAMIC flag could not be read" in " ".join(
        adapter.get_schema_warnings().values()
    )


def test_usage_query_count_known_and_missing_column_is_zero():
    script = FakeScript(columns=["A", "B"], usage_agg_rows=[(FQN, "A", 3)])
    rows = {row.name: row for row in _adapter(script).get_column_usage(TABLE, 30)}
    assert rows["A"].query_count == Known(3)
    assert rows["B"].query_count == Known(0)


def test_usage_rows_carry_no_data_type():
    # Usage rows carry no type: the schema owns data_type now, so
    # every usage row reads NOT_REPORTED whatever the server said.
    script = FakeScript(
        columns=["A", "B", "C"],
        usage_agg_rows=[(FQN, "A", 1)],
        column_types={"A": "TEXT", "B": "", "C": None},
    )
    rows = {row.name: row for row in _adapter(script).get_column_usage(TABLE, 30)}
    assert rows["A"].data_type is NOT_REPORTED
    assert rows["B"].data_type is NOT_REPORTED
    assert rows["C"].data_type is NOT_REPORTED


def test_schema_data_type_known_blank_and_unknown():
    script = FakeScript(
        columns=["A", "B", "C", "D"],
        column_types={"A": "TEXT", "B": "", "C": None, "D": "  "},
    )
    cols = {col.name: col for col in _adapter(script).get_all_columns(TABLE)}
    assert cols["A"].data_type == Known("TEXT")
    assert cols["B"].data_type == Unknown("no DATA_TYPE reported")
    assert cols["C"].data_type == Unknown("no DATA_TYPE reported")
    assert cols["D"].data_type == Unknown("no DATA_TYPE reported")


def test_schema_data_type_malformed_row_is_failed(monkeypatch):
    from snowflake_canned import FakeCursor

    script = FakeScript(columns=["A", "B"], column_types={"A": "TEXT", "B": "NUMBER"})
    orig_fetchall = FakeCursor.fetchall

    def short_row_fetchall(self):
        rows = orig_fetchall(self)
        if "INFORMATION_SCHEMA.COLUMNS" in self._sql:
            return [row[:1] if row[0] == "B" else row for row in rows]
        return rows

    monkeypatch.setattr(FakeCursor, "fetchall", short_row_fetchall)
    cols = {col.name: col for col in _adapter(script).get_all_columns(TABLE)}
    assert cols["A"].data_type == Known("TEXT")
    assert cols["B"].data_type == Failed(
        "malformed INFORMATION_SCHEMA.COLUMNS row: no DATA_TYPE cell"
    )


def test_schema_data_type_non_text_cell_is_failed(monkeypatch):
    # A DATA_TYPE cell that is not text is a failed lookup, never an
    # invented type: Databricks and dbt treat it the same way, and the
    # scan records a schema_types failure that leaves approvals alone.
    from snowflake_canned import FakeCursor

    script = FakeScript(columns=["A", "B"], column_types={"A": "TEXT", "B": "NUMBER"})
    orig_fetchall = FakeCursor.fetchall

    def non_text_type_fetchall(self):
        rows = orig_fetchall(self)
        if "INFORMATION_SCHEMA.COLUMNS" in self._sql:
            return [(row[0], 5, *row[2:]) if row[0] == "B" else row for row in rows]
        return rows

    monkeypatch.setattr(FakeCursor, "fetchall", non_text_type_fetchall)
    cols = {col.name: col for col in _adapter(script).get_all_columns(TABLE)}
    assert cols["A"].data_type == Known("TEXT")
    assert cols["B"].data_type == Failed(
        "malformed INFORMATION_SCHEMA.COLUMNS row: DATA_TYPE is not text"
    )


def test_usage_created_on_is_not_reported():
    adapter = _adapter(FakeScript(usage_agg_rows=[(FQN, "A", 1)]))
    rows = adapter.get_column_usage(TABLE, 30)
    assert rows
    assert all(row.created_on is NOT_REPORTED for row in rows)


def test_schema_core_view_matches_legacy_kinds():
    assert (
        schema_kind(_adapter(FakeScript(table_type="BASE TABLE")).get_all_columns(TABLE)[0].kind)
        == "native"
    )
    assert (
        schema_kind(_adapter(FakeScript(is_dynamic="YES")).get_all_columns(TABLE)[0].kind)
        == "derived"
    )
    assert schema_kind(_adapter(FakeScript(is_dynamic=None)).get_all_columns(TABLE)[0].kind) is None


def test_usage_core_view_matches_legacy_encoding():
    script = FakeScript(
        columns=["A", "B"],
        usage_agg_rows=[(FQN, "A", 2)],
        column_types={"A": "NUMBER", "B": None},
    )
    adapter = _adapter(script)
    legacy = usage_rows(adapter.get_column_usage(TABLE, 30), "snowflake")
    by_name = {meta.name: meta for meta in legacy}
    assert by_name["A"].query_count == 2
    assert by_name["B"].query_count == 0
    assert by_name["A"].created_date == ""
    assert by_name["B"].created_date == ""
    assert by_name["A"].data_type is None
    assert by_name["B"].data_type is None


def _route_scan_at_fake(monkeypatch, script):
    """Route `scan --adapter snowflake` at a fake connection (offline)."""

    # Serial: FakeConnection.cursor() returns one shared FakeCursor
    # (execute sets self._sql, fetchall reads it), so concurrent
    # prefetch would cross-wire results between statements.
    def fake_from_cli(cls, table_name=""):
        return SnowflakeAdapter(
            table_name=table_name,
            connection=FakeConnection(script, table=table_name or None),
            max_concurrency=1,
        )

    def fake_from_options(cls, options, table_name=""):
        return SnowflakeAdapter(
            table_name=table_name,
            connection=FakeConnection(script, table=table_name or None),
            max_concurrency=1,
        )

    monkeypatch.setattr(SnowflakeAdapter, "from_cli", classmethod(fake_from_cli))
    monkeypatch.setattr(SnowflakeAdapter, "from_options", classmethod(fake_from_options))


def test_unseen_table_warns_and_reads_no_column_as_zero():
    script = FakeScript(
        columns=["A", "B"],
        usage_agg_rows=[("OTHER_DB.DEMO.WIDE_EVENTS", "A", 1)],
    )
    adapter = _adapter(script)
    assert adapter.get_column_usage(TABLE, 30) == []
    assert (
        "usage unknown: no ACCESS_HISTORY read of this table in the 30-day usage window"
        in adapter.get_schema_warnings()[TABLE]
    )


def test_scan_warns_for_unseen_table_and_keeps_every_column(cli_runner, monkeypatch, tmp_path):
    from dataprune.cli.app import cli

    script = FakeScript(
        columns=["A", "B"],
        usage_agg_rows=[("OTHER_DB.DEMO.WIDE_EVENTS", "A", 1)],
    )
    _route_scan_at_fake(monkeypatch, script)
    cfg = tmp_path / "dataprune.yml"
    cfg.write_text(
        "adapter:\n  type: snowflake\ntables:\n  - name: DATAPRUNE_DEMO.DEMO.WIDE_EVENTS\n",
        encoding="utf-8",
    )
    store = tmp_path / "rec.db"
    monkeypatch.chdir(tmp_path)
    out = cli_runner.invoke(
        cli, ["scan", "--config", str(cfg), "--no-notify", "--store", str(store)]
    )
    assert out.exit_code == 0, out.stdout
    assert "snowflake_usage_quality" in out.stdout
    assert "no ACCESS_HISTORY read of this table" in out.stdout
    track = tmp_path / "runs.jsonl"
    exported = cli_runner.invoke(
        cli, ["runs", "export", "--latest", "--store", str(store), "--output", str(track)]
    )
    assert exported.exit_code == 0, exported.stdout
    rec = json.loads(track.read_text(encoding="utf-8").splitlines()[-1])
    assert rec["prunable"] == []
    assert rec["total_columns"] == 2
    assert rec["error"] is None
    assert "no ACCESS_HISTORY read of this table" in rec["warnings"]["snowflake_usage_quality"]


def test_schema_types_failure_keeps_column_and_leaves_approval(cli_runner, monkeypatch, tmp_path):
    import json

    from snowflake_canned import FakeCursor
    from store_harness import SqliteStore

    from dataprune.cli.app import cli

    truncate_b = [False]
    script = FakeScript(
        columns=["A", "B", "C"],
        usage_agg_rows=[(FQN, "C", 5)],
        observed_rows=[(FQN, "A"), (FQN, "B"), (FQN, "C")],
        column_types={"A": "NUMBER", "B": "TEXT", "C": "TEXT"},
    )
    orig_fetchall = FakeCursor.fetchall

    def short_b_fetchall(self):
        rows = orig_fetchall(self)
        if truncate_b[0] and "INFORMATION_SCHEMA.COLUMNS" in self._sql:
            return [row[:1] if row[0] == "B" else row for row in rows]
        return rows

    monkeypatch.setattr(FakeCursor, "fetchall", short_b_fetchall)
    _route_scan_at_fake(monkeypatch, script)
    cfg = tmp_path / "dataprune.yml"
    cfg.write_text(
        "adapter:\n"
        "  type: snowflake\n"
        "tables:\n"
        "  - name: DATAPRUNE_DEMO.DEMO.WIDE_EVENTS\n"
        "lineage_guard:\n"
        "  enabled: false\n"
        "recency_guard:\n"
        "  min_age_days: 0\n",
        encoding="utf-8",
    )
    store = tmp_path / "rec.db"
    monkeypatch.chdir(tmp_path)
    scan_args = [
        "scan",
        "--config",
        str(cfg),
        "--no-notify",
        "--store",
        str(store),
        "--max-prune-fraction",
        "1.0",
    ]
    scan1 = cli_runner.invoke(cli, scan_args)
    assert scan1.exit_code == 0, scan1.output
    approved = cli_runner.invoke(
        cli,
        ["approve", "--table", TABLE, "--column", "A", "--reason", "e2e", "--store", str(store)],
    )
    assert approved.exit_code == 0, approved.output
    truncate_b[0] = True
    scan2 = cli_runner.invoke(cli, scan_args)
    assert scan2.exit_code == 1, scan2.output
    assert "Affected columns were kept" in scan2.stderr
    track = tmp_path / "runs.jsonl"
    exported = cli_runner.invoke(
        cli, ["runs", "export", "--latest", "--store", str(store), "--output", str(track)]
    )
    assert exported.exit_code == 0, exported.output
    record = json.loads(track.read_text().splitlines()[-1])
    assert "A" in record["prunable"]
    failures = [f for f in record["data_source_failures"] if f["check"] == "schema_types"]
    assert len(failures) == 1
    assert failures[0]["columns"] == ["B"]
    assert "B" in record["no_refresh_columns"]
    with SqliteStore(str(store)) as store_db:
        rec = store_db.get("snowflake", FQN, "A")
    assert rec is not None and rec.state.value == "approved"
    assert rec.scan_verdict == "prune"


def test_type_change_starts_new_generation_and_revokes_approval(cli_runner, monkeypatch, tmp_path):
    from snowflake_canned import FakeCursor
    from store_harness import SqliteStore

    from dataprune.cli.app import cli

    retype_b = [False]
    script = FakeScript(
        columns=["A", "B", "C"],
        usage_agg_rows=[(FQN, "C", 5)],
        observed_rows=[(FQN, "A"), (FQN, "B"), (FQN, "C")],
        column_types={"A": "NUMBER", "B": "TEXT", "C": "TEXT"},
    )
    orig_fetchall = FakeCursor.fetchall

    def retype_b_fetchall(self):
        rows = orig_fetchall(self)
        if retype_b[0] and "INFORMATION_SCHEMA.COLUMNS" in self._sql:
            return [("B", "NUMBER") + row[2:] if row[0] == "B" else row for row in rows]
        return rows

    monkeypatch.setattr(FakeCursor, "fetchall", retype_b_fetchall)
    _route_scan_at_fake(monkeypatch, script)
    cfg = tmp_path / "dataprune.yml"
    cfg.write_text(
        "adapter:\n"
        "  type: snowflake\n"
        "tables:\n"
        "  - name: DATAPRUNE_DEMO.DEMO.WIDE_EVENTS\n"
        "lineage_guard:\n"
        "  enabled: false\n"
        "recency_guard:\n"
        "  min_age_days: 0\n",
        encoding="utf-8",
    )
    store = tmp_path / "rec.db"
    monkeypatch.chdir(tmp_path)
    scan_args = [
        "scan",
        "--config",
        str(cfg),
        "--no-notify",
        "--store",
        str(store),
        "--max-prune-fraction",
        "1.0",
    ]
    scan1 = cli_runner.invoke(cli, scan_args)
    assert scan1.exit_code == 0, scan1.output
    approved = cli_runner.invoke(
        cli,
        ["approve", "--table", TABLE, "--column", "B", "--reason", "e2e", "--store", str(store)],
    )
    assert approved.exit_code == 0, approved.output
    retype_b[0] = True
    scan2 = cli_runner.invoke(cli, scan_args)
    assert scan2.exit_code == 0, scan2.output
    assert "1 approvals were reset by a schema change — re-approve: B" in scan2.stderr
    assert "Approval reset for B: schema change (generation 0 -> 1)" in scan2.stderr
    with SqliteStore(str(store)) as store_db:
        rec = store_db.get("snowflake", FQN, "B")
    assert rec is not None and rec.state.value == "proposed"
    assert rec.scan_verdict == "prune"
    assert rec.generation == 1


def test_scan_stores_name_type_schema_fingerprint(cli_runner, monkeypatch, tmp_path):
    from store_harness import SqliteStore

    from dataprune.cli.app import cli
    from dataprune.core.recommendations import schema_fingerprint_for_table

    script = FakeScript(
        columns=["A", "B", "C"],
        usage_agg_rows=[(FQN, "C", 5)],
        observed_rows=[(FQN, "A"), (FQN, "B"), (FQN, "C")],
        column_types={"A": "NUMBER", "B": "TEXT", "C": "TEXT"},
    )
    _route_scan_at_fake(monkeypatch, script)
    cfg = tmp_path / "dataprune.yml"
    cfg.write_text(
        "adapter:\n"
        "  type: snowflake\n"
        "tables:\n"
        "  - name: DATAPRUNE_DEMO.DEMO.WIDE_EVENTS\n"
        "lineage_guard:\n"
        "  enabled: false\n"
        "recency_guard:\n"
        "  min_age_days: 0\n",
        encoding="utf-8",
    )
    store = tmp_path / "rec.db"
    monkeypatch.chdir(tmp_path)
    out = cli_runner.invoke(
        cli,
        [
            "scan",
            "--config",
            str(cfg),
            "--no-notify",
            "--store",
            str(store),
            "--max-prune-fraction",
            "1.0",
        ],
    )
    assert out.exit_code == 0, out.output
    expected = schema_fingerprint_for_table({"A": "NUMBER", "B": "TEXT", "C": "TEXT"})
    with SqliteStore(str(store)) as store_db:
        for name in ("A", "B", "C"):
            rec = store_db.get("snowflake", FQN, name)
            assert rec is not None
            assert rec.schema_fingerprint == expected


def test_first_typed_scan_resets_untyped_approval_once(cli_runner, monkeypatch, tmp_path):
    from snowflake_canned import FakeCursor
    from store_harness import SqliteStore

    from dataprune.cli.app import cli
    from dataprune.core.recommendations import schema_fingerprint_for_table

    typed = [False]
    script = FakeScript(
        columns=["A", "B", "C"],
        usage_agg_rows=[(FQN, "C", 5)],
        observed_rows=[(FQN, "A"), (FQN, "B"), (FQN, "C")],
        column_types={"A": "NUMBER", "B": "TEXT", "C": "TEXT"},
    )
    orig_fetchall = FakeCursor.fetchall

    def maybe_untyped_fetchall(self):
        rows = orig_fetchall(self)
        if not typed[0] and "INFORMATION_SCHEMA.COLUMNS" in self._sql:
            return [(name, None) for name, _type in rows]
        return rows

    monkeypatch.setattr(FakeCursor, "fetchall", maybe_untyped_fetchall)
    _route_scan_at_fake(monkeypatch, script)
    cfg = tmp_path / "dataprune.yml"
    cfg.write_text(
        "adapter:\n"
        "  type: snowflake\n"
        "tables:\n"
        "  - name: DATAPRUNE_DEMO.DEMO.WIDE_EVENTS\n"
        "lineage_guard:\n"
        "  enabled: false\n"
        "recency_guard:\n"
        "  min_age_days: 0\n",
        encoding="utf-8",
    )
    store = tmp_path / "rec.db"
    monkeypatch.chdir(tmp_path)
    scan_args = [
        "scan",
        "--config",
        str(cfg),
        "--no-notify",
        "--store",
        str(store),
        "--max-prune-fraction",
        "1.0",
    ]
    scan1 = cli_runner.invoke(cli, scan_args)
    assert scan1.exit_code == 0, scan1.output
    names_only = schema_fingerprint_for_table({"A": None, "B": None, "C": None})
    with SqliteStore(str(store)) as store_db:
        rec = store_db.get("snowflake", FQN, "B")
    assert rec is not None and rec.schema_fingerprint == names_only
    approved = cli_runner.invoke(
        cli,
        ["approve", "--table", TABLE, "--column", "B", "--reason", "e2e", "--store", str(store)],
    )
    assert approved.exit_code == 0, approved.output
    typed[0] = True
    scan2 = cli_runner.invoke(cli, scan_args)
    assert scan2.exit_code == 0, scan2.output
    assert "Approval reset for B: schema change (generation 0 -> 1)" in scan2.stderr
    with SqliteStore(str(store)) as store_db:
        rec = store_db.get("snowflake", FQN, "B")
    assert rec is not None and rec.state.value == "proposed"
    assert rec.generation == 1
    scan3 = cli_runner.invoke(cli, scan_args)
    assert scan3.exit_code == 0, scan3.output
    assert "Approval reset for B" not in scan3.stderr
    with SqliteStore(str(store)) as store_db:
        rec = store_db.get("snowflake", FQN, "B")
    assert rec is not None and rec.generation == 1
