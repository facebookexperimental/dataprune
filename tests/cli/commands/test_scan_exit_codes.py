# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Scan exit codes for data-source failures.

A scan exits 1, with a stderr summary, when a check could not run
because its data source failed. The scan still finishes and writes
the run record and proposals; affected columns stay kept / not
evaluated. A circuit-breaker halt exits 4 and takes precedence.
Absent-by-design cases stay exit 0.
"""

from __future__ import annotations

import json
import sqlite3
import time
from datetime import date, datetime
from pathlib import Path

import pytest
import yaml
from helpers import TESTS_DIR
from strict_cli_runner import StrictCliRunner

import dataprune.cli.commands.scan as scan_mod
import dataprune.core.keep_alive.providers as providers_mod
from dataprune.adapters import ADAPTER_REGISTRY
from dataprune.adapters.duckdb_adapter import DuckDBAdapter
from dataprune.adapters.protocols import ColumnReport, Failed, Known, ProvenAge, RecencyCheckpoint
from dataprune.cli.app import cli
from dataprune.cli.output import summarize_data_source_failures
from dataprune.core.models import DataSourceFailure, FunnelStage, PipelineResult
from dataprune.services.recommendations import RecommendationService

SUMMARY_HEADER = "Data-source failures"


@pytest.fixture
def demo_paths(tmp_path, monkeypatch):
    monkeypatch.setenv("DATAPRUNE_ACTOR", "exit_tester")
    monkeypatch.chdir(tmp_path)
    tree = TESTS_DIR.parent
    return {
        "config": str(tree / "dataprune.yml.example"),
        "store": str(tmp_path / "rec.db"),
        "tmp": tmp_path,
    }


def _use_duckdb_variant(monkeypatch, **overrides):
    """Run scans against a throwaway DuckDBAdapter subclass carrying ``overrides``.

    The scan builds its adapter from the registry, so the subclass is
    registered under "duckdb" for the test. Patching the shared class
    instead would leave it marked as a provider of the added method
    after the patch is undone.
    """
    variant = type("DuckDBAdapterVariant", (DuckDBAdapter,), overrides)
    monkeypatch.setitem(ADAPTER_REGISTRY, "duckdb", variant)
    return variant


def _scan(cli_runner, paths, args, *, store=True, export_name="runs.jsonl", no_notify=True):
    # Returns (exit_code, stdout, stderr): stream reads stay in this
    # helper, since the stream guard only allows .stdout/.stderr on
    # direct cli_runner.invoke(...) results inside test functions.
    cmd = [
        "scan",
        "--adapter",
        "duckdb",
        "--config",
        paths["config"],
    ]
    if no_notify:
        cmd += ["--no-notify"]
    if store:
        cmd += ["--store", paths["store"]]
    cmd += args
    out = cli_runner.invoke(cli, cmd)
    if store:
        exported = cli_runner.invoke(
            cli,
            [
                "runs",
                "export",
                "--latest",
                "--store",
                paths["store"],
                "--output",
                str(paths["tmp"] / export_name),
            ],
        )
        assert exported.exit_code == 0, exported.output
    return out.exit_code, out.stdout, out.stderr


def _record(paths, export_name="runs.jsonl"):
    lines = (paths["tmp"] / export_name).read_text().splitlines()
    assert lines, "no run record written"
    return json.loads(lines[-1])


def test_schema_provider_raw_sqlite_error_exits_1_without_traceback(
    demo_paths, monkeypatch, cli_runner
):
    """A raw driver error from the schema provider reads as a plugin failure.

    The failure message is shown without a traceback, and it is not
    reported as a busy store: only errors the storage backend marks
    busy read that way. The traceback check records print_exc calls
    directly: on the pinned click version its writes never surface
    in the captured streams, so asserting on the streams alone
    would pass with the traceback still printed.
    """
    calls: list[int] = []

    class _TracebackStub:
        @staticmethod
        def print_exc(*args, **kwargs):
            calls.append(1)

    monkeypatch.setattr(scan_mod, "traceback", _TracebackStub())
    _use_duckdb_variant(
        monkeypatch,
        get_all_columns=lambda self, table: (_ for _ in ()).throw(
            sqlite3.OperationalError("database is locked")
        ),
    )
    exit_code, stdout, stderr = _scan(cli_runner, demo_paths, [])
    assert exit_code == 1, stdout + stderr
    assert "database is locked" in stdout + stderr
    assert "Traceback" not in stdout + stderr
    assert "store is busy" not in stdout + stderr
    assert calls == []


def test_schema_provider_failure_export_names_original_type(demo_paths, monkeypatch, cli_runner):
    """A crashing schema provider exports the original failure's type.

    The crash record and the exported run name the failure that
    crashed the scan, not the wrapper around it.
    """
    _use_duckdb_variant(
        monkeypatch,
        get_all_columns=lambda self, table: (_ for _ in ()).throw(RuntimeError("backend down")),
    )
    exit_code, stdout, stderr = _scan(cli_runner, demo_paths, [])
    assert exit_code == 1, stdout + stderr
    assert "RuntimeError: backend down" in stderr
    assert "RuntimeError: backend down" not in stdout
    record = _record(demo_paths, export_name="runs.jsonl")
    assert record["error"] == "RuntimeError: backend down"


def test_usage_provider_raising_exits_1(demo_paths, monkeypatch, cli_runner):
    monkeypatch.setattr(
        DuckDBAdapter,
        "get_column_usage",
        lambda self, table, window: (_ for _ in ()).throw(PermissionError("usage table denied")),
    )
    exit_code, stdout, stderr = _scan(cli_runner, demo_paths, [])
    assert exit_code == 1, stdout + stderr
    assert SUMMARY_HEADER in stderr
    assert "usage" in stderr
    assert "usage table denied" in stderr
    assert "Traceback" not in stdout + stderr
    record = _record(demo_paths)
    assert any(f["check"] == "usage" for f in record["data_source_failures"])
    assert record["prunable"] == []


def test_keep_alive_malformed_answer_exits_1_with_store(demo_paths, monkeypatch, cli_runner):
    # With --store, the Decision wrapper sits between the adapter and the
    # guard: a None is_keep_alive answer must raise so the guard records
    # a provider failure, not coerce to False and prune the column.
    monkeypatch.setattr(
        DuckDBAdapter,
        "is_keep_alive",
        lambda self, table, column: Known(None),
    )
    exit_code, stdout, stderr = _scan(cli_runner, demo_paths, [])
    assert exit_code == 1, stdout + stderr
    assert SUMMARY_HEADER in stderr
    assert "keep_alive" in stderr
    assert "expected bool" in stderr
    assert "Traceback" not in stdout + stderr
    record = _record(demo_paths)
    assert any(f["check"] == "keep_alive" for f in record["data_source_failures"])
    assert record["prunable"] == []


def test_checkpoint_failed_status_exits_1(demo_paths, monkeypatch, cli_runner):
    _use_duckdb_variant(
        monkeypatch,
        get_recency_checkpoint_columns=lambda self, table, min_age: RecencyCheckpoint(
            columns=Failed(
                "Recency checkpoint unavailable — age query failed: statement timeout",
                code="checkpoint_query_failed",
            ),
        ),
    )
    exit_code, stdout, stderr = _scan(cli_runner, demo_paths, [])
    assert exit_code == 1, stdout + stderr
    assert SUMMARY_HEADER in stderr
    assert "recency" in stderr
    assert "statement timeout" in stderr
    assert "Traceback" not in stdout + stderr
    record = _record(demo_paths)
    assert any(f["check"] == "recency" for f in record["data_source_failures"])
    assert record["prunable"] == []


def test_schema_kind_malformed_exits_contract_error(demo_paths, monkeypatch, cli_runner):
    from dataprune.adapters.protocols import SchemaColumn

    monkeypatch.setattr(
        DuckDBAdapter,
        "get_all_columns",
        lambda self, table: [SchemaColumn(name="c1", kind=Known(123))],
    )
    exit_code, stdout, stderr = _scan(cli_runner, demo_paths, [])
    assert exit_code == 1, stdout + stderr
    assert "Traceback" not in stdout + stderr
    assert "kind" in stdout + stderr


def test_usage_created_date_malformed_exits_contract_error(demo_paths, monkeypatch, cli_runner):
    monkeypatch.setattr(
        DuckDBAdapter,
        "get_column_usage",
        lambda self, table, window: [ColumnReport("c1", table, Known(0), created_on=Known(12345))],
    )
    exit_code, stdout, stderr = _scan(cli_runner, demo_paths, [])
    assert exit_code == 1, stdout + stderr
    assert "Traceback" not in stdout + stderr
    assert "created_on" in stdout + stderr


@pytest.mark.parametrize("bad_age", [True, False, -1, 1.5, "90"])
def test_usage_proven_age_malformed_exits_contract_error_and_emit_refuses(
    demo_paths, monkeypatch, cli_runner, bad_age
):
    def _bad_usage(self, table, window):
        return [
            ColumnReport(
                "c1",
                table,
                Known(0),
                proven_age=Known(ProvenAge(bad_age, date(2098, 1, 1))),
            )
        ]

    monkeypatch.setattr(DuckDBAdapter, "get_column_usage", _bad_usage)
    exit_code, stdout, stderr = _scan(cli_runner, demo_paths, [])
    assert exit_code == 1, stdout + stderr
    assert "Traceback" not in stdout + stderr
    assert "proven_age" in stdout + stderr
    out = cli_runner.invoke(cli, ["emit", "--format", "ddl", "--store", demo_paths["store"]])
    assert out.exit_code != 0, out.stdout + out.stderr
    assert "DROP" not in out.stdout
    assert "DROP" not in out.stderr


def test_usage_proven_checkpoint_ds_malformed_exits_contract_error_and_emit_refuses(
    demo_paths, monkeypatch, cli_runner
):
    def _bad_usage(self, table, window):
        return [ColumnReport("c1", table, Known(0), proven_age=Known(ProvenAge(90, 123)))]

    monkeypatch.setattr(DuckDBAdapter, "get_column_usage", _bad_usage)
    exit_code, stdout, stderr = _scan(cli_runner, demo_paths, [])
    assert exit_code == 1, stdout + stderr
    assert "Traceback" not in stdout + stderr
    assert "proven_age.as_of" in stdout + stderr
    out = cli_runner.invoke(cli, ["emit", "--format", "ddl", "--store", demo_paths["store"]])
    assert out.exit_code != 0, out.stdout + out.stderr
    assert "DROP" not in out.stdout
    assert "DROP" not in out.stderr


@pytest.mark.parametrize("bad_ds", [123, datetime(2098, 1, 1, 12, 0)])
def test_checkpoint_non_string_ds_exits_contract_error_and_emit_refuses(
    demo_paths, monkeypatch, cli_runner, bad_ds
):
    def _bad_checkpoint(self, table, min_age):
        from dataprune.adapters.protocols import Known as _Known

        return RecencyCheckpoint(columns=_Known({}), checkpoint_as_of=_Known(bad_ds))

    # DuckDB declares no checkpoint method: the variant adds one.
    _use_duckdb_variant(monkeypatch, get_recency_checkpoint_columns=_bad_checkpoint)
    exit_code, stdout, stderr = _scan(cli_runner, demo_paths, [])
    assert exit_code == 1, stdout + stderr
    assert "Traceback" not in stdout + stderr
    assert "checkpoint_as_of" in stdout + stderr
    out = cli_runner.invoke(cli, ["emit", "--format", "ddl", "--store", demo_paths["store"]])
    assert out.exit_code != 0, out.stdout + out.stderr
    assert "DROP" not in out.stdout
    assert "DROP" not in out.stderr


def test_lineage_malformed_answer_exits_1(demo_paths, monkeypatch, cli_runner):
    monkeypatch.setattr(
        DuckDBAdapter,
        "get_downstream_consumers",
        lambda self, table, column: Known("not-a-list"),
    )
    exit_code, stdout, stderr = _scan(cli_runner, demo_paths, [])
    assert exit_code == 1, stdout + stderr
    assert SUMMARY_HEADER in stderr
    assert "lineage" in stderr
    assert "expected list[str]" in stderr
    assert "Traceback" not in stdout + stderr
    record = _record(demo_paths)
    assert any(f["check"] == "lineage" for f in record["data_source_failures"])
    assert record["prunable"] == []


def test_owner_non_string_answer_warns_and_exits_0(demo_paths, monkeypatch, cli_runner):
    monkeypatch.setattr(
        DuckDBAdapter,
        "resolve_owner",
        lambda self, table, column: Known(123),
    )
    exit_code, stdout, stderr = _scan(cli_runner, demo_paths, [])
    assert exit_code == 0, stdout + stderr
    assert "Traceback" not in stdout + stderr
    record = _record(demo_paths)
    assert "resolve_owner returned int" in record["warnings"]["owner"]
    assert all(f["check"] != "owner" for f in record["data_source_failures"])


def test_lineage_provider_raising_exits_1(demo_paths, monkeypatch, cli_runner):
    monkeypatch.setattr(
        DuckDBAdapter,
        "get_downstream_consumers",
        lambda self, table, column: (_ for _ in ()).throw(
            RuntimeError("lineage service unavailable")
        ),
    )
    exit_code, stdout, stderr = _scan(cli_runner, demo_paths, [])
    assert exit_code == 1, stdout + stderr
    assert SUMMARY_HEADER in stderr
    assert "lineage" in stderr
    assert "lineage service unavailable" in stderr
    record = _record(demo_paths)
    assert any(f["check"] == "lineage" for f in record["data_source_failures"])


def _acquire_exclusive_lock(
    store_path: Path, *, deadline_seconds: float = 10.0
) -> sqlite3.Connection:
    """Connection holding an exclusive lock on ``store_path``.

    The lock is taken by retrying until it is held, not by one attempt
    with no wait: a lock held by another connection at the instant of
    the first attempt is waited out. The deadline bounds a stall,
    never the outcome: once the lock is held, the caller's busy wait
    fails the same way however long scheduling takes.
    """
    holder = sqlite3.connect(str(store_path), timeout=0, isolation_level=None)
    deadline = time.monotonic() + deadline_seconds
    while True:
        try:
            holder.execute("BEGIN EXCLUSIVE")
            return holder
        except sqlite3.OperationalError as exc:
            if "locked" not in str(exc).lower() or time.monotonic() >= deadline:
                holder.close()
                raise
            time.sleep(0.01)


def test_exclusive_lock_waits_until_the_lock_is_free(tmp_path: Path) -> None:
    """Acquiring waits for a held lock to release, then holds it."""
    import threading

    store = tmp_path / "store.db"
    setup = sqlite3.connect(str(store))
    setup.execute("CREATE TABLE t (x)")
    setup.commit()
    setup.close()
    held = threading.Event()

    def _hold_and_release() -> None:
        first = sqlite3.connect(str(store), timeout=0, isolation_level=None)
        first.execute("BEGIN EXCLUSIVE")
        held.set()
        time.sleep(0.2)
        first.execute("ROLLBACK")
        first.close()

    releaser = threading.Thread(target=_hold_and_release)
    releaser.start()
    assert held.wait(timeout=10.0)
    holder = _acquire_exclusive_lock(store)
    try:
        blocked = sqlite3.connect(str(store), timeout=0, isolation_level=None)
        try:
            with pytest.raises(sqlite3.OperationalError, match="locked"):
                blocked.execute("BEGIN EXCLUSIVE")
        finally:
            blocked.close()
    finally:
        holder.execute("ROLLBACK")
        holder.close()
    releaser.join()


def test_keep_alive_store_busy_exits_1(demo_paths, monkeypatch, cli_runner):
    """A store locked during the first keep-alive read fails the scan."""
    monkeypatch.setenv("DATAPRUNE_STORE_BUSY_TIMEOUT", "0.2")
    orig = providers_mod.DecisionKeepAliveProvider.is_keep_alive
    calls = {"n": 0}

    def blip(self, t, column):
        calls["n"] += 1
        if calls["n"] == 1:
            holder = _acquire_exclusive_lock(Path(demo_paths["store"]))
            try:
                return orig(self, t, column)
            finally:
                holder.execute("ROLLBACK")
                holder.close()
        return orig(self, t, column)

    monkeypatch.setattr(providers_mod.DecisionKeepAliveProvider, "is_keep_alive", blip)
    exit_code, stdout, stderr = _scan(cli_runner, demo_paths, [])
    assert exit_code == 1, stdout + stderr
    assert SUMMARY_HEADER in stderr
    assert "keep_alive" in stderr
    assert "busy" in stderr.lower()
    record = _record(demo_paths)
    assert any(f["check"] == "keep_alive" for f in record["data_source_failures"])
    assert record["not_evaluated"] == ["keep_alive"]


def test_dbt_manifest_catalog_only_exits_0(tmp_path, monkeypatch, cli_runner):
    """dbt with only manifest + catalog: usage/recency unknown by design, not a failure."""
    monkeypatch.setenv("DATAPRUNE_ACTOR", "exit_tester")
    monkeypatch.chdir(tmp_path)
    manifest = {
        "metadata": {"dbt_schema_version": "https://schemas.getdbt.com/dbt/manifest/v12.json"},
        "nodes": {
            "model.test.orders": {
                "unique_id": "model.test.orders",
                "name": "orders",
                "resource_type": "model",
                "columns": {"old_col": {"name": "old_col"}},
                "depends_on": {"nodes": []},
                "compiled_code": "select old_col from upstream",
            }
        },
        "child_map": {},
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    catalog_path = tmp_path / "catalog.json"
    catalog_path.write_text(
        json.dumps(
            {
                "metadata": {
                    "dbt_schema_version": "https://schemas.getdbt.com/dbt/catalog/v1.json"
                },
                "nodes": {
                    "model.test.orders": {
                        "columns": {"old_col": {"type": "VARCHAR", "index": 0}},
                        "stats": {
                            "last_modified": {
                                "value": "2020-01-01 08:00UTC",
                                "include": True,
                            }
                        },
                    }
                },
            }
        )
    )
    out = cli_runner.invoke(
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
    assert out.exit_code == 0, out.stdout + out.stderr
    assert SUMMARY_HEADER not in out.stderr


def test_not_applicable_capability_exits_0(demo_paths, cli_runner):
    """DuckDB declares column_kind absent (NOT APPLICABLE): no failure, exit 0."""
    exit_code, stdout, stderr = _scan(cli_runner, demo_paths, [])
    assert exit_code == 0, stdout + stderr
    assert SUMMARY_HEADER not in stderr
    record = _record(demo_paths)
    assert "column_kind" in record["not_applicable"]
    assert record["data_source_failures"] == []


def test_no_keep_alive_source_exits_0(demo_paths, cli_runner):
    """No store, no keep-alive source: nothing to check against, no failure, exit 0."""
    exit_code, stdout, stderr = _scan(cli_runner, demo_paths, [], store=False)
    assert exit_code == 0, stdout + stderr
    assert SUMMARY_HEADER not in stderr


def test_breaker_halt_takes_precedence_over_data_source_failure(
    demo_paths, monkeypatch, cli_runner
):
    def flaky_lineage(self, table, column):
        # deleted_at is prunable in a clean demo scan, so it reaches the
        # lineage guard; a kept-by-usage column (e.g. user_id) would not.
        if column == "deleted_at":
            raise RuntimeError("lineage service unavailable")
        return Known([])

    monkeypatch.setattr(DuckDBAdapter, "get_downstream_consumers", flaky_lineage)
    exit_code, stdout, stderr = _scan(
        cli_runner,
        demo_paths,
        ["--max-prune-fraction", "0.1"],
    )
    assert exit_code == 4, stdout + stderr
    # The data-source summary still prints, even though the breaker wins the exit code.
    assert SUMMARY_HEADER in stderr
    assert "lineage" in stderr
    assert "circuit breaker" in (stdout + stderr).lower()


def test_summarize_groups_by_check_table_and_cause():
    results = [
        PipelineResult(
            table="t",
            total_columns=3,
            data_source_failures=[
                DataSourceFailure(
                    check="usage", table="t", columns=["a", "b"], cause="PermissionError: denied"
                ),
                DataSourceFailure(
                    check="usage", table="t", columns=["b"], cause="PermissionError: denied"
                ),
                DataSourceFailure(
                    check="lineage", table="t", columns=["a"], cause="RuntimeError: down"
                ),
            ],
        ),
        PipelineResult(
            table="u",
            total_columns=1,
            data_source_failures=[
                DataSourceFailure(
                    check="usage", table="u", columns=["c"], cause="PermissionError: denied"
                ),
            ],
        ),
    ]
    lines = summarize_data_source_failures(results)
    assert lines[0] == "Data-source failures: 3 check(s) could not run, 3 column(s) affected."
    assert (
        "  lineage on table 't': 1 column(s) not evaluated — RuntimeError: down (e.g. a)" in lines
    )
    assert (
        "  usage on table 't': 2 column(s) not evaluated — PermissionError: denied (e.g. a, b)"
        in lines
    )
    assert (
        "  usage on table 'u': 1 column(s) not evaluated — PermissionError: denied (e.g. c)"
        in lines
    )
    assert lines[-1].startswith("Affected columns were kept")


def _generations(store_path):
    """(row count, distinct fingerprints, max generation) for the store."""
    conn = sqlite3.connect(store_path)
    try:
        return conn.execute(
            "SELECT COUNT(*), COUNT(DISTINCT schema_fingerprint), MAX(generation) "
            "FROM recommendations"
        ).fetchone()
    finally:
        conn.close()


def _states(store_path, table, columns):
    from store_harness import SqliteStore

    store = SqliteStore(store_path)
    try:
        return {
            c: (lambda rec: rec.state.value if rec is not None else None)(
                store.get("duckdb", table, c)
            )
            for c in columns
        }
    finally:
        store.close()


def test_usage_failure_keeps_approvals_and_writes_no_recommendations(
    demo_paths, monkeypatch, cli_runner
):
    """A usage outage must not reset approvals.

    Usage supplies the column types the fingerprint is built from, so
    with usage unknown the fingerprint is not the table's: the scan
    writes no proposals, opens no new generation, and approvals stand.
    A clean rescan adds no generation either.
    """
    from store_harness import SqliteStore

    paths = demo_paths
    exit_code, _, _ = _scan(cli_runner, paths, [], export_name="runs1.jsonl")
    assert exit_code == 0
    store = SqliteStore(paths["store"])
    try:
        prune = [r for r in store.list() if (r.scan_verdict or "").lower() == "prune"]
        table = prune[0].table
        targets = [r.column for r in prune][:3]
        for c in targets:
            store.decide("duckdb", table, c, actor="u", action="approve", reason="ok")
    finally:
        store.close()
    assert _states(paths["store"], table, targets) == {c: "approved" for c in targets}
    assert _generations(paths["store"]) == (500, 1, 0)

    orig_usage = DuckDBAdapter.get_column_usage
    monkeypatch.setattr(
        DuckDBAdapter,
        "get_column_usage",
        lambda self, table_name, window: (_ for _ in ()).throw(
            RuntimeError("usage backend timed out")
        ),
    )
    exit_code, stdout, stderr = _scan(cli_runner, paths, [], export_name="runs2.jsonl")
    assert exit_code == 1, stdout + stderr
    assert "Recommendations for" in stdout and "not refreshed" in stdout
    assert SUMMARY_HEADER in stderr
    # No recommendations written: no new rows, no new generation, approvals stand.
    assert _generations(paths["store"]) == (500, 1, 0)
    assert _states(paths["store"], table, targets) == {c: "approved" for c in targets}
    record = _record(paths, export_name="runs2.jsonl")
    assert record["prunable"] == []
    assert "usage" in record["not_evaluated"]
    # One grouped entry (not 500): a bounded sample and the true count.
    assert len(record["data_source_failures"]) == 1
    entry = record["data_source_failures"][0]
    assert entry["check"] == "usage"
    assert entry["column_count"] == 500
    assert len(entry["columns"]) == 10
    # The failures field stays small: grouping keeps a table-wide outage
    # to one entry (ungrouped it would be one entry per column, ~60 KB).
    assert len(json.dumps(record["data_source_failures"])) < 2000
    # The store never saw the run, so emit refuses it.
    emit_exit, emit_out, emit_err = _emit(cli_runner, paths)
    assert emit_exit == 1, emit_out + emit_err
    assert "usage" in emit_out + emit_err

    # A clean rescan refreshes recommendations but adds no generation: approvals stand.
    monkeypatch.setattr(DuckDBAdapter, "get_column_usage", orig_usage)
    exit_code, _, _ = _scan(cli_runner, paths, [], export_name="runs3.jsonl")
    assert exit_code == 0
    assert _generations(paths["store"]) == (500, 1, 0)
    assert _states(paths["store"], table, targets) == {c: "approved" for c in targets}


def _emit(cli_runner, paths):
    out = cli_runner.invoke(
        cli,
        [
            "emit",
            "--format",
            "ddl",
            "--store",
            paths["store"],
        ],
    )
    return out.exit_code, out.stdout, out.stderr


def test_lineage_outage_keeps_approvals(demo_paths, monkeypatch, cli_runner):
    """A lineage outage (pre-existing) must not revoke approvals either.

    Every lineage-failure column gets no verdict refresh, so the
    approval stands; the record carries not_evaluated lineage, and
    emit refuses it until acknowledged.
    """
    from store_harness import SqliteStore

    paths = demo_paths
    exit_code, _, _ = _scan(cli_runner, paths, [], export_name="runs1.jsonl")
    assert exit_code == 0
    store = SqliteStore(paths["store"])
    try:
        prune = [r for r in store.list() if (r.scan_verdict or "").lower() == "prune"]
        table = prune[0].table
        targets = [r.column for r in prune][:3]
        for c in targets:
            store.decide("duckdb", table, c, actor="u", action="approve", reason="ok")
    finally:
        store.close()

    monkeypatch.setattr(
        DuckDBAdapter,
        "get_downstream_consumers",
        lambda self, t, col: (_ for _ in ()).throw(RuntimeError("lineage backend returned 503")),
    )
    exit_code, _, stderr = _scan(cli_runner, paths, [], export_name="runs2.jsonl")
    assert exit_code == 1
    assert SUMMARY_HEADER in stderr
    assert _states(paths["store"], table, targets) == {c: "approved" for c in targets}
    record = _record(paths, export_name="runs2.jsonl")
    assert "lineage" in record["not_evaluated"]
    assert len(record["data_source_failures"]) == 1
    assert record["data_source_failures"][0]["column_count"] > 0
    emit_exit, emit_out, emit_err = _emit(cli_runner, paths)
    assert emit_exit == 1, emit_out + emit_err
    assert "lineage" in emit_out + emit_err


def test_notify_failure_plus_data_source_failure_exits_1(demo_paths, monkeypatch, cli_runner):
    """A data-source failure takes precedence over a notify failure (exit 3)."""
    monkeypatch.setattr(
        scan_mod,
        "notify_all",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("notify down")),
    )
    monkeypatch.setattr(
        DuckDBAdapter,
        "get_column_usage",
        lambda self, table_name, window: (_ for _ in ()).throw(
            PermissionError("usage table denied")
        ),
    )
    exit_code, _, stderr = _scan(
        cli_runner,
        demo_paths,
        [],
        export_name="runs.jsonl",
        no_notify=False,
    )
    assert exit_code == 1
    assert SUMMARY_HEADER in stderr


def test_notify_failure_alone_exits_3(demo_paths, monkeypatch, cli_runner):
    """Notify alone still exits 3 (control for the precedence test)."""
    monkeypatch.setattr(
        scan_mod,
        "notify_all",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("notify down")),
    )
    exit_code, stdout, _ = _scan(
        cli_runner,
        demo_paths,
        [],
        export_name="runs.jsonl",
        no_notify=False,
    )
    assert exit_code == 3, stdout


def test_summary_escapes_hostile_cause(demo_paths, monkeypatch, cli_runner):
    """A cause carrying terminal escapes / markup is escaped in the summary."""
    hostile = "bad \x1b[31mred\x1b[0m [bold]boom[/bold]"
    monkeypatch.setattr(
        DuckDBAdapter,
        "get_column_usage",
        lambda self, table_name, window: (_ for _ in ()).throw(PermissionError(hostile)),
    )
    exit_code, _, stderr = _scan(cli_runner, demo_paths, [])
    assert exit_code == 1
    assert SUMMARY_HEADER in stderr
    # Control characters are escaped (ESC shows as \u001b); the summary
    # goes through click.echo, which renders Rich-style markup literally.
    assert "\x1b" not in stderr
    assert "\\u001b" in stderr


def test_summarize_no_failures_is_empty():
    assert summarize_data_source_failures([]) == []
    assert summarize_data_source_failures([PipelineResult(table="t", total_columns=0)]) == []


def test_failed_plus_persistence_suppresses_persistence_summary(tmp_path, monkeypatch):
    """A failed table suppresses the persistence summary: exit 1, no summary."""
    monkeypatch.chdir(tmp_path)
    config = tmp_path / "dataprune.yml"
    config.write_text(
        yaml.safe_dump({"adapter": {"type": "duckdb"}, "tables": [{"name": "t1"}, {"name": "t2"}]})
    )

    def fake_run(self, table, clock=None):
        if table == "t2":
            raise RuntimeError("pipeline down")
        return PipelineResult(
            table=table,
            total_columns=3,
            funnel=[FunnelStage(name="discovered", count=3, columns=["a", "b", "c"])],
            evidence_cards=[],
            prunable=[],
            kept=["a", "b", "c"],
            halted=False,
        )

    monkeypatch.setattr(scan_mod.DataPrunePipeline, "run", fake_run)

    def _boom_apply(self, *args, **kwargs):
        raise RuntimeError("store down")

    monkeypatch.setattr(RecommendationService, "apply_proposals", _boom_apply)
    result = StrictCliRunner().invoke(
        cli,
        ["scan", "--config", str(config), "--no-notify", "--store", str(tmp_path / "rec.db")],
    )
    assert result.exit_code == 1, result.output
    assert "1 of 2 table(s) failed" in result.output
    assert "Pipeline failed for table" in result.output
    assert "Failed to propose recommendations" in result.output
    assert "could not persist" not in result.output
