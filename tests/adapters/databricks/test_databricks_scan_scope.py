# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Databricks per-scan evidence scope: reset per scan and at close."""

from dataclasses import fields
from datetime import UTC, datetime

import pytest
from databricks_canned import (
    CannedConnection,
    executed_sql,
    fixture_rows,
    inventory_handler,
    make_adapter,
)

from dataprune.adapters.databricks import DatabricksAdapter
from dataprune.adapters.databricks.connection import DatabricksAdapterError
from dataprune.adapters.databricks.statements import (
    COVERAGE_SQL,
    LINEAGE_CATALOG_VIEWS_SQL,
    LINEAGE_CONSUMERS_SQL,
    LINEAGE_VIEW_EVENTS_SQL,
    RECENCY_SQL,
    SHARE_MEMBERSHIP_SQL,
    TABLE_META_SQL,
    USE_SHARE_PROOF_SQL,
)
from dataprune.adapters.protocols import Failed, Known, ScanContext, Unknown
from dataprune.core.adapter_values import schema_kind

_SCAN_NOW = datetime(2024, 3, 15, 12, 0, tzinfo=UTC)
_SCAN_TODAY = _SCAN_NOW.astimezone().date()


TABLE = "dataprune_demo.demo.wide_events"

COVERAGE_ROWS = fixture_rows("coverage-covered.json")
SHARE_PROOF_ROWS = fixture_rows("share-proof.json")
MEMBERSHIP_NONE_ROWS = fixture_rows("share-membership-none.json")
TARGETS_EMPTY_ROWS = fixture_rows("lineage-targets-empty.json")
VIEWS_ROWS = fixture_rows("lineage-views.json")
VIEW_EVENTS_ROWS = fixture_rows("lineage-view-events.json")


def _context() -> ScanContext:
    return ScanContext(
        tables=(TABLE,),
        usage_window_days=7,
        min_age_days=90,
        lineage_enabled=True,
        now=_SCAN_NOW,
        today=_SCAN_TODAY,
    )


def _lineage_adapter(fail):
    """Adapter whose lineage-consumers read fails while ``fail[0]`` is true."""

    def override(sql, _params):
        if fail[0] and sql == LINEAGE_CONSUMERS_SQL:
            raise RuntimeError("canned failure")
        if sql == COVERAGE_SQL:
            return list(COVERAGE_ROWS)
        if sql == USE_SHARE_PROOF_SQL:
            return list(SHARE_PROOF_ROWS)
        if sql == SHARE_MEMBERSHIP_SQL:
            return list(MEMBERSHIP_NONE_ROWS)
        if sql == LINEAGE_CONSUMERS_SQL:
            return list(TARGETS_EMPTY_ROWS)
        if sql == LINEAGE_CATALOG_VIEWS_SQL:
            return list(VIEWS_ROWS)
        if sql == LINEAGE_VIEW_EVENTS_SQL:
            return list(VIEW_EVENTS_ROWS)
        return None

    return make_adapter(inventory_handler(on_sql=override))


def _lineage_reads(connection) -> int:
    return sum("TABLE_LINEAGE" in sql.upper() for sql in executed_sql(connection))


def test_lineage_failure_clears_on_new_scan():
    # A cached lineage failure replays until the next scan: after
    # set_scan_context the read runs again and can succeed. Fails on
    # base, where set_scan_context does not exist.
    fail = [True]
    adapter, connection = _lineage_adapter(fail)
    first = adapter.get_downstream_consumers(TABLE, "user_id")
    assert isinstance(first, Failed)
    reads = _lineage_reads(connection)
    replay = adapter.get_downstream_consumers(TABLE, "user_id")
    assert isinstance(replay, Failed)
    assert _lineage_reads(connection) == reads
    adapter.set_scan_context(_context())
    fail[0] = False
    assert adapter.get_downstream_consumers(TABLE, "user_id") == Known([])
    assert _lineage_reads(connection) > reads


def test_lineage_failure_clears_on_close():
    # The same across close(): with an injected connection the
    # adapter stays usable, and the next read retries instead of
    # replaying the cached failure. Fails on base, which replays.
    fail = [True]
    _, connection = _lineage_adapter(fail)
    injected = DatabricksAdapter(
        table_name="",
        connection=connection,
        server_hostname="example.cloud.databricks.com",
        http_path="/sql/1.0/warehouses/abc123",
        auth_mode="pat",
    )
    assert isinstance(injected.get_downstream_consumers(TABLE, "user_id"), Failed)
    reads = _lineage_reads(connection)
    injected.close()
    assert connection.closed is False
    fail[0] = False
    assert injected.get_downstream_consumers(TABLE, "user_id") == Known([])
    assert _lineage_reads(connection) > reads


def test_table_meta_refreshes_on_new_scan():
    # A changed table-meta answer is served stale until the next
    # scan: after set_scan_context the new answer is read. Fails on
    # base, where set_scan_context does not exist.
    answer = [("MANAGED", "DELTA")]

    def override(sql, _params):
        if sql == TABLE_META_SQL:
            return [answer[0]]
        return None

    adapter, _connection = make_adapter(inventory_handler(on_sql=override))
    first = adapter.get_all_columns(TABLE)
    assert [schema_kind(col.kind) for col in first] == ["native"] * 3
    answer[0] = ("MANAGED", "PARQUET")
    stale = adapter.get_all_columns(TABLE)
    assert [schema_kind(col.kind) for col in stale] == ["native"] * 3
    adapter.set_scan_context(_context())
    second = adapter.get_all_columns(TABLE)
    assert all(isinstance(col.kind, Unknown) for col in second)


def test_set_scan_context_clears_remembered_connect_failure():
    # A failed connect is remembered until the next scan: after
    # set_scan_context the open runs again. Fails on base, where
    # set_scan_context does not exist.
    connection = CannedConnection(inventory_handler())
    calls: list[str] = []

    def factory():
        calls.append("open")
        if len(calls) == 1:
            raise RuntimeError("warehouse down")
        return connection

    adapter = DatabricksAdapter(
        connection_factory=factory,
        server_hostname="example.cloud.databricks.com",
        http_path="/sql/1.0/warehouses/abc123",
        auth_mode="pat",
    )
    with pytest.raises(DatabricksAdapterError, match="warehouse down"):
        adapter._connect()
    with pytest.raises(DatabricksAdapterError, match="warehouse down"):
        adapter._connect()
    assert len(calls) == 1
    adapter.set_scan_context(_context())
    assert adapter._connect() is connection
    assert len(calls) == 2


# Every non-scope attribute a Databricks adapter may carry: config,
# connection state, scan output, and the scope itself. Any per-scan
# cache stored on the adapter instead of the scope fails the guard.
_ALLOWED_ADAPTER_ATTRS = frozenset(
    {
        # Config, fixed at construction.
        "table_name",
        "server_hostname",
        "http_path",
        "auth_mode",
        "oauth_scopes",
        "catalog",
        "schema",
        "statement_timeout",
        "connect_timeout",
        "age_proof",
        "_resolved",
        "_connection_factory",
        # Connection state, set once per connection.
        "_session",
        "_identity",
        # The scan clock: the frozen instant plus the check outcome.
        "_scan_now",
        "_clock_lock",
        "_clock_state_lock",
        "_clock_generation",
        "_clock_checked",
        "_clock_refusal",
        # Scan output, read after the scan and never reset.
        "_schema_warnings",
        # The per-scan evidence caches.
        "_scope",
    }
)


def _all_provider_calls(adapter) -> None:
    adapter.get_all_columns(TABLE)
    adapter.get_column_usage(TABLE, 7)
    adapter.get_recency_checkpoint_columns(TABLE, 90)
    adapter.get_downstream_consumers(TABLE, "user_id")
    adapter.get_relation_name(TABLE)


def _preflight_counts(connection) -> tuple[int, int]:
    executed = executed_sql(connection)
    return (
        sum(sql == COVERAGE_SQL for sql in executed),
        sum(sql == USE_SHARE_PROOF_SQL for sql in executed),
    )


def test_preflight_reruns_on_new_scan():
    # The coverage and share-proof probes run once per scan: after
    # set_scan_context both queries run again. Fails on base, where
    # the second scan re-reads the cached verdicts.
    adapter, connection = make_adapter(inventory_handler())
    adapter.get_column_usage(TABLE, 7)
    assert _preflight_counts(connection) == (1, 1)
    adapter.set_scan_context(_context())
    adapter.get_column_usage(TABLE, 7)
    assert _preflight_counts(connection) == (2, 2)


def test_preflight_reruns_after_close():
    # The same across close(): with an injected connection the
    # adapter stays usable, and the next scan re-runs both probes.
    # Fails on base, which re-reads the cached verdicts.
    _, connection = make_adapter(inventory_handler())
    injected = DatabricksAdapter(
        table_name="",
        connection=connection,
        server_hostname="example.cloud.databricks.com",
        http_path="/sql/1.0/warehouses/abc123",
        auth_mode="pat",
    )
    injected.get_column_usage(TABLE, 7)
    assert _preflight_counts(connection) == (1, 1)
    injected.close()
    assert connection.closed is False
    injected.get_column_usage(TABLE, 7)
    assert _preflight_counts(connection) == (2, 2)


def test_revoked_share_detected_on_new_scan():
    # A USE SHARE grant revoked between scans is seen on the next
    # scan: lineage reports it cannot verify membership. Fails on
    # base, where the stale proof calls the table unshared.
    grant = [True]

    def override(sql, _params):
        if sql == USE_SHARE_PROOF_SQL:
            return [(1 if grant[0] else 0,)]
        if sql == COVERAGE_SQL:
            return list(COVERAGE_ROWS)
        if sql == SHARE_MEMBERSHIP_SQL:
            return list(MEMBERSHIP_NONE_ROWS)
        if sql == LINEAGE_CONSUMERS_SQL:
            return list(TARGETS_EMPTY_ROWS)
        if sql == LINEAGE_CATALOG_VIEWS_SQL:
            return list(VIEWS_ROWS)
        if sql == LINEAGE_VIEW_EVENTS_SQL:
            return list(VIEW_EVENTS_ROWS)
        return None

    adapter, _connection = make_adapter(inventory_handler(on_sql=override))
    adapter.get_column_usage(TABLE, 7)
    assert adapter.get_downstream_consumers(TABLE, "user_id") == Known([])
    grant[0] = False
    adapter.set_scan_context(_context())
    revoked = adapter.get_downstream_consumers(TABLE, "user_id")
    assert isinstance(revoked, Failed)
    assert "No USE SHARE grant is visible" in revoked.error


def test_no_evidence_cache_lives_outside_the_scope():
    # Guard: after a full scan on a reused adapter, every attribute
    # is allowlisted, and set_scan_context and close() replace every
    # scope object wholesale.
    def override(sql, _params):
        if sql == RECENCY_SQL:
            return fixture_rows("recency-demo.json")
        return None

    adapter, _connection = make_adapter(inventory_handler(on_sql=override))
    _all_provider_calls(adapter)
    adapter.set_scan_context(_context())
    _all_provider_calls(adapter)
    assert set(vars(adapter)) - _ALLOWED_ADAPTER_ATTRS == set()
    assert len(fields(adapter._scope)) == 12

    def _seed() -> dict:
        seeded = {}
        for field in fields(adapter._scope):
            marker = object()
            setattr(adapter._scope, field.name, marker)
            seeded[field.name] = marker
        return seeded

    def _assert_fresh(seeded: dict) -> None:
        assert [
            name for name, marker in seeded.items() if getattr(adapter._scope, name) is marker
        ] == []

    seeded = _seed()
    adapter.set_scan_context(_context())
    _assert_fresh(seeded)
    seeded = _seed()
    adapter.close()
    _assert_fresh(seeded)
