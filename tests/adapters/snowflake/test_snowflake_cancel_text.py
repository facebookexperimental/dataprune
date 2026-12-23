# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Cancel text: the exact SQL the connector sent, not the ``%s`` template.

``_cancel_sql_text`` computes the cancel text with the connector's
own routine (``cursor._preprocess_pyformat_query`` when the
connection is pyformat, else the template for qmark/server-side
binding), mirrors the connector's DESC-table rewrite, and returns
None — never a guessed text — when the binding is unknown or
preprocessing fails. The real-connector test runs only where
snowflake-connector-python is importable (the py312-snow venv).
"""

from __future__ import annotations

import inspect
import threading
from datetime import UTC, datetime

import pytest

from dataprune.adapters.snowflake.schema import _TableMeta
from dataprune.adapters.snowflake.statements import (
    _DESC_TABLE_RE,
    _account_usage_probe_query,
    _cancel_sql_text,
    _columns_query,
    _container_rows_query,
    _container_times_query,
    _ddl_container_sentinel_query,
    _ddl_sentinel_query,
    _ddl_table_rows_query,
    _dependency_query,
    _flatten_filters,
    _group_databases_query,
    _observed_query,
    _replication_databases_query,
    _replication_groups_query,
    _schema_evolution_query,
    _show_grants_query,
    _table_meta_query,
    _usage_aggregate_query,
    _usage_probe_query,
    _usage_sentinel_query,
    _view_text_query,
)

DB = "DATAPRUNE_DEMO"
SCH = "DEMO"
NAME = "WIDE_EVENTS"
META = _TableMeta(db=DB, sch=SCH, name=NAME, table_type="BASE TABLE")
WHEN = datetime(2025, 6, 1, tzinfo=UTC)
WINDOW_START = datetime(2025, 5, 2, tzinfo=UTC)
RETENTION_START = datetime(2024, 6, 1, tzinfo=UTC)
WINDOW_FILTER = "QUERY_START_TIME >= %s"
SOURCE_FILTER = "EVENT_SOURCE = 'snowflake_sql'"


def _all_builder_queries() -> list[tuple[str, tuple]]:
    """Every statement builder's query for a representative input."""
    domain_filter, object_filter, spellings = _flatten_filters(META)
    return [
        _table_meta_query(DB, SCH, NAME),
        _account_usage_probe_query(DB, SCH, NAME),
        _columns_query(META),
        _usage_sentinel_query(WINDOW_START, WINDOW_FILTER, SOURCE_FILTER),
        _usage_probe_query(
            WINDOW_START, WINDOW_FILTER, SOURCE_FILTER, domain_filter, object_filter, spellings
        ),
        _usage_aggregate_query(
            WINDOW_START, WINDOW_FILTER, SOURCE_FILTER, domain_filter, object_filter, spellings
        ),
        _observed_query(META, RETENTION_START, WHEN),
        _show_grants_query(META),
        _schema_evolution_query(META),
        _replication_databases_query("DATAPRUNE_DEMO"),
        _replication_groups_query(),
        _group_databases_query("REPLICATION", "GRP"),
        _container_times_query("SCHEMA", (DB, SCH)),
        _container_times_query("DATABASE", (DB,)),
        _ddl_container_sentinel_query(WHEN),
        _ddl_sentinel_query(WHEN),
        _container_rows_query(WHEN),
        _ddl_table_rows_query(META, WHEN),
        _dependency_query(META),
        _view_text_query(META),
    ]


class _PyformatConnection:
    is_pyformat = True


class _QmarkConnection:
    is_pyformat = False


class _UnknownConnection:
    pass


class _StubCursor:
    """Cursor whose preprocessing is a recorded stub."""

    def __init__(self, result: str | None = None, *, fail: bool = False) -> None:
        self._result = result
        self._fail = fail
        self.calls: list = []

    def _preprocess_pyformat_query(self, sql, params=None):
        self.calls.append((sql, params))
        if self._fail:
            raise RuntimeError("preprocessing failed")
        return self._result


class _IdentityCursor:
    """Cursor whose preprocessing returns its input, recording it."""

    def __init__(self) -> None:
        self.calls: list = []

    def _preprocess_pyformat_query(self, sql, params=None):
        self.calls.append((sql, params))
        return sql


def test_pyformat_uses_connector_preprocessing() -> None:
    """Pyformat: the cancel text is the preprocessed text, not the template."""
    cursor = _StubCursor("SELECT 'a', 3")
    assert (
        _cancel_sql_text(cursor, _PyformatConnection(), "SELECT %s, %s", ("a", 3))
        == "SELECT 'a', 3"
    )
    assert cursor.calls == [("SELECT %s, %s", ("a", 3))]


def test_qmark_uses_template() -> None:
    """Qmark: the connector sends the template plus server-side bindings."""
    cursor = object()  # no preprocessing routine: must never be touched
    assert _cancel_sql_text(cursor, _QmarkConnection(), "SELECT %s", ("a",)) == "SELECT %s"


def test_missing_is_pyformat_returns_none() -> None:
    """Unknown binding: no cancel text is registered, never a guessed one."""
    assert _cancel_sql_text(_StubCursor("x"), _UnknownConnection(), "SELECT 1", ()) is None


def test_missing_preprocess_returns_none() -> None:
    """Pyformat without the preprocessing routine: no cancel text."""
    assert _cancel_sql_text(object(), _PyformatConnection(), "SELECT %s", ("a",)) is None


def test_preprocess_failure_returns_none() -> None:
    """Preprocessing raising: no cancel text, not the template."""
    cursor = _StubCursor(fail=True)
    assert _cancel_sql_text(cursor, _PyformatConnection(), "SELECT %s", ("a",)) is None


def test_desc_rewrite_mirrored() -> None:
    """The connector rewrites bare DESC to ``describe table <name>``; so does the cancel."""
    assert (
        _cancel_sql_text(object(), _QmarkConnection(), "DESC MYTABLE", ())
        == "describe table MYTABLE"
    )
    assert (
        _cancel_sql_text(object(), _QmarkConnection(), "DESCRIBE foo;", ()) == "describe table foo"
    )
    assert _cancel_sql_text(object(), _QmarkConnection(), "SELECT 1", ()) == "SELECT 1"


def test_whitespace_is_stripped_before_preprocessing() -> None:
    """execute() strips the command (cursor.py:978) before preprocessing.

    A builder with leading/trailing whitespace must cancel with the
    stripped text: the stub receives the stripped command, so the
    strip happens before preprocessing, not after.
    """
    cursor = _IdentityCursor()
    assert (
        _cancel_sql_text(cursor, _PyformatConnection(), "  \n SELECT %s \r\n", ("a",))
        == "SELECT %s"
    )
    assert cursor.calls == [("SELECT %s", ("a",))]
    assert _cancel_sql_text(object(), _QmarkConnection(), "\n\tSELECT %s  ", ("a",)) == "SELECT %s"
    assert (
        _cancel_sql_text(object(), _QmarkConnection(), "  DESC foo\n", ()) == "describe table foo"
    )


def test_no_builder_sql_matches_desc_rewrite() -> None:
    """No real statement is a bare DESC/DESCRIBE, so the rewrite never fires on one."""
    queries = _all_builder_queries()
    assert len(queries) == 20
    for sql, _params in queries:
        assert _DESC_TABLE_RE.match(sql) is None, sql


def test_no_builder_sql_reads_the_server_clock() -> None:
    """Time bounds bind the client scan instant: no CURRENT_TIMESTAMP in any builder.

    The warehouse clock check's own ``SELECT CURRENT_TIMESTAMP()``
    is a fixed statement, not a builder, so it is outside this
    scan by construction.
    """
    for sql, _params in _all_builder_queries():
        upper = sql.upper()
        assert "CURRENT_TIMESTAMP" not in upper, sql
        assert "CURRENT_DATE" not in upper, sql
        assert "SYSDATE" not in upper, sql


def _real_connector_cursor(*, paramstyle: str):
    """An unconnected real cursor in its connected state, capturing sent SQL.

    ``SnowflakeConnection.__init__`` dials the network (``connect()``),
    so the test builds the connection object without ``__init__``
    and fills in the attributes ``connect()`` would have set
    (``_paramstyle``, the converter, ``messages``, defaults, the
    sequence counter, a non-None transport so ``is_closed()`` is
    False). Everything that interpolates is real connector code.
    Returns ``(cursor, connection, captured)`` where ``captured``
    holds the ``sqlText`` the last ``execute()`` sent: ``cmd_query``
    is stubbed to capture it and fail the query by design, so
    ``execute()`` raises and the test asserts on the captured text.
    """
    pytest.importorskip("snowflake.connector")
    from snowflake.connector.connection import (
        DEFAULT_CONFIGURATION,
        DefaultConverterClass,
        SnowflakeConnection,
    )
    from snowflake.connector.cursor import SnowflakeCursor

    conn = object.__new__(SnowflakeConnection)
    for name, (value, _type) in DEFAULT_CONFIGURATION.items():
        setattr(conn, f"_{name}", value)
    conn.messages = []
    conn._paramstyle = paramstyle
    conn.converter = DefaultConverterClass()()
    conn._lock_sequence_counter = threading.Lock()
    conn.sequence_counter = 0
    conn._rest = object()
    captured: dict = {}

    def _capture_cmd_query(query, *args, **kwargs):
        captured["query"] = query
        return {"data": {}, "success": False, "message": "stub failure", "code": 0}

    conn.cmd_query = _capture_cmd_query
    return SnowflakeCursor(conn), conn, captured


def test_real_connector_cancel_text_matches_preprocessing() -> None:
    """Against the real connector: our cancel text is its own preprocessing output.

    Runs under the real connector when importable (py312-snow;
    skipped otherwise). For every builder's real parameter shapes
    — strings with quotes, datetimes, ints, None — the cancel text
    equals ``cursor._preprocess_pyformat_query`` output, and differs
    from the template whenever params are present (so a template
    leak would fail). Under qmark the cancel text is the template.
    """
    cursor, conn, _captured = _real_connector_cursor(paramstyle="pyformat")
    # Golden shape, recorded from the connector: quotes are escaped,
    # None becomes NULL.
    assert (
        _cancel_sql_text(cursor, conn, "SELECT %s, %s FROM T WHERE N = %s", ("a'b", 3, None))
        == "SELECT 'a\\'b', 3 FROM T WHERE N = NULL"
    )
    for sql, params in _all_builder_queries():
        assert _cancel_sql_text(cursor, conn, sql, params) == (
            cursor._preprocess_pyformat_query(sql, params)
        )
        if params:
            assert _cancel_sql_text(cursor, conn, sql, params) != sql
    qmark_cursor, qmark_conn, _qmark_captured = _real_connector_cursor(paramstyle="qmark")
    for sql, params in _all_builder_queries():
        assert _cancel_sql_text(qmark_cursor, qmark_conn, sql, params) == sql


def test_real_connector_cancel_text_matches_sent_sql() -> None:
    """Against the real connector: our cancel text is what execute() sends.

    execute() is driven with a stubbed cmd_query that captures the
    sent text; the stub fails the query by design, so execute()
    raises and the test asserts on the captured text. This catches
    the strip that a comparison against _preprocess_pyformat_query
    alone cannot: the strip happens in execute(), before preprocessing.
    """
    pytest.importorskip("snowflake.connector")
    from snowflake.connector.errors import ProgrammingError

    cursor, conn, captured = _real_connector_cursor(paramstyle="pyformat")
    for sql, params in _all_builder_queries():
        captured.clear()
        with pytest.raises(ProgrammingError):
            cursor.execute(sql, params)
        assert captured["query"] == _cancel_sql_text(cursor, conn, sql, params)
    # Whitespace: execute() strips before sending.
    for sql, params, expected in [
        ("  SELECT %s \n", ("a",), "SELECT 'a'"),
        ("\n\tDESC foo\r\n", (), "describe table foo"),
        ("SELECT 1  ", (), "SELECT 1"),
    ]:
        captured.clear()
        with pytest.raises(ProgrammingError):
            cursor.execute(sql, params)
        assert captured["query"] == expected
        assert captured["query"] == _cancel_sql_text(cursor, conn, sql, params)
    qmark_cursor, qmark_conn, qmark_captured = _real_connector_cursor(paramstyle="qmark")
    qmark_captured.clear()
    with pytest.raises(ProgrammingError):
        qmark_cursor.execute("  SELECT %s ", ("a",))
    assert qmark_captured["query"] == "SELECT %s"
    assert qmark_captured["query"] == _cancel_sql_text(
        qmark_cursor, qmark_conn, "  SELECT %s ", ("a",)
    )


def test_real_connector_provides_the_private_cancel_api() -> None:
    """The connector private API cancel relies on keeps its shape.

    Cancel feature-detects ``_cancel_query(sql, request_id)`` and
    the cursor ``_request_id`` and otherwise lets in-flight reads
    run out, logging only at debug level, so drift in either one
    must fail here rather than silently disable cancellation.
    """
    pytest.importorskip("snowflake.connector")
    from snowflake.connector.connection import SnowflakeConnection

    parameters = list(inspect.signature(SnowflakeConnection._cancel_query).parameters.values())
    assert [parameter.name for parameter in parameters] == ["self", "sql", "request_id"]
    assert all(
        parameter.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD for parameter in parameters
    )
    cursor, _conn, _captured = _real_connector_cursor(paramstyle="pyformat")
    # Pre-initialized, so having the attribute separates a real
    # cursor from one that can never be cancelled.
    assert cursor._request_id is None
