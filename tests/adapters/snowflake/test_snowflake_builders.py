# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Pin the Snowflake statement builders' SQL text and params.

The builders are the single source of truth for each warehouse read:
the extraction from inline SQL must not change a statement's text or
its bound params (the prefetch key is the ``(sql, params)`` pair, so
a drifted builder would miss the cache and re-execute). Each test
below pins one builder's exact output for a representative input.
The name-filter builders (DDL table rows, observed) reuse the
filter helpers for their generated filter text; the fixed parts
and the params are pinned exactly.
"""

from __future__ import annotations

from datetime import UTC, datetime

from dataprune.adapters.snowflake.schema import _TableMeta
from dataprune.adapters.snowflake.statements import (
    _account_usage_probe_query,
    _columns_query,
    _container_rows_query,
    _container_times_query,
    _ddl_container_sentinel_query,
    _ddl_sentinel_query,
    _ddl_table_name_filter,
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


def test_table_meta_query() -> None:
    assert _table_meta_query(DB, SCH, NAME) == (
        "SELECT TABLE_TYPE, CREATED, LAST_DDL, IS_DYNAMIC, IS_HYBRID, IS_ICEBERG FROM "
        '"DATAPRUNE_DEMO".INFORMATION_SCHEMA.TABLES '
        "WHERE TABLE_CATALOG = %s AND TABLE_SCHEMA = %s AND TABLE_NAME = %s",
        (DB, SCH, NAME),
    )


def test_account_usage_probe_query() -> None:
    assert _account_usage_probe_query(DB, SCH, NAME) == (
        "SELECT 1 FROM SNOWFLAKE.ACCOUNT_USAGE.TABLES "
        "WHERE TABLE_CATALOG = %s AND TABLE_SCHEMA = %s AND TABLE_NAME = %s "
        "AND DELETED IS NULL "
        "LIMIT 1",
        (DB, SCH, NAME),
    )


def test_columns_query() -> None:
    assert _columns_query(META) == (
        "SELECT COLUMN_NAME, DATA_TYPE FROM "
        '"DATAPRUNE_DEMO".INFORMATION_SCHEMA.COLUMNS '
        "WHERE TABLE_CATALOG = %s AND TABLE_SCHEMA = %s AND TABLE_NAME = %s "
        "ORDER BY ORDINAL_POSITION",
        (DB, SCH, NAME),
    )


def test_usage_sentinel_query() -> None:
    assert _usage_sentinel_query(WINDOW_START, WINDOW_FILTER, SOURCE_FILTER) == (
        "SELECT DISTINCT QUERY_ID "
        "FROM SNOWFLAKE.ACCOUNT_USAGE.ACCESS_HISTORY, "
        "LATERAL FLATTEN(BASE_OBJECTS_ACCESSED) base "
        "WHERE QUERY_START_TIME >= %s "
        "AND EVENT_SOURCE = 'snowflake_sql' "
        "AND (base.value:objectName::STRING = 'TRUNCATED' "
        "OR base.value:objectId::STRING = '-1' "
        "OR base.value:objectId::STRING = 'TRUNCATED' "
        "OR UPPER(base.value:objectDomain::STRING) = 'TRUNCATED') "
        "LIMIT 11",
        (WINDOW_START,),
    )


def test_flatten_filters_ascii_table() -> None:
    # A plain ASCII table carries no Python-folded twins, so this
    # SQL and these binds are byte-identical to the server-fold
    # read's (verified against it, not just derived from it).
    assert _flatten_filters(META) == (
        "UPPER(base.value:objectDomain::STRING) = 'TABLE'",
        "(UPPER(base.value:objectName::STRING) IN (UPPER(%s), UPPER(%s)) "
        "OR UPPER(base.value:objectName::STRING) LIKE UPPER(%s) ESCAPE '\\\\')",
        [
            "DATAPRUNE_DEMO.DEMO.WIDE_EVENTS",
            '"DATAPRUNE_DEMO"."DEMO"."WIDE_EVENTS"',
            "%WIDE\\_EVENTS%",
        ],
    )


def test_usage_probe_query() -> None:
    domain_filter, object_filter, spellings = _flatten_filters(META)
    assert _usage_probe_query(
        WINDOW_START, WINDOW_FILTER, SOURCE_FILTER, domain_filter, object_filter, spellings
    ) == (
        "SELECT DISTINCT QUERY_ID "
        "FROM SNOWFLAKE.ACCOUNT_USAGE.ACCESS_HISTORY, "
        "LATERAL FLATTEN(BASE_OBJECTS_ACCESSED) base, "
        "LATERAL FLATTEN(base.value:columns, OUTER => TRUE) col "
        f"WHERE {WINDOW_FILTER} AND {SOURCE_FILTER} "
        f"AND {domain_filter} AND {object_filter} "
        "AND (base.value:columns IS NULL "
        "OR NOT IS_ARRAY(base.value:columns) "
        "OR col.value:columnName::STRING = 'TRUNCATED' "
        "OR col.value:columnName::STRING = '' "
        "OR col.value:columnId::STRING IN ('-1', 'TRUNCATED') "
        "OR (col.value IS NOT NULL "
        "AND col.value:columnName::STRING IS NULL)) "
        "LIMIT 1",
        (WINDOW_START, *spellings),
    )


def test_usage_aggregate_query() -> None:
    domain_filter, object_filter, spellings = _flatten_filters(META)
    assert _usage_aggregate_query(
        WINDOW_START, WINDOW_FILTER, SOURCE_FILTER, domain_filter, object_filter, spellings
    ) == (
        "SELECT base.value:objectName::STRING, "
        "col.value:columnName::STRING, COUNT(DISTINCT QUERY_ID) "
        "FROM SNOWFLAKE.ACCOUNT_USAGE.ACCESS_HISTORY, "
        "LATERAL FLATTEN(BASE_OBJECTS_ACCESSED) base, "
        "LATERAL FLATTEN(base.value:columns) col "
        f"WHERE {WINDOW_FILTER} AND {SOURCE_FILTER} "
        f"AND {domain_filter} AND {object_filter} "
        "GROUP BY base.value:objectName::STRING, "
        "col.value:columnName::STRING",
        (WINDOW_START, *spellings),
    )


def test_observed_query() -> None:
    domain_filter, object_filter, spellings = _flatten_filters(META)
    assert _observed_query(META, RETENTION_START, WHEN) == (
        "SELECT DISTINCT base.value:objectName::STRING, "
        "col.value:columnName::STRING "
        "FROM SNOWFLAKE.ACCOUNT_USAGE.ACCESS_HISTORY, "
        "LATERAL FLATTEN(BASE_OBJECTS_ACCESSED) base, "
        "LATERAL FLATTEN(base.value:columns) col "
        "WHERE QUERY_START_TIME >= %s "
        "AND QUERY_START_TIME <= %s "
        "AND EVENT_SOURCE = 'snowflake_sql' "
        f"AND {domain_filter} "
        f"AND {object_filter}",
        (RETENTION_START, WHEN, *spellings),
    )


def test_show_grants_query() -> None:
    assert _show_grants_query(META) == (
        'SHOW GRANTS ON TABLE "DATAPRUNE_DEMO"."DEMO"."WIDE_EVENTS"',
        (),
    )


def test_schema_evolution_query() -> None:
    assert _schema_evolution_query(META) == (
        'SHOW TABLES LIKE \'WIDE_EVENTS\' IN SCHEMA "DATAPRUNE_DEMO"."DEMO"',
        (),
    )


def test_replication_databases_query() -> None:
    assert _replication_databases_query("DATAPRUNE_DEMO") == (
        "SHOW REPLICATION DATABASES LIKE 'DATAPRUNE_DEMO'",
        (),
    )


def test_replication_groups_query() -> None:
    assert _replication_groups_query() == ("SHOW REPLICATION GROUPS", ())


def test_group_databases_query() -> None:
    assert _group_databases_query("REPLICATION", "GRP") == (
        'SHOW DATABASES IN REPLICATION GROUP "GRP"',
        (),
    )


def test_container_times_schema_query() -> None:
    assert _container_times_query("SCHEMA", (DB, SCH)) == (
        'SELECT CREATED, LAST_ALTERED FROM "DATAPRUNE_DEMO".INFORMATION_SCHEMA.SCHEMATA '
        "WHERE SCHEMA_NAME = %s",
        (SCH,),
    )


def test_container_times_database_query() -> None:
    assert _container_times_query("DATABASE", (DB,)) == (
        'SELECT CREATED, LAST_ALTERED FROM "DATAPRUNE_DEMO".INFORMATION_SCHEMA.DATABASES '
        "WHERE DATABASE_NAME = %s",
        (DB,),
    )


def test_ddl_container_sentinel_query() -> None:
    assert _ddl_container_sentinel_query(WHEN) == (
        "SELECT OBJECT_MODIFIED_BY_DDL "
        "FROM SNOWFLAKE.ACCOUNT_USAGE.ACCESS_HISTORY "
        "WHERE QUERY_START_TIME >= %s AND OBJECT_MODIFIED_BY_DDL IS NOT NULL "
        "AND UPPER(OBJECT_MODIFIED_BY_DDL:objectDomain::STRING) "
        "IN ('SCHEMA','DATABASE','TRUNCATED') "
        "AND (UPPER(OBJECT_MODIFIED_BY_DDL:objectName::STRING) = 'TRUNCATED' "
        "OR OBJECT_MODIFIED_BY_DDL:objectId::STRING = '-1' "
        "OR OBJECT_MODIFIED_BY_DDL:objectId::STRING = 'TRUNCATED' "
        "OR UPPER(OBJECT_MODIFIED_BY_DDL:objectDomain::STRING) = 'TRUNCATED') "
        "LIMIT 11",
        (WHEN,),
    )


def test_ddl_sentinel_query() -> None:
    assert _ddl_sentinel_query(WHEN) == (
        "SELECT OBJECT_MODIFIED_BY_DDL "
        "FROM SNOWFLAKE.ACCOUNT_USAGE.ACCESS_HISTORY "
        "WHERE QUERY_START_TIME >= %s AND OBJECT_MODIFIED_BY_DDL IS NOT NULL "
        "AND (UPPER(OBJECT_MODIFIED_BY_DDL:objectName::STRING) = 'TRUNCATED' "
        "OR OBJECT_MODIFIED_BY_DDL:objectId::STRING = '-1' "
        "OR OBJECT_MODIFIED_BY_DDL:objectId::STRING = 'TRUNCATED' "
        "OR UPPER(OBJECT_MODIFIED_BY_DDL:objectDomain::STRING) = 'TRUNCATED') "
        "LIMIT 11",
        (WHEN,),
    )


def test_container_rows_query() -> None:
    assert _container_rows_query(WHEN) == (
        "SELECT QUERY_START_TIME, OBJECT_MODIFIED_BY_DDL "
        "FROM SNOWFLAKE.ACCOUNT_USAGE.ACCESS_HISTORY "
        "WHERE QUERY_START_TIME >= %s AND OBJECT_MODIFIED_BY_DDL IS NOT NULL "
        "AND UPPER(OBJECT_MODIFIED_BY_DDL:objectDomain::STRING) IN ('SCHEMA', 'DATABASE') "
        "AND (OBJECT_MODIFIED_BY_DDL:operationType IS NULL "
        "OR COALESCE(UPPER(OBJECT_MODIFIED_BY_DDL:operationType::STRING), '') "
        "NOT IN ('GRANT','REVOKE','DESCRIBE','SHOW','REFRESH','SUSPEND','RESUME'))",
        (WHEN,),
    )


def test_container_rows_query_filtered() -> None:
    trim = "' ' || CHAR(9) || CHAR(10) || CHAR(11) || CHAR(12) || CHAR(13)"
    top = "OBJECT_MODIFIED_BY_DDL:objectName::STRING"
    dom = "OBJECT_MODIFIED_BY_DDL:objectDomain::STRING"
    p1 = "OBJECT_MODIFIED_BY_DDL:properties:objectName::STRING"
    p2 = "OBJECT_MODIFIED_BY_DDL:properties:swapTargetName::STRING"

    def dots(path):
        return f"(LENGTH(UPPER({path})) - LENGTH(REPLACE(UPPER({path}), '.', '')))"

    def mismatch(path):
        return (
            f"((UPPER({dom}) = 'SCHEMA' AND {dots(path)} <> 1) "
            f"OR (UPPER({dom}) = 'DATABASE' AND {dots(path)} >= 2))"
        )

    like = "LIKE UPPER(%s) ESCAPE '\\\\'"
    contains = " OR ".join(f"UPPER({path}) {like}" for path in (top, top, p1, p1, p2, p2))
    u_top = (
        f"(COALESCE(TRIM(UPPER({top}), {trim}), '') = '' "
        f"OR (TYPEOF(OBJECT_MODIFIED_BY_DDL:objectName) = 'VARCHAR' "
        f"AND REGEXP_INSTR(UPPER({top}), '[^A-Z0-9_$.]') > 0) "
        f"OR (TYPEOF(OBJECT_MODIFIED_BY_DDL:objectName) = 'VARCHAR' "
        f"AND {mismatch(top)}) "
        f"OR TYPEOF(OBJECT_MODIFIED_BY_DDL:objectName) NOT IN ('VARCHAR', 'NULL'))"
    )

    def u_target(field, path):
        vpath = f"OBJECT_MODIFIED_BY_DDL:{field}"
        return (
            f"({vpath} IS NOT NULL AND (COALESCE(TRIM(UPPER({path}), {trim}), '') = '' "
            f"OR REGEXP_INSTR(UPPER({path}), '[^A-Z0-9_$.]') > 0 "
            f"OR {mismatch(path)} "
            f"OR TYPEOF({vpath}) NOT IN ('VARCHAR', 'NULL')))"
        )

    filt = f" AND (({contains}) OR ({u_top} OR {u_target('properties:objectName', p1)} OR {u_target('properties:swapTargetName', p2)}))"
    assert _container_rows_query(WHEN, ("DATAPRUNE_DEMO", "OTHERDB")) == (
        "SELECT QUERY_START_TIME, OBJECT_MODIFIED_BY_DDL "
        "FROM SNOWFLAKE.ACCOUNT_USAGE.ACCESS_HISTORY "
        "WHERE QUERY_START_TIME >= %s AND OBJECT_MODIFIED_BY_DDL IS NOT NULL "
        "AND UPPER(OBJECT_MODIFIED_BY_DDL:objectDomain::STRING) IN ('SCHEMA', 'DATABASE') "
        "AND (OBJECT_MODIFIED_BY_DDL:operationType IS NULL "
        "OR COALESCE(UPPER(OBJECT_MODIFIED_BY_DDL:operationType::STRING), '') "
        "NOT IN ('GRANT','REVOKE','DESCRIBE','SHOW','REFRESH','SUSPEND','RESUME'))" + filt,
        (
            WHEN,
            "%DATAPRUNE\\_DEMO%",
            "%OTHERDB%",
            "%DATAPRUNE\\_DEMO%",
            "%OTHERDB%",
            "%DATAPRUNE\\_DEMO%",
            "%OTHERDB%",
        ),
    )


def test_ddl_table_rows_query() -> None:
    name_filter, name_binds = _ddl_table_name_filter(META)
    assert _ddl_table_rows_query(META, WHEN) == (
        "SELECT QUERY_START_TIME, OBJECT_MODIFIED_BY_DDL "
        "FROM SNOWFLAKE.ACCOUNT_USAGE.ACCESS_HISTORY "
        "WHERE QUERY_START_TIME >= %s AND OBJECT_MODIFIED_BY_DDL IS NOT NULL"
        " AND UPPER(OBJECT_MODIFIED_BY_DDL:objectDomain::STRING) = 'TABLE'"
        f" AND {name_filter}",
        (WHEN, *name_binds),
    )


def test_dependency_query() -> None:
    assert _dependency_query(META) == (
        "SELECT DISTINCT REFERENCING_DATABASE, REFERENCING_SCHEMA, "
        "REFERENCING_OBJECT_NAME, REFERENCING_OBJECT_DOMAIN "
        "FROM SNOWFLAKE.ACCOUNT_USAGE.OBJECT_DEPENDENCIES "
        "WHERE REFERENCED_DATABASE = %s AND REFERENCED_SCHEMA = %s "
        "AND REFERENCED_OBJECT_NAME = %s AND REFERENCED_OBJECT_DOMAIN = 'TABLE'",
        (DB, SCH, NAME),
    )


def test_view_text_query() -> None:
    assert _view_text_query(META) == (
        "SELECT TABLE_SCHEMA, TABLE_NAME, VIEW_DEFINITION "
        'FROM "DATAPRUNE_DEMO".INFORMATION_SCHEMA.VIEWS '
        "WHERE TABLE_SCHEMA <> %s",
        ("INFORMATION_SCHEMA",),
    )


def test_pyformat_builders_escape_percent_in_database() -> None:
    # A spliced identifier beside bind placeholders doubles its
    # percent signs, so client-side interpolation renders one
    # literal percent and every placeholder still binds. Each
    # builder always carries params, which is what makes the
    # connector interpolate at all.
    meta = _TableMeta(db="SALES%DB", sch=SCH, name=NAME, table_type="BASE TABLE")
    queries = [
        _table_meta_query("SALES%DB", SCH, NAME),
        _columns_query(meta),
        _container_times_query("SCHEMA", ("SALES%DB", SCH)),
        _container_times_query("DATABASE", ("SALES%DB",)),
        _view_text_query(meta),
    ]
    for sql, params in queries:
        assert params
        assert '"SALES%%DB"' in sql
        assert '"SALES%DB"' in sql % params
    # The empty-params SHOW builders keep the single percent: with
    # no params the connector sends the statement uninterpolated.
    show_sql, show_params = _show_grants_query(meta)
    assert show_params == ()
    assert '"SALES%DB"' in show_sql
    assert "%%" not in show_sql


def test_pyformat_escape_renders_single_percent_with_connector() -> None:
    # Render through the connector's own client-side pyformat
    # preprocessing, offline: the escaped identifier comes out
    # with a single percent, and the empty-params SHOW text is
    # sent unchanged.
    import pytest

    pytest.importorskip("snowflake.connector")
    from snowflake.connector.connection import SnowflakeConnection
    from snowflake.connector.converter import SnowflakeConverter
    from snowflake.connector.cursor import SnowflakeCursor

    class _StubConnection:
        _interpolate_empty_sequences = False

        def __init__(self) -> None:
            self.converter = SnowflakeConverter()

        _process_params_pyformat = SnowflakeConnection._process_params_pyformat
        _process_single_param = SnowflakeConnection._process_single_param
        _process_params_dict = SnowflakeConnection._process_params_dict

    cursor = SnowflakeCursor.__new__(SnowflakeCursor)
    cursor._connection = _StubConnection()  # type: ignore[attr-defined]
    meta = _TableMeta(db="SALES%DB", sch=SCH, name=NAME, table_type="BASE TABLE")
    # Every builder that splices the database beside bind params
    # always carries params, so the connector always interpolates
    # it: each rendering holds exactly one single-percent name.
    queries = [
        _table_meta_query("SALES%DB", SCH, NAME),
        _columns_query(meta),
        _container_times_query("SCHEMA", ("SALES%DB", SCH)),
        _container_times_query("DATABASE", ("SALES%DB",)),
        _view_text_query(meta),
    ]
    for sql, params in queries:
        assert params
        rendered = cursor._preprocess_pyformat_query(sql, params)
        assert rendered.count('"SALES%DB"') == 1
        assert "%%" not in rendered
    # The empty-params SHOW builders keep the single percent: with
    # no params the connector sends the statement uninterpolated.
    for show_sql, show_params in (_show_grants_query(meta), _schema_evolution_query(meta)):
        assert show_params == ()
        assert cursor._preprocess_pyformat_query(show_sql, show_params) == show_sql


def test_builder_params_are_tuples() -> None:
    """Prefetch keys must be hashable: every builder's params are a tuple."""
    queries = [
        _table_meta_query(DB, SCH, NAME),
        _account_usage_probe_query(DB, SCH, NAME),
        _columns_query(META),
        _usage_sentinel_query(WINDOW_START, WINDOW_FILTER, SOURCE_FILTER),
        _show_grants_query(META),
        _schema_evolution_query(META),
        _replication_databases_query("DATAPRUNE_DEMO"),
        _replication_groups_query(),
        _group_databases_query("REPLICATION", "GRP"),
        _container_times_query("SCHEMA", (DB, SCH)),
        _ddl_container_sentinel_query(WHEN),
        _ddl_sentinel_query(WHEN),
        _container_rows_query(WHEN),
        _ddl_table_rows_query(META, WHEN),
        _dependency_query(META),
        _view_text_query(META),
        _observed_query(META, RETENTION_START, WHEN),
    ]
    for sql, params in queries:
        assert isinstance(sql, str)
        assert isinstance(params, tuple)
        hash((sql, params))
