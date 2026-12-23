# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Offline unit tests for the Snowflake adapter (fake connection/cursor).

No Snowflake driver, network, or credentials are involved: the fake cursor
dispatches on the SQL markers the adapter queries by
(INFORMATION_SCHEMA.COLUMNS / TABLES / ACCESS_HISTORY).
"""

from __future__ import annotations

import json
import re
import sys
import threading
import time
from datetime import UTC, datetime

import pytest
from guard_contexts import make_guard_context
from snowflake_canned import (
    FQN,
    TABLE,
    FakeConnection,
    FakeCursor,
    FakeScript,
    fake_container_times,
)
from snowflake_canned import make_adapter as _adapter
from snowflake_semantic_fake import check_show_statements, check_sql_functions

import dataprune.core.clock as _product_clock
from dataprune.adapters import ADAPTER_REGISTRY
from dataprune.adapters._accessors import adapter_close, drain_failed_closes
from dataprune.adapters._contract import LineageUnavailableError, provides_protocol
from dataprune.adapters.prefetch import PrefetchQueue
from dataprune.adapters.protocols import (
    Failed,
    KeepAliveCheckProvider,
    KeepAliveProvider,
    Known,
    OwnerProvider,
    ScanContext,
    Unknown,
)
from dataprune.adapters.snowflake import (
    SnowflakeAdapter,
    SnowflakeAdapterError,
    SnowflakeUsageUnavailableError,
)
from dataprune.adapters.snowflake.identifiers import (
    tag_key_matches_table,
    tag_key_removal_match,
)
from dataprune.core.adapter_values import checkpoint, schema_kind, usage_rows
from dataprune.core.config import DataPruneConfig
from dataprune.core.keep_alive.providers import (
    DecisionKeepAliveProvider,
    adapter_keep_alive_provider,
)
from dataprune.core.pipeline import DataPrunePipeline
from dataprune.core.tag_keys import TAG_FORMAT_MARKER, encode_tag_key

# Live at import: the adapter binds this instant into its time bounds,
# which the fakes judge against their own live server time.
_SCAN_NOW = datetime.now(UTC)
_SCAN_TODAY = _SCAN_NOW.astimezone().date()


def _usage(adapter, table, days):
    """This adapter's usage rows in the legacy shape, through core's mapper."""
    return usage_rows(adapter.get_column_usage(table, days), "snowflake")


def _kinds(adapter, table):
    """This adapter's schema kinds in the legacy shape, through core's mapper."""
    return {schema_kind(col.kind) for col in adapter.get_all_columns(table)}


def _checkpoint(adapter, table, days):
    """This adapter's checkpoint in the legacy shape, through core's mapper."""
    return checkpoint(adapter.get_recency_checkpoint_columns(table, days), "snowflake", table)


@pytest.fixture(autouse=True)
def _force_serial_prefetch(monkeypatch):
    """No prefetch pool may be built in this file.

    ``FakeConnection.cursor()`` returns one shared ``FakeCursor``
    (``execute`` sets ``self._sql``, ``fetchall`` reads it), so
    concurrent reads would cross-wire results between statements.
    Every adapter built here is serial (``max_concurrency=1`` or no
    scan context). The guard is on construction, not on submit:
    submit failures are swallowed by design (best-effort fallback),
    so patching submit would not fail loudly.
    """

    def guarded_init(self, *args, **kwargs):
        raise AssertionError(
            "test_snowflake_adapter.py is serial-only (shared FakeCursor): "
            "a concurrent adapter would cross-wire results; pass max_concurrency=1"
        )

    monkeypatch.setattr(PrefetchQueue, "__init__", guarded_init)


def test_prefetch_guard_rejects_concurrent_adapter() -> None:
    """The file-level guard fails loudly if a concurrent adapter is built here."""
    adapter = SnowflakeAdapter(max_concurrency=8)
    with pytest.raises(AssertionError, match="serial-only"):
        adapter.set_scan_context(
            ScanContext(
                tables=(),
                usage_window_days=30,
                min_age_days=30,
                lineage_enabled=False,
                now=_SCAN_NOW,
                today=_SCAN_TODAY,
            )
        )


def test_registry_has_snowflake():
    assert ADAPTER_REGISTRY["snowflake"] is SnowflakeAdapter


def test_schema_from_information_schema():
    adapter = _adapter(FakeScript(columns=["A", "B"]))
    assert [c.name for c in adapter.get_all_columns(TABLE)] == ["A", "B"]


def test_schema_table_not_found_raises():
    adapter = _adapter(FakeScript(table_exists=False))
    with pytest.raises(SnowflakeAdapterError, match="not found"):
        adapter.get_all_columns(TABLE)


def test_schema_empty_columns_raises():
    adapter = _adapter(FakeScript(columns=[]))
    with pytest.raises(SnowflakeAdapterError, match="no columns"):
        adapter.get_all_columns(TABLE)


def test_identifier_injection_rejected():
    adapter = _adapter(FakeScript())
    with pytest.raises(SnowflakeAdapterError, match="Invalid Snowflake identifier"):
        adapter.get_all_columns("DB.SCHEMA.TBL; DROP TABLE X; --")
    with pytest.raises(SnowflakeAdapterError, match="Invalid table name"):
        adapter.get_all_columns("A.B.C.D")


def test_split_table_quoted_preserves_case():
    from dataprune.adapters.snowflake.identifiers import _split_table

    assert _split_table('DB.SCH."MixedCase"', None, None) == ("DB", "SCH", "MixedCase")
    assert _split_table('"my db"."my sch"."my tbl"', None, None) == (
        "my db",
        "my sch",
        "my tbl",
    )
    assert _split_table("db.sch.tbl", None, None) == ("DB", "SCH", "TBL")


def test_split_table_escaped_quotes():
    from dataprune.adapters.snowflake.identifiers import _split_table

    assert _split_table('DB.SCH."Q""UOTE"', None, None) == ("DB", "SCH", 'Q"UOTE')
    # Dots inside quotes stay in the part.
    assert _split_table('DB."S.CH".T', None, None) == ("DB", "S.CH", "T")


def test_split_table_bad_shapes_raise_adapter_error():
    from dataprune.adapters.snowflake.identifiers import _split_table

    for bad in ('DB.SCH."unterminated', "DB..T", '"A"."B"."C"."D"', "DB.SCH."):
        with pytest.raises(SnowflakeAdapterError):
            _split_table(bad, None, None)


def test_canonical_fqn_minimal_quoting():
    from dataprune.adapters.snowflake.identifiers import canonical_table_name

    assert canonical_table_name("db.sch.tbl", None, None) == "DB.SCH.TBL"
    assert canonical_table_name('DB.SCH."MixedCase"', None, None) == 'DB.SCH."MixedCase"'
    # Quoted-but-upper renders bare: it round-trips to the same stored name.
    assert canonical_table_name('"MIXEDCASE"', "DB", "SCH") == "DB.SCH.MIXEDCASE"
    assert canonical_table_name("tbl", "DB", "SCH") == "DB.SCH.TBL"


def test_identifier_identity_is_the_stored_form():
    from dataprune.adapters.snowflake.identifiers import _Identifier

    # Unquoted parts upper-fold and quoted parts keep case, so the
    # quoted spelling of a stored name is the same identifier and a
    # quoted case-variant is a different one.
    assert _Identifier.from_part("orders", False) == _Identifier.from_part("ORDERS", True)
    assert _Identifier.from_part("orders", True) != _Identifier.from_part("ORDERS", False)
    assert _Identifier.from_part(" PAD", True).stored == " PAD"
    # Pyformat rendering doubles a literal percent for interpolation.
    assert _Identifier.from_stored("SALES%DB").sql_pyformat() == '"SALES%%DB"'


def test_percent_database_name_scans_schema_usage_and_lineage():
    # A quoted database name containing % is valid input: the reads
    # that splice it beside bind placeholders must still run.
    table = '"SALES%DB".PUBLIC.ORDERS'
    fqn = "SALES%DB.PUBLIC.ORDERS"
    script = FakeScript(
        columns=["A"],
        usage_agg_rows=[(fqn, "A", 1)],
        view_rows=[("PUBLIC", "V1", "select * from orders")],
        created=_days_ago(400),
        last_ddl=_days_ago(400),
    )
    adapter = SnowflakeAdapter(table_name=table, connection=FakeConnection(script, table=table))
    assert [c.name for c in adapter.get_all_columns(table)] == ["A"]
    usage = {m.name: m.query_count for m in _usage(adapter, table, 30)}
    assert usage == {"A": 1}
    assert adapter.get_downstream_consumers(table, "A") == Known(['"SALES%DB".PUBLIC.V1 (VIEW)'])
    # The proof still refuses: a database name needing quotes is
    # unprovable under the quoted-container rule, truthfully.
    result = _checkpoint(adapter, table, 90)
    assert result.status == "ok"
    assert result.columns == set()
    assert "needs quoting" in result.unproven_reasons["A"]


def test_usage_column_name_matches_case_exact():
    script = FakeScript(
        columns=["NOTES", "notes"],
        usage_agg_rows=[(FQN, '"notes"', 1)],
    )
    adapter = _adapter(script)
    # History renders column names verbatim, with no quotes added, so
    # a '"notes"' entry matches no stored column exactly. It matches
    # `notes` after unquoting, so that column's usage is UNKNOWN,
    # never 0 and never credited to the match.
    assert adapter.get_column_usage(TABLE, 30) == []


def test_usage_trim_only_column_name_is_unknown():
    script = FakeScript(
        columns=["PAD"],
        usage_agg_rows=[(FQN, " PAD", 1)],
    )
    adapter = _adapter(script)
    # A leading-space history name matches `PAD` only after trimming.
    assert adapter.get_column_usage(TABLE, 30) == []


def test_usage_unmatched_column_name_is_zero():
    script = FakeScript(
        columns=["A"],
        usage_agg_rows=[(FQN, "ZZZ", 1)],
    )
    adapter = _adapter(script)
    # A history name matching no stored column even after
    # normalizing is another column's read, not this column's.
    usage = {m.name: m.query_count for m in _usage(adapter, TABLE, 30)}
    assert usage == {"A": 0}


def test_usage_object_name_matches_quoted_exact():
    script = FakeScript(
        columns=["A"],
        usage_agg_rows=[
            ('DATAPRUNE_DEMO.DEMO."MixedCase"', "A", 1),
        ],
    )
    adapter = _adapter(script)
    usage = {m.name: m.query_count for m in _usage(adapter, 'DATAPRUNE_DEMO.DEMO."MixedCase"', 30)}
    assert usage == {"A": 1}


def test_usage_quoted_bare_ambiguity_marks_unknown():
    # History serialization of quoted names is undocumented: a bare
    # spelling of a quoted table might be this table, so its reads
    # cannot be silently dropped nor safely counted.
    script = FakeScript(
        columns=["A"],
        usage_agg_rows=[
            ('DATAPRUNE_DEMO.DEMO."MixedCase"', "A", 1),
            ("DATAPRUNE_DEMO.DEMO.MIXEDCASE", "A", 5),
        ],
    )
    adapter = _adapter(script)
    assert adapter.get_column_usage('DATAPRUNE_DEMO.DEMO."MixedCase"', 30) == []


def test_usage_probe_hit_makes_unknown_not_partial_counts():
    script = FakeScript(
        usage_agg_rows=[(FQN, "A", 2)],
        usage_probe_rows=[("q9",)],
    )
    adapter = _adapter(script)
    # A sentinel hit means some reads hid their columns: UNKNOWN, never 0
    # and never the partial counts.
    assert adapter.get_column_usage(TABLE, 30) == []
    warnings = adapter.get_schema_warnings()
    assert warnings, "a truncation warning must name the cause"
    assert "truncat" in next(iter(warnings.values())).lower()


def test_usage_truncated_object_name_skipped_not_poisonous():
    script = FakeScript(usage_agg_rows=[("TRUNCATED", "A", 1), (FQN, "A", 1)])
    adapter = _adapter(script)
    usage = {m.name: m.query_count for m in _usage(adapter, TABLE, 30)}
    assert usage == {"A": 1, "B": 0, "C": 0}


@pytest.mark.parametrize("table_type", ["MATERIALIZED VIEW", "EXTERNAL TABLE"])
def test_mv_and_external_map_to_derived(table_type):
    adapter = _adapter(FakeScript(table_type=table_type))
    kinds = _kinds(adapter, TABLE)
    assert kinds == {"derived"}


def test_dynamic_table_maps_to_derived():
    script = FakeScript(is_dynamic="YES")
    adapter = _adapter(script)
    kinds = _kinds(adapter, TABLE)
    assert kinds == {"derived"}


@pytest.mark.parametrize("flag", ["is_hybrid", "is_iceberg"])
def test_hybrid_and_iceberg_usage_unknown(flag):
    script = FakeScript(**{flag: "YES"})
    adapter = _adapter(script)
    # Reads through other engines are invisible: UNKNOWN, never 0.
    assert adapter.get_column_usage(TABLE, 30) == []
    assert adapter.get_schema_warnings()


def test_null_dynamic_flag_makes_column_kind_unknown():
    # A NULL IS_DYNAMIC is unknown, not absent: the column kind
    # is unknown, so the column-kind guard keeps the column.
    script = FakeScript(is_dynamic=None)
    adapter = _adapter(script)
    kinds = _kinds(adapter, TABLE)
    assert kinds == {None}


def test_null_dynamic_flag_warns_and_declares_column_kind():
    # The damaged cell is named in a schema warning, and the
    # adapter declares column kinds present, so an all-unknown
    # result reads as a source failure.
    script = FakeScript(is_dynamic=None)
    adapter = _adapter(script)
    adapter.get_all_columns(TABLE)
    assert "column kind unknown: the IS_DYNAMIC flag could not be read; every column is kept" in (
        " ".join(adapter.get_schema_warnings().values())
    )
    assert SnowflakeAdapter.declared_capabilities["column_kind"] is True


def test_scan_warning_key_files_dynamic_warning_under_column_kind():
    # Only the exact IS_DYNAMIC warning files under the
    # column-kind key; usage warnings and joined per-table
    # strings stay usage-quality.
    dynamic_warning = (
        "column kind unknown: the IS_DYNAMIC flag could not be read; every column is kept"
    )
    assert SnowflakeAdapter.scan_warning_key(dynamic_warning) == "snowflake_column_kind"
    assert (
        SnowflakeAdapter.scan_warning_key("usage unknown: reads could not be counted")
        == "snowflake_usage_quality"
    )
    joined = dynamic_warning + "; usage unknown: reads could not be counted"
    assert SnowflakeAdapter.scan_warning_key(joined) == "snowflake_usage_quality"


@pytest.mark.parametrize("value", ["  ", "MAYBE"])
def test_unreadable_dynamic_flag_makes_column_kind_unknown(value):
    script = FakeScript(is_dynamic=value)
    adapter = _adapter(script)
    kinds = _kinds(adapter, TABLE)
    assert kinds == {None}


def test_short_tables_row_makes_column_kind_unknown(monkeypatch):
    # A TABLES row missing the IS_DYNAMIC cell leaves the kind
    # unknown, never native.
    script = FakeScript()
    orig_fetchall = FakeCursor.fetchall

    def short_fetchall(self):
        rows = orig_fetchall(self)
        if "INFORMATION_SCHEMA.TABLES" in self._sql:
            return [row[:3] for row in rows]
        return rows

    monkeypatch.setattr(FakeCursor, "fetchall", short_fetchall)
    adapter = _adapter(script)
    kinds = _kinds(adapter, TABLE)
    assert kinds == {None}


def test_known_no_engine_flags_count_usage():
    # Control: known NO/NO flags count usage as before.
    script = FakeScript(
        usage_agg_rows=[(FQN, "A", 1)],
        is_hybrid="NO",
        is_iceberg="NO",
    )
    adapter = _adapter(script)
    usage = {m.name: m.query_count for m in _usage(adapter, TABLE, 30)}
    assert usage == {"A": 1, "B": 0, "C": 0}


@pytest.mark.parametrize(
    "altered", [pytest.param(True, id="ordinary"), pytest.param(False, id="transient")]
)
def test_recorded_live_tables_row_counts_usage_and_native_kind(altered):
    # Row shape recorded from a live account: BASE TABLE with all
    # engine flags NO; an ordinary table created, replaced, then
    # altered has LAST_DDL 0.734s after CREATED, a never-altered
    # transient table has LAST_DDL equal to CREATED. Strict flag
    # parsing costs such tables nothing.
    from datetime import timedelta

    created = _days_ago(400)
    script = FakeScript(
        columns=["A", "B"],
        usage_agg_rows=[(FQN, "A", 3)],
        created=created,
        last_ddl=created + timedelta(seconds=0.734) if altered else created,
        is_dynamic="NO",
        is_hybrid="NO",
        is_iceberg="NO",
    )
    adapter = _adapter(script)
    meta = adapter._table_meta(TABLE)
    assert meta.is_dynamic is False
    assert meta.is_hybrid is False
    assert meta.is_iceberg is False
    assert _kinds(adapter, TABLE) == {"native"}
    usage = {m.name: m.query_count for m in _usage(adapter, TABLE, 30)}
    assert usage == {"A": 3, "B": 0}


def test_null_hybrid_flag_makes_usage_unknown():
    # A NULL IS_HYBRID is unknown, not absent: reads outside
    # Snowflake SQL cannot be ruled out, so usage is UNKNOWN.
    script = FakeScript(usage_agg_rows=[(FQN, "A", 1)], is_hybrid=None)
    adapter = _adapter(script)
    assert adapter.get_column_usage(TABLE, 30) == []
    assert "hybrid/Iceberg flags could not be read" in " ".join(
        adapter.get_schema_warnings().values()
    )


def test_blank_iceberg_flag_makes_usage_unknown():
    script = FakeScript(usage_agg_rows=[(FQN, "A", 1)], is_iceberg="  ")
    adapter = _adapter(script)
    assert adapter.get_column_usage(TABLE, 30) == []
    assert "hybrid/Iceberg flags could not be read" in " ".join(
        adapter.get_schema_warnings().values()
    )


def test_unrecognised_hybrid_flag_makes_usage_unknown():
    script = FakeScript(usage_agg_rows=[(FQN, "A", 1)], is_hybrid="MAYBE")
    adapter = _adapter(script)
    assert adapter.get_column_usage(TABLE, 30) == []
    assert "hybrid/Iceberg flags could not be read" in " ".join(
        adapter.get_schema_warnings().values()
    )


def test_short_tables_row_makes_usage_unknown(monkeypatch):
    # A TABLES row missing the flag cells leaves both flags
    # unknown: usage is UNKNOWN, never counted.
    script = FakeScript(usage_agg_rows=[(FQN, "A", 1)])
    orig_fetchall = FakeCursor.fetchall

    def short_fetchall(self):
        rows = orig_fetchall(self)
        if "INFORMATION_SCHEMA.TABLES" in self._sql:
            return [row[:4] for row in rows]
        return rows

    monkeypatch.setattr(FakeCursor, "fetchall", short_fetchall)
    adapter = _adapter(script)
    assert adapter.get_column_usage(TABLE, 30) == []
    assert "hybrid/Iceberg flags could not be read" in " ".join(
        adapter.get_schema_warnings().values()
    )


def test_tables_row_selects_flags_and_ddl():
    adapter = _adapter(FakeScript())
    adapter.get_all_columns(TABLE)
    selects = [
        s for s in adapter._connection.cursor_obj.executed if "INFORMATION_SCHEMA.TABLES" in s
    ]
    assert len(selects) == 1
    for column in (
        "TABLE_TYPE",
        "CREATED",
        "LAST_DDL",
        "IS_DYNAMIC",
        "IS_HYBRID",
        "IS_ICEBERG",
    ):
        assert column in selects[0]


def test_last_ddl_parsed_from_tables_row():
    script = FakeScript(last_ddl="2026-01-02 03:04:05")
    adapter = _adapter(script)
    meta = adapter._table_meta(TABLE)
    assert meta.last_ddl is not None
    assert (meta.last_ddl.year, meta.last_ddl.month, meta.last_ddl.day) == (2026, 1, 2)


def test_no_show_tables_in_schema_usage_lineage_paths():
    # Table flags always come from INFORMATION_SCHEMA.TABLES, never SHOW
    # TABLES. SHOW GRANTS (share detection, a SHOW-only property) is the
    # only SHOW these paths may issue; its shape is pinned separately, as
    # is recency's SHOW for the SHOW-only schema-evolution flag.
    script = FakeScript(
        usage_agg_rows=[(FQN, "A", 1)],
        observed_rows=[(FQN, "A")],
        dependency_rows=[("OTHER_DB", "S1", "V1", "VIEW")],
    )
    adapter = _adapter(script)
    adapter.get_all_columns(TABLE)
    adapter.get_column_usage(TABLE, 30)
    adapter.get_downstream_consumers(TABLE, "A")
    executed = adapter._connection.cursor_obj.executed
    assert [s for s in executed if s.startswith("SHOW TABLES")] == []
    shows = [s for s in executed if s.startswith("SHOW")]
    # The failover membership read runs in the usage path: an
    # unreadable member list makes the table's usage unknown
    # (get_column_usage), so exactly one replication listing runs
    # per scan; SHOW GRANTS (share detection) is the only other
    # SHOW these paths may issue.
    assert [s for s in shows if not s.startswith("SHOW GRANTS ON TABLE")] == [
        "SHOW REPLICATION GROUPS"
    ]


def test_table_missing_from_account_usage_is_unknown():
    script = FakeScript(in_account_usage=False)
    adapter = _adapter(script)
    # Shared/imported (or newer than the usage latency): history incomplete.
    assert adapter.get_column_usage(TABLE, 30) == []
    assert adapter.get_schema_warnings()


def test_dropped_namesake_does_not_count_as_live_table():
    """A dropped table of the same name must not satisfy the existence probe."""

    class _Cursor:
        def __init__(self):
            self.description = []
            self.executed: list[tuple[str, tuple]] = []
            self._sql = ""

        def execute(self, sql, params=()):
            self.executed.append((sql, tuple(params or ())))
            self._sql = sql

        def fetchall(self):
            if self._sql.startswith("SELECT CURRENT_TIMESTAMP()"):
                # The warehouse clock agrees with the product clock.
                return [(_product_clock.datetime.now(UTC),)]
            if "INFORMATION_SCHEMA.TABLES" in self._sql:
                return [("BASE TABLE", _days_ago(400), _days_ago(400), "NO", "NO", "NO")]
            if "ACCOUNT_USAGE.TABLES" in self._sql:
                # Only a dropped namesake exists: it matches without
                # the dropped filter, and is omitted with it.
                return [(1,)] if "DELETED IS NULL" not in self._sql else []
            return []

        def close(self):
            pass

    class _Connection:
        def __init__(self):
            self.cursor_obj = _Cursor()

        def cursor(self):
            return self.cursor_obj

        def close(self):
            pass

    connection = _Connection()
    adapter = SnowflakeAdapter(table_name=TABLE, connection=connection)
    assert adapter._table_meta(TABLE).in_account_usage is False
    assert adapter.get_column_usage(TABLE, 30) == []
    assert "not visible" in adapter.get_schema_warnings()[TABLE]
    probe = [
        (sql, params)
        for sql, params in connection.cursor_obj.executed
        if "ACCOUNT_USAGE.TABLES" in sql
    ]
    assert len(probe) == 1
    assert "DELETED IS NULL" in probe[0][0]
    assert probe[0][1] == ("DATAPRUNE_DEMO", "DEMO", "WIDE_EVENTS")


def test_usage_sql_is_server_side():
    script = FakeScript(usage_agg_rows=[(FQN, "A", 1)])
    adapter = _adapter(script)
    adapter.get_column_usage(TABLE, 30)
    usage_sql = [s for s in adapter._connection.cursor_obj.executed if "ACCESS_HISTORY" in s]
    assert usage_sql, "expected an ACCESS_HISTORY query"
    assert not any("BASE_OBJECTS_ACCESSED" in s and "FLATTEN" not in s for s in usage_sql), (
        "must not fetch raw BASE_OBJECTS_ACCESSED without server-side flattening"
    )
    main = [s for s in usage_sql if "GROUP BY" in s]
    assert len(main) == 1
    assert "LATERAL FLATTEN" in main[0]
    assert "COUNT(DISTINCT QUERY_ID)" in main[0]
    assert "EVENT_SOURCE" in main[0] and "snowflake_sql" in main[0]
    assert "UPPER(base.value:objectDomain::STRING) = 'TABLE'" in main[0]
    assert "UPPER(base.value:objectName::STRING) IN" in main[0]
    probe = [s for s in usage_sql if "OUTER" in s]
    assert len(probe) == 1, "expected a separate sentinel/coverage probe"
    assert "TRUNCATED" in probe[0] and "-1" in probe[0]
    assert "UPPER(base.value:objectDomain::STRING) = 'TABLE'" in probe[0]


def test_usage_binds_window_and_object_name(frozen_clock):
    from datetime import timedelta

    script = FakeScript(usage_agg_rows=[(FQN, "A", 1)])
    adapter = _adapter(script)
    adapter.get_column_usage(TABLE, 30)
    cursor = adapter._connection.cursor_obj
    for sql, params in zip(cursor.executed, cursor.params):
        if "GROUP BY" in sql:
            assert params[0] == frozen_clock - timedelta(days=30)
            assert FQN in params[1:]
            assert all(p == p.upper() for p in params[1:])
            break
    else:
        pytest.fail("no aggregate usage query executed")


def test_usage_binds_unfolded_spellings_for_quoted_table():
    table = 'DATAPRUNE_DEMO.DEMO."MixedCase"'
    script = FakeScript(usage_agg_rows=[(table, "A", 1)])
    adapter = SnowflakeAdapter(table_name=table, connection=FakeConnection(script))
    adapter.get_column_usage(table, 30)
    cursor = adapter._connection.cursor_obj
    for sql, params in zip(cursor.executed, cursor.params):
        if "GROUP BY" in sql:
            assert 'DATAPRUNE_DEMO.DEMO."MixedCase"' in params[1:]
            assert "IN (UPPER(%s)" in sql
            assert "LIKE UPPER(%s)" in sql
            break
    else:
        pytest.fail("no aggregate usage query executed")


def test_usage_counts_distinct_queries_per_column():
    script = FakeScript(
        usage_agg_rows=[
            (FQN, "A", 2),
            (FQN, "B", 1),
            ("OTHER_DB.DEMO.WIDE_EVENTS", "A", 9),
        ],
    )
    adapter = _adapter(script)
    usage = {m.name: m.query_count for m in _usage(adapter, TABLE, 30)}
    assert usage == {"A": 2, "B": 1, "C": 0}


def test_usage_no_rows_for_table_is_unknown_not_zero():
    # No ACCESS_HISTORY row for this table: latency gap and never-queried
    # are indistinguishable, so usage is UNKNOWN (empty list -> pipeline
    # treats every column as unknown, fail closed).
    adapter = _adapter(FakeScript())
    assert adapter.get_column_usage(TABLE, 30) == []


def test_usage_other_tables_do_not_create_coverage():
    script = FakeScript(usage_agg_rows=[("OTHER_DB.DEMO.WIDE_EVENTS", "A", 1)])
    adapter = _adapter(script)
    assert adapter.get_column_usage(TABLE, 30) == []


@pytest.mark.parametrize(
    "row",
    [
        (FQN, None, 1),
        (FQN, "A", "not-a-count"),
        (FQN, "A"),
    ],
)
def test_usage_malformed_aggregate_row_raises_not_empty(row):
    script = FakeScript(usage_agg_rows=[row])
    adapter = _adapter(script)
    with pytest.raises(SnowflakeUsageUnavailableError):
        adapter.get_column_usage(TABLE, 30)


def test_usage_connection_failure_raises_not_empty():
    adapter = _adapter(FakeScript(raise_on="ACCESS_HISTORY"))
    with pytest.raises(SnowflakeUsageUnavailableError):
        adapter.get_column_usage(TABLE, 30)


def test_usage_created_date_always_unknown():
    script = FakeScript(usage_agg_rows=[(FQN, "A", 1)])
    adapter = _adapter(script)
    for meta in _usage(adapter, TABLE, 30):
        assert meta.created_date == ""


def test_usage_rows_carry_no_data_type():
    # Usage rows carry no type: the schema owns data_type now, so the
    # legacy view reads None for every usage row.
    script = FakeScript(
        usage_agg_rows=[(FQN, "A", 2), (FQN, "B", 1)],
        column_types={"A": "NUMBER", "B": None, "C": "TIMESTAMP_NTZ"},
    )
    adapter = _adapter(script)
    types = {m.name: m.data_type for m in _usage(adapter, TABLE, 30)}
    assert types == {"A": None, "B": None, "C": None}


def test_pipeline_unknown_usage_keeps_the_schema_type():
    # Usage is unknown for both columns (no usage rows), yet each
    # column keeps the type the schema reported: the type comes from
    # the schema only, never from the usage rows.
    script = FakeScript(columns=["A", "B"])
    adapter = _adapter(script)
    pipeline = DataPrunePipeline(
        usage_provider=adapter,
        schema_provider=adapter,
        lineage_provider=None,
        owner_provider=None,
        keep_alive_provider=None,
        cleanup_list_provider=None,
        config=_pipeline_config(),
    )
    usage_meta = pipeline.discover(TABLE).columns
    by_name = {m.name: m for m in usage_meta}
    assert by_name["A"].query_count is None
    assert by_name["A"].data_type == "TEXT"
    assert by_name["B"].data_type == "TEXT"


def test_column_kind_base_table_native():
    assert (
        schema_kind(_adapter(FakeScript(table_type="BASE TABLE")).get_all_columns(TABLE)[0].kind)
        == "native"
    )
    # Views are refused outright (test_view_scan_refused); MVs, external
    # and dynamic tables map to derived (dedicated tests above).


def test_checkpoint_columns_from_old_access():
    # Young dbt-style table: a post-cutoff CREATE OR REPLACE snapshot
    # lists the columns, so continuity holds and the observed A/B
    # prove despite the young CREATED.
    from datetime import datetime, timedelta

    script = FakeScript(
        observed_rows=[(FQN, "A"), (FQN, "B")],
        ddl_rows=[_replace_entry("A", "B")],
        created=datetime.now(UTC) - timedelta(days=10),
        last_ddl=datetime.now(UTC) - timedelta(days=10),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == {"A", "B"}
    assert result.warning is None


def test_checkpoint_zero_threshold_covers_whole_schema():
    adapter = _adapter(FakeScript(columns=["A", "B"]))
    result = _checkpoint(adapter, TABLE, 0)
    assert result.status == "ok"
    assert result.columns == {"A", "B"}


def test_checkpoint_failure_is_unavailable_not_empty_ok():
    adapter = _adapter(FakeScript(raise_on="ACCESS_HISTORY", last_ddl=_days_ago(10)))
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status != "ok"
    assert result.warning
    assert result.columns == set()


def _ddl_row(operation, properties=None, object_name=FQN, ts=None, domain="TABLE"):
    """A DDL history row; ts=None serves the scenario's LAST_DDL."""
    import json as json_lib

    return (
        ts,
        json_lib.dumps(
            {
                "objectDomain": domain,
                "objectName": object_name,
                "operationType": operation,
                "properties": properties,
            }
        ),
    )


def test_checkpoint_ignores_unmatched_objects():
    script = FakeScript(
        observed_rows=[
            ("OTHER_DB.DEMO.WIDE_EVENTS", "A"),
            ("DATAPRUNE_DEMO.DEMO.WIDE_EVENTS", "ZZZ"),
        ],
        ddl_rows=[],
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    # Nothing observed for our columns; DDL path proves them instead.
    assert result.status == "ok"
    assert result.columns == {"A", "B", "C"}


def test_checkpoint_shortcut_proves_unobserved_columns():
    script = FakeScript(observed_rows=[], ddl_rows=[])
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == {"A", "B", "C"}


def test_column_added_between_tables_and_columns_reads_is_unproven(monkeypatch):
    # A column added after the TABLES read but before the COLUMNS
    # read is listed while the cached LAST_DDL predates its ADD:
    # the re-read sees the moved LAST_DDL and proves nothing.
    from datetime import datetime

    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[],
        ddl_rows=[],
        created=_days_ago(400),
        last_ddl=_days_ago(400),
    )
    orig_fetchall = FakeCursor.fetchall
    fired = []

    def racing_fetchall(self):
        rows = orig_fetchall(self)
        if "INFORMATION_SCHEMA.TABLES" in self._sql and not fired:
            fired.append(True)
            script.columns = ["A", "B", "NEWCOL"]
            script.last_ddl = datetime.now(UTC)
        return rows

    monkeypatch.setattr(FakeCursor, "fetchall", racing_fetchall)
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert fired
    assert result.status == "ok"
    assert result.columns == set()
    assert "metadata changed" in result.unproven_reasons["NEWCOL"]


def test_unchanged_tables_reread_keeps_shortcut_proof():
    # Control: an unchanged re-read keeps the shortcut proof, and
    # the TABLES row is read twice (once for the meta, once to
    # confirm it still postdates the column read).
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[],
        ddl_rows=[],
        created=_days_ago(400),
        last_ddl=_days_ago(400),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == {"A", "B"}
    executed = adapter._connection.cursor_obj.executed
    assert len([s for s in executed if "INFORMATION_SCHEMA.TABLES" in s]) == 2


@pytest.mark.parametrize("mode", ["raise", "empty"])
def test_tables_reread_failure_fails_checkpoint(mode, monkeypatch):
    # A failed re-read is a checkpoint failure, never a proof on
    # the stale meta.
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[],
        ddl_rows=[],
        created=_days_ago(400),
        last_ddl=_days_ago(400),
    )
    orig_fetchall = FakeCursor.fetchall
    tables_reads = []

    def failing_fetchall(self):
        if "INFORMATION_SCHEMA.TABLES" in self._sql:
            tables_reads.append(True)
            if len(tables_reads) > 1:
                if mode == "raise":
                    raise RuntimeError("tables boom")
                return []
        return orig_fetchall(self)

    monkeypatch.setattr(FakeCursor, "fetchall", failing_fetchall)
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "checkpoint_query_failed"
    assert result.columns == set()
    assert "table metadata re-read failed" in (result.warning or "")


def test_checkpoint_young_table_unproven_with_truthful_reason():
    from datetime import datetime, timedelta

    script = FakeScript(
        observed_rows=[],
        ddl_rows=[],
        created=datetime.now(UTC) - timedelta(days=10),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == set()
    assert set(result.unproven_reasons) == {"A", "B", "C"}
    assert "90d cutoff" in result.unproven_reasons["A"]


def test_checkpoint_add_column_marks_only_it_unproven():
    script = FakeScript(
        observed_rows=[(FQN, "A"), (FQN, "B"), (FQN, "C")],
        ddl_rows=[
            _ddl_row(
                "ALTER",
                {"columns": {"C": {"objectId": {"value": 9}, "subOperationType": "ADD"}}},
            )
        ],
        last_ddl=_days_ago(10),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == {"A", "B"}
    assert "ADD" in result.unproven_reasons["C"]


@pytest.mark.parametrize("operation", ["UNDROP"])
def test_checkpoint_recreate_poisons_all_columns(operation):
    script = FakeScript(
        observed_rows=[], ddl_rows=[_ddl_row(operation, {})], last_ddl=_days_ago(10)
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == set()
    assert len(result.unproven_reasons) == 3


def test_checkpoint_unparseable_ddl_poisons_all_columns():
    script = FakeScript(
        observed_rows=[(FQN, "A"), (FQN, "B"), (FQN, "C")],
        ddl_rows=[_ddl_row("ALTER", {"mystery": {"nested": [1, 2]}})],
        last_ddl=_days_ago(10),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == set()
    assert "unparseable" in result.unproven_reasons["A"]


def test_checkpoint_ddl_failure_vetoes_observed_when_last_ddl_new():
    script = FakeScript(
        observed_rows=[(FQN, "A")],
        raise_on="OBJECT_MODIFIED_BY_DDL",
        last_ddl=_days_ago(10),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "checkpoint_query_failed"
    assert result.columns == set()
    assert "DDL history unreadable" in result.warning


def test_checkpoint_ddl_failure_vetoes_young_table_observations():
    # Young table with unreadable history: CREATED past the cutoff
    # counts like a newer LAST_DDL here too, so old same-named
    # observations cannot stand unvetoed.
    from datetime import datetime, timedelta

    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A")],
        raise_on="OBJECT_MODIFIED_BY_DDL",
        created=datetime.now(UTC) - timedelta(days=10),
        last_ddl_is_null=True,
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "checkpoint_query_failed"
    assert result.columns == set()
    assert "DDL history unreadable" in result.warning


def test_checkpoint_ddl_failure_keeps_observed_when_no_ddl_since_cutoff():
    # Old table, NULL LAST_DDL, unreadable history: no evidence of
    # change since the cutoff, so the observed A stands.
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A")],
        raise_on="OBJECT_MODIFIED_BY_DDL",
        created=_days_ago(400),
        last_ddl_is_null=True,
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == {"A"}
    # Raw text: no "age unknown: " prefix (the recency guard adds
    # it, rendering "age unknown: column age could not be proven").
    assert result.unproven_reasons["B"] == "column age could not be proven"


def test_rename_then_alter_proves_nothing():
    # ADD under the old name plus a rename into place, then a later
    # ALTER that explains LAST_DDL: name-keyed history never sees the
    # ADD, so the column is unproven.
    old = "DATAPRUNE_DEMO.DEMO.WIDE_EVENTS_OLD"
    script = FakeScript(
        columns=["A", "NEW_COL"],
        observed_rows=[],
        ddl_rows=[
            _add_entry("NEW_COL", object_name=old, ts=_days_ago(25)),
            _ddl_row(
                "ALTER",
                {"objectName": {"value": FQN}},
                object_name=old,
                ts=_days_ago(20),
            ),
            _add_entry("A", sub_op="ALTER", ts=_days_ago(10)),
        ],
        created=_days_ago(400),
        last_ddl=_days_ago(10),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == set()
    assert "schema changed since the cutoff" in result.unproven_reasons["NEW_COL"]


def test_tolerance_gap_proves_nothing():
    # An unmatched rename inside the old tolerance of LAST_DDL no
    # longer matters: any post-cutoff LAST_DDL leaves unobserved
    # columns unproven.
    old = "DATAPRUNE_DEMO.DEMO.WIDE_EVENTS_OLD"
    script = FakeScript(
        columns=["A", "NEW_COL"],
        observed_rows=[],
        ddl_rows=[
            _add_entry("NEW_COL", object_name=old, ts=_days_ago(12)),
            _ddl_row(
                "ALTER",
                {"objectName": {"value": FQN}},
                object_name=old,
                ts=_days_ago(10),
            ),
            _add_entry("A", sub_op="ALTER", ts=_days_ago(10.03)),
        ],
        created=_days_ago(400),
        last_ddl=_days_ago(10),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == set()
    assert "schema changed since the cutoff" in result.unproven_reasons["NEW_COL"]


def test_unrecorded_add_proves_nothing():
    # History cannot vouch for DDL it never recorded: a recorded
    # ALTER explaining LAST_DDL proves nothing about NEW_COL.
    script = FakeScript(
        columns=["A", "NEW_COL"],
        observed_rows=[],
        ddl_rows=[_add_entry("A", sub_op="ALTER", ts=_days_ago(10))],
        created=_days_ago(400),
        last_ddl=_days_ago(10),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == set()
    assert "schema changed since the cutoff" in result.unproven_reasons["NEW_COL"]


def test_checkpoint_min_age_over_365_refuses_as_ok_with_unproven_reasons():
    adapter = _adapter(FakeScript(observed_rows=[(FQN, "A")]))
    result = _checkpoint(adapter, TABLE, 400)
    assert result.status == "ok"
    assert result.columns == set()
    assert result.warning is None
    assert result.unproven_reasons == {
        name: "min_age_days=400 exceeds the 365-day ACCESS_HISTORY retention"
        for name in ("A", "B", "C")
    }
    assert "365" in adapter.get_schema_warnings().get(TABLE, "")


def test_recency_guard_renders_unproven_reason_not_too_recent():
    from dataprune.adapters.protocols import Known, RecencyCheckpoint, Unknown
    from dataprune.core.guards.recency import RecencyGuard, RecencyGuardConfig
    from dataprune.core.models import ColumnMetadata

    mapped = checkpoint(
        RecencyCheckpoint(
            columns=Known({"A": Unknown("table created 2026-06-01, newer than 90d cutoff")})
        ),
        "snowflake",
        TABLE,
    )
    guard = RecencyGuard()
    out = guard.run(
        [ColumnMetadata(name="A", table=TABLE, query_count=0, created_date="")],
        RecencyGuardConfig(min_age_days=90),
        make_guard_context(recency_checkpoint=mapped),
    )
    assert [c.name for c in out.failed] == ["A"]
    assert out.reasons["A"].startswith("age unknown:")
    assert "too recent" not in out.reasons["A"]


def test_checkpoint_sql_is_bounded_and_filtered():
    script = FakeScript(observed_rows=[(FQN, "A")], last_ddl=_days_ago(10))
    adapter = _adapter(script)
    _checkpoint(adapter, TABLE, 90)
    executed = adapter._connection.cursor_obj.executed
    observed = [s for s in executed if "FLATTEN" in s]
    assert len(observed) == 1
    assert "EVENT_SOURCE" in observed[0] and "snowflake_sql" in observed[0]
    assert "UPPER(base.value:objectDomain::STRING) = 'TABLE'" in observed[0]
    assert "UPPER(base.value:objectName::STRING) IN" in observed[0]
    assert "QUERY_START_TIME >= %s" in observed[0]
    assert "QUERY_START_TIME <= %s" in observed[0]
    ddl = [s for s in executed if "OBJECT_MODIFIED_BY_DDL" in s]
    probe = [s for s in ddl if "objectId::STRING" in s]
    main = [s for s in ddl if "objectId::STRING" not in s and "IN ('SCHEMA', 'DATABASE')" not in s]
    container = [s for s in ddl if "IN ('SCHEMA', 'DATABASE')" in s]
    assert len(main) == 1
    assert len(probe) == 1
    assert len(container) == 1
    assert "LIMIT 11" in probe[0]


def test_checkpoint_binds_past_cutoff():
    from datetime import datetime, timedelta

    script = FakeScript(observed_rows=[(FQN, "A")], last_ddl=_days_ago(10))
    adapter = _adapter(script)
    _checkpoint(adapter, TABLE, 90)
    cursor = adapter._connection.cursor_obj
    cutoffs = [
        params[1] for sql, params in zip(cursor.executed, cursor.params) if "SELECT DISTINCT" in sql
    ]
    assert len(cutoffs) == 1
    age = datetime.now(UTC) - cutoffs[0]
    assert timedelta(days=89) < age < timedelta(days=91)


def test_usage_honors_table_argument():
    script = FakeScript(usage_agg_rows=[(FQN, "A", 1)])
    adapter = _adapter(script)
    adapter.get_column_usage("DATAPRUNE_DEMO.DEMO.OTHER_TABLE", 30)
    cursor = adapter._connection.cursor_obj
    tables = [
        params
        for sql, params in zip(cursor.executed, cursor.params)
        if "INFORMATION_SCHEMA.TABLES" in sql
    ]
    assert tables == [("DATAPRUNE_DEMO", "DEMO", "OTHER_TABLE")]
    agg = [params for sql, params in zip(cursor.executed, cursor.params) if "GROUP BY" in sql]
    assert len(agg) == 1
    assert "DATAPRUNE_DEMO.DEMO.OTHER_TABLE" in agg[0][1:]


def test_connect_passes_credentials(monkeypatch):
    connect_kwargs: dict = {}

    def fake_connect(**kwargs):
        connect_kwargs.update(kwargs)
        return FakeConnection(FakeScript())

    _fake_driver(monkeypatch, fake_connect)
    SnowflakeAdapter(
        table_name=TABLE,
        account="a",
        user="u",
        password="p",
        warehouse="w",
        database="d",
        schema="s",
        role="r",
    )._connect()
    assert connect_kwargs == {
        "account": "a",
        "user": "u",
        "password": "p",
        "warehouse": "w",
        "database": "d",
        "schema": "s",
        "role": "r",
        "paramstyle": "pyformat",
    }


def test_from_cli_reads_role_env(monkeypatch):
    monkeypatch.setenv("SNOWFLAKE_ACCOUNT", "acct")
    monkeypatch.setenv("SNOWFLAKE_USER", "user")
    monkeypatch.setenv("SNOWFLAKE_PASSWORD", "secret")
    monkeypatch.setenv("SNOWFLAKE_ROLE", "ANALYST")
    monkeypatch.setattr(SnowflakeAdapter, "driver_available", classmethod(lambda cls: True))
    adapter = SnowflakeAdapter.from_cli(table_name=TABLE)
    assert adapter.role == "ANALYST"


def test_lineage_dependency_row_names_dependent():
    script = FakeScript(
        dependency_rows=[("OTHER_DB", "S1", "V1", "VIEW")],
    )
    adapter = _adapter(script)
    consumers = adapter.get_downstream_consumers(TABLE, "A")
    assert consumers == Known(["OTHER_DB.S1.V1 (VIEW)"])


def test_lineage_no_dependents_passes():
    adapter = _adapter(FakeScript())
    assert adapter.get_downstream_consumers(TABLE, "A") == Known([])
    assert adapter.get_downstream_consumers(TABLE, "B") == Known([])


def test_lineage_lookup_failure_is_unavailable():
    adapter = _adapter(FakeScript(raise_on="OBJECT_DEPENDENCIES"))
    result = adapter.get_downstream_consumers(TABLE, "A")
    assert isinstance(result, Failed)


def test_lineage_view_definition_match_is_case_insensitive():
    script = FakeScript(
        view_rows=[("DEMO", "V2", "select a from demo.wide_events")],
    )
    adapter = _adapter(script)
    consumers = adapter.get_downstream_consumers(TABLE, "A")
    assert consumers == Known(["DATAPRUNE_DEMO.DEMO.V2 (VIEW)"])


def test_lineage_view_definition_ignores_unrelated():
    script = FakeScript(view_rows=[("DEMO", "V3", "select 1")])
    adapter = _adapter(script)
    assert adapter.get_downstream_consumers(TABLE, "A") == Known([])


def test_lineage_empty_view_definition_counts_as_dependent():
    script = FakeScript(view_rows=[("DEMO", "EMPTY_V", "")])
    adapter = _adapter(script)
    consumers = adapter.get_downstream_consumers(TABLE, "A")
    assert consumers == Known(["DATAPRUNE_DEMO.DEMO.EMPTY_V (VIEW)"])


@pytest.mark.parametrize(
    "definition",
    [
        'select * from "a""b"',
        'select * from DB.S."a""b"',
        'select * from "DB"."S"."a""b"',
        'select * from "DB" . "S" . "a""b"',
    ],
)
def test_view_mentions_table_with_doubled_quote(definition):
    from dataprune.adapters.snowflake.lineage import _view_mentions_table
    from dataprune.adapters.snowflake.schema import _TableMeta

    meta = _TableMeta(db="DB", sch="S", name='a"b', table_type="BASE TABLE")
    assert _view_mentions_table(definition, meta) is True


def test_view_mentions_table_with_doubled_quote_prefix_stays_negative():
    from dataprune.adapters.snowflake.lineage import _view_mentions_table
    from dataprune.adapters.snowflake.schema import _TableMeta

    meta = _TableMeta(db="DB", sch="S", name='a"b', table_type="BASE TABLE")
    assert _view_mentions_table('select * from "a""bc"', meta) is False


def test_lineage_malformed_dependency_row_is_unavailable():
    script = FakeScript(dependency_rows=[(None, "S1", "V1", "VIEW")])
    adapter = _adapter(script)
    result = adapter.get_downstream_consumers(TABLE, "A")
    assert isinstance(result, Failed)


def test_lineage_queries_once_per_table():
    script = FakeScript(
        dependency_rows=[("OTHER_DB", "S1", "V1", "VIEW")],
        view_rows=[("DEMO", "V3", "select 1")],
    )
    adapter = _adapter(script)
    adapter.get_downstream_consumers(TABLE, "A")
    adapter.get_downstream_consumers(TABLE, "B")
    executed = adapter._connection.cursor_obj.executed
    assert len([s for s in executed if "OBJECT_DEPENDENCIES" in s]) == 1
    assert len([s for s in executed if "INFORMATION_SCHEMA.VIEWS" in s]) == 1


def test_lineage_unknown_column_is_unavailable():
    adapter = _adapter(FakeScript())
    result = adapter.get_downstream_consumers(TABLE, "no_such_column")
    assert isinstance(result, Failed)


def test_lineage_guard_keeps_with_dependent_names():
    from dataprune.core.adapter_values import LineageView
    from dataprune.core.guards.lineage import LineageGuard, LineageGuardConfig
    from dataprune.core.models import ColumnMetadata

    script = FakeScript(dependency_rows=[("OTHER_DB", "S1", "V1", "VIEW")])
    adapter = _adapter(script)
    guard = LineageGuard()
    out = guard.run(
        [ColumnMetadata(name="A", table=TABLE, query_count=0, created_date="")],
        LineageGuardConfig(enabled=True),
        make_guard_context(lineage_provider=LineageView(adapter, "snowflake")),
    )
    assert [c.name for c in out.failed] == ["A"]
    assert "OTHER_DB.S1.V1" in out.reasons["A"]


def test_cleanup_list_not_applicable_for_snowflake():
    from dataprune.adapters.protocols import CleanupListProvider
    from dataprune.core.guards.cleanup_list import CleanupListGuard, CleanupListGuardConfig
    from dataprune.core.models import ColumnMetadata

    adapter = _adapter(FakeScript())
    assert adapter.declared_capabilities == {
        "cleanup_list": False,
        "owner": False,
        "column_kind": True,
    }
    assert not provides_protocol(adapter, CleanupListProvider)
    guard = CleanupListGuard()
    out = guard.run(
        [ColumnMetadata(name="A", table=TABLE, query_count=0, created_date="")],
        CleanupListGuardConfig(),
        make_guard_context(declared_capabilities={"cleanup_list": False}),
    )
    assert out.metadata["applicable"] is False


class _NoStoredDecisions:
    """Recommendation lookup with no stored decisions."""

    def get(self, *args, **kwargs):
        return None


def test_owner_and_keep_alive_providers_absent():
    """Snowflake supplies no owner or keep-alive provider.

    The scan's fallback chain reports this outcome: no adapter keep-alive
    fallback, the keep-alive guard evaluates with no tags, and every card
    reads its owner as unknown.
    """
    adapter = _adapter(FakeScript(usage_agg_rows=[(FQN, "A", 1)]))
    assert not provides_protocol(adapter, OwnerProvider)
    assert not provides_protocol(adapter, KeepAliveProvider)
    assert not provides_protocol(adapter, KeepAliveCheckProvider)
    for name in ("resolve_owner", "is_keep_alive", "get_keep_alive_tags"):
        assert not hasattr(SnowflakeAdapter, name)
    assert adapter_keep_alive_provider(adapter, "snowflake") is None
    pipeline = DataPrunePipeline(
        usage_provider=adapter,
        schema_provider=adapter,
        lineage_provider=None,
        owner_provider=None,
        keep_alive_provider=DecisionKeepAliveProvider(
            _NoStoredDecisions(), "snowflake", fallback_provider=None
        ),
        cleanup_list_provider=None,
        config=_pipeline_config(),
    )
    result = pipeline.run(TABLE)
    assert "keep_alive_passed" in [stage.name for stage in result.funnel]
    assert result.guard_metadata["keep_alive"]["evaluated"] is True
    assert result.evidence_cards
    for card in result.evidence_cards:
        assert card.owner_team == "unknown (not in config)"
        keep_alive = next(check for check in card.checks if check.guard == "keep_alive")
        assert keep_alive.reason == "no keep-alive tag"


def test_from_cli_missing_credentials_raises(monkeypatch):
    for var in ("SNOWFLAKE_ACCOUNT", "SNOWFLAKE_USER", "SNOWFLAKE_PASSWORD"):
        monkeypatch.delenv(var, raising=False)
    with pytest.raises(SnowflakeAdapterError, match="SNOWFLAKE_ACCOUNT"):
        SnowflakeAdapter.from_cli(table_name=TABLE)


def test_from_cli_reads_timeout_env(monkeypatch):
    monkeypatch.setenv("SNOWFLAKE_ACCOUNT", "acct")
    monkeypatch.setenv("SNOWFLAKE_USER", "user")
    monkeypatch.setenv("SNOWFLAKE_PASSWORD", "secret")
    monkeypatch.setenv("SNOWFLAKE_LOGIN_TIMEOUT", "15")
    monkeypatch.setenv("SNOWFLAKE_NETWORK_TIMEOUT", "120")
    monkeypatch.setenv("SNOWFLAKE_STATEMENT_TIMEOUT", "45")
    monkeypatch.setattr(SnowflakeAdapter, "driver_available", classmethod(lambda cls: True))
    adapter = SnowflakeAdapter.from_cli(table_name=TABLE)
    assert adapter.login_timeout == 15
    assert adapter.network_timeout == 120
    assert adapter.statement_timeout == 45


def test_from_cli_rejects_bad_timeout(monkeypatch):
    monkeypatch.setenv("SNOWFLAKE_ACCOUNT", "acct")
    monkeypatch.setenv("SNOWFLAKE_USER", "user")
    monkeypatch.setenv("SNOWFLAKE_PASSWORD", "secret")
    monkeypatch.setenv("SNOWFLAKE_LOGIN_TIMEOUT", "soon")
    monkeypatch.setattr(SnowflakeAdapter, "driver_available", classmethod(lambda cls: True))
    with pytest.raises(SnowflakeAdapterError, match="SNOWFLAKE_LOGIN_TIMEOUT"):
        SnowflakeAdapter.from_cli(table_name=TABLE)


def test_connect_passes_timeouts_and_sets_statement_timeout(monkeypatch):
    from types import SimpleNamespace

    connect_kwargs: dict = {}

    def fake_connect(**kwargs):
        connect_kwargs.update(kwargs)
        return FakeConnection(FakeScript())

    driver = SimpleNamespace(connect=fake_connect)
    monkeypatch.setitem(sys.modules, "snowflake", SimpleNamespace(connector=driver))
    monkeypatch.setitem(sys.modules, "snowflake.connector", driver)
    adapter = SnowflakeAdapter(
        table_name=TABLE,
        account="a",
        user="u",
        password="p",
        login_timeout=15,
        network_timeout=120,
        statement_timeout=45,
    )
    adapter._connect()
    assert connect_kwargs["login_timeout"] == 15
    assert connect_kwargs["network_timeout"] == 120
    assert adapter._connection.cursor_obj.executed == [
        "ALTER SESSION SET STATEMENT_TIMEOUT_IN_SECONDS = 45"
    ]


def test_connect_leaves_driver_defaults_when_timeouts_unset(monkeypatch):
    from types import SimpleNamespace

    connect_kwargs: dict = {}

    def fake_connect(**kwargs):
        connect_kwargs.update(kwargs)
        return FakeConnection(FakeScript())

    driver = SimpleNamespace(connect=fake_connect)
    monkeypatch.setitem(sys.modules, "snowflake", SimpleNamespace(connector=driver))
    monkeypatch.setitem(sys.modules, "snowflake.connector", driver)
    adapter = SnowflakeAdapter(table_name=TABLE, account="a", user="u", password="p")
    adapter._connect()
    assert "login_timeout" not in connect_kwargs
    assert "network_timeout" not in connect_kwargs
    assert adapter._connection.cursor_obj.executed == []


def test_from_cli_reads_env_without_connecting(monkeypatch):
    monkeypatch.setenv("SNOWFLAKE_ACCOUNT", "acct")
    monkeypatch.setenv("SNOWFLAKE_USER", "user")
    monkeypatch.setenv("SNOWFLAKE_PASSWORD", "secret")
    monkeypatch.setenv("SNOWFLAKE_WAREHOUSE", "WH")
    monkeypatch.setenv("SNOWFLAKE_DATABASE", "DB")
    monkeypatch.setattr(SnowflakeAdapter, "driver_available", classmethod(lambda cls: True))
    adapter = SnowflakeAdapter.from_cli(table_name=TABLE)
    assert adapter.account == "acct"
    assert adapter.warehouse == "WH"
    assert adapter.database == "DB"
    assert adapter._connection is None


def _fake_driver(monkeypatch, connect):
    from types import SimpleNamespace

    driver = SimpleNamespace(connect=connect)
    monkeypatch.setitem(sys.modules, "snowflake", SimpleNamespace(connector=driver))
    monkeypatch.setitem(sys.modules, "snowflake.connector", driver)


def _driver_error(message, errno):
    exc = RuntimeError(message)
    exc.errno = errno  # type: ignore[attr-defined]
    return exc


def test_adapter_error_base_shared():
    from dataprune.adapters import AdapterError, DbtArtifactError

    assert issubclass(SnowflakeAdapterError, AdapterError)
    assert issubclass(SnowflakeUsageUnavailableError, AdapterError)
    assert issubclass(DbtArtifactError, AdapterError)


def test_scan_table_failure_no_traceback(tmp_path, monkeypatch):
    from strict_cli_runner import StrictCliRunner

    from dataprune.cli.app import cli

    monkeypatch.chdir(tmp_path)
    _fake_from_cli(monkeypatch, FakeScript(table_type="VIEW"))
    out = StrictCliRunner().invoke(
        cli,
        [
            "scan",
            "--adapter",
            "snowflake",
            "--table",
            TABLE,
            "--no-notify",
            "--max-prune-fraction",
            "1.0",
        ],
    )
    assert out.exit_code == 1, out.output
    assert "scan the base table" in out.output
    assert "Traceback" not in out.output


def test_connect_error_scrubs_host_and_account(monkeypatch):
    def connect(**kwargs):
        raise RuntimeError("could not reach myacct123.snowflakecomputing.com for myacct123")

    _fake_driver(monkeypatch, connect)
    adapter = SnowflakeAdapter(table_name=TABLE, account="myacct123", user="u", password="p")
    with pytest.raises(SnowflakeAdapterError) as caught:
        adapter._connect()
    message = str(caught.value)
    assert "myacct123" not in message
    assert "*.snowflakecomputing.com" in message
    assert "<account>" in message


def test_scrub_text_covers_other_host_suffixes_and_account_case():
    adapter = SnowflakeAdapter(table_name=TABLE, account="MYORG-ACCT", user="u", password="p")
    for text in (
        "host='myorg-acct.snowflakecomputing.cn' failed",
        "host='MYORG-ACCT.snowflakecomputing.mil' failed",
        "host='xy12345.SNOWFLAKECOMPUTING.CN' failed",
        "host='myorg-acct.eu-central-1.snowflakecomputing.com' failed",
        "host='myorg-acct.privatelink.snowflakecomputing.com' failed",
        "account myorg-acct is locked",
        "Account MYORG-ACCT is locked",
    ):
        scrubbed = adapter._scrub_text(text)
        assert "myorg-acct" not in scrubbed.lower(), scrubbed
        assert "snowflakecomputing.cn" not in scrubbed.lower(), scrubbed
        assert "snowflakecomputing.mil" not in scrubbed.lower(), scrubbed
    assert adapter._scrub_text("host='x.snowflakecomputing.cn'") == (
        "host='*.snowflakecomputing.com'"
    )
    assert "<account>" in adapter._scrub_text("account myorg-acct is locked")


def test_scrub_text_keeps_word_after_host():
    adapter = SnowflakeAdapter(table_name=TABLE, account="MYORG-ACCT", user="u", password="p")
    scrubbed = adapter._scrub_text("connect to x.snowflakecomputing.com.Aborting now")
    assert scrubbed == "connect to *.snowflakecomputing.com.Aborting now", scrubbed


def test_query_error_scrubs_host():
    script = FakeScript(
        raise_on="SELECT COLUMN_NAME",
        error_text="role failed at myacct123.snowflakecomputing.com",
    )
    adapter = SnowflakeAdapter(
        table_name=TABLE,
        account="myacct123",
        connection=FakeConnection(script),
    )
    with pytest.raises(SnowflakeAdapterError) as caught:
        adapter.get_all_columns(TABLE)
    message = str(caught.value)
    assert "myacct123" not in message
    assert "*.snowflakecomputing.com" in message


def test_002003_names_snowflake_db_and_missing_objects(monkeypatch):
    def connect(**kwargs):
        raise _driver_error("driver said no", 2003)

    _fake_driver(monkeypatch, connect)
    adapter = SnowflakeAdapter(table_name=TABLE, account="a", user="u", password="p")
    with pytest.raises(SnowflakeAdapterError) as caught:
        adapter.get_all_columns(TABLE)
    message = str(caught.value)
    assert "SNOWFLAKE database" in message
    assert "itself is missing" in message


@pytest.mark.parametrize(
    ("errno", "fixed"),
    [
        (390100, "authentication failed"),
        (2003, "IMPORTED PRIVILEGES"),
        (604, "canceled"),
    ],
)
def test_connect_errno_maps_to_fixed_text(monkeypatch, errno, fixed):
    def connect(**kwargs):
        raise _driver_error("driver said no", errno)

    _fake_driver(monkeypatch, connect)
    adapter = SnowflakeAdapter(table_name=TABLE, account="a", user="u", password="p")
    with pytest.raises(SnowflakeAdapterError) as caught:
        adapter._connect()
    assert fixed in str(caught.value)


def test_from_cli_names_only_missing_vars(monkeypatch):
    monkeypatch.setenv("SNOWFLAKE_ACCOUNT", "acct")
    monkeypatch.setenv("SNOWFLAKE_USER", "user")
    monkeypatch.delenv("SNOWFLAKE_PASSWORD", raising=False)
    with pytest.raises(SnowflakeAdapterError) as caught:
        SnowflakeAdapter.from_cli(table_name=TABLE)
    message = str(caught.value)
    assert "SNOWFLAKE_PASSWORD" in message
    assert "SNOWFLAKE_ACCOUNT" not in message
    assert "SNOWFLAKE_USER" not in message


def test_from_cli_missing_driver_raises_clean(monkeypatch):
    monkeypatch.setenv("SNOWFLAKE_ACCOUNT", "acct")
    monkeypatch.setenv("SNOWFLAKE_USER", "user")
    monkeypatch.setenv("SNOWFLAKE_PASSWORD", "secret")
    monkeypatch.setattr(SnowflakeAdapter, "driver_available", classmethod(lambda cls: False))
    with pytest.raises(
        SnowflakeAdapterError,
        match=r'pip install -e "\.\[snowflake\]"` from your DataPrune checkout',
    ):
        SnowflakeAdapter.from_cli(table_name=TABLE)


def test_list_adapters_marks_missing_driver(monkeypatch):
    from strict_cli_runner import StrictCliRunner

    from dataprune.cli.app import cli

    monkeypatch.setattr(SnowflakeAdapter, "driver_available", classmethod(lambda cls: False))
    out = StrictCliRunner().invoke(cli, ["list-adapters"])
    assert out.exit_code == 0, out.output
    snowflake_rows = [line for line in out.output.splitlines() if "snowflake" in line]
    assert snowflake_rows, out.output
    joined = " ".join(out.output.split())
    assert "driver not installed" in joined
    assert 'pip install -e ".[snowflake]" from your DataPrune checkout' in joined


def test_list_adapters_no_mark_when_driver_present(monkeypatch):
    from strict_cli_runner import StrictCliRunner

    from dataprune.adapters.databricks import DatabricksAdapter
    from dataprune.cli.app import cli

    monkeypatch.setattr(SnowflakeAdapter, "driver_available", classmethod(lambda cls: True))
    monkeypatch.setattr(DatabricksAdapter, "driver_available", classmethod(lambda cls: True))
    out = StrictCliRunner().invoke(cli, ["list-adapters"])
    assert out.exit_code == 0, out.output
    assert "driver not installed" not in out.output


def test_from_options_applies_documented_keys(monkeypatch):
    monkeypatch.setenv("SNOWFLAKE_ACCOUNT", "acct")
    monkeypatch.setenv("SNOWFLAKE_USER", "user")
    monkeypatch.setenv("SNOWFLAKE_PASSWORD", "secret")
    monkeypatch.setenv("SNOWFLAKE_WAREHOUSE", "ENV_WH")
    monkeypatch.setattr(SnowflakeAdapter, "driver_available", classmethod(lambda cls: True))
    adapter = SnowflakeAdapter.from_options(
        {
            "warehouse": "OPT_WH",
            "database": "OPT_DB",
            "schema": "OPT_SCH",
            "role": "OPT_ROLE",
            "login_timeout": "15",
            "network_timeout": "120",
            "statement_timeout": "45",
        },
        table_name=TABLE,
    )
    assert adapter.warehouse == "OPT_WH"
    assert adapter.database == "OPT_DB"
    assert adapter.schema == "OPT_SCH"
    assert adapter.role == "OPT_ROLE"
    assert adapter.login_timeout == 15
    assert adapter.network_timeout == 120
    assert adapter.statement_timeout == 45


def test_from_options_falls_back_to_env(monkeypatch):
    monkeypatch.setenv("SNOWFLAKE_ACCOUNT", "acct")
    monkeypatch.setenv("SNOWFLAKE_USER", "user")
    monkeypatch.setenv("SNOWFLAKE_PASSWORD", "secret")
    monkeypatch.setenv("SNOWFLAKE_WAREHOUSE", "ENV_WH")
    monkeypatch.setattr(SnowflakeAdapter, "driver_available", classmethod(lambda cls: True))
    adapter = SnowflakeAdapter.from_options({"role": "OPT_ROLE"}, table_name=TABLE)
    assert adapter.warehouse == "ENV_WH"
    assert adapter.role == "OPT_ROLE"
    assert adapter.database is None


def test_from_options_blank_value_falls_back_to_env(monkeypatch):
    monkeypatch.setenv("SNOWFLAKE_ACCOUNT", "acct")
    monkeypatch.setenv("SNOWFLAKE_USER", "user")
    monkeypatch.setenv("SNOWFLAKE_PASSWORD", "secret")
    monkeypatch.setenv("SNOWFLAKE_WAREHOUSE", "ENV_WH")
    monkeypatch.setenv("SNOWFLAKE_DATABASE", "ENV_DB")
    monkeypatch.setenv("SNOWFLAKE_SCHEMA", "ENV_SCH")
    monkeypatch.setenv("SNOWFLAKE_ROLE", "ENV_ROLE")
    monkeypatch.setenv("SNOWFLAKE_LOGIN_TIMEOUT", "15")
    monkeypatch.setattr(SnowflakeAdapter, "driver_available", classmethod(lambda cls: True))
    adapter = SnowflakeAdapter.from_options(
        {
            "warehouse": "",
            "database": "   ",
            "schema": "",
            "role": "   ",
            "login_timeout": "",
        },
        table_name=TABLE,
    )
    assert adapter.warehouse == "ENV_WH"
    assert adapter.database == "ENV_DB"
    assert adapter.schema == "ENV_SCH"
    assert adapter.role == "ENV_ROLE"
    assert adapter.login_timeout == 15


def test_from_options_blank_env_value_means_unset(monkeypatch):
    monkeypatch.setenv("SNOWFLAKE_ACCOUNT", "acct")
    monkeypatch.setenv("SNOWFLAKE_USER", "user")
    monkeypatch.setenv("SNOWFLAKE_PASSWORD", "secret")
    monkeypatch.setenv("SNOWFLAKE_DATABASE", "   ")
    monkeypatch.setenv("SNOWFLAKE_LOGIN_TIMEOUT", "   ")
    monkeypatch.setattr(SnowflakeAdapter, "driver_available", classmethod(lambda cls: True))
    adapter = SnowflakeAdapter.from_options({}, table_name=TABLE)
    assert adapter.database is None
    assert adapter.login_timeout is None


def test_canonical_table_offline_blank_option_falls_back_to_env(monkeypatch):
    monkeypatch.setenv("SNOWFLAKE_DATABASE", "ENV_DB")
    monkeypatch.setenv("SNOWFLAKE_SCHEMA", "ENV_SCH")
    assert (
        SnowflakeAdapter.canonical_table_offline("ORDERS", {"database": "", "schema": "   "})
        == "ENV_DB.ENV_SCH.ORDERS"
    )


def test_from_options_refuses_unknown_keys(monkeypatch):
    monkeypatch.setenv("SNOWFLAKE_ACCOUNT", "acct")
    monkeypatch.setenv("SNOWFLAKE_USER", "user")
    monkeypatch.setenv("SNOWFLAKE_PASSWORD", "secret")
    monkeypatch.setattr(SnowflakeAdapter, "driver_available", classmethod(lambda cls: True))
    with pytest.raises(SnowflakeAdapterError) as caught:
        SnowflakeAdapter.from_options({"warehous": "WH"}, table_name=TABLE)
    message = str(caught.value)
    assert "warehous" in message
    assert "warehouse" in message


def test_from_options_rejects_bad_timeout(monkeypatch):
    monkeypatch.setenv("SNOWFLAKE_ACCOUNT", "acct")
    monkeypatch.setenv("SNOWFLAKE_USER", "user")
    monkeypatch.setenv("SNOWFLAKE_PASSWORD", "secret")
    monkeypatch.setattr(SnowflakeAdapter, "driver_available", classmethod(lambda cls: True))
    with pytest.raises(SnowflakeAdapterError, match="login_timeout"):
        SnowflakeAdapter.from_options({"login_timeout": "soon"}, table_name=TABLE)


@pytest.mark.parametrize(
    ("key", "raw"),
    [
        ("statement_timeout", "-5"),
        ("statement_timeout", "999999"),
        ("statement_timeout", "١٢"),
        ("statement_timeout", "+5"),
        ("statement_timeout", "-0"),
        ("statement_timeout", "1_0"),
        ("login_timeout", "0"),
        ("network_timeout", "0"),
    ],
)
def test_from_options_refuses_unbounded_or_non_ascii_timeouts(monkeypatch, key, raw):
    monkeypatch.setenv("SNOWFLAKE_ACCOUNT", "acct")
    monkeypatch.setenv("SNOWFLAKE_USER", "user")
    monkeypatch.setenv("SNOWFLAKE_PASSWORD", "secret")
    monkeypatch.setattr(SnowflakeAdapter, "driver_available", classmethod(lambda cls: True))
    with pytest.raises(SnowflakeAdapterError) as caught:
        SnowflakeAdapter.from_options({key: raw}, table_name=TABLE)
    message = str(caught.value)
    assert key in message
    assert "--adapter-option" in message


def test_from_options_timeout_refusal_names_the_env_var(monkeypatch):
    monkeypatch.setenv("SNOWFLAKE_ACCOUNT", "acct")
    monkeypatch.setenv("SNOWFLAKE_USER", "user")
    monkeypatch.setenv("SNOWFLAKE_PASSWORD", "secret")
    monkeypatch.setenv("SNOWFLAKE_LOGIN_TIMEOUT", "0")
    monkeypatch.setattr(SnowflakeAdapter, "driver_available", classmethod(lambda cls: True))
    with pytest.raises(SnowflakeAdapterError) as caught:
        SnowflakeAdapter.from_options({}, table_name=TABLE)
    message = str(caught.value)
    assert "login_timeout" in message
    assert "SNOWFLAKE_LOGIN_TIMEOUT" in message


def test_from_options_refuses_a_publicly_resolved_bad_timeout(monkeypatch):
    from dataprune.adapters.options import resolve_options

    monkeypatch.setenv("SNOWFLAKE_PASSWORD", "secret")
    monkeypatch.setattr(SnowflakeAdapter, "driver_available", classmethod(lambda cls: True))
    resolved = resolve_options(
        SnowflakeAdapter.option_specs,
        adapter="Snowflake",
        flags={"account": "acct", "user": "user", "login_timeout": "0"},
        environ={"SNOWFLAKE_PASSWORD": "secret"},
        config_label=None,
    )
    with pytest.raises(SnowflakeAdapterError, match="login_timeout"):
        SnowflakeAdapter.from_options(resolved, table_name=TABLE)


def test_from_options_accepts_timeout_edges(monkeypatch):
    monkeypatch.setenv("SNOWFLAKE_ACCOUNT", "acct")
    monkeypatch.setenv("SNOWFLAKE_USER", "user")
    monkeypatch.setenv("SNOWFLAKE_PASSWORD", "secret")
    monkeypatch.setattr(SnowflakeAdapter, "driver_available", classmethod(lambda cls: True))
    adapter = SnowflakeAdapter.from_options(
        {"login_timeout": "1", "network_timeout": "1", "statement_timeout": "0"},
        table_name=TABLE,
    )
    assert adapter.login_timeout == 1
    assert adapter.network_timeout == 1
    assert adapter.statement_timeout == 0
    adapter = SnowflakeAdapter.from_options({"statement_timeout": "604800"}, table_name=TABLE)
    assert adapter.statement_timeout == 604800


def test_from_options_timeout_maxima_reach_the_adapter_unchanged(monkeypatch):
    monkeypatch.setenv("SNOWFLAKE_ACCOUNT", "acct")
    monkeypatch.setenv("SNOWFLAKE_USER", "user")
    monkeypatch.setenv("SNOWFLAKE_PASSWORD", "secret")
    monkeypatch.setattr(SnowflakeAdapter, "driver_available", classmethod(lambda cls: True))
    adapter = SnowflakeAdapter.from_options(
        {
            "login_timeout": "86400",
            "network_timeout": "86400",
            "statement_timeout": "604800",
        },
        table_name=TABLE,
    )
    assert adapter.login_timeout == 86400
    assert adapter.network_timeout == 86400
    assert adapter.statement_timeout == 604800
    adapter = SnowflakeAdapter.from_options({"login_timeout": "0005"}, table_name=TABLE)
    assert adapter.login_timeout == 5


@pytest.mark.parametrize(
    ("key", "bounds", "bad"),
    [
        ("login_timeout", "1 to 86400", -5),
        ("login_timeout", "1 to 86400", 0),
        ("login_timeout", "1 to 86400", 86401),
        ("login_timeout", "1 to 86400", 10**9),
        ("login_timeout", "1 to 86400", True),
        ("login_timeout", "1 to 86400", 1.5),
        ("login_timeout", "1 to 86400", "5"),
        ("network_timeout", "1 to 86400", -5),
        ("network_timeout", "1 to 86400", 0),
        ("network_timeout", "1 to 86400", 86401),
        ("network_timeout", "1 to 86400", 10**9),
        ("network_timeout", "1 to 86400", True),
        ("network_timeout", "1 to 86400", 1.5),
        ("network_timeout", "1 to 86400", "5"),
        ("statement_timeout", "0 to 604800", -5),
        ("statement_timeout", "0 to 604800", 604801),
        ("statement_timeout", "0 to 604800", 10**9),
        ("statement_timeout", "0 to 604800", True),
        ("statement_timeout", "0 to 604800", 1.5),
        ("statement_timeout", "0 to 604800", "5"),
    ],
)
def test_constructor_refuses_timeouts_out_of_bounds(key, bounds, bad):
    with pytest.raises(SnowflakeAdapterError) as caught:
        SnowflakeAdapter(**{key: bad})
    message = str(caught.value)
    assert key in message
    assert "from the constructor" in message
    assert bounds in message


def test_constructor_refuses_a_timeout_too_large_to_spell():
    with pytest.raises(SnowflakeAdapterError) as caught:
        SnowflakeAdapter(login_timeout=10**5000)
    assert "1 to 86400" in str(caught.value)


def test_constructor_accepts_timeout_edges_and_unset():
    adapter = SnowflakeAdapter()
    assert adapter.login_timeout is None
    assert adapter.network_timeout is None
    assert adapter.statement_timeout is None
    adapter = SnowflakeAdapter(login_timeout=1, network_timeout=1, statement_timeout=0)
    assert adapter.login_timeout == 1
    assert adapter.network_timeout == 1
    assert adapter.statement_timeout == 0
    adapter = SnowflakeAdapter(login_timeout=86400, network_timeout=86400, statement_timeout=604800)
    assert adapter.login_timeout == 86400
    assert adapter.network_timeout == 86400
    assert adapter.statement_timeout == 604800


def test_cli_refuses_adapter_option_without_from_options(tmp_path, monkeypatch):
    from strict_cli_runner import StrictCliRunner

    from dataprune.cli.app import cli

    monkeypatch.chdir(tmp_path)
    out = StrictCliRunner().invoke(
        cli,
        [
            "scan",
            "--adapter",
            "duckdb",
            "--adapter-option",
            "stale_after_days=30",
            "--no-notify",
        ],
    )
    assert out.exit_code == 2, out.output
    assert "does not accept --adapter-option" in out.output


def test_cli_passes_option_to_snowflake_from_options(tmp_path, monkeypatch):
    from strict_cli_runner import StrictCliRunner

    from dataprune.cli.app import cli

    monkeypatch.chdir(tmp_path)
    seen: dict = {}

    def fake_from_options(cls, options, table_name=""):
        seen.update(options)
        return SnowflakeAdapter(
            table_name=table_name,
            connection=FakeConnection(FakeScript(columns=["HELD", "FREE"])),
            # Serial: the shared FakeCursor below cannot run concurrent prefetch.
            max_concurrency=1,
        )

    monkeypatch.setattr(SnowflakeAdapter, "from_options", classmethod(fake_from_options))
    out = StrictCliRunner().invoke(
        cli,
        [
            "scan",
            "--adapter",
            "snowflake",
            "--table",
            TABLE,
            "--adapter-option",
            "warehouse=OPT_WH",
            "--no-notify",
            "--max-prune-fraction",
            "1.0",
        ],
    )
    assert out.exit_code == 0, out.output
    assert seen == {"warehouse": "OPT_WH"}


def test_example_config_warns_for_non_duckdb(tmp_path, monkeypatch):
    from strict_cli_runner import StrictCliRunner

    from dataprune.cli.app import cli

    monkeypatch.chdir(tmp_path)
    (tmp_path / "dataprune.yml.example").write_text("circuit_breaker:\n  max_prune_fraction: 1.0\n")
    _fake_from_cli(monkeypatch, FakeScript(columns=["HELD", "FREE"]))
    out = StrictCliRunner().invoke(
        cli,
        [
            "scan",
            "--adapter",
            "snowflake",
            "--table",
            TABLE,
            "--no-notify",
            "--max-prune-fraction",
            "1.0",
        ],
    )
    assert out.exit_code == 0, out.output
    assert "dataprune.yml.example was auto-loaded" in out.output
    assert "DuckDB-tuned demo config" in out.output


def test_columns_fetched_once_per_table():
    script = FakeScript(usage_agg_rows=[(FQN, "A", 1)])
    adapter = _adapter(script)
    adapter.get_all_columns(TABLE)
    adapter.get_all_columns(TABLE.lower())
    adapter.get_column_usage(TABLE, 30)
    column_queries = [
        s for s in adapter._connection.cursor_obj.executed if "INFORMATION_SCHEMA.COLUMNS" in s
    ]
    assert len(column_queries) == 1


def test_close_closes_owned_connection():
    conn = FakeConnection(FakeScript())
    adapter = SnowflakeAdapter(table_name=TABLE, connection_factory=lambda: conn)
    adapter.get_all_columns(TABLE)
    adapter.close()
    assert conn.closed is True
    adapter.close()


def test_interrupted_conn_close_retried_by_backstop():
    class _InterruptingConn(FakeConnection):
        def __init__(self, script: FakeScript) -> None:
            super().__init__(script)
            self.close_calls = 0

        def close(self) -> None:
            self.close_calls += 1
            if self.close_calls == 1:
                raise KeyboardInterrupt

    conn = _InterruptingConn(FakeScript())
    adapter = SnowflakeAdapter(table_name=TABLE, connection_factory=lambda: conn)
    adapter.get_all_columns(TABLE)
    with pytest.raises(KeyboardInterrupt):
        adapter_close(adapter)
    assert adapter._connection is conn
    drain_failed_closes()
    assert conn.close_calls == 2
    assert adapter._connection is None


def test_close_leaves_injected_connection_open():
    conn = FakeConnection(FakeScript())
    adapter = SnowflakeAdapter(table_name=TABLE, connection=conn)
    adapter.get_all_columns(TABLE)
    adapter.close()
    assert conn.closed is False


def test_missing_connector_error_names_extra(monkeypatch):
    monkeypatch.setitem(sys.modules, "snowflake", None)
    monkeypatch.setitem(sys.modules, "snowflake.connector", None)
    adapter = SnowflakeAdapter(
        table_name=TABLE,
        account="acct",
        user="user",
        password="secret",
    )
    with pytest.raises(
        SnowflakeAdapterError,
        match=r'pip install -e "\.\[snowflake\]"` from your DataPrune checkout',
    ):
        adapter.get_all_columns(TABLE)


def _pipeline_config() -> DataPruneConfig:
    config = DataPruneConfig(table=TABLE, adapter={"type": "snowflake"})
    config.usage_guard.max_queries = 2
    config.usage_guard.window_days = 30
    config.recency_guard.min_age_days = 0
    config.lineage_guard.enabled = False
    config.critical_guard.protected_columns = []
    config.critical_guard.protected_patterns = []
    config.pii_guard.enabled = False
    config.cleanup_list_guard.enabled = False
    config.circuit_breaker.max_prune_fraction = 1.0
    return config


def test_pipeline_flags_unused_old_column_prunable():
    script = FakeScript(
        columns=["A", "B"],
        usage_agg_rows=[(FQN, "A", 5)],
        observed_rows=[(FQN, "A"), (FQN, "B")],
    )
    adapter = _adapter(script)
    pipeline = DataPrunePipeline(
        usage_provider=adapter,
        schema_provider=adapter,
        lineage_provider=None,
        owner_provider=None,
        keep_alive_provider=None,
        cleanup_list_provider=adapter,
        config=_pipeline_config(),
    )
    result = pipeline.run(TABLE)
    assert result.prunable == ["B"]
    assert "A" in result.kept


def test_pipeline_no_access_history_keeps_everything_unknown():
    adapter = _adapter(FakeScript(columns=["A", "B"]))
    pipeline = DataPrunePipeline(
        usage_provider=adapter,
        schema_provider=adapter,
        lineage_provider=None,
        owner_provider=None,
        keep_alive_provider=None,
        cleanup_list_provider=adapter,
        config=_pipeline_config(),
    )
    result = pipeline.run(TABLE)
    assert result.prunable == []
    assert sorted(result.kept) == ["A", "B"]


def _fake_from_cli(monkeypatch, script: FakeScript):
    """Route `scan --adapter snowflake` at a fake connection (offline)."""

    # Serial: FakeConnection.cursor() returns one shared FakeCursor
    # (execute sets self._sql, fetchall reads it), so concurrent
    # prefetch would cross-wire results between statements. The CLI
    # calls set_scan_context, which would otherwise start a pool.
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


def _capturing_fake_from_cli(monkeypatch, script: FakeScript, made: list):
    """Like `_fake_from_cli`, recording each adapter it builds."""

    def fake_from_cli(cls, table_name=""):
        adapter = SnowflakeAdapter(
            table_name=table_name,
            connection=FakeConnection(script, table=table_name or None),
            max_concurrency=1,
        )
        made.append(adapter)
        return adapter

    def fake_from_options(cls, options, table_name=""):
        adapter = SnowflakeAdapter(
            table_name=table_name,
            connection=FakeConnection(script, table=table_name or None),
            max_concurrency=1,
        )
        made.append(adapter)
        return adapter

    monkeypatch.setattr(SnowflakeAdapter, "from_cli", classmethod(fake_from_cli))
    monkeypatch.setattr(SnowflakeAdapter, "from_options", classmethod(fake_from_options))


def _key_pair(key: str) -> tuple[str, str]:
    """The (table, column) pair a flat test key names: split at the last dot."""
    table, dot, column = key.rpartition(".")
    return (table, column) if dot else ("", key)


def _key_matches_table(key: str, table: str, column: str, **kwargs):
    """Whether the pair a stored codec key names matches, under Snowflake rules."""
    stored_table, stored_column = _key_pair(key)
    return tag_key_matches_table(stored_table, stored_column, table, column, **kwargs)


def _key_removal_match(key: str, table: str, column: str, **kwargs):
    """Whether the pair a stored codec key names lifts, under Snowflake rules."""
    stored_table, stored_column = _key_pair(key)
    return tag_key_removal_match(stored_table, stored_column, table, column, **kwargs)


def _tag_file_data(key: str, tag: dict) -> dict:
    """A format 2 hold file holding one tag under the pair a flat test key names."""
    return {TAG_FORMAT_MARKER: 2, encode_tag_key(*_key_pair(key)): [tag]}


@pytest.mark.parametrize(
    "stored_key,expected",
    [
        # Exact and case-folded spellings of this table hold.
        ("DATAPRUNE_DEMO.DEMO.WIDE_EVENTS.HELD", True),
        ("dataprune_demo.demo.wide_events.HELD", True),
        ('"DATAPRUNE_DEMO"."DEMO"."WIDE_EVENTS".HELD', True),
        # Partial keys resolve against the scanned table's own db/schema.
        ("DEMO.WIDE_EVENTS.HELD", True),
        ("WIDE_EVENTS.HELD", True),
        # Column stays case-exact; other tables and garbage never match.
        ("dataprune_demo.demo.wide_events.kept_on_request", False),
        ("model.jaffle_shop.orders.HELD", False),
        ("DATAPRUNE_DEMO.DEMO.OTHER.HELD", False),
        ("HELD", False),
        ("DATAPRUNE_DEMO.DEMO.WIDE_EVENTS.HELD.EXTRA", False),
        ('"unterminated.HELD', False),
    ],
)
def test__key_matches_table(stored_key, expected):
    assert _key_matches_table(stored_key, FQN, "HELD") is expected


def test_relation_name_is_canonical_fqn():
    adapter = _adapter(FakeScript())
    assert adapter.get_relation_name(TABLE) == Known(FQN)
    assert adapter.get_relation_name('dataprune_demo.demo."MixedCase"') == Known(
        'DATAPRUNE_DEMO.DEMO."MixedCase"'
    )


def test_infer_dialect_maps_snowflake():
    from dataprune.core.emit.ddl import _infer_dialect

    assert _infer_dialect("snowflake", None) == "snowflake"
    assert _infer_dialect("Snowflake", None) == "snowflake"
    assert _infer_dialect("snowflake", "duckdb") == "duckdb"


def test_scan_approve_emit_snowflake_end_to_end(tmp_path, monkeypatch):
    from strict_cli_runner import StrictCliRunner

    from dataprune.cli.app import cli

    monkeypatch.chdir(tmp_path)
    script = FakeScript(
        columns=["HELD", "FREE"],
        usage_agg_rows=[(FQN, "HELD", 3)],
        observed_rows=[(FQN, "HELD"), (FQN, "FREE")],
    )
    _fake_from_cli(monkeypatch, script)
    config = tmp_path / "snowflake.yml"
    config.write_text(
        "lineage_guard:\n  enabled: true\ncircuit_breaker:\n  max_prune_fraction: 1.0\n"
    )
    track = tmp_path / "runs.jsonl"
    store = tmp_path / "recs.db"
    report = tmp_path / "report.md"
    runner = StrictCliRunner()
    scan = runner.invoke(
        cli,
        [
            "scan",
            "--adapter",
            "snowflake",
            "--table",
            TABLE,
            "--config",
            str(config),
            "--no-notify",
            "--store",
            str(store),
            "--output",
            str(report),
            "--max-prune-fraction",
            "1.0",
        ],
    )
    assert scan.exit_code == 0, scan.output
    exported = runner.invoke(
        cli,
        [
            "runs",
            "export",
            "--latest",
            "--store",
            str(store),
            "--output",
            str(track),
        ],
    )
    assert exported.exit_code == 0, exported.output
    assert "~3h ago" in scan.output
    assert "no lineage source" not in scan.output
    assert "365 days" in report.read_text()
    approved = runner.invoke(
        cli,
        ["approve", "--table", TABLE, "--column", "FREE", "--reason", "e2e", "--store", str(store)],
    )
    assert approved.exit_code == 0, approved.output
    emitted = runner.invoke(
        cli,
        ["emit", "--format", "ddl", "--store", str(store)],
    )
    assert emitted.exit_code == 0, emitted.output
    assert 'ALTER TABLE "DATAPRUNE_DEMO"."DEMO"."WIDE_EVENTS" DROP COLUMN "FREE";' in emitted.output
    assert "~3h ago" in emitted.output


def test_cli_scan_serial_under_tiny_switchinterval_and_fetch_delay(tmp_path, monkeypatch):
    """The canned CLI scan stays correct under hostile thread scheduling.

    ``FakeConnection.cursor()`` returns one shared ``FakeCursor``:
    with a pool, a tiny switch interval and a fetch delay cross-wire
    ``execute``/``fetchall`` pairs between statements (18/18 CLI tests
    fail with ``max_concurrency=8`` and a 2 ms delay). The CLI fakes
    force ``max_concurrency=1``, so this scan must pass even then.
    """
    from strict_cli_runner import StrictCliRunner

    from dataprune.cli.app import cli

    monkeypatch.chdir(tmp_path)
    script = FakeScript(
        columns=["HELD", "FREE"],
        usage_agg_rows=[(FQN, "HELD", 3)],
        observed_rows=[(FQN, "HELD"), (FQN, "FREE")],
    )
    _fake_from_cli(monkeypatch, script)
    orig_fetchall = FakeCursor.fetchall

    def delayed(self):
        time.sleep(0.002)
        return orig_fetchall(self)

    monkeypatch.setattr(FakeCursor, "fetchall", delayed)
    old_interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        result = StrictCliRunner().invoke(
            cli,
            [
                "scan",
                "--adapter",
                "snowflake",
                "--table",
                TABLE,
                "--no-notify",
                "--max-prune-fraction",
                "1.0",
            ],
        )
    finally:
        sys.setswitchinterval(old_interval)
    assert result.exit_code == 0, result.output
    assert "FREE" in result.output


def test_cli_scans_serial_under_delay_and_switchinterval(tmp_path, monkeypatch):
    """The three custom CLI fakes stay serial under hostile thread scheduling.

    Like the _fake_from_cli proof above, but for the three tests that
    build their adapter through their own from_options (option
    passing, closes-owned-connection, atexit backstop): each had
    defaulted to a pool against the shared FakeCursor.
    """
    from strict_cli_runner import StrictCliRunner

    from dataprune.cli.app import cli

    monkeypatch.chdir(tmp_path)
    script = _snowflake_scan_script()

    def _run(fake_from_options):
        monkeypatch.setattr(SnowflakeAdapter, "from_options", classmethod(fake_from_options))
        out = StrictCliRunner().invoke(
            cli,
            [
                "scan",
                "--adapter",
                "snowflake",
                "--table",
                TABLE,
                "--no-notify",
                "--max-prune-fraction",
                "1.0",
            ],
        )
        assert out.exit_code == 0, out.output

    def _option_passing(cls, options, table_name=""):
        return SnowflakeAdapter(
            table_name=table_name,
            connection=FakeConnection(FakeScript(columns=["HELD", "FREE"])),
            max_concurrency=1,
        )

    def _closes_owned(cls, options, table_name=""):
        return SnowflakeAdapter(
            table_name=table_name,
            connection_factory=lambda: FakeConnection(script),
            max_concurrency=1,
        )

    def _atexit_backstop(cls, options, table_name=""):
        return SnowflakeAdapter(
            table_name=table_name,
            connection_factory=lambda: FakeConnection(script),
            max_concurrency=1,
        )

    orig_fetchall = FakeCursor.fetchall

    def delayed(self):
        time.sleep(0.002)
        return orig_fetchall(self)

    monkeypatch.setattr(FakeCursor, "fetchall", delayed)
    old_interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        _run(_option_passing)
        _run(_closes_owned)
        _run(_atexit_backstop)
    finally:
        sys.setswitchinterval(old_interval)


def test_scan_canonicalizes_snowflake_table(tmp_path, monkeypatch):
    from strict_cli_runner import StrictCliRunner

    from dataprune.cli.app import cli

    monkeypatch.chdir(tmp_path)
    script = FakeScript(
        columns=["HELD", "FREE"],
        usage_agg_rows=[(FQN, "HELD", 1)],
        observed_rows=[(FQN, "HELD"), (FQN, "FREE")],
    )
    _fake_from_cli(monkeypatch, script)
    track = tmp_path / "runs.jsonl"
    store_path = tmp_path / "rec.db"
    out = StrictCliRunner().invoke(
        cli,
        [
            "scan",
            "--adapter",
            "snowflake",
            "--table",
            "dataprune_demo.demo.wide_events",
            "--no-notify",
            "--store",
            str(store_path),
            "--max-prune-fraction",
            "1.0",
        ],
    )
    assert out.exit_code == 0, out.output
    exported = StrictCliRunner().invoke(
        cli,
        [
            "runs",
            "export",
            "--latest",
            "--store",
            str(store_path),
            "--output",
            str(track),
        ],
    )
    assert exported.exit_code == 0, exported.output
    rec = json.loads(track.read_text().splitlines()[-1])
    assert rec["table"] == "DATAPRUNE_DEMO.DEMO.WIDE_EVENTS"


def test_tag_key_matches_table_bare_key_in_quoted_containers():
    """Bare keep-alive keys hold for tables in quoted containers."""
    assert _key_matches_table("T.COL", 'D."lower_s".T', "COL") is True
    assert _key_matches_table('"lower_s".T.COL', 'D."lower_s".T', "COL") is True
    assert _key_matches_table("T.COL", 'D."my s".T', "COL") is True
    assert _key_matches_table("T.COL", "D.S.T", "COL") is True
    assert _key_matches_table("T.COL", '"lower_d"."lower_s".T', "COL") is True
    assert _key_matches_table("T.COL", 'D."lower_s".OTHER', "COL") is False


def test_tag_key_matches_table_uses_defaults():
    """Partial keys resolve with explicit defaults, else the table parts."""
    assert (
        _key_matches_table(
            "WIDE_EVENTS.HELD",
            "OTHER_DB.DEMO.WIDE_EVENTS",
            "HELD",
            database="DATAPRUNE_DEMO",
            schema="DEMO",
        )
        is False
    )
    assert (
        _key_matches_table(
            "WIDE_EVENTS.HELD",
            "DATAPRUNE_DEMO.DEMO.WIDE_EVENTS",
            "HELD",
            database="DATAPRUNE_DEMO",
            schema="DEMO",
        )
        is True
    )
    # No defaults: the table's own parts (backward compatible).
    assert _key_matches_table("WIDE_EVENTS.HELD", "OTHER_DB.DEMO.WIDE_EVENTS", "HELD") is True
    # Full keys never need defaults.
    assert (
        _key_matches_table(
            "dataprune_demo.demo.wide_events.HELD",
            "DATAPRUNE_DEMO.DEMO.WIDE_EVENTS",
            "HELD",
            database="DATAPRUNE_DEMO",
            schema="DEMO",
        )
        is True
    )


def test_tag_key_removal_match_owns_exact_or_qualified():
    """Removal lifts exact spellings and qualified keys, never bare ones."""

    table = "DATAPRUNE_DEMO.DEMO.WIDE_EVENTS"
    assert _key_removal_match(f"{table}.HELD", table, "HELD") is True
    assert _key_removal_match("dataprune_demo.demo.wide_events.HELD", table, "HELD") is True
    assert _key_removal_match("WIDE_EVENTS.HELD", table, "HELD") is False
    assert _key_removal_match("DEMO.WIDE_EVENTS.HELD", table, "HELD") is False
    # An exact bare spelling still removes (explicit match).
    assert _key_removal_match("WIDE_EVENTS.HELD", "WIDE_EVENTS", "HELD") is True
    # A qualified key for another table never lifts.
    assert _key_removal_match("DATAPRUNE_DEMO.DEMO.OTHER.HELD", table, "HELD") is False


def _days_ago(days):
    from datetime import datetime, timedelta

    return datetime.now(UTC) - timedelta(days=days)


def _add_entry(column_key, sub_op="ADD", object_name=FQN, ts=None, shape="live"):
    # The fake emits the live array shape by default; shape="dict" keeps
    # the docs shape as a second case.
    if shape == "live":
        return _ddl_row(
            "ALTER",
            {"columns": [{"objectId": 77, "objectName": column_key, "subOperationType": sub_op}]},
            object_name=object_name,
            ts=ts,
        )
    return _ddl_row(
        "ALTER",
        {"columns": {column_key: {"objectId": {"value": 77}, "subOperationType": sub_op}}},
        object_name=object_name,
        ts=ts,
    )


def _replace_entry(*column_keys, ts=None, shape="live"):
    if shape == "live":
        return _ddl_row(
            "REPLACE",
            {
                "columns": [
                    {"objectId": idx, "objectName": key}
                    for idx, key in enumerate(column_keys, start=1)
                ]
            },
            ts=ts,
        )
    columns = {
        key: {"objectId": {"value": idx}, "subOperationType": "ADD"}
        for idx, key in enumerate(column_keys, start=1)
    }
    return _ddl_row("REPLACE", {"columns": columns}, ts=ts)


def test_ddl_shortcut_reads_only_container_history():
    # The shortcut proves without the TABLE history read, but it does
    # run the cached container read (a container break may not move
    # the table's LAST_DDL).
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[],
        ddl_rows=[_add_entry("A")],
        created=_days_ago(400),
        last_ddl=_days_ago(400),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == {"A", "B"}
    executed = adapter._connection.cursor_obj.executed
    assert [s for s in executed if "OBJECT_MODIFIED_BY_DDL" in s and "LIKE" in s] == []
    assert len([s for s in executed if "IN ('SCHEMA', 'DATABASE')" in s]) == 1


def test_ddl_null_last_ddl_proves_nothing_without_history():
    # NULL LAST_DDL is unexpected (LAST_DDL equals CREATED at
    # creation), so the shortcut does not fire: the history is read
    # and unobserved columns stay unproven.
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[],
        ddl_rows=[],
        created=_days_ago(400),
        last_ddl_is_null=True,
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == set()
    # Raw text: no "age unknown: " prefix (the recency guard adds
    # it, rendering "age unknown: column age could not be proven").
    assert result.unproven_reasons["A"] == "column age could not be proven"
    executed = adapter._connection.cursor_obj.executed
    assert any("OBJECT_MODIFIED_BY_DDL" in s for s in executed)


def test_ddl_latency_window_unproven():
    # LAST_DDL an hour ago: the causing DDL may still hide in the ~3h
    # access-history lag, so nothing is proven even with no visible touch.
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A")],
        ddl_rows=[],
        created=_days_ago(400),
        last_ddl=_days_ago(1 / 24),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == set()
    assert "lag" in result.unproven_reasons["A"]


def test_ddl_lowercase_key_vetoes():
    script = FakeScript(
        columns=["NEW_COL", "OLD_COL"],
        observed_rows=[(FQN, "NEW_COL"), (FQN, "OLD_COL")],
        ddl_rows=[_add_entry("new_col")],
        created=_days_ago(400),
        last_ddl=_days_ago(10),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == {"OLD_COL"}
    assert "ADD" in result.unproven_reasons["NEW_COL"]


def test_ddl_quoted_key_vetoes():
    script = FakeScript(
        columns=["NewCol", "OLD_COL"],
        observed_rows=[(FQN, "NewCol"), (FQN, "OLD_COL")],
        ddl_rows=[_add_entry('"NewCol"')],
        created=_days_ago(400),
        last_ddl=_days_ago(10),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == {"OLD_COL"}


def test_ddl_truncated_key_poisons():
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        ddl_rows=[
            _ddl_row(
                "ALTER",
                {
                    "columns": {
                        "TRUNCATED": {
                            "objectId": {"value": -1},
                            "subOperationType": "TRUNCATED",
                        }
                    }
                },
            )
        ],
        created=_days_ago(400),
        last_ddl=_days_ago(10),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == set()
    assert "TRUNCATED" in result.unproven_reasons["A"]


def test_ddl_truncated_key_with_valid_subop_poisons():
    # A TRUNCATED key poisons even with a valid sub-operation; the
    # unknown-subop guard must not be the only tripwire.
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        ddl_rows=[
            _ddl_row(
                "ALTER",
                {"columns": {"TRUNCATED": {"objectId": {"value": 5}, "subOperationType": "ADD"}}},
                ts=_days_ago(10),
            )
        ],
        created=_days_ago(400),
        last_ddl=_days_ago(10),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == set()
    assert "TRUNCATED" in result.unproven_reasons["A"]


def test_ddl_unknown_subop_poisons():
    # An unknown sub-operation poisons even with a valid key; the
    # TRUNCATED guard must not be the only tripwire.
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        ddl_rows=[
            _ddl_row(
                "ALTER",
                {"columns": {"A": {"objectId": {"value": 5}, "subOperationType": "BOGUS"}}},
                ts=_days_ago(10),
            )
        ],
        created=_days_ago(400),
        last_ddl=_days_ago(10),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == set()
    assert "unknown DDL sub-operation" in result.unproven_reasons["A"]


def test_pre_cutoff_truncated_key_forces_gap():
    # A TRUNCATED pre-cutoff entry voids at-cutoff evidence even
    # though no drop of the column is recorded.
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A")],
        ddl_rows=[
            _replace_entry("A", "B"),
            _add_entry("TRUNCATED", sub_op="DROP", ts=_days_ago(100)),
        ],
        created=_days_ago(400),
        last_ddl=_days_ago(10),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == set()
    assert "pre-cutoff evidence is unusable" in result.unproven_reasons["A"]


def test_pre_cutoff_unknown_subop_forces_gap():
    # An unknown pre-cutoff sub-operation voids at-cutoff evidence.
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A")],
        ddl_rows=[
            _replace_entry("A", "B"),
            _add_entry("A", sub_op="BOGUS", ts=_days_ago(100)),
        ],
        created=_days_ago(400),
        last_ddl=_days_ago(10),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == set()
    assert "pre-cutoff evidence is unusable" in result.unproven_reasons["A"]


def test_ddl_unqualified_name_poisons():
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        ddl_rows=[_add_entry("A", object_name="WIDE_EVENTS")],
        created=_days_ago(400),
        last_ddl=_days_ago(10),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == set()
    assert "unqualified" in result.unproven_reasons["A"]


def test_ddl_other_table_entries_ignored():
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        ddl_rows=[
            _add_entry("A", object_name="OTHER_DB.DEMO.WIDE_EVENTS"),
            # A column-free op for this table, plus a dated entry that
            # explains LAST_DDL, so the foreign entry's non-veto is
            # what's tested.
            _ddl_row("GRANT", {}),
            _ddl_row("ALTER", {"columns": {}}),
        ],
        created=_days_ago(400),
        last_ddl=_days_ago(10),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == {"A", "B"}


def test_ddl_unparseable_json_poisons():
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        ddl_rows=[(_days_ago(10), "{not json}")],
        created=_days_ago(400),
        last_ddl=_days_ago(10),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == set()
    assert "unparseable" in result.unproven_reasons["A"]


def test_ddl_nondict_payload_poisons():
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        ddl_rows=[(_days_ago(10), ["not", "a", "dict"])],
        created=_days_ago(400),
        last_ddl=_days_ago(10),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == set()
    assert "unparseable" in result.unproven_reasons["A"]


def test_ddl_query_filters_server_side():
    script = FakeScript(observed_rows=[], ddl_rows=[], last_ddl=_days_ago(10))
    adapter = _adapter(script)
    _checkpoint(adapter, TABLE, 90)
    executed = adapter._connection.cursor_obj.executed
    params = adapter._connection.cursor_obj.params
    ddl = [
        (s, p)
        for s, p in zip(executed, params)
        if "OBJECT_MODIFIED_BY_DDL" in s
        and "objectId::STRING" not in s
        and "IN ('SCHEMA', 'DATABASE')" not in s
    ]
    assert len(ddl) == 1
    probe = [
        (s, p)
        for s, p in zip(executed, params)
        if "OBJECT_MODIFIED_BY_DDL" in s and "objectId::STRING" in s
    ]
    assert len(probe) == 1
    sql, bound = ddl[0]
    assert "QUERY_START_TIME >= %s" in sql
    assert "QUERY_START_TIME <= %s" not in sql
    assert "UPPER(OBJECT_MODIFIED_BY_DDL:objectDomain::STRING) = 'TABLE'" in sql
    assert "UPPER(OBJECT_MODIFIED_BY_DDL:objectName::STRING) LIKE" in sql
    # Each name field gets an IN arm over the spellings and exacts
    # OR'd with the anchored LIKE arm: the bare and fully-quoted
    # spellings (minimal equals bare for this plain name), the 6
    # exact 1-/2-part forms, then the ends-with pattern, per field.
    # A keep-gate ORs the unattributable shapes with a contains arm.
    trim_chars = "' ' || CHAR(9) || CHAR(10) || CHAR(11) || CHAR(12) || CHAR(13)"
    for name_field in ("objectName", "properties:objectName", "properties:swapTargetName"):
        trimmed = f"TRIM(UPPER(OBJECT_MODIFIED_BY_DDL:{name_field}::STRING), {trim_chars})"
        assert f"{trimmed} IN (" in sql
        assert f"{trimmed} LIKE UPPER(%s)" in sql
        assert f"UPPER(OBJECT_MODIFIED_BY_DDL:{name_field}::STRING) LIKE UPPER(%s)" in sql
    assert "REGEXP_INSTR(UPPER(" in sql
    assert "TYPEOF(OBJECT_MODIFIED_BY_DDL:objectName) NOT IN ('VARCHAR', 'NULL')" in sql
    # The escape char is a SQL literal: two source backslashes make one.
    assert "ESCAPE '\\\\'" in sql
    assert "ESCAPE '\\'" not in sql.replace("ESCAPE '\\\\'", "")
    # A plain ASCII table carries no Python-folded twins: every name
    # slot stays wrapped (30 wrapped, plus the cutoff bound), so this
    # SQL is byte-identical to the server-fold read's.
    assert sql.count("UPPER(%s)") == 30
    assert sql.count("%s") == 31
    assert "LIKE %s" not in sql
    assert ", %s" not in sql
    spellings = ["DATAPRUNE_DEMO.DEMO.WIDE_EVENTS", '"DATAPRUNE_DEMO"."DEMO"."WIDE_EVENTS"']
    exacts = [
        "WIDE_EVENTS",
        '"WIDE_EVENTS"',
        "DEMO.WIDE_EVENTS",
        '"DEMO"."WIDE_EVENTS"',
        'DEMO."WIDE_EVENTS"',
        '"DEMO".WIDE_EVENTS',
    ]
    assert bound[1:] == tuple(
        [*spellings, *exacts, "%.WIDE\\_EVENTS"] * 3 + ["%WIDE\\_EVENTS%"] * 3
    )


def test_replace_full_list_keeps_observed_proof():
    # A dbt-style replace listing every column keeps continuity: an old
    # observation still proves age.
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A")],
        ddl_rows=[_replace_entry("A", "B")],
        created=_days_ago(400),
        last_ddl=_days_ago(10),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == {"A"}


def test_replace_pre_cutoff_table_drop_breaks_continuity():
    # A pre-cutoff table DROP breaks identity with no column DROP and
    # no snapshot: the old observation needs a post-break sighting.
    # The pre_break check, not just the drops check.
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A")],
        ddl_rows=[
            _replace_entry("A", "B"),
            _ddl_row("DROP", None, ts=_days_ago(100)),
        ],
        created=_days_ago(400),
        last_ddl=_days_ago(10),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == set()
    assert "identity broke" in result.unproven_reasons["A"]


def test_observed_column_young_null_last_ddl_unexplained_is_unproven():
    # Young table with NULL LAST_DDL and no explaining entry: CREATED
    # past the cutoff counts like a newer LAST_DDL, so the old
    # observation proves nothing.
    from datetime import datetime, timedelta

    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A")],
        ddl_rows=[],
        created=datetime.now(UTC) - timedelta(days=10),
        last_ddl_is_null=True,
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == set()
    assert "no post-cutoff DDL entry" in result.unproven_reasons["A"]


def test_observed_column_young_table_runs_at_cutoff_gap():
    # A young table runs the at-cutoff check like a newer LAST_DDL:
    # the pre-cutoff DROP breaks continuity for the old observation.
    from datetime import datetime, timedelta

    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A")],
        ddl_rows=[
            _ddl_row("ALTER", {"columns": {}}, ts=_days_ago(5)),
            _ddl_row("DROP", None, ts=_days_ago(95)),
        ],
        created=datetime.now(UTC) - timedelta(days=10),
        last_ddl_is_null=True,
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == set()
    assert "identity broke" in result.unproven_reasons["A"]


def test_observed_column_unexplained_schema_change_is_unproven():
    # A rename into a dropped name with no DROP record in history:
    # LAST_DDL is newer than the cutoff but no post-cutoff entry
    # under this name explains it, so the old observation proves
    # nothing (history need not record every query).
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A")],
        ddl_rows=[
            _ddl_row(
                "ALTER",
                {"objectName": {"value": "DATAPRUNE_DEMO.DEMO.OTHER"}},
                object_name="DATAPRUNE_DEMO.DEMO.WIDE_EVENTS_OLD",
                ts=_days_ago(20),
            ),
        ],
        created=_days_ago(400),
        last_ddl=_days_ago(20),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == set()
    assert "no post-cutoff DDL entry" in result.unproven_reasons["A"]


def test_undated_entry_does_not_explain_schema_change():
    # An entry without a timestamp may predate the cutoff, so it
    # cannot explain a newer LAST_DDL: observations stay unproven.
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A")],
        ddl_rows=[_ddl_row("ALTER", {"columns": {}}, ts="not-a-timestamp")],
        created=_days_ago(400),
        last_ddl=_days_ago(10),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == set()
    assert "no post-cutoff DDL entry" in result.unproven_reasons["A"]


def test_grant_entry_does_not_explain_schema_change():
    # Column-free ops are not schema changes: a GRANT alone leaves a
    # newer LAST_DDL unexplained, so observations stay unproven.
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A")],
        ddl_rows=[_ddl_row("GRANT", {"grantee": {"value": "ROLE_X"}})],
        created=_days_ago(400),
        last_ddl=_days_ago(10),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == set()
    assert "no post-cutoff DDL entry" in result.unproven_reasons["A"]


def test_observed_column_pre_cutoff_drop_without_recreate_is_unproven():
    # The name's previous holder was dropped before the cutoff
    # and another table renamed into the name after it. The rename is
    # recorded under the old name, so no veto fires — but the
    # pre-cutoff DROP still breaks continuity for the old observation.
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A")],
        ddl_rows=[
            _ddl_row(
                "ALTER",
                {"objectName": {"value": "DATAPRUNE_DEMO.DEMO.OTHER"}},
                object_name="DATAPRUNE_DEMO.DEMO.WIDE_EVENTS_OLD",
                ts=_days_ago(20),
            ),
            _ddl_row("DROP", None, ts=_days_ago(95)),
            # A dated entry that explains LAST_DDL, so the at-cutoff
            # gap (not the unexplained-change veto) is what's tested.
            _ddl_row("ALTER", {"columns": {}}),
        ],
        created=_days_ago(400),
        last_ddl=_days_ago(20),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == set()
    assert "identity broke" in result.unproven_reasons["A"]


def test_pre_cutoff_snapshot_after_drop_proves_without_recreate():
    # Control: with a pre-cutoff sighting after the break, the wider
    # at-cutoff check still lets the observation stand.
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A")],
        ddl_rows=[
            _ddl_row(
                "ALTER",
                {"objectName": {"value": "DATAPRUNE_DEMO.DEMO.OTHER"}},
                object_name="DATAPRUNE_DEMO.DEMO.WIDE_EVENTS_OLD",
                ts=_days_ago(20),
            ),
            _replace_entry("A", "B", ts=_days_ago(92)),
            _ddl_row("DROP", None, ts=_days_ago(95)),
            # A dated entry that explains LAST_DDL, so the sighting
            # (not the unexplained-change veto) decides the proof.
            _ddl_row("ALTER", {"columns": {}}),
        ],
        created=_days_ago(400),
        last_ddl=_days_ago(20),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == {"A"}


def test_replace_pre_cutoff_snapshot_after_drop_proves():
    # A pre-cutoff snapshot listing the column after its drop
    # re-establishes at-cutoff existence.
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A")],
        ddl_rows=[
            _replace_entry("A", "B"),
            _add_entry("A", sub_op="DROP", ts=_days_ago(100)),
            _replace_entry("A", "B", ts=_days_ago(95)),
        ],
        created=_days_ago(400),
        last_ddl=_days_ago(10),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == {"A"}


def test_replace_absent_column_is_reintroduced_unproven():
    # B is listed nowhere in the post-cutoff replace yet exists now: it
    # was reintroduced, so neither proof path covers it.
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        ddl_rows=[_replace_entry("A")],
        created=_days_ago(400),
        last_ddl=_days_ago(10),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == {"A"}
    assert "eintroduc" in result.unproven_reasons["B"]


def test_replace_space_twin_does_not_vouch_for_column():
    # A snapshot listing only the leading-space twin is not evidence
    # PAD was in it: PAD counts as reintroduced, B still proves.
    script = FakeScript(
        columns=["PAD", "B"],
        observed_rows=[(FQN, "PAD"), (FQN, "B")],
        ddl_rows=[_replace_entry(" PAD", "B")],
        created=_days_ago(400),
        last_ddl=_days_ago(10),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == {"B"}
    assert "eintroduc" in result.unproven_reasons["PAD"]


def test_replace_exact_space_column_counts_as_present():
    # Control: the space column itself, listed exactly, proves.
    script = FakeScript(
        columns=[" PAD", "B"],
        observed_rows=[(FQN, " PAD"), (FQN, "B")],
        ddl_rows=[_replace_entry(" PAD", "B")],
        created=_days_ago(400),
        last_ddl=_days_ago(10),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == {" PAD", "B"}


def test_pre_cutoff_snapshot_space_twin_is_not_a_sighting():
    # PAD was dropped pre-cutoff; a pre-cutoff snapshot listing only
    # its space twin does not re-establish it at the cutoff.
    script = FakeScript(
        columns=["PAD", "B"],
        observed_rows=[(FQN, "PAD")],
        ddl_rows=[
            _replace_entry("PAD", "B"),
            _add_entry("PAD", sub_op="DROP", ts=_days_ago(100)),
            _replace_entry(" PAD", "B", ts=_days_ago(95)),
        ],
        created=_days_ago(400),
        last_ddl=_days_ago(10),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == set()
    assert "absent from a pre-cutoff" in result.unproven_reasons["PAD"]


def test_replace_quoted_key_does_not_vouch_for_column():
    # A snapshot key carrying quotes denotes only its own text: the
    # quoted rendering could be a column whose stored name itself
    # starts and ends with a quote, so it never vouches for PAD.
    script = FakeScript(
        columns=["PAD", "B"],
        observed_rows=[(FQN, "PAD"), (FQN, "B")],
        ddl_rows=[_replace_entry('"PAD"', "B")],
        created=_days_ago(400),
        last_ddl=_days_ago(10),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == {"B"}
    assert "eintroduc" in result.unproven_reasons["PAD"]


def test_pre_cutoff_snapshot_quoted_key_is_not_a_sighting():
    # PAD was dropped pre-cutoff; a pre-cutoff snapshot listing only
    # its quoted rendering does not re-establish it at the cutoff.
    script = FakeScript(
        columns=["PAD", "B"],
        observed_rows=[(FQN, "PAD")],
        ddl_rows=[
            _replace_entry("PAD", "B"),
            _add_entry("PAD", sub_op="DROP", ts=_days_ago(100)),
            _replace_entry('"PAD"', "B", ts=_days_ago(95)),
        ],
        created=_days_ago(400),
        last_ddl=_days_ago(10),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == set()
    assert "age unknown" in result.unproven_reasons["PAD"]


def test_pre_cutoff_replace_omitting_column_counts_as_drop():
    # A pre-cutoff replace that omits X drops it: re-listed after
    # the cutoff, X keeps no at-cutoff evidence and stays
    # unproven, while B (listed throughout) still proves.
    script = FakeScript(
        columns=["X", "B"],
        observed_rows=[(FQN, "X"), (FQN, "B")],
        ddl_rows=[
            _replace_entry("B", ts=_days_ago(100)),
            _replace_entry("X", "B"),
        ],
        created=_days_ago(400),
        last_ddl=_days_ago(10),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == {"B"}
    assert "absent from a pre-cutoff" in result.unproven_reasons["X"]


def test_pre_cutoff_add_after_omission_clears_drop():
    # Control: a pre-cutoff ADD of X after the omitting replace
    # re-establishes X at the cutoff.
    script = FakeScript(
        columns=["X", "B"],
        observed_rows=[(FQN, "X"), (FQN, "B")],
        ddl_rows=[
            _ddl_row(
                "CREATE",
                {"columns": [{"objectId": 1, "objectName": "B"}]},
                ts=_days_ago(100),
            ),
            _add_entry("X", ts=_days_ago(95)),
            _replace_entry("X", "B"),
        ],
        created=_days_ago(400),
        last_ddl=_days_ago(10),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == {"X", "B"}


def test_pre_cutoff_listing_after_omission_clears_drop():
    # Control: a later pre-cutoff replace listing X clears the
    # earlier omission.
    script = FakeScript(
        columns=["X", "B"],
        observed_rows=[(FQN, "X"), (FQN, "B")],
        ddl_rows=[
            _replace_entry("B", ts=_days_ago(100)),
            _replace_entry("X", "B", ts=_days_ago(95)),
            _replace_entry("X", "B"),
        ],
        created=_days_ago(400),
        last_ddl=_days_ago(10),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == {"X", "B"}


@pytest.mark.parametrize("lookalike", ["x", " X"])
def test_pre_cutoff_lookalike_add_does_not_clear_omission(lookalike):
    # A pre-cutoff ADD of a lookalike name is not a sighting of X:
    # sightings are exact, so the omission still drops X.
    script = FakeScript(
        columns=["X", "B"],
        observed_rows=[(FQN, "X"), (FQN, "B")],
        ddl_rows=[
            _replace_entry("B", ts=_days_ago(100)),
            _add_entry(lookalike, ts=_days_ago(95)),
            _replace_entry("X", "B"),
        ],
        created=_days_ago(400),
        last_ddl=_days_ago(10),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert "X" not in result.columns
    assert "absent from a pre-cutoff" in result.unproven_reasons["X"]


def test_dict_snapshot_lowercase_key_does_not_count_as_present():
    # History lowercases dict-shape keys, so a lowercase key could
    # denote a case-variant twin that existed in the window: it
    # refuses instead of vouching for the uppercase column.
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        ddl_rows=[_replace_entry("a", "b", shape="dict")],
        created=_days_ago(10),
        last_ddl=_days_ago(10),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == set()
    assert "eintroduc" in result.unproven_reasons["A"]


def test_dict_snapshot_verbatim_key_counts_as_present():
    # Control: a dict key matching the stored name verbatim counts.
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        ddl_rows=[_replace_entry("A", "B", shape="dict")],
        created=_days_ago(10),
        last_ddl=_days_ago(10),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == {"A", "B"}


def test_dict_snapshot_key_counts_only_for_exact_column():
    # A dict key counts only for the stored name it matches
    # verbatim: a lists a, never its uppercase twin A.
    script = FakeScript(
        columns=["A", "a", "B"],
        observed_rows=[(FQN, "A"), (FQN, "a"), (FQN, "B")],
        ddl_rows=[_replace_entry("a", "B", shape="dict")],
        created=_days_ago(400),
        last_ddl=_days_ago(10),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == {"a", "B"}
    assert "eintroduc" in result.unproven_reasons["A"]


def _twin_replace_entry(*column_keys, ts=None):
    # A CREATE/REPLACE snapshot of the quoted case-variant twin table.
    return _ddl_row(
        "REPLACE",
        {
            "columns": [
                {"objectId": idx, "objectName": key} for idx, key in enumerate(column_keys, start=1)
            ]
        },
        object_name='DATAPRUNE_DEMO.DEMO."wide_events"',
        ts=ts,
    )


def test_case_variant_twin_snapshot_is_not_a_sighting():
    # The twin table's pre-cutoff snapshot cannot re-establish this
    # table's column after its identity break.
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A")],
        ddl_rows=[
            _ddl_row("DROP", None, ts=_days_ago(95)),
            _twin_replace_entry("A", "B", ts=_days_ago(92)),
            _ddl_row("ALTER", {"columns": {}}, ts=_days_ago(20)),
        ],
        created=_days_ago(400),
        last_ddl=_days_ago(20),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == set()
    assert "identity broke" in result.unproven_reasons["A"]


def test_own_snapshot_still_sights_beside_twin_snapshot():
    # Control: this table's own pre-cutoff snapshot after the break
    # still proves, twin rows notwithstanding.
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A")],
        ddl_rows=[
            _ddl_row("DROP", None, ts=_days_ago(95)),
            _twin_replace_entry("B", ts=_days_ago(93)),
            _replace_entry("A", "B", ts=_days_ago(92)),
            _ddl_row("ALTER", {"columns": {}}, ts=_days_ago(20)),
        ],
        created=_days_ago(400),
        last_ddl=_days_ago(20),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == {"A"}


def test_case_variant_twin_entry_does_not_explain_last_ddl():
    # A dated entry for the twin table cannot explain this table's
    # newer LAST_DDL, so the old observation stays unproven.
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A")],
        ddl_rows=[
            _ddl_row(
                "ALTER",
                {"columns": {}},
                object_name='DATAPRUNE_DEMO.DEMO."wide_events"',
                ts=_days_ago(20),
            ),
        ],
        created=_days_ago(400),
        last_ddl=_days_ago(20),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == set()
    assert "no post-cutoff DDL entry" in result.unproven_reasons["A"]


def _snapshot_columns(*column_keys):
    return {
        "columns": [
            {"objectId": idx, "objectName": key} for idx, key in enumerate(column_keys, start=1)
        ]
    }


def test_two_part_replace_omission_marks_column_reintroduced():
    # A post-cutoff replace under a two-part (fold-only) name is
    # absence evidence: X missing from it was reintroduced, even
    # though the row can never prove presence.
    script = FakeScript(
        columns=["A", "X"],
        observed_rows=[(FQN, "A"), (FQN, "X")],
        ddl_rows=[
            _ddl_row("CREATE", _snapshot_columns("A", "X"), ts=_days_ago(300)),
            _ddl_row(
                "REPLACE",
                _snapshot_columns("A"),
                object_name="DEMO.WIDE_EVENTS",
                ts=_days_ago(60),
            ),
            _ddl_row(
                "REPLACE",
                _snapshot_columns("A", "X"),
                object_name="DEMO.WIDE_EVENTS",
                ts=_days_ago(50),
            ),
            _add_entry("A", sub_op="ALTER_COLUMN_ALTER_COMMENT"),
        ],
        created=_days_ago(400),
        last_ddl=_days_ago(40),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == set()
    assert "reintroduced" in result.unproven_reasons["X"]


def test_unquoted_rendering_replace_omission_marks_column_reintroduced():
    # The stored table name is quoted lowercase; history renders
    # some rows unquoted (fold-only). The omission still vetoes.
    exact = 'DATAPRUNE_DEMO.DEMO."orders"'
    folded = "DATAPRUNE_DEMO.DEMO.orders"
    script = FakeScript(
        columns=["A", "X"],
        observed_rows=[(exact, "A"), (exact, "X")],
        ddl_rows=[
            _ddl_row("CREATE", _snapshot_columns("A", "X"), object_name=exact, ts=_days_ago(300)),
            _ddl_row("REPLACE", _snapshot_columns("A"), object_name=folded, ts=_days_ago(60)),
            _ddl_row("REPLACE", _snapshot_columns("A", "X"), object_name=folded, ts=_days_ago(50)),
            _add_entry("A", sub_op="ALTER_COLUMN_ALTER_COMMENT", object_name=exact),
        ],
        created=_days_ago(400),
        last_ddl=_days_ago(40),
    )
    adapter = _adapter(script, table=exact)
    result = _checkpoint(adapter, exact, 90)
    assert result.status == "ok"
    assert "X" not in result.columns
    assert "reintroduced" in result.unproven_reasons["X"]


def test_exact_replace_listing_column_everywhere_still_proves():
    # Control: exact post-cutoff replaces listing X in every list
    # keep its proof (A is touched by the comment ALTER).
    script = FakeScript(
        columns=["A", "X"],
        observed_rows=[(FQN, "A"), (FQN, "X")],
        ddl_rows=[
            _ddl_row("CREATE", _snapshot_columns("A", "X"), ts=_days_ago(300)),
            _replace_entry("A", "X", ts=_days_ago(60)),
            _replace_entry("A", "X", ts=_days_ago(50)),
            _add_entry("A", sub_op="ALTER_COLUMN_ALTER_COMMENT"),
        ],
        created=_days_ago(400),
        last_ddl=_days_ago(40),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == {"X"}


def test_two_part_pre_cutoff_omission_counts_as_drop():
    # A pre-cutoff two-part replace omitting X is a drop: the
    # earlier exact sighting does not clear a later omission.
    script = FakeScript(
        columns=["A", "X"],
        observed_rows=[(FQN, "A"), (FQN, "X")],
        ddl_rows=[
            _ddl_row("CREATE", _snapshot_columns("A", "X"), ts=_days_ago(300)),
            _ddl_row(
                "REPLACE",
                _snapshot_columns("A"),
                object_name="DEMO.WIDE_EVENTS",
                ts=_days_ago(100),
            ),
            _replace_entry("A", "X"),
        ],
        created=_days_ago(400),
        last_ddl=_days_ago(10),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == {"A"}
    assert "absent from a pre-cutoff" in result.unproven_reasons["X"]


def test_two_part_pre_cutoff_listing_is_not_a_sighting():
    # Control: a two-part list naming X is absence evidence only,
    # never a sighting: X dropped earlier stays unproven.
    script = FakeScript(
        columns=["A", "X"],
        observed_rows=[(FQN, "A"), (FQN, "X")],
        ddl_rows=[
            _add_entry("X", sub_op="DROP", ts=_days_ago(110)),
            _ddl_row(
                "REPLACE",
                _snapshot_columns("A", "X"),
                object_name="DEMO.WIDE_EVENTS",
                ts=_days_ago(100),
            ),
            _replace_entry("A", "X"),
        ],
        created=_days_ago(400),
        last_ddl=_days_ago(10),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert "X" not in result.columns
    assert "dropped pre-cutoff" in result.unproven_reasons["X"]


def test_replace_unparseable_list_poisons():
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        ddl_rows=[_ddl_row("REPLACE", {"columns": ["not", "a", "dict"]})],
        created=_days_ago(400),
        last_ddl=_days_ago(10),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == set()
    assert "unparseable" in result.unproven_reasons["A"]


def test_path1_add_vetoes_observed():
    # Observed 100+ days ago but re-added 5 days ago: the old sighting
    # proves nothing about the current column.
    script = FakeScript(
        columns=["NEW_COL", "OLD_COL"],
        observed_rows=[(FQN, "NEW_COL"), (FQN, "OLD_COL")],
        ddl_rows=[_add_entry("NEW_COL")],
        created=_days_ago(400),
        last_ddl=_days_ago(5),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == {"OLD_COL"}
    assert "ADD" in result.unproven_reasons["NEW_COL"]


def test_path1_rename_vetoes_observed():
    # A rename records the new name; the renamed column is young even
    # when its name was observed long ago.
    script = FakeScript(
        columns=["NEW_COL", "OLD_COL"],
        observed_rows=[(FQN, "NEW_COL"), (FQN, "OLD_COL")],
        ddl_rows=[_add_entry("NEW_COL", sub_op="ALTER")],
        created=_days_ago(400),
        last_ddl=_days_ago(5),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == {"OLD_COL"}


def test_path1_veto_runs_when_young():
    # A young table proves nothing via DDL, but the veto still applies
    # to observations: only the untouched observed column stands.
    script = FakeScript(
        columns=["NEW_COL", "OLD_COL"],
        observed_rows=[(FQN, "NEW_COL"), (FQN, "OLD_COL")],
        ddl_rows=[_add_entry("NEW_COL")],
        created=_days_ago(10),
        last_ddl=_days_ago(5),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == {"OLD_COL"}
    assert "ADD" in result.unproven_reasons["NEW_COL"]


def test_evolution_enabled_refuses_proof():
    # Schema evolution can add columns with no DDL at all, so neither
    # proof path is sound.
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        ddl_rows=[],
        created=_days_ago(400),
        last_ddl=_days_ago(400),
        show_evolution="Y",
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == set()
    assert "evolution" in result.unproven_reasons["A"]


def test_placeholder_last_ddl_vetoes_observed_when_history_unreadable():
    # A placeholder LAST_DDL is unknown, not "no DDL since the
    # cutoff": with the history unreadable the observation cannot
    # stand unvetoed.
    from datetime import datetime

    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A")],
        ddl_rows=[],
        created=_days_ago(400),
        last_ddl=datetime(1970, 1, 1, tzinfo=UTC),
        raise_on="OBJECT_MODIFIED_BY_DDL",
        error_text="ddl boom",
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == set()
    assert "unreadable" in result.unproven_reasons["A"]


def test_placeholder_last_ddl_vetoes_observed_despite_explaining_entry():
    # An unknown LAST_DDL vetoes every observed column: even with a
    # dated entry in the history, a post-cutoff DDL still inside
    # the history lag cannot be ruled out.
    from datetime import datetime

    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A")],
        ddl_rows=[
            _ddl_row("DROP", None, ts=_days_ago(95)),
            _ddl_row("ALTER", {"columns": {}}, ts=_days_ago(20)),
        ],
        created=_days_ago(400),
        last_ddl=datetime(1970, 1, 1, tzinfo=UTC),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == set()
    assert "LAST_DDL" in result.unproven_reasons["A"]
    assert "unreadable" in result.unproven_reasons["A"]


def test_placeholder_last_ddl_vetoes_observed_with_clean_history():
    # A placeholder LAST_DDL is unknown, not "no DDL since the
    # cutoff": a readable, clean history cannot rescue the
    # observation, because the DDL that moved LAST_DDL may still
    # sit inside the history lag.
    from datetime import datetime

    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A")],
        ddl_rows=[_ddl_row("ALTER", {"columns": {}}, ts=_days_ago(20))],
        created=_days_ago(400),
        last_ddl=datetime(1970, 1, 1, tzinfo=UTC),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == set()
    assert "LAST_DDL" in result.unproven_reasons["A"]
    assert "unreadable" in result.unproven_reasons["A"]


def test_unknown_last_ddl_names_reason_for_never_read_column():
    # A never-read column on a table with an unknown LAST_DDL gets
    # the LAST_DDL reason, not the generic unproven text.
    from datetime import datetime

    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A")],
        ddl_rows=[_ddl_row("ALTER", {"columns": {}}, ts=_days_ago(20))],
        created=_days_ago(400),
        last_ddl=datetime(1970, 1, 1, tzinfo=UTC),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == set()
    assert "LAST_DDL" in result.unproven_reasons["B"]
    assert "unreadable" in result.unproven_reasons["B"]


def test_null_created_counts_as_unknown(monkeypatch):
    # A NULL CREATED has no documented meaning (unlike LAST_DDL's
    # clone-arrival NULL): the table may be young, so with the
    # history unreadable the observation cannot stand.
    script = FakeScript(
        columns=["A", "NEW_COL"],
        observed_rows=[(FQN, "NEW_COL")],
        ddl_rows=[],
        raise_on="OBJECT_MODIFIED_BY_DDL",
        error_text="ddl boom",
    )
    orig_fetchall = FakeCursor.fetchall

    def null_created_fetchall(self):
        rows = orig_fetchall(self)
        if "INFORMATION_SCHEMA.TABLES" in self._sql:
            return [(row[0], None, None, *row[3:]) for row in rows]
        return rows

    monkeypatch.setattr(FakeCursor, "fetchall", null_created_fetchall)
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "checkpoint_query_failed"
    assert result.columns == set()
    assert "DDL history unreadable" in result.warning
    assert adapter._table_meta(TABLE).created_unknown is True


def test_null_last_ddl_observation_stands_with_clean_history():
    # Control: a genuine NULL LAST_DDL is known-absent (clone-arrival
    # tables), not unknown: with a readable history and no change
    # since the cutoff the observation stands.
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A")],
        ddl_rows=[
            _ddl_row("DROP", None, ts=_days_ago(95)),
            _ddl_row("ALTER", {"columns": {}}, ts=_days_ago(20)),
        ],
        created=_days_ago(400),
        last_ddl_is_null=True,
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == {"A"}


def test_placeholder_created_counts_as_possibly_changed():
    # A placeholder CREATED is unknown: the table may be young, so
    # the at-cutoff check runs and the break vetoes A.
    from datetime import datetime

    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A")],
        ddl_rows=[
            _ddl_row("DROP", None, ts=_days_ago(95)),
            _ddl_row("ALTER", {"columns": {}}, ts=_days_ago(20)),
        ],
        created=datetime(1970, 1, 1, tzinfo=UTC),
        last_ddl=_days_ago(400),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == set()
    assert "identity broke" in result.unproven_reasons["A"]


def test_unparseable_last_ddl_counts_as_unknown():
    # A present-but-unparseable LAST_DDL cell is unknown evidence,
    # like a placeholder: unreadable history vetoes the observation.
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A")],
        ddl_rows=[],
        created=_days_ago(400),
        last_ddl="not-a-timestamp",
        raise_on="OBJECT_MODIFIED_BY_DDL",
        error_text="ddl boom",
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == set()
    assert "unreadable" in result.unproven_reasons["A"]


def test_evolution_unknown_flag_refuses_proof():
    # An unrecognised flag value is unknown, not disabled: the
    # proof fails instead of taking the shortcut.
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[],
        ddl_rows=[],
        created=_days_ago(400),
        last_ddl=_days_ago(400),
        show_evolution="MAYBE",
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "checkpoint_query_failed"
    assert result.columns == set()
    assert "schema-evolution flag is unreadable" in result.warning


def test_evolution_unknown_flag_is_not_cached():
    # The unknown reading must not cache as disabled: once the flag
    # reads cleanly the proof proceeds.
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[],
        ddl_rows=[],
        created=_days_ago(400),
        last_ddl=_days_ago(400),
        show_evolution="MAYBE",
    )
    adapter = _adapter(script)
    first = _checkpoint(adapter, TABLE, 90)
    assert first.columns == set()
    assert adapter._table_meta(TABLE).schema_evolution is None
    script.show_evolution = "N"
    second = _checkpoint(adapter, TABLE, 90)
    assert second.columns == {"A", "B"}


@pytest.mark.parametrize("flag", ["ENABLED", "ON", "2", 2, 1.0])
def test_evolution_unrecognised_flag_values_refuse(flag):
    # Only the documented spellings read as enabled or disabled:
    # any other value is unknown and fails, never disabled.
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[],
        ddl_rows=[],
        created=_days_ago(400),
        last_ddl=_days_ago(400),
        show_evolution=flag,
    )
    result = _checkpoint(_adapter(script), TABLE, 90)
    assert result.status == "checkpoint_query_failed"
    assert result.columns == set()
    assert "schema-evolution flag is unreadable" in result.warning


@pytest.mark.parametrize("flag", ["Y", "YES", "TRUE", "T", "1", True, 1])
def test_evolution_enabled_spellings_refuse(flag):
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[],
        ddl_rows=[],
        created=_days_ago(400),
        last_ddl=_days_ago(400),
        show_evolution=flag,
    )
    result = _checkpoint(_adapter(script), TABLE, 90)
    assert result.columns == set()
    assert "evolution is enabled" in result.unproven_reasons["A"]


@pytest.mark.parametrize("flag", ["N", "NO", "FALSE", "F", "0", False, 0])
def test_evolution_disabled_spellings_prove(flag):
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[],
        ddl_rows=[],
        created=_days_ago(400),
        last_ddl=_days_ago(400),
        show_evolution=flag,
    )
    result = _checkpoint(_adapter(script), TABLE, 90)
    assert result.columns == {"A", "B"}


def test_evolution_check_failure_refuses_proof():
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A")],
        ddl_rows=[],
        raise_on="SHOW TABLES",
        error_text="SHOW failed",
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "checkpoint_query_failed"
    assert result.columns == set()
    assert "schema-evolution check failed" in result.warning


def test_evolution_show_miss_refuses_proof():
    # A table missing from SHOW TABLES has unknown evolution status;
    # it must not read as "no evolution".
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A")],
        ddl_rows=[],
        created=_days_ago(400),
        last_ddl=_days_ago(400),
        show_tables_rows=[],
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == set()
    assert "not listed" in result.unproven_reasons["A"]


def test_schema_warnings_keep_all_messages_per_table():
    # Two warnings for one table must both survive; the last one
    # must not overwrite the first.
    script = FakeScript()
    adapter = _adapter(script)
    adapter._warn(TABLE, "first problem")
    adapter._warn(TABLE, "second problem")
    warnings = adapter.get_schema_warnings()
    assert "first problem" in warnings[TABLE]
    assert "second problem" in warnings[TABLE]


def test_primary_database_proceeds():
    # A primary database is unaffected by the replica check.
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[],
        ddl_rows=[],
        created=_days_ago(400),
        last_ddl=_days_ago(400),
        replication_rows=[("DATAPRUNE_DEMO", True, "MY_ACCOUNT1", "XY12345", "MYORG")],
    )
    adapter = _adapter(script, account="xy12345.us-east-1")
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == {"A", "B"}


def test_unreplicated_table_proves_via_shortcut():
    # Control: no replication rows and no groups, with a realistic
    # old LAST_DDL, passes every replica check and proves via the
    # shortcut (guards against over-refusal).
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[],
        ddl_rows=[],
        created=_days_ago(400),
        last_ddl=_days_ago(400),
        replication_rows=[],
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == {"A", "B"}
    executed = adapter._connection.cursor_obj.executed
    assert any("SHOW REPLICATION DATABASES" in s for s in executed)
    assert any("SHOW REPLICATION GROUPS" in s for s in executed)


def test_primary_failover_group_proceeds():
    # Membership in a primary FAILOVER group is not a secondary: the
    # proof stands (guards against over-refusal).
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[],
        ddl_rows=[],
        created=_days_ago(400),
        last_ddl=_days_ago(400),
        replication_groups_rows=[
            (
                "MY_ACCOUNT1",
                "FG1",
                "FAILOVER",
                True,
                "XY12345",
                "MYORG",
                "DATABASES, USERS, ROLES, WAREHOUSES",
            )
        ],
        group_members_rows={"FG1": [("DATAPRUNE_DEMO",)]},
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == {"A", "B"}


def test_primary_failover_group_routes_to_review():
    # After a failover promotion, reads on the old primary are
    # invisible to this account's ACCESS_HISTORY, so usage counts
    # may under-count for every column — including columns with
    # visible reads. With the default max_queries=2, the 0-, 1- and
    # 2-read columns would all be PRUNE candidates; instead the
    # failover hook routes every survivor to REVIEW. Nothing
    # auto-prunes; a human decides. The reason names the group.
    script = FakeScript(
        columns=["A", "B", "C"],
        usage_agg_rows=[(FQN, "A", 1), (FQN, "C", 2)],
        observed_rows=[(FQN, "A"), (FQN, "B"), (FQN, "C")],
        created=_days_ago(400),
        last_ddl=_days_ago(400),
        replication_groups_rows=[
            (
                "MY_ACCOUNT1",
                "FG1",
                "FAILOVER",
                True,
                "XY12345",
                "MYORG",
                "DATABASES, USERS, ROLES, WAREHOUSES",
            )
        ],
        group_members_rows={"FG1": [("DATAPRUNE_DEMO",)]},
    )
    adapter = _adapter(script)
    usage = {column.name: column for column in _usage(adapter, TABLE, 30)}
    assert usage["A"].query_count == 1
    assert usage["B"].query_count == 0
    assert usage["C"].query_count == 2
    reason = adapter.usage_review_reason(TABLE)
    assert reason is not None
    assert "FG1" in reason
    config = _pipeline_config()
    config.lineage_guard.enabled = True
    pipeline = DataPrunePipeline(
        usage_provider=adapter,
        schema_provider=adapter,
        lineage_provider=adapter,
        owner_provider=None,
        keep_alive_provider=None,
        cleanup_list_provider=adapter,
        config=config,
    )
    result = pipeline.run(TABLE)
    assert result.prunable == []
    assert sorted(result.needs_review) == ["A", "B", "C"]
    assert "FG1" in result.guard_metadata["usage"]["review_reason"]


def test_primary_replication_group_no_review():
    # A primary REPLICATION group (not failover) has no promotion:
    # the hook stays silent and absent columns still read 0
    # (guards against over-refusal).
    script = FakeScript(
        columns=["A", "B"],
        usage_agg_rows=[(FQN, "A", 1)],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        created=_days_ago(400),
        last_ddl=_days_ago(400),
        replication_groups_rows=[
            ("MY_ACCOUNT1", "RG1", "REPLICATION", True, "XY12345", "MYORG", "DATABASES")
        ],
        group_members_rows={"RG1": [("DATAPRUNE_DEMO",)]},
    )
    adapter = _adapter(script)
    assert adapter.usage_review_reason(TABLE) is None
    usage = {column.name: column for column in _usage(adapter, TABLE, 30)}
    assert usage["A"].query_count == 1
    assert usage["B"].query_count == 0


def test_failover_group_without_databases_no_review():
    # A primary FAILOVER group holding only users, roles, and
    # warehouses has no database to promote: the rule does not
    # apply, even when its member list would contain this
    # database. The member list is never read for such a group.
    script = FakeScript(
        columns=["A", "B"],
        usage_agg_rows=[(FQN, "A", 1)],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        created=_days_ago(400),
        last_ddl=_days_ago(400),
        replication_groups_rows=[
            ("MY_ACCOUNT1", "FG1", "FAILOVER", True, "XY12345", "MYORG", "USERS, ROLES, WAREHOUSES")
        ],
        group_members_rows={"FG1": [("DATAPRUNE_DEMO",)]},
    )
    adapter = _adapter(script)
    assert adapter.usage_review_reason(TABLE) is None
    executed = adapter._connection.cursor_obj.executed
    assert not any(s.startswith("SHOW DATABASES IN") for s in executed)
    config = _pipeline_config()
    config.lineage_guard.enabled = True
    pipeline = DataPrunePipeline(
        usage_provider=adapter,
        schema_provider=adapter,
        lineage_provider=adapter,
        owner_provider=None,
        keep_alive_provider=None,
        cleanup_list_provider=adapter,
        config=config,
    )
    result = pipeline.run(TABLE)
    assert "B" in result.prunable
    assert result.needs_review == []


def test_failed_group_listing_cached_per_scan():
    # A failed group listing is cached per scan: two hook calls
    # (two tables) pay the timeout once, not once per table. Both
    # calls raise the cached failure.
    script = FakeScript(
        columns=["A"],
        usage_agg_rows=[],
        observed_rows=[],
        raise_on="SHOW REPLICATION GROUPS",
        error_text="boom",
    )
    adapter = _adapter(script)
    with pytest.raises(SnowflakeAdapterError, match="boom"):
        adapter.usage_review_reason(TABLE)
    with pytest.raises(SnowflakeAdapterError, match="boom"):
        adapter.usage_review_reason("DATAPRUNE_DEMO.DEMO.OTHER")
    executed = adapter._connection.cursor_obj.executed
    assert sum(1 for s in executed if s.startswith("SHOW REPLICATION GROUPS")) == 1


@pytest.mark.parametrize("value", ["MAYBE", None, "  "])
def test_unreadable_group_is_primary_fails_closed(value):
    # An unreadable is_primary is a data-source failure, never a
    # secondary reading that skips the REVIEW route.
    script = FakeScript(
        columns=["A"],
        usage_agg_rows=[],
        observed_rows=[],
        replication_groups_rows=[
            ("MY_ACCOUNT1", "FG1", "FAILOVER", value, "XY12345", "MYORG", "DATABASES")
        ],
        group_members_rows={"FG1": [("DATAPRUNE_DEMO",)]},
    )
    adapter = _adapter(script)
    with pytest.raises(SnowflakeAdapterError, match="unreadable is_primary"):
        adapter.usage_review_reason(TABLE)


def _group_script(kind, primary, object_types, members, **overrides):
    script = FakeScript(
        columns=["A", "B"],
        usage_agg_rows=[(FQN, "A", 100)],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        created=_days_ago(400),
        last_ddl=_days_ago(400),
        replication_groups_rows=[
            ("MY_ACCOUNT1", "FG1", kind, primary, "XY12345", "MYORG", object_types)
        ],
        group_members_rows={"FG1": [(member,) for member in members]},
        **overrides,
    )
    return _adapter(script)


def test_unknown_primary_replication_group_counts_usage():
    # An unreadable flag on a REPLICATION group cannot promote a
    # database: no REVIEW route, no failure, usage counts.
    adapter = _group_script("REPLICATION", "MAYBE", "DATABASES", ["DATAPRUNE_DEMO"])
    assert adapter.usage_review_reason(TABLE) is None
    config = _pipeline_config()
    config.lineage_guard.enabled = True
    pipeline = DataPrunePipeline(
        usage_provider=adapter,
        schema_provider=adapter,
        lineage_provider=adapter,
        owner_provider=None,
        keep_alive_provider=None,
        cleanup_list_provider=adapter,
        config=config,
    )
    result = pipeline.run(TABLE)
    assert result.data_source_failures == []
    assert result.prunable == ["B"]


def test_unknown_primary_failover_group_without_databases_counts_usage():
    # A failover group without DATABASES has no database to
    # promote, whatever its unreadable flag says.
    adapter = _group_script("FAILOVER", "MAYBE", "USERS, ROLES", ["DATAPRUNE_DEMO"])
    assert adapter.usage_review_reason(TABLE) is None
    usage = {m.name: m.query_count for m in _usage(adapter, TABLE, 30)}
    assert usage == {"A": 100, "B": 0}


def test_unknown_primary_failover_group_not_holding_database_counts_usage():
    # A failover group holding some other database cannot
    # promote this one.
    adapter = _group_script("FAILOVER", "MAYBE", "DATABASES", ["OTHER_DB"])
    assert adapter.usage_review_reason(TABLE) is None
    usage = {m.name: m.query_count for m in _usage(adapter, TABLE, 30)}
    assert usage == {"A": 100, "B": 0}


def test_unknown_primary_group_not_holding_database_proves_recency():
    # Recency: an unknown-flag group that does not hold this
    # database cannot make it a replica, so the shortcut proves.
    adapter = _group_script("FAILOVER", "MAYBE", "DATABASES", ["OTHER_DB"])
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == {"A", "B"}


def test_secondary_group_without_databases_does_not_refuse_recency():
    # A known secondary group whose object_types lack DATABASES
    # cannot replicate a database: no refusal.
    adapter = _group_script("FAILOVER", False, "USERS, ROLES", ["DATAPRUNE_DEMO"])
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == {"A", "B"}


def test_unknown_primary_group_empty_members_refuses_without_calling_secondary():
    # Unknown flag plus an unreadable (empty) member list:
    # membership is unknown, and the refusal does not call the
    # group secondary.
    adapter = _group_script("FAILOVER", "MAYBE", "DATABASES", [])
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == set()
    reason = result.unproven_reasons["A"]
    assert "is_primary unreadable" in reason
    assert "secondary" not in reason


def test_secondary_failover_group_gives_no_review_reason():
    # Control: a known secondary failover group routes nothing
    # to REVIEW.
    script = FakeScript(
        columns=["A"],
        usage_agg_rows=[],
        observed_rows=[],
        replication_groups_rows=[
            ("MY_ACCOUNT1", "FG1", "FAILOVER", False, "XY12345", "MYORG", "DATABASES")
        ],
        group_members_rows={"FG1": [("DATAPRUNE_DEMO",)]},
    )
    adapter = _adapter(script)
    assert adapter.usage_review_reason(TABLE) is None


def test_unreadable_group_is_primary_scan_keeps_columns():
    # At min_age_days 0 the unreadable flag still keeps every
    # column: the usage failure is recorded, nothing prunes.
    script = FakeScript(
        columns=["A", "B"],
        usage_agg_rows=[(FQN, "A", 100)],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        created=_days_ago(400),
        last_ddl=_days_ago(400),
        replication_groups_rows=[
            ("MY_ACCOUNT1", "FG1", "FAILOVER", "MAYBE", "XY12345", "MYORG", "DATABASES")
        ],
        group_members_rows={"FG1": [("DATAPRUNE_DEMO",)]},
    )
    adapter = _adapter(script)
    config = _pipeline_config()
    config.lineage_guard.enabled = True
    pipeline = DataPrunePipeline(
        usage_provider=adapter,
        schema_provider=adapter,
        lineage_provider=adapter,
        owner_provider=None,
        keep_alive_provider=None,
        cleanup_list_provider=adapter,
        config=config,
    )
    result = pipeline.run(TABLE)
    assert result.prunable == []
    assert result.needs_review == []
    assert sorted(result.kept) == ["A", "B"]
    assert [failure.check for failure in result.data_source_failures] == ["usage"]
    assert "unreadable is_primary" in result.data_source_failures[0].cause


def test_unreadable_group_is_primary_refuses_recency():
    # The recency proof refuses the same way: group membership
    # is unknown, so column age is unknown.
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A")],
        ddl_rows=[],
        created=_days_ago(400),
        last_ddl=_days_ago(400),
        replication_groups_rows=[
            ("MY_ACCOUNT1", "FG1", "FAILOVER", "MAYBE", "XY12345", "MYORG", "DATABASES")
        ],
        group_members_rows={"FG1": [("DATAPRUNE_DEMO",)]},
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == set()
    assert "is_primary flag is unreadable" in result.unproven_reasons["A"]
    assert "may be a secondary" in result.unproven_reasons["A"]


def test_failover_group_empty_member_list_makes_usage_unknown():
    # An empty member list for a DATABASES failover group is
    # unreadable, not "not a member": the table's usage is UNKNOWN
    # (kept with a warning), never a data-source failure.
    script = FakeScript(
        columns=["A"],
        usage_agg_rows=[],
        observed_rows=[],
        replication_groups_rows=[
            ("MY_ACCOUNT1", "FG1", "FAILOVER", True, "XY12345", "MYORG", "DATABASES")
        ],
        group_members_rows={"FG1": []},
    )
    adapter = _adapter(script)
    assert adapter.usage_review_reason(TABLE) is None
    assert _usage(adapter, TABLE, 30) == []
    warnings = adapter.get_schema_warnings()[TABLE]
    assert "usage unknown" in warnings
    assert "MONITOR" in warnings
    assert "FG1" in warnings


def test_failover_verified_membership_wins_over_empty_member_list():
    # Precedence: group 1 has an empty member list, but group 2 is
    # a primary FAILOVER group holding this database, so the hook
    # returns group 2's REVIEW reason and usage counts are still
    # returned. Fails on base, where the empty list raises.
    script = FakeScript(
        columns=["A", "B"],
        usage_agg_rows=[(FQN, "A", 1)],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        created=_days_ago(400),
        last_ddl=_days_ago(400),
        replication_groups_rows=[
            ("MY_ACCOUNT1", "FG1", "FAILOVER", True, "XY12345", "MYORG", "DATABASES"),
            ("MY_ACCOUNT1", "FG2", "FAILOVER", True, "XY12345", "MYORG", "DATABASES"),
        ],
        group_members_rows={"FG1": [], "FG2": [("DATAPRUNE_DEMO",)]},
    )
    adapter = _adapter(script)
    reason = adapter.usage_review_reason(TABLE)
    assert reason is not None
    assert "FG2" in reason
    usage = {column.name: column for column in _usage(adapter, TABLE, 30)}
    assert usage["A"].query_count == 1
    assert usage["B"].query_count == 0


def test_failover_member_read_failure_still_counts_usage_and_hook_raises():
    # Pin, passing on base and head: a member-list read failure does
    # not escape get_column_usage (the hook reports it as a usage
    # data-source failure, as today), so counts are still returned.
    script = FakeScript(
        columns=["A", "B"],
        usage_agg_rows=[(FQN, "A", 1)],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        created=_days_ago(400),
        last_ddl=_days_ago(400),
        replication_groups_rows=[
            ("MY_ACCOUNT1", "FG1", "FAILOVER", True, "XY12345", "MYORG", "DATABASES")
        ],
        group_members_rows={"FG1": [("DATAPRUNE_DEMO",)]},
        raise_on="SHOW DATABASES IN",
        error_text="boom",
    )
    adapter = _adapter(script)
    usage = {column.name: column for column in _usage(adapter, TABLE, 30)}
    assert usage["A"].query_count == 1
    assert usage["B"].query_count == 0
    with pytest.raises(SnowflakeAdapterError, match="boom"):
        adapter.usage_review_reason(TABLE)


def test_transient_failover_member_read_failure_is_not_lost_on_the_hook_reread():
    # The member read fails once inside get_column_usage, which leaves
    # the failure to the hook; the hook's later read lists nothing.
    # The hook must raise the failure it saw, not turn the empty
    # re-read into "no review" with no usage-unknown warning.
    script = FakeScript(
        columns=["A", "B"],
        usage_agg_rows=[(FQN, "A", 1)],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        created=_days_ago(400),
        last_ddl=_days_ago(400),
        replication_groups_rows=[
            ("MY_ACCOUNT1", "FG1", "FAILOVER", True, "XY12345", "MYORG", "DATABASES")
        ],
        group_members_rows={"FG1": []},
        raise_on="SHOW DATABASES IN",
        error_text="boom",
    )
    adapter = _adapter(script)
    usage = {column.name: column for column in _usage(adapter, TABLE, 30)}
    assert usage["A"].query_count == 1
    script.raise_on = None
    with pytest.raises(SnowflakeAdapterError, match="boom"):
        adapter.usage_review_reason(TABLE)


def test_empty_failover_member_list_keeps_two_tables_without_failing(
    tmp_path, monkeypatch, cli_runner
):
    # End to end: two tables in different databases under one
    # primary FAILOVER group with an empty member list. Exit 0, no
    # data-source failure, every column KEPT with the usage-unknown
    # MONITOR reason. Fails on base with exit 1 and a usage
    # data-source failure for both tables.
    import json

    import yaml

    from dataprune.cli.app import cli

    table2 = "OTHER_DB.DEMO.WIDE_EVENTS"
    script = FakeScript(
        columns=["A", "B"],
        usage_agg_rows=[],
        observed_rows=[],
        replication_groups_rows=[
            ("MY_ACCOUNT1", "FG1", "FAILOVER", True, "XY12345", "MYORG", "DATABASES")
        ],
        group_members_rows={"FG1": []},
    )
    _fake_from_cli(monkeypatch, script)
    cfg = tmp_path / "dataprune.yml"
    cfg.write_text(
        yaml.safe_dump(
            {"adapter": {"type": "snowflake"}, "tables": [{"name": FQN}, {"name": table2}]}
        )
    )
    monkeypatch.chdir(tmp_path)
    store = tmp_path / "recs.db"
    scan = cli_runner.invoke(
        cli,
        ["scan", "--config", str(cfg), "--no-notify", "--store", str(store)],
    )
    assert scan.exit_code == 0, scan.output
    assert scan.stderr.count("usage unknown: failover group FG1") == 2
    assert "MONITOR on failover group FG1" in scan.stderr
    assert "data-source failure" not in scan.stdout
    track = tmp_path / "runs.jsonl"
    exported = cli_runner.invoke(
        cli, ["runs", "export", "--store", str(store), "--output", str(track)]
    )
    assert exported.exit_code == 0, exported.output
    records = [json.loads(line) for line in track.read_text().splitlines()]
    assert [rec["table"] for rec in records] == [FQN, table2]
    for rec in records:
        assert rec["prunable"] == []
        assert rec["needs_review"] == []
        assert rec["data_source_failures"] == []
        assert rec["total_columns"] == 2


def test_secondary_failover_group_empty_member_list_changes_nothing():
    # Pin, passing on base and head: a known-secondary group is
    # skipped before its member list is read, so an empty list
    # changes nothing — no review reason, counts returned.
    script = FakeScript(
        columns=["A", "B"],
        usage_agg_rows=[(FQN, "A", 1)],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        created=_days_ago(400),
        last_ddl=_days_ago(400),
        replication_groups_rows=[
            ("MY_ACCOUNT1", "FG1", "FAILOVER", False, "XY12345", "MYORG", "DATABASES")
        ],
        group_members_rows={"FG1": []},
    )
    adapter = _adapter(script)
    assert adapter.usage_review_reason(TABLE) is None
    usage = {column.name: column for column in _usage(adapter, TABLE, 30)}
    assert usage["A"].query_count == 1
    assert usage["B"].query_count == 0


def test_failover_group_null_object_types_fails_closed():
    # A NULL object_types is unreadable, not "no databases":
    # a NULL object_types must fail as a data-source failure, never REVIEW.
    script = FakeScript(
        columns=["A"],
        usage_agg_rows=[],
        observed_rows=[],
        replication_groups_rows=[
            ("MY_ACCOUNT1", "FG1", "FAILOVER", True, "XY12345", "MYORG", None)
        ],
        group_members_rows={"FG1": [("DATAPRUNE_DEMO",)]},
    )
    adapter = _adapter(script)
    with pytest.raises(SnowflakeAdapterError, match="unreadable object_types"):
        adapter.usage_review_reason(TABLE)


def test_failover_metadata_read_error_fails_closed():
    # A metadata read error is a data-source failure: the hook
    # raises, and the pipeline treats it as KEEP plus a recorded
    # failure, never REVIEW.
    script = FakeScript(
        columns=["A"],
        usage_agg_rows=[],
        observed_rows=[],
        raise_on="INFORMATION_SCHEMA.TABLES",
        error_text="boom",
    )
    adapter = _adapter(script)
    with pytest.raises(SnowflakeAdapterError, match="boom"):
        adapter.usage_review_reason(TABLE)


def test_failover_group_member_list_failure_fails_closed():
    # A member-list failure must fail as a data-source failure,
    # never REVIEW.
    script = FakeScript(
        columns=["A"],
        usage_agg_rows=[],
        observed_rows=[],
        replication_groups_rows=[
            ("MY_ACCOUNT1", "FG1", "FAILOVER", True, "XY12345", "MYORG", "DATABASES")
        ],
        group_members_rows={"FG1": [("DATAPRUNE_DEMO",)]},
        raise_on="SHOW DATABASES IN",
        error_text="boom",
    )
    adapter = _adapter(script)
    with pytest.raises(SnowflakeAdapterError, match="boom"):
        adapter.usage_review_reason(TABLE)


def test_denied_show_grants_keeps_columns_with_recorded_failure():
    # A denied SHOW GRANTS fails the usage gate: the columns are
    # kept, a usage failure is recorded, and nothing routes to
    # REVIEW on the outage evidence.
    script = FakeScript(
        columns=["A", "B"],
        usage_agg_rows=[(FQN, "A", 100)],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        created=_days_ago(400),
        last_ddl=_days_ago(400),
        raise_on="SHOW GRANTS ON TABLE",
        error_text="permission denied at SHOW GRANTS ON TABLE",
    )
    adapter = _adapter(script)
    config = _pipeline_config()
    pipeline = DataPrunePipeline(
        usage_provider=adapter,
        schema_provider=adapter,
        lineage_provider=None,
        owner_provider=None,
        keep_alive_provider=None,
        cleanup_list_provider=adapter,
        config=config,
    )
    result = pipeline.run(TABLE)
    assert result.prunable == []
    assert result.needs_review == []
    assert sorted(result.kept) == ["A", "B"]
    assert [failure.check for failure in result.data_source_failures] == ["usage"]
    assert "SHOW GRANTS" in result.data_source_failures[0].cause


def test_denied_replication_groups_keeps_columns_with_recorded_failure():
    # A denied SHOW REPLICATION GROUPS fails the review hook: the
    # columns are kept, a usage failure is recorded, and nothing
    # routes to REVIEW on the outage evidence.
    script = FakeScript(
        columns=["A", "B"],
        usage_agg_rows=[(FQN, "A", 100)],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        created=_days_ago(400),
        last_ddl=_days_ago(400),
        raise_on="SHOW REPLICATION GROUPS",
        error_text="permission denied at SHOW REPLICATION GROUPS",
    )
    adapter = _adapter(script)
    config = _pipeline_config()
    config.lineage_guard.enabled = True
    pipeline = DataPrunePipeline(
        usage_provider=adapter,
        schema_provider=adapter,
        lineage_provider=adapter,
        owner_provider=None,
        keep_alive_provider=None,
        cleanup_list_provider=adapter,
        config=config,
    )
    result = pipeline.run(TABLE)
    assert result.prunable == []
    assert result.needs_review == []
    assert sorted(result.kept) == ["A", "B"]
    assert [failure.check for failure in result.data_source_failures] == ["usage"]
    assert "REPLICATION GROUPS" in result.data_source_failures[0].cause


def test_denied_show_grants_scan_exits_1_with_approvals_preserved(tmp_path, monkeypatch):
    """A denied SHOW GRANTS scan exits 1 and preserves approvals: emit refuses on the failed run, and the approval survives."""
    from strict_cli_runner import StrictCliRunner

    from dataprune.cli.app import cli

    monkeypatch.chdir(tmp_path)
    script = FakeScript(
        columns=["HELD", "FREE"],
        usage_agg_rows=[(FQN, "HELD", 3)],
        observed_rows=[(FQN, "HELD"), (FQN, "FREE")],
    )
    _fake_from_cli(monkeypatch, script)
    config = tmp_path / "snowflake.yml"
    config.write_text(
        "lineage_guard:\n  enabled: true\ncircuit_breaker:\n  max_prune_fraction: 1.0\n"
    )
    store = tmp_path / "recs.db"
    runner = StrictCliRunner()
    scan = runner.invoke(
        cli,
        [
            "scan",
            "--adapter",
            "snowflake",
            "--table",
            TABLE,
            "--config",
            str(config),
            "--no-notify",
            "--store",
            str(store),
            "--max-prune-fraction",
            "1.0",
        ],
    )
    assert scan.exit_code == 0, scan.output
    approved = runner.invoke(
        cli,
        [
            "approve",
            "--table",
            TABLE,
            "--column",
            "FREE",
            "--reason",
            "e2e",
            "--store",
            str(store),
        ],
    )
    assert approved.exit_code == 0, approved.output
    failing = FakeScript(
        columns=["HELD", "FREE"],
        usage_agg_rows=[(FQN, "HELD", 3)],
        observed_rows=[(FQN, "HELD"), (FQN, "FREE")],
        raise_on="SHOW GRANTS ON TABLE",
        error_text="permission denied at SHOW GRANTS ON TABLE",
    )
    _fake_from_cli(monkeypatch, failing)
    denied = runner.invoke(
        cli,
        [
            "scan",
            "--adapter",
            "snowflake",
            "--table",
            TABLE,
            "--config",
            str(config),
            "--no-notify",
            "--store",
            str(store),
            "--max-prune-fraction",
            "1.0",
        ],
    )
    assert denied.exit_code == 1, denied.output
    # Emit refuses on the failed run (its recommendations were not
    # refreshed), and the approval itself survives untouched.
    refused = runner.invoke(
        cli,
        ["emit", "--format", "ddl", "--store", str(store)],
    )
    assert refused.exit_code == 1, refused.output
    assert "recommendations skipped" in refused.output
    from store_harness import SqliteStore

    from dataprune.core.recommendations import RecommendationState

    store_db = SqliteStore(store, read_only=True)
    try:
        rec = store_db.get("snowflake", TABLE, "FREE")
        assert rec is not None
        assert rec.state == RecommendationState.APPROVED
    finally:
        store_db.close()


def _malformed_gate_outcome(tmp_path, monkeypatch, script):
    """Pipeline result + CLI exit code for a script, for malformed-shape gates."""
    from strict_cli_runner import StrictCliRunner

    from dataprune.cli.app import cli

    adapter = _adapter(script)
    config = _pipeline_config()
    pipeline = DataPrunePipeline(
        usage_provider=adapter,
        schema_provider=adapter,
        lineage_provider=None,
        owner_provider=None,
        keep_alive_provider=None,
        cleanup_list_provider=adapter,
        config=config,
    )
    result = pipeline.run(TABLE)
    _fake_from_cli(monkeypatch, script)
    config_path = tmp_path / "snowflake.yml"
    config_path.write_text(
        "lineage_guard:\n  enabled: false\ncircuit_breaker:\n  max_prune_fraction: 1.0\n"
    )
    store = tmp_path / "recs.db"
    monkeypatch.chdir(tmp_path)
    scan = StrictCliRunner().invoke(
        cli,
        [
            "scan",
            "--adapter",
            "snowflake",
            "--table",
            TABLE,
            "--config",
            str(config_path),
            "--no-notify",
            "--store",
            str(store),
            "--max-prune-fraction",
            "1.0",
        ],
    )
    return result, scan.exit_code


def _assert_gate_failure_kept(result, exit_code):
    assert result.prunable == []
    assert result.needs_review == []
    assert sorted(result.kept) == ["A", "B"]
    assert [failure.check for failure in result.data_source_failures] == ["usage"]
    assert exit_code == 1


def test_malformed_grants_short_row_keeps_with_failure(tmp_path, monkeypatch):
    # A SHOW GRANTS short row (no granted_to cell) is a shape
    # failure: KEEP, a recorded failure, exit 1 — never PRUNE.
    script = FakeScript(
        columns=["A", "B"],
        usage_agg_rows=[(FQN, "A", 100)],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        created=_days_ago(400),
        last_ddl=_days_ago(400),
        grant_rows=[()],
    )
    result, exit_code = _malformed_gate_outcome(tmp_path, monkeypatch, script)
    _assert_gate_failure_kept(result, exit_code)


def test_malformed_grants_null_granted_to_keeps_with_failure(tmp_path, monkeypatch):
    # A SHOW GRANTS row with NULL granted_to is a shape failure:
    # KEEP, a recorded failure, exit 1 — never PRUNE.
    script = FakeScript(
        columns=["A", "B"],
        usage_agg_rows=[(FQN, "A", 100)],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        created=_days_ago(400),
        last_ddl=_days_ago(400),
        grant_rows=[(None, "SELECT", "TABLE", "WIDE_EVENTS", None, "MYSHARE", False, "SYSADMIN")],
    )
    result, exit_code = _malformed_gate_outcome(tmp_path, monkeypatch, script)
    _assert_gate_failure_kept(result, exit_code)


def test_malformed_grants_null_row_after_ownership_keeps_with_failure(tmp_path, monkeypatch):
    # An ownership row plus a NULL-granted_to row is a shape
    # failure: KEEP, a recorded failure, exit 1 — never PRUNE.
    script = FakeScript(
        columns=["A", "B"],
        usage_agg_rows=[(FQN, "A", 100)],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        created=_days_ago(400),
        last_ddl=_days_ago(400),
        grant_rows=[
            (None, "OWNERSHIP", "TABLE", "WIDE_EVENTS", "ROLE", "SYSADMIN", False, "SYSADMIN"),
            (None, "SELECT", "TABLE", "WIDE_EVENTS", None, "MYSHARE", False, "SYSADMIN"),
        ],
    )
    result, exit_code = _malformed_gate_outcome(tmp_path, monkeypatch, script)
    _assert_gate_failure_kept(result, exit_code)


def test_malformed_member_null_row_keeps_with_failure(tmp_path, monkeypatch):
    # A failover member list with a NULL row is a shape failure:
    # KEEP, a recorded failure, exit 1 — the row must not drop
    # silently and hide this database.
    script = FakeScript(
        columns=["A", "B"],
        usage_agg_rows=[(FQN, "A", 100)],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        created=_days_ago(400),
        last_ddl=_days_ago(400),
        replication_groups_rows=[
            ("MY_ACCOUNT1", "FG1", "FAILOVER", True, "XY12345", "MYORG", "DATABASES")
        ],
        group_members_rows={"FG1": [("OTHER_DB",), (None,)]},
    )
    result, exit_code = _malformed_gate_outcome(tmp_path, monkeypatch, script)
    _assert_gate_failure_kept(result, exit_code)


def test_malformed_grants_empty_keeps_with_failure(tmp_path, monkeypatch):
    # An empty SHOW GRANTS is a shape failure: KEEP, a recorded
    # failure, exit 1 — never UNKNOWN.
    script = FakeScript(
        columns=["A", "B"],
        usage_agg_rows=[(FQN, "A", 100)],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        created=_days_ago(400),
        last_ddl=_days_ago(400),
        grant_rows=[],
    )
    result, exit_code = _malformed_gate_outcome(tmp_path, monkeypatch, script)
    _assert_gate_failure_kept(result, exit_code)


def test_malformed_grants_blank_grantee_keeps_with_failure(tmp_path, monkeypatch):
    # A SHOW GRANTS row with a blank granted_to is a shape failure:
    # KEEP, a recorded failure, exit 1 — never PRUNE.
    script = FakeScript(
        columns=["A", "B"],
        usage_agg_rows=[(FQN, "A", 100)],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        created=_days_ago(400),
        last_ddl=_days_ago(400),
        grant_rows=[(None, "SELECT", "TABLE", "WIDE_EVENTS", "", "MYSHARE", False, "SYSADMIN")],
    )
    result, exit_code = _malformed_gate_outcome(tmp_path, monkeypatch, script)
    _assert_gate_failure_kept(result, exit_code)


def test_malformed_member_short_row_keeps_with_failure(tmp_path, monkeypatch):
    # A failover member list with a short row in a mixed list is a
    # shape failure: KEEP, a recorded failure, exit 1 — the row
    # must not drop silently and hide this database.
    script = FakeScript(
        columns=["A", "B"],
        usage_agg_rows=[(FQN, "A", 100)],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        created=_days_ago(400),
        last_ddl=_days_ago(400),
        replication_groups_rows=[
            ("MY_ACCOUNT1", "FG1", "FAILOVER", True, "XY12345", "MYORG", "DATABASES")
        ],
        group_members_rows={"FG1": [("OTHER_DB",), ()]},
    )
    result, exit_code = _malformed_gate_outcome(tmp_path, monkeypatch, script)
    _assert_gate_failure_kept(result, exit_code)


def test_malformed_member_blank_name_keeps_with_failure(tmp_path, monkeypatch):
    # A failover member list with a blank member name is a shape
    # failure: KEEP, a recorded failure, exit 1 — the row must
    # not drop silently and hide this database.
    script = FakeScript(
        columns=["A", "B"],
        usage_agg_rows=[(FQN, "A", 100)],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        created=_days_ago(400),
        last_ddl=_days_ago(400),
        replication_groups_rows=[
            ("MY_ACCOUNT1", "FG1", "FAILOVER", True, "XY12345", "MYORG", "DATABASES")
        ],
        group_members_rows={"FG1": [("OTHER_DB",), ("",)]},
    )
    result, exit_code = _malformed_gate_outcome(tmp_path, monkeypatch, script)
    _assert_gate_failure_kept(result, exit_code)


def test_malformed_grants_share_then_short_row_keeps_with_failure(tmp_path, monkeypatch):
    # A SHARE row must not let a malformed row later in the answer
    # pass: every row is validated before concluding anything.
    script = FakeScript(
        columns=["A", "B"],
        usage_agg_rows=[(FQN, "A", 100)],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        created=_days_ago(400),
        last_ddl=_days_ago(400),
        grant_rows=[
            (None, "SELECT", "TABLE", "WIDE_EVENTS", "SHARE", "ANALYTICS_SHARE", False, "SYSADMIN"),
            (),
        ],
    )
    result, exit_code = _malformed_gate_outcome(tmp_path, monkeypatch, script)
    _assert_gate_failure_kept(result, exit_code)


def test_malformed_grants_short_row_then_share_keeps_with_failure(tmp_path, monkeypatch):
    # A malformed row before a SHARE row is still a shape failure.
    script = FakeScript(
        columns=["A", "B"],
        usage_agg_rows=[(FQN, "A", 100)],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        created=_days_ago(400),
        last_ddl=_days_ago(400),
        grant_rows=[
            (),
            (None, "SELECT", "TABLE", "WIDE_EVENTS", "SHARE", "ANALYTICS_SHARE", False, "SYSADMIN"),
        ],
    )
    result, exit_code = _malformed_gate_outcome(tmp_path, monkeypatch, script)
    _assert_gate_failure_kept(result, exit_code)


def test_malformed_grants_share_then_null_row_keeps_with_failure(tmp_path, monkeypatch):
    # A SHARE row followed by a NULL-granted_to row is a shape failure.
    script = FakeScript(
        columns=["A", "B"],
        usage_agg_rows=[(FQN, "A", 100)],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        created=_days_ago(400),
        last_ddl=_days_ago(400),
        grant_rows=[
            (None, "SELECT", "TABLE", "WIDE_EVENTS", "SHARE", "ANALYTICS_SHARE", False, "SYSADMIN"),
            (None, "SELECT", "TABLE", "WIDE_EVENTS", None, "MYSHARE", False, "SYSADMIN"),
        ],
    )
    result, exit_code = _malformed_gate_outcome(tmp_path, monkeypatch, script)
    _assert_gate_failure_kept(result, exit_code)


def test_malformed_member_null_row_first_keeps_with_failure(tmp_path, monkeypatch):
    # A malformed member row first is still a shape failure.
    script = FakeScript(
        columns=["A", "B"],
        usage_agg_rows=[(FQN, "A", 100)],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        created=_days_ago(400),
        last_ddl=_days_ago(400),
        replication_groups_rows=[
            ("MY_ACCOUNT1", "FG1", "FAILOVER", True, "XY12345", "MYORG", "DATABASES")
        ],
        group_members_rows={"FG1": [(None,), ("OTHER_DB",)]},
    )
    result, exit_code = _malformed_gate_outcome(tmp_path, monkeypatch, script)
    _assert_gate_failure_kept(result, exit_code)


def test_malformed_member_short_row_first_keeps_with_failure(tmp_path, monkeypatch):
    # A short member row first is still a shape failure.
    script = FakeScript(
        columns=["A", "B"],
        usage_agg_rows=[(FQN, "A", 100)],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        created=_days_ago(400),
        last_ddl=_days_ago(400),
        replication_groups_rows=[
            ("MY_ACCOUNT1", "FG1", "FAILOVER", True, "XY12345", "MYORG", "DATABASES")
        ],
        group_members_rows={"FG1": [(), ("OTHER_DB",)]},
    )
    result, exit_code = _malformed_gate_outcome(tmp_path, monkeypatch, script)
    _assert_gate_failure_kept(result, exit_code)


def test_malformed_grants_missing_column_keeps_with_failure(tmp_path, monkeypatch):
    # A SHOW GRANTS missing the granted_to column is a shape
    # failure: KEEP, a recorded failure, exit 1 — never UNKNOWN.
    script = FakeScript(
        columns=["A", "B"],
        usage_agg_rows=[(FQN, "A", 100)],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        created=_days_ago(400),
        last_ddl=_days_ago(400),
        grant_columns=("created_on", "privilege", "granted_on", "name", "grantee_name"),
        grant_rows=[(None, "SELECT", "TABLE", "WIDE_EVENTS", "ANALYST")],
    )
    result, exit_code = _malformed_gate_outcome(tmp_path, monkeypatch, script)
    _assert_gate_failure_kept(result, exit_code)


def test_failover_group_letter_case_still_reviews():
    # Group, database, and object-type names match
    # case-insensitively: a mixed-case group kind and name, a
    # lowercase member, and lowercase object_types must still
    # route to REVIEW, with the group name in the reason.
    script = FakeScript(
        columns=["A"],
        usage_agg_rows=[],
        observed_rows=[],
        replication_groups_rows=[
            ("MY_ACCOUNT1", "Fg1", "Failover", True, "XY12345", "MYORG", "databases, users")
        ],
        group_members_rows={"Fg1": [("dataprune_demo",)]},
    )
    adapter = _adapter(script)
    reason = adapter.usage_review_reason(TABLE)
    assert reason is not None
    assert "Fg1" in reason


def test_replica_no_current_account_row_refuses():
    # Replication rows exist but none belongs to our account: that
    # ambiguity refuses, it does not read "not replicated".
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[],
        ddl_rows=[],
        created=_days_ago(400),
        last_ddl=_days_ago(400),
        replication_rows=[("DATAPRUNE_DEMO", True, "OTHER_ACCT", "OTHER_ACCT")],
    )
    adapter = _adapter(script, account="xy12345.us-east-1")
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == set()
    assert "current account" in result.unproven_reasons["A"]


def test_replica_group_secondary_refuses():
    # No legacy-replication rows, but our database sits in a secondary
    # replication group in our account.
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[],
        ddl_rows=[],
        created=_days_ago(400),
        last_ddl=_days_ago(400),
        replication_groups_rows=[
            ("MY_ACCOUNT1", "RG1", "REPLICATION", False, "XY12345", "MYORG", "DATABASES")
        ],
        group_members_rows={"RG1": [("DATAPRUNE_DEMO",)]},
    )
    adapter = _adapter(script, account="xy12345.us-east-1")
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == set()
    assert "group" in result.unproven_reasons["A"]


def test_replica_group_primary_proceeds():
    # Membership in a primary group is not a secondary: the proof
    # stands (guards against over-refusal).
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[],
        ddl_rows=[],
        created=_days_ago(400),
        last_ddl=_days_ago(400),
        replication_groups_rows=[
            ("MY_ACCOUNT1", "RG1", "REPLICATION", True, "XY12345", "MYORG", "DATABASES")
        ],
        group_members_rows={"RG1": [("DATAPRUNE_DEMO",)]},
    )
    adapter = _adapter(script, account="xy12345.us-east-1")
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == {"A", "B"}


def test_replica_failover_listing_not_queried():
    # SHOW REPLICATION GROUPS already includes FAILOVER rows and
    # SHOW FAILOVER GROUPS needs Business Critical, so the adapter
    # never issues it — an Enterprise error must not refuse the proof.
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[],
        ddl_rows=[],
        created=_days_ago(400),
        last_ddl=_days_ago(400),
        raise_on="SHOW FAILOVER GROUPS",
    )
    adapter = _adapter(script, account="xy12345.us-east-1")
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == {"A", "B"}


def test_replica_groups_error_refuses():
    # An unreadable group listing cannot rule out a group replica.
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[],
        ddl_rows=[],
        created=_days_ago(400),
        last_ddl=_days_ago(400),
        raise_on="SHOW REPLICATION GROUPS",
    )
    adapter = _adapter(script, account="xy12345.us-east-1")
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "checkpoint_query_failed"
    assert result.columns == set()
    assert "replication-group check failed" in result.warning


def test_replica_group_membership_error_refuses():
    # A secondary group whose member list cannot be read fails.
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[],
        ddl_rows=[],
        created=_days_ago(400),
        last_ddl=_days_ago(400),
        replication_groups_rows=[
            ("MY_ACCOUNT1", "RG1", "REPLICATION", False, "XY12345", "MYORG", "DATABASES")
        ],
        raise_on="SHOW DATABASES IN",
    )
    adapter = _adapter(script, account="xy12345.us-east-1")
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "checkpoint_query_failed"
    assert result.columns == set()
    assert "member list of replication group RG1 unreadable" in result.warning


def test_replica_check_failure_refuses_proof():
    # A failed replica check fails: USAGE suffices to see the rows,
    # so a failure is unusual and cannot rule out a secondary.
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[],
        ddl_rows=[],
        created=_days_ago(400),
        last_ddl=_days_ago(400),
        raise_on="SHOW REPLICATION",
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "checkpoint_query_failed"
    assert result.columns == set()
    assert "replica check failed" in result.warning


def test_replica_check_unreadable_refuses_proof():
    # SHOW output without the account/primary columns cannot rule out
    # a secondary either.
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[],
        ddl_rows=[],
        created=_days_ago(400),
        last_ddl=_days_ago(400),
        replication_columns=("name", "comment"),
        replication_rows=[("DATAPRUNE_DEMO", "x")],
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "checkpoint_query_failed"
    assert result.columns == set()
    assert "replica check is unreadable" in result.warning


def test_replica_group_org_form_account_matches_session():
    # With the preferred org-qualified SNOWFLAKE_ACCOUNT, the
    # first .-_ segment is the ORG name, so env-derived identity never
    # matches. The session identity must match our secondary group.
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[],
        ddl_rows=[],
        created=_days_ago(400),
        last_ddl=_days_ago(400),
        session_identity=("MYACCT", "XY12345", "MYORG"),
        replication_groups_rows=[
            ("MYACCT", "RG1", "REPLICATION", False, "XY12345", "MYORG", "DATABASES")
        ],
        group_members_rows={"RG1": [("DATAPRUNE_DEMO",)]},
    )
    adapter = _adapter(script, account="myorg-myacct")
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == set()
    assert "group" in result.unproven_reasons["A"]


def test_replica_identity_failure_refuses():
    # An unreadable session identity cannot rule out a replica.
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[],
        ddl_rows=[],
        created=_days_ago(400),
        last_ddl=_days_ago(400),
        raise_on="SELECT CURRENT_ACCOUNT_NAME",
    )
    adapter = _adapter(script, account="xy12345.us-east-1")
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "checkpoint_query_failed"
    assert result.columns == set()
    assert "replica check failed" in result.warning


def test_replica_foreign_org_group_row_skipped():
    # Same account name in another org is not our group: the row is
    # skipped, not examined.
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[],
        ddl_rows=[],
        created=_days_ago(400),
        last_ddl=_days_ago(400),
        session_identity=("MYACCT", "XY12345", "MYORG"),
        replication_groups_rows=[
            ("MYACCT", "RG1", "REPLICATION", False, "XY99999", "FOREIGNORG", "DATABASES")
        ],
        group_members_rows={"RG1": [("DATAPRUNE_DEMO",)]},
    )
    # Bare-name env matches the row by name, so only the org veto skips it.
    adapter = _adapter(script, account="myacct")
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == {"A", "B"}


def test_replica_foreign_org_legacy_row_not_ours():
    # Same account name in another org is not our database: rows
    # exist but none belongs to this account.
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[],
        ddl_rows=[],
        created=_days_ago(400),
        last_ddl=_days_ago(400),
        session_identity=("MYACCT", "XY12345", "MYORG"),
        replication_rows=[("DATAPRUNE_DEMO", False, "MYACCT", "XY99999", "FOREIGNORG")],
    )
    # Bare-name env matches the row by name, so only the org veto skips it.
    adapter = _adapter(script, account="myacct")
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == set()
    assert "current account" in result.unproven_reasons["A"]


def test_replica_name_only_match_refuses_secondary():
    # The row names this account but carries a foreign locator: the
    # name-plus-org match still identifies our secondary. Uses the
    # default doc-shaped session (lowercase name and org), so skipped
    # upper-casing or a locator-only match fails this test.
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[],
        ddl_rows=[],
        created=_days_ago(400),
        last_ddl=_days_ago(400),
        replication_rows=[("DATAPRUNE_DEMO", False, "MY_ACCOUNT1", "OTHERLOC", "MYORG")],
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == set()
    assert "is a secondary" in result.unproven_reasons["A"]


def test_replica_locator_only_match_refuses_secondary():
    # The row carries this account's locator under a foreign name
    # (renamed account): the locator match still identifies our
    # secondary. A name-only match fails this test.
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[],
        ddl_rows=[],
        created=_days_ago(400),
        last_ddl=_days_ago(400),
        replication_rows=[("DATAPRUNE_DEMO", False, "RENAMED_ACCT", "XY12345", "MYORG")],
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == set()
    assert "is a secondary" in result.unproven_reasons["A"]


def test_evolution_show_statement_is_valid():
    script = FakeScript(observed_rows=[], ddl_rows=[])
    adapter = _adapter(script)
    _checkpoint(adapter, TABLE, 90)
    executed = adapter._connection.cursor_obj.executed
    shows = [s for s in executed if s.startswith("SHOW TABLES")]
    assert len(shows) == 1
    assert "ESCAPE" not in shows[0]
    assert shows[0].startswith("SHOW TABLES LIKE 'WIDE_EVENTS' IN SCHEMA ")
    assert '"DATAPRUNE_DEMO"."DEMO"' in shows[0]


def test_observed_other_table_ignored():
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[("OTHER_DB.DEMO.WIDE_EVENTS", "A")],
        ddl_rows=[],
        created=_days_ago(10),
        last_ddl=_days_ago(10),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == set()


def test_swap_poisons():
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        ddl_rows=[
            _ddl_row(
                "ALTER",
                {"swapTargetName": {"value": "OTHER_DB.DEMO.WIDE_EVENTS"}},
            )
        ],
        created=_days_ago(400),
        last_ddl=_days_ago(10),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == set()
    assert "swap" in result.unproven_reasons["A"]


def test_table_drop_since_cutoff_poisons_with_drop_reason():
    # Table-level DROP is its own poison with its own reason; it must
    # not fall through to the unknown-operation guard.
    script = FakeScript(
        columns=["A"],
        observed_rows=[(FQN, "A")],
        ddl_rows=[_ddl_row("DROP", None, ts=_days_ago(10))],
        created=_days_ago(400),
        last_ddl=_days_ago(10),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == set()
    assert "dropped" in result.unproven_reasons["A"]


def test_replace_truncated_key_poisons():
    # A TRUNCATED key inside a CREATE/REPLACE column list voids the
    # snapshot, even when every stored column is listed.
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        ddl_rows=[_replace_entry("A", "B", "TRUNCATED", ts=_days_ago(10))],
        created=_days_ago(400),
        last_ddl=_days_ago(10),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == set()
    assert "truncated" in result.unproven_reasons["A"].lower()


def test_unknown_ddl_operation_poisons():
    # An unknown operation with well-formed properties still poisons;
    # the properties guard must not mask it.
    script = FakeScript(
        columns=["A"],
        observed_rows=[(FQN, "A")],
        ddl_rows=[
            _ddl_row(
                "COMMENT",
                {
                    "columns": {
                        "ZZZ_NO_COL": {
                            "objectId": {"value": 3},
                            "subOperationType": "ADD",
                        }
                    }
                },
                ts=_days_ago(10),
            )
        ],
        created=_days_ago(400),
        last_ddl=_days_ago(10),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == set()
    assert "unknown DDL operation" in result.unproven_reasons["A"]


def test_drop_of_present_column_vetoes():
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        ddl_rows=[_add_entry("A", sub_op="DROP")],
        created=_days_ago(400),
        last_ddl=_days_ago(10),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == {"B"}
    assert "DROP" in result.unproven_reasons["A"]


def test_refresh_and_grant_entries_ignored():
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        ddl_rows=[
            _ddl_row("REFRESH", None),
            _ddl_row("GRANT", {"grantee": {"value": "ROLE_X"}}),
            # A dated entry that explains LAST_DDL, so the column-free
            # entries' non-veto is what's tested.
            _ddl_row("ALTER", {"columns": {}}),
        ],
        created=_days_ago(400),
        last_ddl=_days_ago(10),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == {"A", "B"}


# ----------------------------------------------------------------------
# Usage probes: non-array columns, object sentinels, unqualified endings.
#
# The column probe catches any `columns` that is not an array (string,
# JSON null, object) via NOT IS_ARRAY. A window-wide object-sentinel
# probe catches TRUNCATED object names/ids (truncated shapes carry no
# usable name, so the probe is deliberately not name-filtered). The
# aggregate also fetches 1-/2-part endings and quoted variants via a
# LIKE-OR; endings this table cannot attribute yield UNKNOWN, never
# silent drops and never partial counts.
# ----------------------------------------------------------------------


def _sentinel_statements(adapter):
    return [
        s
        for s in adapter._connection.cursor_obj.executed
        if "FLATTEN" in s and "TRUNCATED" in s and "OUTER" not in s and "GROUP BY" not in s
    ]


def test_sentinel_probe_runs_once_per_scan():
    script = FakeScript(
        usage_agg_rows=[(FQN, "A", 3)],
        sentinel_rows=[("q1",), ("q2",)],
    )
    adapter = _adapter(script)
    assert adapter.get_column_usage(TABLE, 30) == []
    assert adapter.get_column_usage("DATAPRUNE_DEMO.DEMO.OTHER", 30) == []
    assert len(_sentinel_statements(adapter)) == 1
    warnings = adapter.get_schema_warnings()
    assert "q1" in warnings[TABLE] and "q2" in warnings[TABLE]
    assert "narrow the usage window" in warnings[TABLE]
    assert TABLE in warnings["DATAPRUNE_DEMO.DEMO.OTHER"]


def test_sentinel_probe_cached_per_window():
    script = FakeScript(
        usage_agg_rows=[(FQN, "A", 3)],
        sentinel_rows=[("q1",)],
    )
    adapter = _adapter(script)
    assert adapter.get_column_usage(TABLE, 30) == []
    assert adapter.get_column_usage(TABLE, 7) == []
    assert len(_sentinel_statements(adapter)) == 2


def test_sentinel_probe_sql_is_window_wide(frozen_clock):
    from datetime import timedelta

    script = FakeScript(usage_agg_rows=[(FQN, "A", 1)])
    adapter = _adapter(script)
    adapter.get_column_usage(TABLE, 30)
    cursor = adapter._connection.cursor_obj
    sentinel = [
        (s, p)
        for s, p in zip(cursor.executed, cursor.params)
        if "FLATTEN" in s and "TRUNCATED" in s and "OUTER" not in s and "GROUP BY" not in s
    ]
    assert len(sentinel) == 1
    sql, params = sentinel[0]
    assert "base.value:objectName::STRING = 'TRUNCATED'" in sql
    assert "base.value:objectId::STRING = '-1'" in sql
    assert "TRY_CAST" not in sql
    assert "LIMIT 11" in sql
    # Window-wide: no object-name filter, only the bound client instant.
    assert params == (frozen_clock - timedelta(days=30),)


def test_usage_unqualified_ending_marks_unknown_mixed():
    script = FakeScript(
        usage_agg_rows=[(FQN, "A", 3), ("WIDE_EVENTS", "A", 5)],
    )
    adapter = _adapter(script)
    assert adapter.get_column_usage(TABLE, 30) == []
    warnings = adapter.get_schema_warnings()
    assert warnings
    assert "unattributable" in next(iter(warnings.values())).lower()


def test_usage_quoted_case_mismatch_marks_unknown():
    script = FakeScript(
        usage_agg_rows=[(FQN, "A", 3), ('"DATAPRUNE_DEMO"."DEMO"."wide_events"', "A", 5)],
    )
    adapter = _adapter(script)
    assert adapter.get_column_usage(TABLE, 30) == []


def test_usage_truncated_column_marks_unavailable():
    script = FakeScript(usage_agg_rows=[(FQN, "TRUNCATED", 5)])
    adapter = _adapter(script)
    with pytest.raises(SnowflakeUsageUnavailableError):
        adapter.get_column_usage(TABLE, 30)


def test_usage_object_filter_includes_endings():
    script = FakeScript(usage_agg_rows=[(FQN, "A", 1)])
    adapter = _adapter(script)
    adapter.get_column_usage(TABLE, 30)
    cursor = adapter._connection.cursor_obj
    agg = [(s, p) for s, p in zip(cursor.executed, cursor.params) if "GROUP BY" in s]
    assert len(agg) == 1
    sql, params = agg[0]
    assert "UPPER(base.value:objectName::STRING) LIKE" in sql
    assert "ESCAPE '\\\\'" in sql
    assert params[-1] == "%WIDE\\_EVENTS%"


def test_usage_lowercase_aggregate_row_counts():
    script = FakeScript(
        columns=["A"],
        usage_agg_rows=[("dataprune_demo.demo.wide_events", "A", 2)],
    )
    adapter = _adapter(script)
    usage = {m.name: m.query_count for m in _usage(adapter, TABLE, 30)}
    assert usage == {"A": 2}


# ----------------------------------------------------------------------
# Canonicalization through options and the keep-alive spelling guard.
#
# Scan canonicalizes through the adapter instance so --adapter-option
# database/schema beat the environment. Decisions and hold accept
# the same two options offline (no connection is opened); anything else
# is refused. Without --adapter, hold add refuses a spelling that
# canonical scans would never read instead of storing a dead key.
# ----------------------------------------------------------------------


def _fake_from_cli_with_options(monkeypatch, script, connections):
    """Fake scan construction that honors database/schema like from_options."""

    import os as os_lib

    # Serial, like _fake_from_cli: the shared FakeCursor cannot run
    # concurrent prefetch without cross-wiring results.
    def fake_from_cli(cls, table_name=""):
        conn = FakeConnection(script, table=table_name or None)
        connections.append(conn)
        return SnowflakeAdapter(
            table_name=table_name,
            connection=conn,
            database=os_lib.environ.get("SNOWFLAKE_DATABASE", "").strip() or None,
            schema=os_lib.environ.get("SNOWFLAKE_SCHEMA", "").strip() or None,
            max_concurrency=1,
        )

    def fake_from_options(cls, options, table_name=""):
        conn = FakeConnection(script, table=table_name or None)
        connections.append(conn)
        return SnowflakeAdapter(
            table_name=table_name,
            connection=conn,
            database=options.get("database")
            or os_lib.environ.get("SNOWFLAKE_DATABASE", "").strip()
            or None,
            schema=options.get("schema")
            or os_lib.environ.get("SNOWFLAKE_SCHEMA", "").strip()
            or None,
            max_concurrency=1,
        )

    monkeypatch.setattr(SnowflakeAdapter, "from_cli", classmethod(fake_from_cli))
    monkeypatch.setattr(SnowflakeAdapter, "from_options", classmethod(fake_from_options))


def _snowflake_scan_script():
    return FakeScript(
        columns=["HELD", "FREE"],
        usage_agg_rows=[(FQN, "HELD", 1)],
        observed_rows=[(FQN, "HELD"), (FQN, "FREE")],
    )


def _tables_params(connections):
    for conn in connections:
        for sql, params in zip(conn.cursor_obj.executed, conn.cursor_obj.params):
            if "INFORMATION_SCHEMA.TABLES" in sql:
                return params
    raise AssertionError("no INFORMATION_SCHEMA.TABLES query executed")


def test_scan_canonicalizes_through_instance_options(monkeypatch, tmp_path):
    from strict_cli_runner import StrictCliRunner

    from dataprune.cli.app import cli

    monkeypatch.setenv("SNOWFLAKE_DATABASE", "OTHER_DB")
    monkeypatch.setenv("SNOWFLAKE_SCHEMA", "DEMO")
    script = _snowflake_scan_script()
    connections = []
    _fake_from_cli_with_options(monkeypatch, script, connections)
    monkeypatch.chdir(tmp_path)
    out = StrictCliRunner().invoke(
        cli,
        [
            "scan",
            "--adapter",
            "snowflake",
            "--table",
            "WIDE_EVENTS",
            "--adapter-option",
            "database=DATAPRUNE_DEMO",
            "--no-notify",
            "--max-prune-fraction",
            "1.0",
        ],
    )
    assert out.exit_code == 0, out.output
    assert _tables_params(connections) == ("DATAPRUNE_DEMO", "DEMO", "WIDE_EVENTS")


def test_scan_options_only_defaults(monkeypatch, tmp_path):
    from strict_cli_runner import StrictCliRunner

    from dataprune.cli.app import cli

    monkeypatch.delenv("SNOWFLAKE_DATABASE", raising=False)
    monkeypatch.delenv("SNOWFLAKE_SCHEMA", raising=False)
    script = _snowflake_scan_script()
    connections = []
    _fake_from_cli_with_options(monkeypatch, script, connections)
    monkeypatch.chdir(tmp_path)
    out = StrictCliRunner().invoke(
        cli,
        [
            "scan",
            "--adapter",
            "snowflake",
            "--table",
            "WIDE_EVENTS",
            "--adapter-option",
            "database=DATAPRUNE_DEMO",
            "--adapter-option",
            "schema=DEMO",
            "--no-notify",
            "--max-prune-fraction",
            "1.0",
        ],
    )
    assert out.exit_code == 0, out.output
    assert _tables_params(connections) == ("DATAPRUNE_DEMO", "DEMO", "WIDE_EVENTS")


def test_scan_env_only_canonicalization_unchanged(monkeypatch, tmp_path):
    from strict_cli_runner import StrictCliRunner

    from dataprune.cli.app import cli

    monkeypatch.setenv("SNOWFLAKE_DATABASE", "DATAPRUNE_DEMO")
    monkeypatch.setenv("SNOWFLAKE_SCHEMA", "DEMO")
    script = _snowflake_scan_script()
    connections = []
    _fake_from_cli_with_options(monkeypatch, script, connections)
    monkeypatch.chdir(tmp_path)
    out = StrictCliRunner().invoke(
        cli,
        [
            "scan",
            "--adapter",
            "snowflake",
            "--table",
            "wide_events",
            "--no-notify",
            "--max-prune-fraction",
            "1.0",
        ],
    )
    assert out.exit_code == 0, out.output
    assert _tables_params(connections) == ("DATAPRUNE_DEMO", "DEMO", "WIDE_EVENTS")


def _snowflake_store(tmp_path):
    from store_harness import SqliteStore

    from dataprune.core.recommendations import schema_fingerprint_for_table

    store_path = tmp_path / "dataprune.db"
    store = SqliteStore(store_path)
    store.record_observation(
        "snowflake",
        FQN,
        {"HELD": "TEXT", "FREE": "TEXT"},
        schema_fingerprint=schema_fingerprint_for_table({"HELD": "TEXT", "FREE": "TEXT"}),
        run_id="run1",
    )
    store.close()
    return store_path


def test_approve_accepts_adapter_option(monkeypatch, tmp_path):
    from store_harness import SqliteStore
    from strict_cli_runner import StrictCliRunner

    from dataprune.cli.app import cli

    monkeypatch.delenv("SNOWFLAKE_DATABASE", raising=False)
    monkeypatch.delenv("SNOWFLAKE_SCHEMA", raising=False)
    store_path = _snowflake_store(tmp_path)
    out = StrictCliRunner().invoke(
        cli,
        [
            "approve",
            "--table",
            "WIDE_EVENTS",
            "--column",
            "HELD",
            "--adapter",
            "snowflake",
            "--adapter-option",
            "database=DATAPRUNE_DEMO",
            "--adapter-option",
            "schema=DEMO",
            "--reason",
            "owner confirmed unused",
            "--store",
            str(store_path),
        ],
    )
    assert out.exit_code == 0, out.output
    with SqliteStore(store_path) as store:
        rec = store.get("snowflake", FQN, "HELD")
    assert rec is not None and rec.state.value == "approved"


def test_approve_rejects_nondatabase_option(tmp_path):
    from strict_cli_runner import StrictCliRunner

    from dataprune.cli.app import cli

    store_path = _snowflake_store(tmp_path)
    out = StrictCliRunner().invoke(
        cli,
        [
            "approve",
            "--table",
            "WIDE_EVENTS",
            "--column",
            "HELD",
            "--adapter",
            "snowflake",
            "--adapter-option",
            "warehouse=OTHER_WH",
            "--reason",
            "owner confirmed unused",
            "--store",
            str(store_path),
        ],
    )
    assert out.exit_code == 2
    assert "database" in out.output and "schema" in out.output


def test_decision_non_snowflake_rejects_options(tmp_path):
    from strict_cli_runner import StrictCliRunner

    from dataprune.cli.app import cli

    store_path = _snowflake_store(tmp_path)
    out = StrictCliRunner().invoke(
        cli,
        [
            "approve",
            "--table",
            "t",
            "--column",
            "HELD",
            "--adapter",
            "duckdb",
            "--adapter-option",
            "database=X",
            "--reason",
            "owner confirmed unused",
            "--store",
            str(store_path),
        ],
    )
    assert out.exit_code == 2
    assert "does not accept" in out.output


def test_prefer_stored_spelling_uses_options(monkeypatch, tmp_path):
    from store_harness import SqliteStore
    from strict_cli_runner import StrictCliRunner

    from dataprune.cli.app import cli

    monkeypatch.delenv("SNOWFLAKE_DATABASE", raising=False)
    monkeypatch.delenv("SNOWFLAKE_SCHEMA", raising=False)
    store_path = _snowflake_store(tmp_path)
    out = StrictCliRunner().invoke(
        cli,
        [
            "approve",
            "--table",
            "wide_events",
            "--column",
            "HELD",
            "--adapter-option",
            "database=DATAPRUNE_DEMO",
            "--adapter-option",
            "schema=DEMO",
            "--reason",
            "owner confirmed unused",
            "--store",
            str(store_path),
        ],
    )
    assert out.exit_code == 0, out.output
    with SqliteStore(store_path) as store:
        rec = store.get("snowflake", FQN, "HELD")
    assert rec is not None and rec.state.value == "approved"


# ----------------------------------------------------------------------
# Provider-side shares.
#
# Consumer reads and consumer-side dependents are invisible to the
# provider account, so a table granted to any share reads usage UNKNOWN
# and lineage unknown. Detection is one SHOW GRANTS ON TABLE per
# table (cached): any granted_to=SHARE row, an empty answer, or a
# failed check all refuse to claim the table is unshared.
# ----------------------------------------------------------------------


def _share_grant_rows():
    return [
        (None, "OWNERSHIP", "TABLE", "WIDE_EVENTS", "ROLE", "SYSADMIN", False, "SYSADMIN"),
        (None, "SELECT", "TABLE", "WIDE_EVENTS", "SHARE", "ANALYTICS_SHARE", False, "SYSADMIN"),
    ]


def test_usage_shared_table_unknown():
    script = FakeScript(
        usage_agg_rows=[(FQN, "A", 3)],
        grant_rows=_share_grant_rows(),
    )
    adapter = _adapter(script)
    assert adapter.get_column_usage(TABLE, 30) == []
    warnings = adapter.get_schema_warnings()
    assert warnings
    assert "share" in next(iter(warnings.values())).lower()


def test_usage_grants_without_granted_to_raises():
    # SHOW GRANTS output without the granted_to column is a shape
    # failure: the usage gate raises, never UNKNOWN.
    script = FakeScript(
        usage_agg_rows=[(FQN, "A", 3)],
        grant_columns=("created_on", "privilege", "granted_on", "name", "grantee_name"),
        grant_rows=[(None, "SELECT", "TABLE", "WIDE_EVENTS", "ANALYST")],
    )
    adapter = _adapter(script)
    with pytest.raises(SnowflakeAdapterError, match="granted_to"):
        adapter.get_column_usage(TABLE, 30)


def test_usage_share_substring_grant_unknown():
    # A grantee that merely contains SHARE (e.g. an application
    # package share) still reads as shared: exact match would miss it.
    script = FakeScript(
        usage_agg_rows=[(FQN, "A", 3)],
        grant_rows=[
            (
                None,
                "SELECT",
                "TABLE",
                "WIDE_EVENTS",
                "APPLICATION PACKAGE SHARE",
                "PKG",
                False,
                "SYSADMIN",
            ),
        ],
    )
    adapter = _adapter(script)
    assert adapter.get_column_usage(TABLE, 30) == []
    warnings = adapter.get_schema_warnings()
    assert warnings
    assert "share" in next(iter(warnings.values())).lower()


def test_usage_database_role_grant_unknown():
    script = FakeScript(
        usage_agg_rows=[(FQN, "A", 3)],
        grant_rows=[
            (None, "OWNERSHIP", "TABLE", "WIDE_EVENTS", "ROLE", "SYSADMIN", False, "SYSADMIN"),
            (
                None,
                "SELECT",
                "TABLE",
                "WIDE_EVENTS",
                "DATABASE_ROLE",
                "DATAPRUNE_DEMO.SHARE_READER",
                False,
                "SYSADMIN",
            ),
        ],
    )
    adapter = _adapter(script)
    assert adapter.get_column_usage(TABLE, 30) == []
    warnings = adapter.get_schema_warnings()
    assert "database role" in next(iter(warnings.values())).lower()


def test_usage_share_grantee_match_is_case_insensitive():
    script = FakeScript(
        usage_agg_rows=[(FQN, "A", 3)],
        grant_rows=[
            (None, "SELECT", "TABLE", "WIDE_EVENTS", "share", "X.S", False, "SYSADMIN"),
        ],
    )
    adapter = _adapter(script)
    assert adapter.get_column_usage(TABLE, 30) == []


def test_usage_grants_empty_raises():
    # An empty SHOW GRANTS is a shape failure: a real table always
    # has the OWNERSHIP grant. The usage gate raises, never UNKNOWN.
    script = FakeScript(
        usage_agg_rows=[(FQN, "A", 3)],
        grant_rows=[],
    )
    adapter = _adapter(script)
    with pytest.raises(SnowflakeAdapterError, match="no rows"):
        adapter.get_column_usage(TABLE, 30)


def test_usage_grants_failure_raises():
    # A failed SHOW GRANTS is a data-source failure: the usage gate
    # raises, never [] for unknown.
    script = FakeScript(
        usage_agg_rows=[(FQN, "A", 3)],
        raise_on="SHOW GRANTS",
        error_text="SHOW GRANTS failed",
    )
    adapter = _adapter(script)
    with pytest.raises(SnowflakeAdapterError, match="SHOW GRANTS failed"):
        adapter.get_column_usage(TABLE, 30)


def test_shared_check_sql_shape():
    script = FakeScript(usage_agg_rows=[(FQN, "A", 1)])
    adapter = _adapter(script)
    adapter.get_column_usage(TABLE, 30)
    executed = adapter._connection.cursor_obj.executed
    grants = [s for s in executed if s.startswith("SHOW GRANTS")]
    assert len(grants) == 1
    assert grants[0] == 'SHOW GRANTS ON TABLE "DATAPRUNE_DEMO"."DEMO"."WIDE_EVENTS"'


def test_shared_check_cached_per_table():
    script = FakeScript(
        columns=["A"],
        usage_agg_rows=[(FQN, "A", 1)],
        dependency_rows=[],
        view_rows=[],
        grant_rows=_share_grant_rows(),
    )
    adapter = _adapter(script)
    adapter.get_column_usage(TABLE, 30)
    result = adapter.get_downstream_consumers(TABLE, "A")
    assert isinstance(result, Unknown)
    executed = adapter._connection.cursor_obj.executed
    assert len([s for s in executed if s.startswith("SHOW GRANTS")]) == 1


FQN2 = "DATAPRUNE_DEMO.DEMO.WIDE_EVENTS_2"


def test_scan_records_per_table_warnings(monkeypatch, tmp_path):
    import yaml
    from strict_cli_runner import StrictCliRunner

    from dataprune.cli.app import cli

    script = FakeScript(
        columns=["A"],
        usage_probe_rows=[("q1",)],
        usage_agg_rows=[],
        observed_rows=[],
    )
    _fake_from_cli(monkeypatch, script)
    cfg = tmp_path / "dataprune.yml"
    cfg.write_text(
        yaml.safe_dump(
            {"adapter": {"type": "snowflake"}, "tables": [{"name": FQN}, {"name": FQN2}]}
        )
    )
    monkeypatch.chdir(tmp_path)
    out = StrictCliRunner().invoke(cli, ["scan", "--config", str(cfg), "--no-notify"])
    assert out.exit_code == 0, out.output
    # Same truncation reason on two tables: both results carry it, and the
    # console prints it per table instead of deduping by message text.
    assert out.output.count("snowflake_usage_quality") == 2
    assert out.output.count("usage unknown: truncated or malformed") == 4


def test_scan_closes_owned_connection(monkeypatch, tmp_path):
    from strict_cli_runner import StrictCliRunner

    from dataprune.cli.app import cli

    closed = []

    class ClosingConn(FakeConnection):
        def close(self):
            closed.append(True)

    script = _snowflake_scan_script()

    def fake_from_options(cls, options, table_name=""):
        return SnowflakeAdapter(
            table_name=table_name,
            connection_factory=lambda: ClosingConn(script),
            # Serial: the shared FakeCursor below cannot run concurrent prefetch.
            max_concurrency=1,
        )

    monkeypatch.setattr(SnowflakeAdapter, "from_options", classmethod(fake_from_options))
    monkeypatch.chdir(tmp_path)
    out = StrictCliRunner().invoke(
        cli,
        [
            "scan",
            "--adapter",
            "snowflake",
            "--table",
            TABLE,
            "--no-notify",
            "--max-prune-fraction",
            "1.0",
        ],
    )
    assert out.exit_code == 0, out.output
    assert closed == [True]


def test_scan_atexit_backstop_holds_adapter_weakly(monkeypatch, tmp_path):
    # The atexit close backstop must not keep the adapter alive in
    # long-lived processes; after the scan it must be collectable and
    # the backstop must no-op.
    import atexit as atexit_lib
    import gc
    import weakref

    from strict_cli_runner import StrictCliRunner

    from dataprune.adapters import _accessors as accessors
    from dataprune.cli.app import cli

    registered: list = []
    made: list = []
    monkeypatch.setattr(atexit_lib, "register", lambda fn: registered.append(fn))
    # One process-wide hook: start unregistered with empty tables so
    # this scan's registration is the one counted below.
    monkeypatch.setattr(accessors, "_exit_backstop_hook_registered", False)
    monkeypatch.setattr(accessors, "_pending_exit_close", {})
    monkeypatch.setattr(accessors, "_closed_adapters", {})
    monkeypatch.setattr(accessors, "_failed_close_adapters", {})
    monkeypatch.setattr(accessors, "_drain_attempted", {})
    script = _snowflake_scan_script()

    def fake_from_options(cls, options, table_name=""):
        adapter = SnowflakeAdapter(
            table_name=table_name,
            connection_factory=lambda: FakeConnection(script),
            # Serial: the shared FakeCursor below cannot run concurrent prefetch.
            max_concurrency=1,
        )
        made.append(weakref.ref(adapter))
        return adapter

    monkeypatch.setattr(SnowflakeAdapter, "from_options", classmethod(fake_from_options))
    monkeypatch.chdir(tmp_path)
    out = StrictCliRunner().invoke(
        cli,
        [
            "scan",
            "--adapter",
            "snowflake",
            "--table",
            TABLE,
            "--no-notify",
            "--max-prune-fraction",
            "1.0",
        ],
    )
    assert out.exit_code == 0, out.output
    assert len(registered) == 1
    assert len(made) == 1
    gc.collect()
    assert made[0]() is None
    registered[0]()


def test_session_timeout_failure_drops_connection():
    script = FakeScript(raise_on="ALTER SESSION")
    adapter = SnowflakeAdapter(
        table_name=TABLE,
        connection_factory=lambda: FakeConnection(script),
        statement_timeout=60,
    )
    with pytest.raises(SnowflakeAdapterError, match="STATEMENT_TIMEOUT"):
        adapter.get_all_columns(TABLE)
    assert adapter._connection is None


def test_lineage_bare_table_name_in_view_counts_as_dependent():
    script = FakeScript(
        view_rows=[("DEMO", "V4", "select a from wide_events")],
    )
    adapter = _adapter(script)
    consumers = adapter.get_downstream_consumers(TABLE, "A")
    assert consumers == Known(["DATAPRUNE_DEMO.DEMO.V4 (VIEW)"])


def test_lineage_view_bare_dollar_name_counts_as_dependent():
    # A bare reference to a table whose name ends in a non-word
    # character has no word boundary after it; it still counts.
    table = "DATAPRUNE_DEMO.DEMO.ORDERS$"
    script = FakeScript(
        columns=["A"],
        view_rows=[("DEMO", "V6", "select * from orders$")],
    )
    adapter = _adapter(script, table=table)
    assert adapter.get_downstream_consumers(table, "A") == Known(["DATAPRUNE_DEMO.DEMO.V6 (VIEW)"])


def test_lineage_view_bare_dash_name_counts_as_dependent():
    table = 'DATAPRUNE_DEMO.DEMO."ORDERS-"'
    script = FakeScript(
        columns=["A"],
        view_rows=[("DEMO", "V7", 'select * from "ORDERS-"')],
    )
    adapter = _adapter(script, table=table)
    assert adapter.get_downstream_consumers(table, "A") == Known(["DATAPRUNE_DEMO.DEMO.V7 (VIEW)"])


def test_lineage_view_dollar_suffix_still_counts_for_plain_name():
    # Control: the wider boundary keeps the existing over-match of a
    # plain name touching a dollar suffix.
    table = "DATAPRUNE_DEMO.DEMO.ORDERS"
    script = FakeScript(
        columns=["A"],
        view_rows=[("DEMO", "V8", "select * from orders$x")],
    )
    adapter = _adapter(script, table=table)
    assert adapter.get_downstream_consumers(table, "A") == Known(["DATAPRUNE_DEMO.DEMO.V8 (VIEW)"])


def test_lineage_nontext_view_definition_is_unavailable():
    script = FakeScript(view_rows=[("DEMO", "V5", 123)])
    adapter = _adapter(script)
    result = adapter.get_downstream_consumers(TABLE, "A")
    assert isinstance(result, Failed)
    assert re.search("non-text", result.error)


def test_adapter_sql_parses_as_snowflake():
    """Every SQL family the adapter emits parses as Snowflake SQL.

    The calls below cover schema, connection and secondary roles,
    usage (plus the share check), recency (DDL consult, DDL sentinel
    probe, container read, schema-evolution SHOW, replication and
    session identity), and lineage. A family is required only when
    the capability that emits it is exercised (usage returns rows,
    the recency consult runs, lineage returns). Every executed
    statement is parsed, whatever emitted it.
    """
    import sqlglot

    script = FakeScript(
        columns=["A", "B"],
        usage_agg_rows=[(FQN, "A", 3)],
        observed_rows=[(FQN, "A")],
        dependency_rows=[("OTHER_DB", "S1", "V1", "VIEW")],
        view_rows=[("DEMO", "V1", "select a from demo.wide_events")],
        ddl_rows=[
            _ddl_row(
                "CREATE", {}, object_name="DATAPRUNE_DEMO.DEMO", ts=_days_ago(10), domain="SCHEMA"
            ),
            _ddl_row(
                "CREATE", {}, object_name="DATAPRUNE_DEMO", ts=_days_ago(10), domain="DATABASE"
            ),
        ],
        # A non-primary replication group for the session account, with
        # members that exclude our database: _group_databases runs
        # (SHOW DATABASES IN ... GROUP) without refusing the table.
        replication_groups_rows=[
            ("MY_ACCOUNT1", "RG1", "REPLICATION", False, "XY12345", "MYORG", "DATABASES")
        ],
        group_members_rows={"RG1": [("OTHER_DB",)]},
        # Container CREATE rows: the SCHEMA one is a verified no-op
        # (container_created), so the loop reaches the DATABASE one
        # and both CREATED lookups are emitted.
        container_created={("SCHEMA", "DATAPRUNE_DEMO.DEMO"): _days_ago(200)},
        created=_days_ago(400),
        last_ddl=_days_ago(10),
    )
    conns: list[FakeConnection] = []

    def factory():
        conn = FakeConnection(script)
        conns.append(conn)
        return conn

    adapter = SnowflakeAdapter(
        table_name=TABLE, connection_factory=factory, statement_timeout=60, role="ANALYST"
    )
    adapter.get_all_columns(TABLE)
    usage = adapter.get_column_usage(TABLE, 30)
    _checkpoint(adapter, TABLE, 90)
    try:
        adapter.get_downstream_consumers(TABLE, "A")
        lineage_ok = True
    except LineageUnavailableError:
        lineage_ok = False
    # Call the replica and session helpers directly as well, so their
    # SQL is represented even when a public method does not reach them.
    if callable(getattr(adapter, "_session_identity", None)):
        adapter._session_identity()
    if callable(getattr(adapter, "_legacy_replica_refusal", None)):
        adapter._legacy_replica_refusal("DATAPRUNE_DEMO")
    groups_fn = getattr(adapter, "_current_account_groups", None)
    groups: list = []
    if callable(groups_fn):
        groups = groups_fn()
    group_db_fn = getattr(adapter, "_group_databases", None)
    if callable(group_db_fn):
        for kind, name, _primary, _object_types in groups:
            group_db_fn(kind, name)
    if callable(getattr(adapter, "_table_shared_out", None)):
        adapter._table_shared_out(TABLE)
    if callable(getattr(adapter, "_secondary_refusal", None)):
        adapter._secondary_refusal(TABLE)
    assert len(conns) == 1
    executed = conns[0].cursor_obj.executed
    # Every query family the calls above emit must be represented.
    markers = [
        "INFORMATION_SCHEMA.COLUMNS",
        "INFORMATION_SCHEMA.TABLES",
        "ALTER SESSION SET",
        "USE SECONDARY ROLES NONE",
    ]
    if usage:
        markers += [
            "ACCOUNT_USAGE.TABLES",
            "GROUP BY",
            "OUTER => TRUE",
            "base.value:objectId::STRING = '-1'",
            "SHOW GRANTS ON TABLE",
        ]
    if any("OBJECT_MODIFIED_BY_DDL" in s for s in executed):
        markers += [
            "OBJECT_MODIFIED_BY_DDL",
            "IN ('SCHEMA', 'DATABASE')",
            "OBJECT_MODIFIED_BY_DDL:objectId::STRING = '-1'",
            "SELECT DISTINCT base.value:objectName",
            "SHOW TABLES LIKE",
            "SHOW REPLICATION DATABASES",
            "SHOW REPLICATION GROUPS",
            "SELECT CURRENT_ACCOUNT_NAME()",
            "INFORMATION_SCHEMA.SCHEMATA",
            "INFORMATION_SCHEMA.DATABASES",
            "LAST_ALTERED",
        ]
    if lineage_ok:
        markers += ["OBJECT_DEPENDENCIES", "INFORMATION_SCHEMA.VIEWS"]
    if groups:
        markers += ["SHOW DATABASES IN"]
    for marker in markers:
        assert any(marker in s for s in executed), f"missing family: {marker}"
    # Syntax only: sqlglot accepts unknown functions and mistyped
    # TRY_CAST. SHOW statements get sqlglot's tokenizer (it catches
    # unterminated quotes, the main risk for these string-built
    # statements) plus check_show_statements' per-family regex
    # templates; SHOW TABLES also keeps parse_one (sqlglot parses
    # it structurally, but treats the other SHOW families as opaque
    # Commands and rejects the valid SHOW DATABASES IN ... GROUP).
    # Function names and TRY_CAST string-only-ness are pinned by
    # check_sql_functions.
    for sql in set(executed):
        assert sql.count("(") == sql.count(")"), f"unbalanced parens: {sql}"
        if sql.strip().upper().startswith("SHOW "):
            sqlglot.tokenize(sql, dialect="snowflake")
            if sql.strip().startswith("SHOW TABLES"):
                sqlglot.parse_one(sql, dialect="snowflake")
            check_show_statements(sql)
        else:
            # Bind params are driver-side; stand in literals to parse shapes.
            sqlglot.parse_one(sql.replace("%s", "'DUMMY'"), dialect="snowflake")
        check_sql_functions(sql)


def test_secondary_roles_none_issued_when_role_set():
    script = FakeScript()
    adapter = SnowflakeAdapter(
        table_name=TABLE,
        connection_factory=lambda: FakeConnection(script),
        role="ANALYST",
    )
    adapter.get_all_columns(TABLE)
    assert "USE SECONDARY ROLES NONE" in adapter._connection.cursor_obj.executed


def test_secondary_roles_none_skipped_without_role():
    script = FakeScript()
    adapter = SnowflakeAdapter(table_name=TABLE, connection_factory=lambda: FakeConnection(script))
    adapter.get_all_columns(TABLE)
    assert not any("SECONDARY ROLES" in s for s in adapter._connection.cursor_obj.executed)


def test_secondary_roles_none_skipped_for_injected_connection():
    adapter = _adapter(FakeScript(), account=None)
    adapter.role = "ANALYST"
    adapter.get_all_columns(TABLE)
    assert not any("SECONDARY ROLES" in s for s in adapter._connection.cursor_obj.executed)


def test_secondary_roles_warns_once_across_reconnect(monkeypatch, caplog):
    import logging

    connections: list[FakeConnection] = []

    def connect(**kwargs):
        conn = FakeConnection(
            FakeScript(
                raise_on="USE SECONDARY ROLES",
                error_text="dial xy12345.snowflakecomputing.com:443 for myacct123 refused",
            )
        )
        connections.append(conn)
        return conn

    _fake_driver(monkeypatch, connect)
    adapter = SnowflakeAdapter(
        table_name=TABLE, account="myacct123", user="u", password="p", role="ANALYST"
    )
    with caplog.at_level(logging.WARNING, logger="dataprune.adapters.snowflake"):
        adapter.get_all_columns(TABLE)
        adapter.close()
        # Reconnect on a thread with a bounded join: a never-released
        # lock must fail this test within seconds instead of hanging it.
        outcome: dict = {}

        def reconnect():
            try:
                outcome["conn"] = adapter._connect()
            except BaseException as exc:  # noqa: BLE001 - collected and asserted below
                outcome["error"] = exc

        thread = threading.Thread(target=reconnect)
        thread.start()
        thread.join(timeout=5)
        assert not thread.is_alive()
        assert outcome.get("conn") is connections[1]
    # Two connections (a real reconnect), one warning, scrubbed.
    assert len(connections) == 2
    assert all("USE SECONDARY ROLES NONE" in conn.cursor_obj.executed for conn in connections)
    warnings = [
        record
        for record in caplog.records
        if record.levelno == logging.WARNING and "secondary roles" in record.message.lower()
    ]
    assert len(warnings) == 1
    assert "xy12345" not in warnings[0].message
    assert "myacct123" not in warnings[0].message
    assert "*.snowflakecomputing.com" in warnings[0].message


def test_secondary_roles_none_via_driver_connect(monkeypatch):
    # The real direct-connect path (not a factory or injected connection):
    # the driver connection runs ALTER SESSION first, then USE SECONDARY
    # ROLES NONE.
    script = FakeScript()
    connections: list[FakeConnection] = []

    def connect(**kwargs):
        assert kwargs["role"] == "ANALYST"
        conn = FakeConnection(script)
        connections.append(conn)
        return conn

    _fake_driver(monkeypatch, connect)
    adapter = SnowflakeAdapter(
        table_name=TABLE,
        account="a",
        user="u",
        password="p",
        role="ANALYST",
        statement_timeout=60,
    )
    adapter.get_all_columns(TABLE)
    assert len(connections) == 1
    executed = connections[0].cursor_obj.executed
    alter_at = next(i for i, sql in enumerate(executed) if sql.startswith("ALTER SESSION SET"))
    use_at = next(i for i, sql in enumerate(executed) if sql == "USE SECONDARY ROLES NONE")
    assert alter_at < use_at


def test_connect_errno_630_maps_to_timeout_hint(monkeypatch):
    real = "Statement reached its statement or warehouse timeout of 1 second(s) and was canceled."

    def connect(**kwargs):
        raise _driver_error(real, 630)

    _fake_driver(monkeypatch, connect)
    adapter = SnowflakeAdapter(table_name=TABLE, account="a", user="u", password="p")
    with pytest.raises(SnowflakeAdapterError) as caught:
        adapter._connect()
    message = str(caught.value)
    assert "000630" in message
    assert "SNOWFLAKE_STATEMENT_TIMEOUT" in message
    assert real in message


def test_driver_error_detail_newlines_become_sentence_breaks(monkeypatch):
    def connect(**kwargs):
        raise _driver_error("first line\nsecond line", 2003)

    _fake_driver(monkeypatch, connect)
    adapter = SnowflakeAdapter(table_name=TABLE, account="a", user="u", password="p")
    with pytest.raises(SnowflakeAdapterError) as caught:
        adapter._connect()
    message = str(caught.value)
    assert "first line second line" in message
    assert "\n" not in message
    assert "\\n" not in message


def test_ddl_array_rename_marks_previous_name_touched():
    script = FakeScript(
        columns=["A", "B", "C", "C2"],
        created=_days_ago(400),
        last_ddl=_days_ago(10),
        observed_rows=[(FQN, "C"), (FQN, "C2")],
        ddl_rows=[
            _ddl_row(
                "ALTER",
                {
                    "columns": [
                        {
                            "objectId": 2,
                            "objectName": "C2",
                            "previousObjectName": "C",
                            "subOperationType": "ALTER",
                        }
                    ]
                },
                ts=_days_ago(10),
            )
        ],
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == set()
    assert "touched by DDL ALTER" in result.unproven_reasons["C2"]
    assert "renamed from C" in result.unproven_reasons["C"]


def test_ddl_rename_to_poisons():
    # A matched table rename is an identity break: the name now refers
    # to a different incarnation of the table.
    script = FakeScript(
        created=_days_ago(400),
        last_ddl=_days_ago(10),
        observed_rows=[(FQN, "A")],
        ddl_rows=[
            _ddl_row(
                "ALTER",
                {"objectName": "DATAPRUNE_DEMO.DEMO.NEW_NAME"},
                object_name=FQN,
                ts=_days_ago(10),
            )
        ],
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == set()
    assert "renamed" in result.unproven_reasons["A"]


def test_ddl_dbt_style_daily_replace_becomes_provable():
    script = FakeScript(
        created=_days_ago(400),
        last_ddl=_days_ago(1),
        observed_rows=[(FQN, "A"), (FQN, "B")],
        ddl_rows=[
            _ddl_row(
                "REPLACE",
                {
                    "columns": [
                        {"objectId": 1, "objectName": "A", "subOperationType": "ADD"},
                        {"objectId": 2, "objectName": "B", "subOperationType": "ADD"},
                    ],
                    "creationMode": "CREATE",
                },
                ts=_days_ago(10),
            ),
            _ddl_row(
                "REPLACE",
                {
                    "columns": [
                        {"objectId": 1, "objectName": "A", "subOperationType": "ADD"},
                        {"objectId": 2, "objectName": "B", "subOperationType": "ADD"},
                    ],
                    "creationMode": "CREATE",
                },
                ts=_days_ago(1),
            ),
        ],
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == {"A", "B"}


def test_ddl_dict_shape_replace_snapshot_still_supported():
    script = FakeScript(
        created=_days_ago(400),
        last_ddl=_days_ago(10),
        observed_rows=[(FQN, "A")],
        ddl_rows=[
            _ddl_row(
                "REPLACE",
                {
                    "columns": {
                        "A": {"objectId": {"value": 1}},
                        "B": {"objectId": {"value": 2}},
                    }
                },
                ts=_days_ago(10),
            )
        ],
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == {"A"}


def test_ddl_mixed_dict_and_array_shapes_parse_per_row():
    # One window mixes the pre-2026_01 dict shape and the live array
    # shape (history is formatted at write time, so a 365-day read can
    # hold both). Each row parses in its own shape: both ADDs land on
    # stored columns, and the untouched observed columns stay proven.
    # If either shape failed to parse, the poison would veto A and B too.
    script = FakeScript(
        columns=["A", "B", "C", "D"],
        observed_rows=[(FQN, "A"), (FQN, "B"), (FQN, "C"), (FQN, "D")],
        ddl_rows=[
            _add_entry("C", shape="dict", ts=_days_ago(10)),
            _add_entry("D", shape="live", ts=_days_ago(9)),
        ],
        created=_days_ago(400),
        last_ddl=_days_ago(9),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == {"A", "B"}
    assert "ADD" in result.unproven_reasons["C"]
    assert "ADD" in result.unproven_reasons["D"]


def test_secondary_roles_003107_is_already_restricted_no_warning(caplog):
    import logging

    script = FakeScript(
        raise_on="USE SECONDARY ROLES",
        raise_errno=3107,
        error_text="Current session is restricted. USE ROLE not allowed.",
    )
    adapter = SnowflakeAdapter(
        table_name=TABLE,
        connection_factory=lambda: FakeConnection(script),
        role="ANALYST",
    )
    with caplog.at_level(logging.DEBUG, logger="dataprune.adapters.snowflake"):
        columns = adapter.get_all_columns(TABLE)
    assert [c.name for c in columns] == ["A", "B", "C"]
    assert not [
        r
        for r in caplog.records
        if r.levelno >= logging.WARNING and "secondary roles" in r.message.lower()
    ]
    assert [r for r in caplog.records if r.levelno == logging.DEBUG and "003107" in r.message]


def test_pre_cutoff_rename_marks_previous_name_dropped():
    # In the live shape: C renamed to D before the cutoff; a post-cutoff
    # REPLACE re-lists C. The current C is a new incarnation, so its old
    # observation must not prove it old.
    script = FakeScript(
        columns=["C", "D"],
        observed_rows=[(FQN, "C")],
        ddl_rows=[
            _ddl_row(
                "CREATE",
                {"columns": [{"objectId": 1, "objectName": "C"}]},
                ts=_days_ago(200),
            ),
            _ddl_row(
                "ALTER",
                {
                    "columns": [
                        {
                            "objectId": 7,
                            "objectName": "D",
                            "previousObjectName": "C",
                            "subOperationType": "RENAME",
                        }
                    ]
                },
                ts=_days_ago(150),
            ),
            _ddl_row(
                "REPLACE",
                {
                    "columns": [
                        {"objectId": 1, "objectName": "C", "subOperationType": "ADD"},
                        {"objectId": 2, "objectName": "D", "subOperationType": "ADD"},
                    ]
                },
                ts=_days_ago(10),
            ),
        ],
        created=_days_ago(200),
        last_ddl=_days_ago(10),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert "C" not in result.columns
    assert "at-cutoff" in result.unproven_reasons["C"]


@pytest.mark.parametrize("shape", ["dict", "live"])
def test_rename_away_after_cutoff_vetoes(shape):
    # The old table is renamed away after the cutoff; another matched
    # post-cutoff ALTER must not let the current table's columns prove old.
    if shape == "live":
        add = [{"objectId": 7, "objectName": "X", "subOperationType": "ADD"}]
    else:
        add = {"X": {"objectId": {"value": 7}, "subOperationType": "ADD"}}
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        ddl_rows=[
            _ddl_row("ALTER", {"columns": add}, ts=_days_ago(15)),
            _ddl_row(
                "ALTER",
                {"objectName": "DATAPRUNE_DEMO.DEMO.WIDE_EVENTS_OLD"},
                ts=_days_ago(12),
            ),
        ],
        created=_days_ago(20),
        last_ddl=_days_ago(10),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == set()


def test_ddl_duplicate_entries_keep_truncation_signal():
    # Duplicate names in one entry must not collapse away a -1 sentinel.
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        ddl_rows=[
            _ddl_row(
                "ALTER",
                {
                    "columns": [
                        {"objectId": -1, "objectName": "A", "subOperationType": "ALTER"},
                        {"objectId": 5, "objectName": "A", "subOperationType": "ALTER"},
                    ]
                },
                ts=_days_ago(10),
            )
        ],
        created=_days_ago(400),
        last_ddl=_days_ago(10),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == set()


def test_ddl_missing_objectid_is_not_fatal():
    # objectId is optional; an entry without it still vetoes its column.
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        ddl_rows=[
            _ddl_row(
                "ALTER",
                {"columns": [{"objectName": "A", "subOperationType": "ADD"}]},
                ts=_days_ago(10),
            )
        ],
        created=_days_ago(400),
        last_ddl=_days_ago(10),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == {"B"}


def test_ddl_replace_snapshot_element_without_object_id_parses():
    # In snapshot form: objectId is optional in a CREATE/REPLACE
    # snapshot too. The old code required it and poisoned the snapshot,
    # vetoing every column; the new code parses the snapshot and proves
    # the listed observed columns.
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        ddl_rows=[
            _ddl_row(
                "REPLACE",
                {"columns": [{"objectName": "A"}, {"objectId": 2, "objectName": "B"}]},
                ts=_days_ago(10),
            )
        ],
        created=_days_ago(400),
        last_ddl=_days_ago(10),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == {"A", "B"}


def test_ddl_swap_with_us_poisons():
    # A SWAP recorded under the other table, with this table as the swap
    # target, is an identity break.
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A")],
        ddl_rows=[
            _ddl_row(
                "ALTER",
                {"swapTargetName": FQN},
                object_name="DATAPRUNE_DEMO.DEMO.OTHER",
                ts=_days_ago(10),
            )
        ],
        created=_days_ago(400),
        last_ddl=_days_ago(10),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == set()
    assert "swapped" in result.unproven_reasons["A"]


def test_ddl_sentinel_probe_poisons_on_truncation():
    script = FakeScript(
        ddl_sentinel_rows=[("TRUNCATED",)],
        observed_rows=[(FQN, "A")],
        created=_days_ago(400),
        last_ddl=_days_ago(10),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == set()
    assert "truncated" in result.unproven_reasons["A"].lower()


def test_ddl_suspend_resume_are_column_free():
    script = FakeScript(
        created=_days_ago(400),
        last_ddl=_days_ago(10),
        observed_rows=[(FQN, "A")],
        ddl_rows=[
            _ddl_row("SUSPEND", {}, ts=_days_ago(10)),
            _ddl_row("RESUME", {}, ts=_days_ago(9)),
        ],
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == set()
    assert "unknown DDL operation" not in result.unproven_reasons["A"]


def _container_row(operation, properties, object_name, ts, domain):
    # A SCHEMA/DATABASE DDL row (live shape by default; wrap targets
    # in {"value": ...} for the dict shape).
    return _ddl_row(operation, properties, object_name=object_name, ts=ts, domain=domain)


def _mask_ddl_row():
    # A matched post-cutoff ALTER that does
    # not veto A/B, so only the identity break can veto them.
    return _add_entry("X", ts=_days_ago(15))


@pytest.mark.parametrize("shape", ["live", "dict"])
def test_ddl_schema_swap_blue_green_poisons(shape):
    # ALTER SCHEMA DEMO SWAP WITH DEMO_BLUE — every table in DEMO
    # is now another object, and no TABLE-domain row records it.
    target = (
        "DATAPRUNE_DEMO.DEMO_BLUE" if shape == "live" else {"value": "DATAPRUNE_DEMO.DEMO_BLUE"}
    )
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        ddl_rows=[
            _mask_ddl_row(),
            _container_row(
                "ALTER",
                {"swapTargetName": target},
                "DATAPRUNE_DEMO.DEMO",
                _days_ago(12),
                "SCHEMA",
            ),
        ],
        created=_days_ago(20),
        last_ddl=_days_ago(10),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == set()
    assert "schema" in result.unproven_reasons["A"].lower()


@pytest.mark.parametrize("shape", ["live", "dict"])
def test_ddl_schema_rename_into_place_poisons(shape):
    # The old schema renamed away, then DEMO_NEW renamed to DEMO.
    def _name(value):
        return value if shape == "live" else {"value": value}

    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        ddl_rows=[
            _mask_ddl_row(),
            _container_row(
                "ALTER",
                {"objectName": _name("DATAPRUNE_DEMO.DEMO_OLD")},
                "DATAPRUNE_DEMO.DEMO",
                _days_ago(13),
                "SCHEMA",
            ),
            _container_row(
                "ALTER",
                {"objectName": _name("DATAPRUNE_DEMO.DEMO")},
                "DATAPRUNE_DEMO.DEMO_NEW",
                _days_ago(12),
                "SCHEMA",
            ),
        ],
        created=_days_ago(20),
        last_ddl=_days_ago(10),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == set()
    assert "schema" in result.unproven_reasons["A"].lower()


def test_ddl_rename_into_bare_target_poisons():
    # A rename-into whose target is a bare name resolves against
    # the entry's database/schema context.
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        ddl_rows=[
            _mask_ddl_row(),
            _ddl_row(
                "ALTER",
                {"objectName": "WIDE_EVENTS"},
                object_name="DATAPRUNE_DEMO.DEMO.WIDE_EVENTS_NEW",
                ts=_days_ago(12),
            ),
        ],
        created=_days_ago(20),
        last_ddl=_days_ago(10),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == set()
    assert "renamed" in result.unproven_reasons["A"]


def test_ddl_swap_bare_target_poisons():
    # A swap whose target is a bare name resolves the same way.
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        ddl_rows=[
            _mask_ddl_row(),
            _ddl_row(
                "ALTER",
                {"swapTargetName": "WIDE_EVENTS"},
                object_name="DATAPRUNE_DEMO.DEMO.WIDE_EVENTS_BLUE",
                ts=_days_ago(12),
            ),
        ],
        created=_days_ago(20),
        last_ddl=_days_ago(10),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == set()
    assert "swapped" in result.unproven_reasons["A"]


def test_ddl_two_part_target_from_other_db_is_ignored():
    # A 2-part target takes its database from the entry: a swap in
    # another database whose target reads DEMO.WIDE_EVENTS is not ours.
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        ddl_rows=[
            _mask_ddl_row(),
            _ddl_row(
                "ALTER",
                {"swapTargetName": "DEMO.WIDE_EVENTS"},
                object_name="OTHER_DB.DEMO.WIDE_EVENTS_BLUE",
                ts=_days_ago(12),
            ),
        ],
        created=_days_ago(400),
        last_ddl=_days_ago(10),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == {"A", "B"}


def test_ddl_unresolvable_target_poisons():
    # A bare target in an entry whose own name carries no database:
    # the target cannot be attributed, so it fails closed.
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        ddl_rows=[
            _mask_ddl_row(),
            _ddl_row(
                "ALTER",
                {"objectName": "WIDE_EVENTS"},
                object_name="DEMO.WIDE_EVENTS_BLUE",
                ts=_days_ago(12),
            ),
        ],
        created=_days_ago(20),
        last_ddl=_days_ago(10),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == set()
    assert "unattributable" in result.unproven_reasons["A"]


@pytest.mark.parametrize(
    "domain,operation,properties,object_name",
    [
        ("DATABASE", "ALTER", {"swapTargetName": "DATAPRUNE_DEMO_BLUE"}, "DATAPRUNE_DEMO"),
        (
            "DATABASE",
            "ALTER",
            {"objectName": "DATAPRUNE_DEMO_NEW"},
            "DATAPRUNE_DEMO",
        ),
        ("DATABASE", "DROP", {}, "DATAPRUNE_DEMO"),
        ("DATABASE", "UNDROP", {}, "DATAPRUNE_DEMO"),
        ("DATABASE", "REPLACE", {}, "DATAPRUNE_DEMO"),
        ("DATABASE", "CLONE", {}, "DATAPRUNE_DEMO"),
        ("SCHEMA", "REPLACE", {}, "DATAPRUNE_DEMO.DEMO"),
        ("SCHEMA", "CLONE", {}, "DATAPRUNE_DEMO.DEMO"),
        ("SCHEMA", "DROP", {}, "DATAPRUNE_DEMO.DEMO"),
        ("SCHEMA", "UNDROP", {}, "DATAPRUNE_DEMO.DEMO"),
        ("SCHEMA", "CREATE", {}, "DATAPRUNE_DEMO.DEMO"),
    ],
)
def test_ddl_container_break_ops_poison(domain, operation, properties, object_name):
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        ddl_rows=[
            _mask_ddl_row(),
            _container_row(operation, properties, object_name, _days_ago(12), domain),
        ],
        created=_days_ago(20),
        last_ddl=_days_ago(10),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == set()
    assert domain.lower() in result.unproven_reasons["A"].lower()


@pytest.mark.parametrize(
    "operation,properties,object_name",
    [
        ("GRANT", {}, "DATAPRUNE_DEMO.DEMO"),
        ("ALTER", {"objectName": "DATAPRUNE_DEMO.DEMO"}, "DATAPRUNE_DEMO.DEMO"),
        ("ALTER", {}, "DATAPRUNE_DEMO.DEMO"),
    ],
)
def test_ddl_container_safe_ops_do_not_poison(operation, properties, object_name):
    # A grant, or an ALTER property change (no rename/swap), on our
    # own schema does not change table identity.
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        ddl_rows=[
            _mask_ddl_row(),
            _container_row(operation, properties, object_name, _days_ago(12), "SCHEMA"),
        ],
        created=_days_ago(400),
        last_ddl=_days_ago(10),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == {"A", "B"}


def test_ddl_container_row_for_other_schema_is_ignored():
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        ddl_rows=[
            _mask_ddl_row(),
            _container_row(
                "ALTER",
                {"swapTargetName": "DATAPRUNE_DEMO.OTHER_BLUE"},
                "DATAPRUNE_DEMO.OTHER",
                _days_ago(12),
                "SCHEMA",
            ),
        ],
        created=_days_ago(400),
        last_ddl=_days_ago(10),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == {"A", "B"}


def test_ddl_ambiguous_container_target_poisons():
    # A 1-part SCHEMA target matching our schema, in a row whose own
    # name carries no database, cannot be ruled out: fail closed.
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        ddl_rows=[
            _mask_ddl_row(),
            _container_row(
                "ALTER",
                {"objectName": "DEMO"},
                "OTHER",
                _days_ago(12),
                "SCHEMA",
            ),
        ],
        created=_days_ago(20),
        last_ddl=_days_ago(10),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == set()


def test_ddl_pre_cutoff_schema_swap_breaks_continuity():
    # Pre-cutoff schema swap, then a post-cutoff REPLACE re-listing
    # the columns: the old observations predate the break.
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        ddl_rows=[
            _container_row(
                "ALTER",
                {"swapTargetName": "DATAPRUNE_DEMO.DEMO_BLUE"},
                "DATAPRUNE_DEMO.DEMO",
                _days_ago(120),
                "SCHEMA",
            ),
            _replace_entry("A", "B", ts=_days_ago(10)),
        ],
        created=_days_ago(400),
        last_ddl=_days_ago(10),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == set()


def test_ddl_pre_cutoff_database_drop_breaks_continuity():
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        ddl_rows=[
            _container_row("DROP", {}, "DATAPRUNE_DEMO", _days_ago(120), "DATABASE"),
            _replace_entry("A", "B", ts=_days_ago(10)),
        ],
        created=_days_ago(400),
        last_ddl=_days_ago(10),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == set()


def test_ddl_pre_cutoff_schema_grant_does_not_break():
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        ddl_rows=[
            _container_row("GRANT", {}, "DATAPRUNE_DEMO.DEMO", _days_ago(120), "SCHEMA"),
            _replace_entry("A", "B", ts=_days_ago(10)),
        ],
        created=_days_ago(400),
        last_ddl=_days_ago(10),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == {"A", "B"}


def test_ddl_container_query_fetches_all_container_rows():
    # The container read has no name filter (the client-side matcher
    # decides) and runs from the once-per-scan cache.
    script = FakeScript(observed_rows=[], ddl_rows=[], last_ddl=_days_ago(10))
    adapter = _adapter(script)
    _checkpoint(adapter, TABLE, 90)
    executed = adapter._connection.cursor_obj.executed
    params = adapter._connection.cursor_obj.params
    container = [(s, p) for s, p in zip(executed, params) if "IN ('SCHEMA', 'DATABASE')" in s]
    assert len(container) == 1
    sql, bound = container[0]
    assert "LIKE" not in sql
    assert "OBJECT_MODIFIED_BY_DDL:objectName::STRING) IN (" not in sql
    assert len(bound) == 1


def test_ddl_container_fetch_cached_once_per_scan():
    # Two consults on one adapter issue one container read.
    from datetime import datetime, timedelta

    adapter = _adapter(FakeScript())
    cutoff = datetime.now(UTC) - timedelta(days=90)
    adapter._ddl_consult(TABLE, cutoff, {"A"})
    adapter._ddl_consult(TABLE, cutoff, {"A"})
    container = [
        sql for sql in adapter._connection.cursor_obj.executed if "IN ('SCHEMA', 'DATABASE')" in sql
    ]
    consults = [
        sql
        for sql in adapter._connection.cursor_obj.executed
        if "OBJECT_MODIFIED_BY_DDL" in sql
        and "objectId::STRING" not in sql
        and "IN ('SCHEMA', 'DATABASE')" not in sql
    ]
    assert len(consults) == 2
    assert len(container) == 1


def test_ddl_sentinel_probe_error_fails_closed():
    # The probe raises (000630) while the main read succeeds. A
    # failed probe must not read as "no truncation": the history is
    # unreadable, so nothing is proven.
    mask = _ddl_row(
        "ALTER",
        {"columns": [{"objectId": 7, "objectName": "X", "subOperationType": "ADD"}]},
        ts=_days_ago(15),
    )
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        ddl_rows=[mask],
        ddl_sentinel_rows=[('{"objectName": "TRUNCATED", "objectDomain": "TABLE"}',)],
        created=_days_ago(400),
        last_ddl=_days_ago(10),
        raise_on="SELECT OBJECT_MODIFIED_BY_DDL FROM",
        error_text="000630 timeout",
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "checkpoint_query_failed"
    assert result.columns == set()
    assert "DDL truncation-sentinel probe failed" in result.warning


def test_ddl_shortcut_denied_by_container_break():
    # CREATED and LAST_DDL both predate the cutoff, but a schema
    # swap (which may not move the table's LAST_DDL) happened after
    # it: the shortcut must not trust the table's age. The shortcut
    # falls through to path 1, which vetoes on the swap.
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        ddl_rows=[
            _container_row(
                "ALTER",
                {"swapTargetName": "DATAPRUNE_DEMO.DEMO_BLUE"},
                "DATAPRUNE_DEMO.DEMO",
                _days_ago(10),
                "SCHEMA",
            ),
        ],
        created=_days_ago(400),
        last_ddl=_days_ago(400),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.columns == set()
    assert "swapped" in result.unproven_reasons["A"]


def test_ddl_container_query_excludes_column_free_ops():
    # GRANT/REVOKE/... container rows never reach the client
    # (server-side exclusion); the shortcut still proves.
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        ddl_rows=[
            _container_row("GRANT", {}, "DATAPRUNE_DEMO.DEMO", _days_ago(10), "SCHEMA"),
            _container_row("SHOW", {}, "DATAPRUNE_DEMO.DEMO", _days_ago(10), "SCHEMA"),
            _container_row("REVOKE", {}, "DATAPRUNE_DEMO", _days_ago(10), "DATABASE"),
        ],
        created=_days_ago(400),
        last_ddl=_days_ago(400),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == {"A", "B"}
    container_sql = [
        s for s in adapter._connection.cursor_obj.executed if "IN ('SCHEMA', 'DATABASE')" in s
    ]
    assert len(container_sql) == 1
    assert "OBJECT_MODIFIED_BY_DDL:operationType IS NULL" in container_sql[0]
    assert (
        "NOT IN ('GRANT','REVOKE','DESCRIBE','SHOW','REFRESH','SUSPEND','RESUME')"
        in container_sql[0]
    )


def test_ddl_container_null_operation_reaches_client_and_poisons():
    # A JSON-null operationType (a real JSON null, not a missing
    # key) still reaches the client (the COALESCE arm: VARIANT null
    # is not SQL NULL) and poisons, fail closed.
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        ddl_rows=[
            _container_row(None, {}, "DATAPRUNE_DEMO.DEMO", _days_ago(10), "SCHEMA"),
        ],
        created=_days_ago(400),
        last_ddl=_days_ago(400),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == set()
    container_sql = [
        s for s in adapter._connection.cursor_obj.executed if "IN ('SCHEMA', 'DATABASE')" in s
    ]
    assert len(container_sql) == 1
    assert "COALESCE(UPPER(OBJECT_MODIFIED_BY_DDL:operationType::STRING), '')" in container_sql[0]


def test_ddl_shortcut_min_age_below_window_still_checks_container():
    # min_age_days=7 < 30: a schema rename 20 days ago is inside
    # the usage-window cap, so the shortcut must not trust the table.
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[],
        ddl_rows=[
            _container_row(
                "ALTER",
                {"objectName": "DATAPRUNE_DEMO.DEMO_OLD"},
                "DATAPRUNE_DEMO.DEMO",
                _days_ago(20),
                "SCHEMA",
            ),
        ],
        created=_days_ago(400),
        last_ddl=_days_ago(400),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 7)
    assert result.status == "ok"
    assert result.columns == set()


def test_ddl_container_lookback_not_frozen_across_calls():
    # The cache holds rows, not verdicts: the same adapter with
    # min_age 90 then 7 sees a 60-day-old break inside 90, outside 30.
    # One container fetch serves both calls.
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[],
        ddl_rows=[
            _container_row(
                "ALTER",
                {"swapTargetName": "DATAPRUNE_DEMO.DEMO_BLUE"},
                "DATAPRUNE_DEMO.DEMO",
                _days_ago(60),
                "SCHEMA",
            ),
        ],
        created=_days_ago(400),
        last_ddl=_days_ago(400),
    )
    adapter = _adapter(script)
    assert _checkpoint(adapter, TABLE, 90).columns == set()
    assert _checkpoint(adapter, TABLE, 7).columns == {"A", "B"}
    container = [
        s for s in adapter._connection.cursor_obj.executed if "IN ('SCHEMA', 'DATABASE')" in s
    ]
    assert len(container) == 1


def test_rename_between_cutoff_and_window_start_min_age_7():
    # A schema rename 20 days ago is inside the 30-day usage
    # window but before the 7-day cutoff. Old-name reads in days
    # 20-30 are dropped from usage, so the observation must not
    # prove A.
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A")],
        ddl_rows=[
            _container_row(
                "ALTER",
                {"objectName": "DATAPRUNE_DEMO.DEMO"},
                "DATAPRUNE_DEMO.DEMO_OLD",
                _days_ago(20),
                "SCHEMA",
            ),
        ],
        created=_days_ago(400),
        last_ddl=_days_ago(400),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 7)
    assert result.status == "ok"
    assert result.columns == set(), result


def test_swap_between_cutoff_and_window_start_min_age_7():
    # Same as the rename case above, with a schema swap 20 days ago.
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A")],
        ddl_rows=[
            _container_row(
                "ALTER",
                {"swapTargetName": "DATAPRUNE_DEMO.DEMO_BLUE"},
                "DATAPRUNE_DEMO.DEMO",
                _days_ago(20),
                "SCHEMA",
            ),
        ],
        created=_days_ago(400),
        last_ddl=_days_ago(400),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 7)
    assert result.status == "ok"
    assert result.columns == set(), result


def test_rename_between_cutoff_and_window_start_min_age_90():
    # Control: with the default 90-day cutoff the 20-day-old
    # rename is post-cutoff and poisons, as before.
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A")],
        ddl_rows=[
            _container_row(
                "ALTER",
                {"objectName": "DATAPRUNE_DEMO.DEMO"},
                "DATAPRUNE_DEMO.DEMO_OLD",
                _days_ago(20),
                "SCHEMA",
            ),
        ],
        created=_days_ago(400),
        last_ddl=_days_ago(400),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == set(), result


def test_column_rename_inside_usage_window_is_unprovable():
    # RENAME COLUMN A_OLD TO A 20 days ago: reads of
    # A_OLD in days 20-30 are dropped from usage, so A must not
    # prove (the window rename vetoes both names).
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        ddl_rows=[
            _ddl_row(
                "ALTER",
                {
                    "columns": [
                        {
                            "objectId": 5,
                            "objectName": "A",
                            "previousObjectName": "A_OLD",
                            "subOperationType": "ALTER",
                        }
                    ]
                },
                ts=_days_ago(20),
            ),
        ],
        created=_days_ago(400),
        last_ddl=_days_ago(20),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 7)
    assert result.status == "ok"
    assert "A" not in result.columns, result


def test_table_swap_inside_usage_window_is_unprovable():
    # A table swap 20 days ago must not prove.
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A")],
        ddl_rows=[
            _ddl_row(
                "ALTER",
                {"swapTargetName": "DATAPRUNE_DEMO.DEMO.WIDE_EVENTS_BLUE"},
                ts=_days_ago(20),
            ),
        ],
        created=_days_ago(400),
        last_ddl=_days_ago(20),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 7)
    assert result.status == "ok"
    assert result.columns == set(), result


def test_demo_shape_proves_all_four_at_min_age_7():
    # Demo shape at min_age 7 where only A and B were
    # ever read: the window-consult is clean (the CREATE only sets
    # pre_break), so the shortcut proves all four columns again.
    script = FakeScript(
        columns=["A", "B", "C", "D"],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        ddl_rows=[
            _container_row(
                "CREATE",
                {"creationMode": "CREATE"},
                "DATAPRUNE_DEMO.DEMO",
                _days_ago(10),
                "SCHEMA",
            ),
        ],
        created=_days_ago(9),
        last_ddl=_days_ago(9),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 7)
    assert result.status == "ok"
    assert result.columns == {"A", "B", "C", "D"}, result


def test_order_container_check_runs_before_window_check():
    # (a): the container check runs before the window-check. A
    # young never-altered table plus an in-window schema swap is
    # denied by the container check and falls through to path 1;
    # the window-check never proves it.
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[],
        ddl_rows=[
            _container_row(
                "ALTER",
                {"swapTargetName": "DATAPRUNE_DEMO.DEMO_BLUE"},
                "DATAPRUNE_DEMO.DEMO",
                _days_ago(20),
                "SCHEMA",
            ),
        ],
        created=_days_ago(10),
        last_ddl=_days_ago(10),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 7)
    assert result.status == "ok"
    assert result.columns == set(), result


def test_window_sentinel_old_truncated_row_does_not_block():
    # (b): a truncated row 200 days ago is outside the window-check
    # lookback, so it must not block the window-check (the
    # consult's 365-day probe would still catch it on path 1).
    # LAST_DDL is explained by the in-window retype, so the
    # window-check can prove.
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[],
        ddl_rows=[
            _ddl_row(
                "ALTER",
                {
                    "columns": [
                        {
                            "dataType": "VARCHAR(100)",
                            "objectId": 27649,
                            "objectName": "B",
                            "subOperationType": "ALTER_COLUMN_ALTER_TYPE",
                        }
                    ]
                },
                ts=_days_ago(20),
            ),
        ],
        ddl_sentinel_rows=[
            (
                _days_ago(200),
                '{"objectName": "TRUNCATED", "objectDomain": "TABLE"}',
            ),
        ],
        created=_days_ago(400),
        last_ddl=_days_ago(20),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 7)
    assert result.status == "ok"
    assert result.columns == {"A", "B"}, result


def test_window_sentinel_in_window_truncated_row_blocks():
    # (b): a truncated row inside the window blocks the
    # window-check (and the consult's 365-day probe on path 1).
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        ddl_rows=[],
        ddl_sentinel_rows=[
            (
                _days_ago(10),
                '{"objectName": "TRUNCATED", "objectDomain": "TABLE"}',
            ),
        ],
        created=_days_ago(400),
        last_ddl=_days_ago(20),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 7)
    assert result.status == "ok"
    assert result.columns == set(), result


def test_window_check_error_fails_checkpoint():
    # (c) guard, error flipped: the window-consult errors, so the
    # window-check must not prove. The window-check was the only
    # proof path for the never-read column, so the read error
    # fails the checkpoint instead of vetoing with the error text.
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A")],
        ddl_rows=[],
        raise_on="OBJECT_MODIFIED_BY_DDL:objectName::STRING) LIKE",
        created=_days_ago(400),
        last_ddl=_days_ago(20),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 7)
    assert result.status == "checkpoint_query_failed"
    assert result.columns == set(), result
    assert "consult error:" in result.warning


def test_window_check_error_with_every_column_observed_still_proves():
    # Same window-consult error, but every column is observed: path 1
    # proves them all without the window read, so no failure. Fails
    # on the strict window raise; passes on base, where the error
    # outcome vetoes nothing either.
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        ddl_rows=[],
        raise_on="OBJECT_MODIFIED_BY_DDL:objectName::STRING) LIKE",
        created=_days_ago(400),
        last_ddl=_days_ago(20),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 7)
    assert result.status == "ok"
    assert result.columns == {"A", "B"}, result


def test_window_check_recreated_falls_through_to_path1():
    # (c) guard, recreated flipped: a post-cutoff REPLACE makes
    # the window-consult unclean, so the window-check must not
    # prove. Path 1 proves nothing (nothing observed). (LAST_DDL
    # is scripted separately; the fake does not move it.)
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[],
        ddl_rows=[_replace_entry("A", "B", ts=_days_ago(5))],
        created=_days_ago(400),
        last_ddl=_days_ago(20),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 7)
    assert result.status == "ok"
    assert result.columns == set(), result


def test_relabeled_rename_must_not_set_matched():
    # A RENAME COLUMN inside the window, relabeled
    # to post-cutoff, must not set matched_post_cutoff: it must
    # not "explain" the post-cutoff LAST_DDL and switch off the
    # unexplained-change veto.
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        ddl_rows=[
            _ddl_row(
                "ALTER",
                {
                    "columns": [
                        {
                            "objectId": 5,
                            "objectName": "X",
                            "previousObjectName": "X_OLD",
                            "subOperationType": "ALTER",
                        }
                    ]
                },
                ts=_days_ago(20),
            ),
        ],
        created=_days_ago(400),
        last_ddl=_days_ago(5),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 7)
    assert result.status == "ok"
    assert result.columns == set(), result


def test_never_read_reason_names_window_check():
    # Reason text: a never-read column the window-check could
    # not prove says why (the window-consult outcome + LAST_DDL).
    # A is vetoed by the rename poison; B was never read.
    last_ddl = _days_ago(20)
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A")],
        ddl_rows=[
            _ddl_row(
                "ALTER",
                {"objectName": FQN},
                object_name="DATAPRUNE_DEMO.DEMO.WIDE_EVENTS_OLD",
                ts=_days_ago(20),
            ),
        ],
        created=_days_ago(400),
        last_ddl=last_ddl,
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 7)
    assert result.status == "ok"
    assert result.columns == set(), result
    assert result.unproven_reasons["A"] == (
        "table renamed since the cutoff; column continuity unknown"
    )
    assert result.unproven_reasons["B"] == (
        "never read before the cutoff; the window-checked shortcut "
        "could not prove it (table renamed since the cutoff; column "
        f"continuity unknown; LAST_DDL {last_ddl.isoformat()})"
    )


def test_container_denial_break_reason_carried_into_never_read_reason():
    # Item 2: when the container check denies the shortcut with a
    # break reason, that reason is carried into the never-read
    # reason. A is vetoed by the swap poison; B was never read.
    last_ddl = _days_ago(400)
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A")],
        ddl_rows=[
            _container_row(
                "ALTER",
                {"swapTargetName": "DATAPRUNE_DEMO.DEMO_BLUE"},
                "DATAPRUNE_DEMO.DEMO",
                _days_ago(20),
                "SCHEMA",
            ),
        ],
        created=_days_ago(400),
        last_ddl=last_ddl,
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == set(), result
    assert result.unproven_reasons["A"] == (
        "schema swapped since the cutoff; column continuity unknown"
    )
    assert result.unproven_reasons["B"] == (
        "never read before the cutoff; the shortcut's container "
        "check denied it (schema swapped since the cutoff; column "
        f"continuity unknown; LAST_DDL {last_ddl.isoformat()})"
    )


def test_container_denial_sentinel_hit_carried_into_never_read_reason():
    # Item 2: a scoped sentinel hit denies the shortcut, and its
    # reason is carried into the never-read reason.
    last_ddl = _days_ago(400)
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A")],
        ddl_rows=[],
        ddl_sentinel_rows=[
            ('{"objectName": "TRUNCATED", "objectDomain": "SCHEMA"}',),
        ],
        created=_days_ago(400),
        last_ddl=last_ddl,
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == set(), result
    assert result.unproven_reasons["B"] == (
        "never read before the cutoff; the shortcut's container "
        "check denied it (DDL truncation sentinel hit: a "
        "container-domain row in the lookback carries a truncation "
        f"marker; LAST_DDL {last_ddl.isoformat()})"
    )


def test_container_denial_unparseable_carried_into_never_read_reason():
    # Item 2: an unparseable container row denies the shortcut,
    # and its reason is carried into the never-read reason.
    last_ddl = _days_ago(400)
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A")],
        ddl_rows=[(_days_ago(10), "{not json}")],
        created=_days_ago(400),
        last_ddl=last_ddl,
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == set(), result
    assert result.unproven_reasons["B"] == (
        "never read before the cutoff; the shortcut's container "
        "check denied it (unparseable container DDL row in the "
        f"lookback; LAST_DDL {last_ddl.isoformat()})"
    )


def test_truncated_alter_in_window_poisons():
    # In-window truncation rule: a TABLE ALTER in the window with a TRUNCATED column
    # (which may hide a RENAME COLUMN) poisons instead of only
    # setting pre_poison. The window-consult is unclean, so the
    # shortcut falls through to path 1, which vetoes on the poison.
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        ddl_rows=[
            _ddl_row(
                "ALTER",
                {
                    "columns": [
                        {
                            "objectId": 5,
                            "objectName": "TRUNCATED",
                            "subOperationType": "ADD",
                        }
                    ]
                },
                ts=_days_ago(20),
            ),
        ],
        created=_days_ago(400),
        last_ddl=_days_ago(20),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 7)
    assert result.status == "ok"
    assert result.columns == set(), result


def test_unparseable_row_in_window_poisons():
    # In-window truncation rule: an unparseable DDL row in the window poisons instead of
    # only setting pre_poison.
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        ddl_rows=[(_days_ago(20), "{not json}")],
        created=_days_ago(400),
        last_ddl=_days_ago(20),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 7)
    assert result.status == "ok"
    assert result.columns == set(), result


def test_container_denial_reason_applies_to_all_never_read_columns():
    # Item 2, all-never-read case: with nothing observed, every
    # column gets the container-denial reason (not the generic
    # fallback). The generic text itself is pinned by the NULL
    # LAST_DDL test, where no denial applies.
    last_ddl = _days_ago(400)
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[],
        ddl_rows=[
            _container_row(
                "ALTER",
                {"swapTargetName": "DATAPRUNE_DEMO.DEMO_BLUE"},
                "DATAPRUNE_DEMO.DEMO",
                _days_ago(20),
                "SCHEMA",
            ),
        ],
        created=_days_ago(400),
        last_ddl=last_ddl,
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == set(), result
    assert result.unproven_reasons["A"] == (
        "never read before the cutoff; the shortcut's container "
        "check denied it (schema swapped since the cutoff; column "
        f"continuity unknown; LAST_DDL {last_ddl.isoformat()})"
    )


def test_database_role_create_does_not_break_table():
    # Item 1: a DATABASE-domain CREATE of DATAPRUNE_DEMO.DATAPRUNE_DBROLE
    # (a database role, 1 day ago) must not break tables in
    # DATAPRUNE_DEMO: a 2-part DATABASE name is a child object, not
    # the database. Read (A, B) and never-read (C, D) columns all prove.
    script = FakeScript(
        columns=["A", "B", "C", "D"],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        ddl_rows=[
            _container_row(
                "CREATE",
                {"creationMode": "CREATE"},
                "DATAPRUNE_DEMO.DEMO",
                _days_ago(10),
                "SCHEMA",
            ),
            _ddl_row(
                "CREATE",
                {},
                object_name="DATAPRUNE_DEMO.DATAPRUNE_DBROLE",
                ts=_days_ago(1),
                domain="DATABASE",
            ),
        ],
        created=_days_ago(9),
        last_ddl=_days_ago(9),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 7)
    assert result.status == "ok"
    assert result.columns == {"A", "B", "C", "D"}, result


def test_match_container_database_names():
    # Item 1: DATABASE names are single-part. A 2-part name is a
    # child object (ignored); a quoted 1-part name containing a
    # dot still matches as one part; 3+ parts or unparseable
    # still poison.
    from dataprune.adapters.snowflake.ddl import _match_container
    from dataprune.adapters.snowflake.schema import _TableMeta

    meta = _TableMeta(db="DATAPRUNE_DEMO", sch="DEMO", name="WIDE_EVENTS", table_type="BASE TABLE")
    assert _match_container("DATAPRUNE_DEMO.DATAPRUNE_DBROLE", meta, "DATABASE") == "ignore"
    assert _match_container("OTHER_DB.ROLE", meta, "DATABASE") == "ignore"
    assert _match_container("DATAPRUNE_DEMO", meta, "DATABASE") == "match"
    assert _match_container("OTHER_DB", meta, "DATABASE") == "ignore"
    meta_dot = _TableMeta(db="MY.DB", sch="DEMO", name="T", table_type="BASE TABLE")
    assert _match_container('"MY.DB"', meta_dot, "DATABASE") == "match"
    assert _match_container("MY.DB", meta_dot, "DATABASE") == "ignore"
    assert _match_container("A.B.C", meta, "DATABASE") == "poison"
    assert _match_container('"unterminated', meta, "DATABASE") == "poison"
    assert _match_container("", meta, "DATABASE") == "poison"
    assert _match_container(None, meta, "DATABASE") == "poison"


def test_two_part_database_row_with_one_part_swap_target_breaks():
    # Per-name guard (a): a 2-part DATABASE-domain row carrying a
    # 1-part swapTargetName equal to our database still breaks.
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        ddl_rows=[
            _ddl_row(
                "ALTER",
                {"swapTargetName": "DATAPRUNE_DEMO"},
                object_name="DATAPRUNE_DEMO.DATAPRUNE_DBROLE",
                ts=_days_ago(10),
                domain="DATABASE",
            ),
        ],
        created=_days_ago(400),
        last_ddl=_days_ago(400),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == set(), result


def test_two_part_database_row_with_one_part_rename_target_breaks():
    # Per-name guard (b): a 2-part DATABASE-domain row carrying a
    # 1-part rename target in properties.objectName equal to our
    # database still breaks.
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        ddl_rows=[
            _ddl_row(
                "ALTER",
                {"objectName": "DATAPRUNE_DEMO"},
                object_name="DATAPRUNE_DEMO.DATAPRUNE_DBROLE",
                ts=_days_ago(10),
                domain="DATABASE",
            ),
        ],
        created=_days_ago(400),
        last_ddl=_days_ago(400),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == set(), result


def test_create_clone_source_does_not_recreate_our_table():
    # (a): a post-cutoff CREATE whose top-level name is OTHER
    # (WIDE_EVENTS_COPY, a CLONE of our table) is NOT a CREATE
    # about our table, even though properties.objectName names
    # our table as the creation source. LAST_DDL is explained by
    # the in-window retype, so the window-check proves.
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[],
        ddl_rows=[
            _ddl_row(
                "ALTER",
                {
                    "columns": [
                        {
                            "dataType": "VARCHAR(100)",
                            "objectId": 27649,
                            "objectName": "B",
                            "subOperationType": "ALTER_COLUMN_ALTER_TYPE",
                        }
                    ]
                },
                ts=_days_ago(20),
            ),
            _ddl_row(
                "CREATE",
                {
                    "objectName": FQN,
                    "columns": [
                        {"objectId": 1, "objectName": "A"},
                        {"objectId": 2, "objectName": "B"},
                    ],
                },
                object_name="DATAPRUNE_DEMO.DEMO.WIDE_EVENTS_COPY",
                ts=_days_ago(5),
            ),
        ],
        created=_days_ago(400),
        last_ddl=_days_ago(20),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 7)
    assert result.status == "ok"
    assert result.columns == {"A", "B"}, result


def test_rename_into_us_still_breaks():
    # (c): a rename OTHER -> ours (properties.objectName = ours)
    # still breaks: property targets count for rename operations.
    # Same shape as the table-rename-into-place case, plus the poison reason.
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        ddl_rows=[
            _ddl_row(
                "ALTER",
                {"objectName": FQN},
                object_name="DATAPRUNE_DEMO.DEMO.WIDE_EVENTS_OLD",
                ts=_days_ago(20),
            ),
        ],
        created=_days_ago(400),
        last_ddl=_days_ago(20),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 7)
    assert result.status == "ok"
    assert result.columns == set(), result
    assert "renamed" in result.unproven_reasons["A"]


def test_swap_targeting_us_still_breaks():
    # (d): a swap naming ours as swapTargetName still breaks:
    # property targets count for swap operations.
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        ddl_rows=[
            _ddl_row(
                "ALTER",
                {"swapTargetName": FQN},
                object_name="DATAPRUNE_DEMO.DEMO.WIDE_EVENTS_BLUE",
                ts=_days_ago(20),
            ),
        ],
        created=_days_ago(400),
        last_ddl=_days_ago(20),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 7)
    assert result.status == "ok"
    assert result.columns == set(), result
    assert "swapped" in result.unproven_reasons["A"]


def _live_container_payload(domain, object_id, object_name, operation, properties):
    """A container DDL record in the shape captured live."""
    payload = {"objectDomain": domain, "operationType": operation, "properties": dict(properties)}
    if object_id is not None:
        payload["objectId"] = object_id
    if object_name is not None:
        payload["objectName"] = object_name
    return payload


def _live_container_meta(db, sch):
    from dataprune.adapters.snowflake import _TableMeta

    return _TableMeta(db=db, sch=sch, name="WIDE_EVENTS", table_type="BASE TABLE")


def _live_container_break(payload, meta, started_days_ago, created_days_ago):
    """The CREATE rule verdict for a live container record."""
    from dataprune.adapters.snowflake.ddl import _container_break_reason

    created = None if created_days_ago is None else _days_ago(created_days_ago)
    return _container_break_reason(
        payload,
        meta,
        started=_days_ago(started_days_ago),
        created_lookup=lambda kind, name: created,
    )


def test_live_plain_schema_create_is_a_break():
    # Live shape: plain CREATE SCHEMA with a fresh CREATED is a
    # real create (rule 4: a fresh CREATE stays a break).
    payload = _live_container_payload("Schema", 233, "DATAPRUNE_SMOKE.P1", "CREATE", {})
    reason = _live_container_break(payload, _live_container_meta("DATAPRUNE_SMOKE", "P1"), 10, 10)
    assert reason is not None and "create" in reason


def test_live_noop_schema_create_is_a_verified_noop():
    # Live shape: CREATE SCHEMA IF NOT EXISTS on an existing schema
    # carries the existing schema's objectId and an old CREATED, so
    # rule 1 verifies it as a no-op: not a break. The shape is
    # identical to a plain create; only CREATED distinguishes them.
    payload = _live_container_payload("Schema", 233, "DATAPRUNE_SMOKE.P1", "CREATE", {})
    assert (
        _live_container_break(payload, _live_container_meta("DATAPRUNE_SMOKE", "P1"), 10, 400)
        is None
    )


def test_live_database_replace_is_a_break():
    # Live shape: CREATE OR REPLACE on an existing database is
    # logged as REPLACE.
    payload = _live_container_payload("Database", None, "DATAPRUNE_SMOKE", "REPLACE", {})
    reason = _live_container_break(
        payload, _live_container_meta("DATAPRUNE_SMOKE", "DEMO"), 10, 400
    )
    assert reason is not None and "replace" in reason


def test_live_database_clone_creation_mode_breaks():
    # Live shape: a database CLONE carries creationMode CLONE plus
    # source keys. Rule 2 checks the marker before rule 1, so it
    # breaks even with an old CREATED.
    payload = _live_container_payload(
        "Database",
        141,
        "DATAPRUNE_SMOKE_CL",
        "CREATE",
        {
            "creationMode": "CLONE",
            "sourceDomain": "Database",
            "sourceId": 121,
            "sourceName": "DATAPRUNE_SMOKE_CS",
        },
    )
    reason = _live_container_break(
        payload, _live_container_meta("DATAPRUNE_SMOKE_CL", "DEMO"), 10, 400
    )
    assert reason is not None and "creationMode" in reason


def test_live_database_from_share_breaks():
    # Live shape: a database FROM_SHARE carries creationMode
    # FROM_SHARE. It is not in the no-op allowlist, so it breaks.
    payload = _live_container_payload(
        "Database",
        3,
        "SNOWFLAKE_SAMPLE_DATA",
        "CREATE",
        {
            "creationMode": "FROM_SHARE",
            "sourceDomain": "Foreign Share",
            "sourceName": "SFC_SAMPLES.SAMPLE_DATA",
            "statementParameters": {"COMMENT": "..."},
            "subOperationType": "ADD",
        },
    )
    reason = _live_container_break(
        payload, _live_container_meta("SNOWFLAKE_SAMPLE_DATA", "DEMO"), 10, 400
    )
    assert reason is not None and "creationMode" in reason


def test_live_container_rename_breaks():
    # Live shape: a rename carries the NEW name under
    # properties.objectName, for schemas and databases alike.
    schema = _live_container_payload(
        "Schema", 262, "DATAPRUNE_SMOKE.S1", "ALTER", {"objectName": "DATAPRUNE_SMOKE.S2"}
    )
    reason = _live_container_break(schema, _live_container_meta("DATAPRUNE_SMOKE", "S1"), 10, 400)
    assert reason is not None and "renamed" in reason
    database = _live_container_payload(
        "Database", None, "DATAPRUNE_SMOKE_D1", "ALTER", {"objectName": "DATAPRUNE_SMOKE_D2"}
    )
    reason = _live_container_break(
        database, _live_container_meta("DATAPRUNE_SMOKE_D1", "DEMO"), 10, 400
    )
    assert reason is not None and "renamed" in reason


def test_live_container_swap_pair_breaks():
    # Live shape: a swap is TWO ALTER rows with the same query_id,
    # each naming the other side as its swap target. Both break.
    first = _live_container_payload(
        "Schema",
        242,
        "DATAPRUNE_SMOKE.S3",
        "ALTER",
        {
            "swapTargetDomain": "Schema",
            "swapTargetId": 262,
            "swapTargetName": "DATAPRUNE_SMOKE.S2",
        },
    )
    reason = _live_container_break(first, _live_container_meta("DATAPRUNE_SMOKE", "S3"), 10, 400)
    assert reason is not None and "swapped" in reason
    mirror = _live_container_payload(
        "Schema",
        262,
        "DATAPRUNE_SMOKE.S2",
        "ALTER",
        {
            "swapTargetDomain": "Schema",
            "swapTargetId": 242,
            "swapTargetName": "DATAPRUNE_SMOKE.S3",
        },
    )
    reason = _live_container_break(mirror, _live_container_meta("DATAPRUNE_SMOKE", "S2"), 10, 400)
    assert reason is not None and "swapped" in reason
    database = _live_container_payload(
        "Database",
        None,
        "DATAPRUNE_SMOKE_D1",
        "ALTER",
        {
            "swapTargetDomain": "Database",
            "swapTargetId": 1,
            "swapTargetName": "DATAPRUNE_SMOKE_D2",
        },
    )
    reason = _live_container_break(
        database, _live_container_meta("DATAPRUNE_SMOKE_D1", "DEMO"), 10, 400
    )
    assert reason is not None and "swapped" in reason


def test_live_container_drop_undrop_break():
    # Live shape: DROP then UNDROP with the same objectId. Both break.
    drop = _live_container_payload("Schema", 265, "DATAPRUNE_SMOKE.DU", "DROP", {})
    reason = _live_container_break(drop, _live_container_meta("DATAPRUNE_SMOKE", "DU"), 10, 400)
    assert reason is not None and "drop" in reason
    undrop = _live_container_payload("Schema", 265, "DATAPRUNE_SMOKE.DU", "UNDROP", {})
    reason = _live_container_break(undrop, _live_container_meta("DATAPRUNE_SMOKE", "DU"), 10, 400)
    assert reason is not None and "undrop" in reason
    database_drop = _live_container_payload("Database", None, "DATAPRUNE_SMOKE_DU", "DROP", {})
    reason = _live_container_break(
        database_drop, _live_container_meta("DATAPRUNE_SMOKE_DU", "DEMO"), 10, 400
    )
    assert reason is not None and "drop" in reason


def test_live_show_row_with_null_name_is_not_a_break():
    # Live shape: SHOW rows carry a null objectName and objectId 0.
    # SHOW is column-free, so the row is not a break.
    payload = _live_container_payload("Schema", 0, None, "SHOW", {})
    assert (
        _live_container_break(payload, _live_container_meta("DATAPRUNE_SMOKE", "P1"), 10, 400)
        is None
    )


def test_live_database_role_row_is_ignored():
    # Live shape: database-role DDL is logged under the domain
    # "Database role", never "Database": it is not a break for the
    # database, and it must not match as one.
    payload = _live_container_payload(
        "Database role", 1741, "DATAPRUNE_DEMO.DATAPRUNE_DBROLE", "CREATE", {}
    )
    assert (
        _live_container_break(payload, _live_container_meta("DATAPRUNE_DEMO", "DEMO"), 10, 400)
        is None
    )


def test_live_table_clone_source_name_is_not_the_subject():
    # Live shape: a table CLONE records its source under
    # properties.sourceName, never properties.objectName. The
    # CREATE-subject rule reads only the top-level objectName, so
    # a clone INTO our table (top-level ours, source elsewhere)
    # is a CREATE of our table: the CREATE snapshot proves the
    # listed observed columns. If sourceName redirected the
    # subject, the row would be ignored and the unexplained-change
    # veto would fire instead.
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        ddl_rows=[
            _ddl_row(
                "CREATE",
                {
                    "columns": [
                        {"objectId": 1, "objectName": "A", "subOperationType": "ADD"},
                        {"objectId": 2, "objectName": "B", "subOperationType": "ADD"},
                    ],
                    "creationMode": "CLONE",
                    "sourceDomain": "Table",
                    "sourceId": 2050,
                    "sourceName": "OTHER_DB.OTHER_SCHEMA.SOURCE",
                },
                ts=_days_ago(5),
            ),
        ],
        created=_days_ago(400),
        last_ddl=_days_ago(5),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 7)
    assert result.status == "ok"
    assert result.columns == {"A", "B"}, result


def test_live_table_clone_copy_is_not_rename_class():
    # Live shape: a table CLONE OF our table (top-level the copy,
    # source under properties.sourceName) is CREATE-family, so it
    # is not rename-class: the rename relabeling never applies.
    from dataprune.adapters.snowflake import (
        _TableMeta as _Meta,
    )
    from dataprune.adapters.snowflake.ddl import (
        _is_table_rename_class,
        _match_ddl_object,
    )

    payload = {
        "objectDomain": "Table",
        "objectName": "DATAPRUNE_DEMO.DEMO.WIDE_EVENTS_COPY",
        "operationType": "CREATE",
        "properties": {
            "columns": [
                {"objectId": 1, "objectName": "A", "subOperationType": "ADD"},
            ],
            "creationMode": "CLONE",
            "sourceDomain": "Table",
            "sourceId": 2050,
            "sourceName": "DATAPRUNE_DEMO.DEMO.WIDE_EVENTS",
        },
    }
    assert _is_table_rename_class(payload) is False
    meta = _Meta(db="DATAPRUNE_DEMO", sch="DEMO", name="WIDE_EVENTS", table_type="BASE TABLE")
    assert _match_ddl_object(payload["objectName"], meta) == "ignore"


def test_clone_into_ours_is_create_not_rename():
    # A clone INTO ours (top-level ours, properties
    # objectName = the source, no columns) is a CREATE, not a
    # rename: the rename classifiers are gated on non-CREATE
    # operations. The CREATE branch cannot take a snapshot, so
    # it poisons as unparseable (not "renamed").
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        ddl_rows=[
            _ddl_row(
                "CREATE",
                {"objectName": "OTHER_DB.OTHER_SCHEMA.SOURCE"},
                ts=_days_ago(5),
            ),
        ],
        created=_days_ago(400),
        last_ddl=_days_ago(20),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 7)
    assert result.status == "ok"
    assert result.columns == set(), result
    assert "unparseable" in result.unproven_reasons["A"]
    assert "renamed" not in result.unproven_reasons["A"]


def test_create_or_replace_ours_clone_is_create_not_rename():
    # CREATE OR REPLACE ours CLONE x is a CREATE
    # (REPLACE), not a rename, even with a clone source recorded.
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        ddl_rows=[
            _ddl_row(
                "REPLACE",
                {"objectName": "OTHER_DB.OTHER_SCHEMA.X"},
                ts=_days_ago(5),
            ),
        ],
        created=_days_ago(400),
        last_ddl=_days_ago(20),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 7)
    assert result.status == "ok"
    assert result.columns == set(), result
    assert "unparseable" in result.unproven_reasons["A"]
    assert "renamed" not in result.unproven_reasons["A"]


def test_create_schema_sibling_clone_of_ours_unaffected():
    # CREATE SCHEMA S2 CLONE <our schema> does not
    # break our tables: the container CREATE is keyed and
    # judged by its top-level name only (S2), not its source.
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[],
        ddl_rows=[
            _container_row(
                "CREATE",
                {"objectName": "DATAPRUNE_DEMO.DEMO"},
                "DATAPRUNE_DEMO.DEMO_BLUE",
                _days_ago(5),
                "SCHEMA",
            ),
        ],
        created=_days_ago(400),
        last_ddl=_days_ago(400),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == {"A", "B"}, result


def test_create_schema_ours_clone_goes_through_create_rule():
    # CREATE SCHEMA <ours> CLONE S0 goes through the
    # CREATE rule (top-level ours matches): a fresh CREATE breaks.
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[],
        ddl_rows=[
            _container_row(
                "CREATE",
                {"objectName": "DATAPRUNE_DEMO.S0"},
                "DATAPRUNE_DEMO.DEMO",
                _days_ago(5),
                "SCHEMA",
            ),
        ],
        created=_days_ago(400),
        last_ddl=_days_ago(400),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == set(), result


def test_unreadable_top_level_create_row_poisons():
    # An unreadable top-level name on a CREATE row
    # poisons (fail closed): the top-level verdict is poison,
    # and CREATE-family gating only skips property targets.
    # The name is an unterminated quote that still matches the
    # read's LIKE filter, so the consult sees the row.
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        ddl_rows=[
            _ddl_row(
                "CREATE",
                {"columns": [{"objectId": 1, "objectName": "A"}]},
                object_name='"WIDE_EVENTS',
                ts=_days_ago(5),
            ),
        ],
        created=_days_ago(400),
        last_ddl=_days_ago(20),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 7)
    assert result.status == "ok"
    assert result.columns == set(), result


def test_column_less_alter_in_window_does_not_poison():
    # Availability: an in-window column-less ALTER (SET COMMENT
    # shape, no columns key) cannot hide a RENAME COLUMN, so it
    # is not relabeled: the window-consult is clean and the read
    # columns still prove.
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        ddl_rows=[
            _ddl_row("ALTER", {"comment": "hello"}, ts=_days_ago(20)),
        ],
        created=_days_ago(400),
        last_ddl=_days_ago(20),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 7)
    assert result.status == "ok"
    assert result.columns == {"A", "B"}, result


def test_container_lag_schema_in_lag_vetoes():
    # The schema's LAST_ALTERED is 1h ago (inside the
    # ~3h history lag): the shortcut falls through and path 1
    # vetoes every column with the lag reason (both paths).
    lag_ts = _days_ago(1 / 24)
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        ddl_rows=[],
        container_last_altered={("SCHEMA", "DATAPRUNE_DEMO.DEMO"): lag_ts},
        created=_days_ago(400),
        last_ddl=_days_ago(400),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == set(), result
    assert result.unproven_reasons["A"] == (
        "schema DATAPRUNE_DEMO.DEMO LAST_ALTERED "
        f"{lag_ts.isoformat()} is within the ~3h access-history lag "
        "window; a rename/swap/undrop may be invisible, so column "
        "age is unknown"
    )


def test_container_lag_database_in_lag_vetoes():
    # The database's LAST_ALTERED is 1h ago: veto.
    lag_ts = _days_ago(1 / 24)
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        ddl_rows=[],
        container_last_altered={("DATABASE", "DATAPRUNE_DEMO"): lag_ts},
        created=_days_ago(400),
        last_ddl=_days_ago(400),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == set(), result
    assert result.unproven_reasons["A"] == (
        "database DATAPRUNE_DEMO LAST_ALTERED "
        f"{lag_ts.isoformat()} is within the ~3h access-history lag "
        "window; a rename/swap/undrop may be invisible, so column "
        "age is unknown"
    )


def test_container_lag_outside_lag_unchanged():
    # LAST_ALTERED 4h ago is outside the lag window, and equals
    # CREATED (the container was never altered): no veto; the
    # table proves as before.
    outside_lag = _days_ago(4 / 24)
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[],
        ddl_rows=[],
        container_created={("SCHEMA", "DATAPRUNE_DEMO.DEMO"): outside_lag},
        container_last_altered={("SCHEMA", "DATAPRUNE_DEMO.DEMO"): outside_lag},
        created=_days_ago(400),
        last_ddl=_days_ago(400),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == {"A", "B"}, result


def test_container_times_reread_for_second_table_in_schema():
    # Container times are re-read at each table's recency entry:
    # a schema swap landing between two tables of one scan vetoes
    # the second table instead of reusing the first table's times.
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[],
        ddl_rows=[],
        container_created={("SCHEMA", "DATAPRUNE_DEMO.DEMO"): _days_ago(400)},
        container_last_altered={("SCHEMA", "DATAPRUNE_DEMO.DEMO"): _days_ago(400)},
        created=_days_ago(400),
        last_ddl=_days_ago(400),
    )
    adapter = _adapter(script)
    first = _checkpoint(adapter, TABLE, 90)
    assert first.columns == {"A", "B"}
    script.container_last_altered[("SCHEMA", "DATAPRUNE_DEMO.DEMO")] = _days_ago(1 / 24)
    second = _checkpoint(adapter, "DATAPRUNE_DEMO.DEMO.SECOND_EVENTS", 90)
    assert second.status == "ok"
    assert second.columns == set()
    assert "LAST_ALTERED" in second.unproven_reasons["A"]
    assert "lag window" in second.unproven_reasons["A"]
    executed = adapter._connection.cursor_obj.executed
    assert len([s for s in executed if "INFORMATION_SCHEMA.SCHEMATA" in s]) == 2


def test_new_scan_context_rereads_cached_columns():
    # A new scan re-reads: columns cached by the first scan do
    # not leak into the second.
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[],
        ddl_rows=[],
        created=_days_ago(400),
        last_ddl=_days_ago(400),
    )
    adapter = SnowflakeAdapter(
        table_name=TABLE, connection=FakeConnection(script), max_concurrency=1
    )
    context = ScanContext(
        tables=(TABLE,),
        usage_window_days=30,
        min_age_days=90,
        lineage_enabled=True,
        now=_SCAN_NOW,
        today=_SCAN_TODAY,
    )
    adapter.set_scan_context(context)
    first = _checkpoint(adapter, TABLE, 90)
    assert first.columns == {"A", "B"}
    script.columns = ["A", "B", "NEWCOL"]
    adapter.set_scan_context(context)
    second = _checkpoint(adapter, TABLE, 90)
    assert second.columns == {"A", "B", "NEWCOL"}


def test_close_rereads_cached_columns():
    # Closing drops the scan caches: a later use re-reads instead
    # of serving the closed scan's columns.
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[],
        ddl_rows=[],
        created=_days_ago(400),
        last_ddl=_days_ago(400),
    )
    conn = FakeConnection(script)
    adapter = SnowflakeAdapter(table_name=TABLE, connection_factory=lambda: conn, max_concurrency=1)
    first = _checkpoint(adapter, TABLE, 90)
    assert first.columns == {"A", "B"}
    adapter.close()
    script.columns = ["A", "B", "NEWCOL"]
    second = _checkpoint(adapter, TABLE, 90)
    assert second.columns == {"A", "B", "NEWCOL"}


def test_container_created_epoch_zero_unproven():
    # A container CREATED at epoch 0 is a placeholder, not proof:
    # it reads as unknown, so the table does not prove.
    from datetime import datetime

    epoch = datetime(1970, 1, 1, tzinfo=UTC)
    outside_lag = _days_ago(4 / 24)
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[],
        ddl_rows=[],
        container_created={("SCHEMA", "DATAPRUNE_DEMO.DEMO"): epoch},
        container_last_altered={("SCHEMA", "DATAPRUNE_DEMO.DEMO"): outside_lag},
        created=_days_ago(400),
        last_ddl=_days_ago(400),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == set(), result


def test_container_last_altered_epoch_zero_unproven():
    # A container LAST_ALTERED at epoch 0 is a placeholder, not proof.
    from datetime import datetime

    epoch = datetime(1970, 1, 1, tzinfo=UTC)
    outside_lag = _days_ago(4 / 24)
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[],
        ddl_rows=[],
        container_created={("SCHEMA", "DATAPRUNE_DEMO.DEMO"): outside_lag},
        container_last_altered={("SCHEMA", "DATAPRUNE_DEMO.DEMO"): epoch},
        created=_days_ago(400),
        last_ddl=_days_ago(400),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == set(), result


def test_table_created_and_last_ddl_epoch_zero_unproven():
    # Table CREATED/LAST_DDL at epoch 0 are placeholders, not proof.
    from datetime import datetime

    epoch = datetime(1970, 1, 1, tzinfo=UTC)
    outside_lag = _days_ago(4 / 24)
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[],
        ddl_rows=[],
        container_created={("SCHEMA", "DATAPRUNE_DEMO.DEMO"): outside_lag},
        container_last_altered={("SCHEMA", "DATAPRUNE_DEMO.DEMO"): outside_lag},
        created=epoch,
        last_ddl=epoch,
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == set(), result


def test_table_meta_created_epoch_zero_reads_unknown():
    # Pins the table CREATED check alone: created reads as unknown
    # while last_ddl stays a real, past-floor date.
    from datetime import datetime

    epoch = datetime(1970, 1, 1, tzinfo=UTC)
    script = FakeScript(created=epoch, last_ddl=_days_ago(400))
    meta = _adapter(script)._table_meta(TABLE)
    assert meta.created is None
    assert meta.last_ddl is not None


def test_table_meta_last_ddl_epoch_zero_reads_unknown():
    # Pins the table LAST_DDL check alone: last_ddl reads as unknown
    # while created stays a real, past-floor date.
    from datetime import datetime

    epoch = datetime(1970, 1, 1, tzinfo=UTC)
    script = FakeScript(created=_days_ago(400), last_ddl=epoch)
    meta = _adapter(script)._table_meta(TABLE)
    assert meta.last_ddl is None
    assert meta.created is not None


def test_container_times_created_epoch_zero_reads_unknown():
    # Pins the container CREATED check alone: CREATED reads as
    # unknown while LAST_ALTERED stays a real, past-floor date.
    from datetime import datetime

    epoch = datetime(1970, 1, 1, tzinfo=UTC)
    outside_lag = _days_ago(4 / 24)
    script = FakeScript(
        container_created={("SCHEMA", "DATAPRUNE_DEMO.DEMO"): epoch},
        container_last_altered={("SCHEMA", "DATAPRUNE_DEMO.DEMO"): outside_lag},
    )
    created, altered = _adapter(script)._container_times_stored(
        "SCHEMA", ("DATAPRUNE_DEMO", "DEMO")
    )
    assert created is None
    assert altered == outside_lag


def test_just_after_floor_table_times_prove():
    # 1990-01-02 is past the floor: it proves age like any normal date.
    from datetime import datetime

    after_floor = datetime(1990, 1, 2, tzinfo=UTC)
    outside_lag = _days_ago(4 / 24)
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[],
        ddl_rows=[],
        container_created={("SCHEMA", "DATAPRUNE_DEMO.DEMO"): outside_lag},
        container_last_altered={("SCHEMA", "DATAPRUNE_DEMO.DEMO"): outside_lag},
        created=after_floor,
        last_ddl=after_floor,
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == {"A", "B"}, result


def test_normal_table_times_prove():
    # A normal created date (2020) proves age like any other date.
    from datetime import datetime

    normal = datetime(2020, 1, 1, tzinfo=UTC)
    outside_lag = _days_ago(4 / 24)
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[],
        ddl_rows=[],
        container_created={("SCHEMA", "DATAPRUNE_DEMO.DEMO"): outside_lag},
        container_last_altered={("SCHEMA", "DATAPRUNE_DEMO.DEMO"): outside_lag},
        created=normal,
        last_ddl=normal,
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == {"A", "B"}, result


def test_container_lag_lookup_error_unprovable():
    # A lookup error fails closed (unprovable).
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        ddl_rows=[],
        raise_on="INFORMATION_SCHEMA.SCHEMATA",
        created=_days_ago(400),
        last_ddl=_days_ago(400),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "checkpoint_query_failed"
    assert result.columns == set(), result
    assert result.warning == (
        "recency checkpoint unavailable — schema DATAPRUNE_DEMO.DEMO "
        "LAST_ALTERED could not be read "
        "(lookup failed: Snowflake query failed: boom); "
        "container age unknown"
    )


def test_container_create_rule1_lookup_failure_fails_checkpoint():
    # Rule 1 needs the container's current CREATED to verify the
    # no-op: with the container-times read failing, the checkpoint
    # fails instead of vetoing. The direct lookup raises too (it is
    # the only way to reach rule 1's raise: the lag guard raises
    # first on the same cached outcome). Fails on base with the veto.
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[],
        ddl_rows=[
            _ddl_row(
                "CREATE",
                {},
                object_name="DATAPRUNE_DEMO.DEMO",
                ts=_days_ago(10),
                domain="SCHEMA",
            ),
        ],
        raise_on="INFORMATION_SCHEMA.SCHEMATA",
        error_text="boom",
        created=_days_ago(400),
        last_ddl=_days_ago(400),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "checkpoint_query_failed"
    assert "could not be read" in result.warning
    from dataprune.adapters.snowflake.recency import _RecencyReadFailed

    with pytest.raises(_RecencyReadFailed):
        adapter._container_created("SCHEMA", "DATAPRUNE_DEMO.DEMO")


def test_container_lag_missing_row_unprovable():
    # A missing SCHEMATA row fails closed.
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        ddl_rows=[],
        container_missing={("SCHEMA", "DATAPRUNE_DEMO.DEMO")},
        created=_days_ago(400),
        last_ddl=_days_ago(400),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == set(), result
    assert result.unproven_reasons["A"] == (
        "schema DATAPRUNE_DEMO.DEMO LAST_ALTERED could not be read "
        "(container not found); "
        "container age unknown"
    )


def test_container_lag_multiple_rows_unprovable():
    # Multiple SCHEMATA rows fail closed (ambiguous).
    created_ts = _days_ago(400)
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        ddl_rows=[],
        container_created={("SCHEMA", "DATAPRUNE_DEMO.DEMO"): [created_ts, created_ts]},
        created=_days_ago(400),
        last_ddl=_days_ago(400),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == set(), result
    assert result.unproven_reasons["A"] == (
        "schema DATAPRUNE_DEMO.DEMO LAST_ALTERED could not be read "
        "(more than one row for the container); "
        "container age unknown"
    )


def test_failed_observation_read_is_checkpoint_query_failed():
    # A failed observation read with a readable DDL consult reports
    # Failed(checkpoint_query_failed), not a silent map of unknowns.
    # The recent LAST_DDL denies the shortcut, so path 1 decides.
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        ddl_rows=[],
        created=_days_ago(400),
        last_ddl=_days_ago(10),
        raise_on="SELECT DISTINCT base.value:objectName",
        error_text="boom",
    )
    adapter = _adapter(script)
    typed = adapter.get_recency_checkpoint_columns(TABLE, 90)
    assert isinstance(typed.columns, Failed)
    assert typed.columns.code == "checkpoint_query_failed"
    assert typed.columns.error == ("recency checkpoint unavailable — Snowflake query failed: boom")
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "checkpoint_query_failed"
    assert result.columns == set()
    assert result.warning == ("recency checkpoint unavailable — Snowflake query failed: boom")


@pytest.mark.parametrize(
    ("error_text", "errno", "needle"),
    [
        ("boom", None, "Snowflake query failed: boom"),
        ("boom", 2003, "Snowflake object not found or not authorized (002003)"),
        ("boom", 630, "Snowflake statement timed out (000630)"),
        ("boom", 604, "Snowflake statement canceled (000604)"),
    ],
)
def test_failed_observation_read_reports_each_failure_mode(error_text, errno, needle):
    # Every observation-read failure mode reports the same way: the
    # consultant's text in a Failed(checkpoint_query_failed).
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        ddl_rows=[],
        created=_days_ago(400),
        last_ddl=_days_ago(10),
        raise_on="SELECT DISTINCT base.value:objectName",
        error_text=error_text,
        raise_errno=errno,
    )
    adapter = _adapter(script)
    typed = adapter.get_recency_checkpoint_columns(TABLE, 90)
    assert isinstance(typed.columns, Failed)
    assert typed.columns.code == "checkpoint_query_failed"
    assert typed.columns.error.startswith("recency checkpoint unavailable — ")
    assert needle in typed.columns.error
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "checkpoint_query_failed"
    assert result.warning == typed.columns.error


def test_replica_refusal_renders_current_table_and_rereads_failures():
    # The replica failure is not cached: the second table in the
    # database re-runs the legacy check. The first table fails;
    # the second table's verdict renders its own name.
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[],
        ddl_rows=[],
        created=_days_ago(400),
        last_ddl=_days_ago(400),
        replication_rows=[],
        replication_groups_rows=[
            ("MY_ACCOUNT1", "FG1", "FAILOVER", False, "XY12345", "MYORG", "DATABASES")
        ],
        group_members_rows={"FG1": [("DATAPRUNE_DEMO",)]},
        raise_on="SHOW REPLICATION DATABASES",
        error_text="boom",
    )
    adapter = _adapter(script)
    first = _checkpoint(adapter, TABLE, 90)
    assert first.status == "checkpoint_query_failed"
    assert first.columns == set()
    assert "replica check failed" in first.warning
    script.raise_on = None
    second = _checkpoint(adapter, "DATAPRUNE_DEMO.DEMO.SECOND_EVENTS", 90)
    assert second.status == "ok"
    assert second.columns == set()
    reason = second.unproven_reasons["A"]
    assert reason.startswith("DATAPRUNE_DEMO.DEMO.SECOND_EVENTS:")
    assert "member of secondary failover group FG1" in reason
    assert TABLE not in reason
    executed = adapter._connection.cursor_obj.executed
    assert sum(1 for s in executed if s.startswith("SHOW REPLICATION DATABASES")) == 2


def test_failed_replication_groups_listing_cached_per_scan():
    # A failed SHOW REPLICATION GROUPS is cached per scan: two
    # tables pay the timeout once. Both failures carry the original
    # text, without a table prefix.
    script = FakeScript(
        columns=["A"],
        observed_rows=[],
        ddl_rows=[],
        created=_days_ago(400),
        last_ddl=_days_ago(400),
        replication_rows=[],
        raise_on="SHOW REPLICATION GROUPS",
        error_text="boom",
    )
    adapter = _adapter(script)
    first = _checkpoint(adapter, TABLE, 90)
    assert first.status == "checkpoint_query_failed"
    assert first.columns == set()
    assert "replication-group check failed (Snowflake query failed: boom)" in (first.warning)
    second = _checkpoint(adapter, "DATAPRUNE_DEMO.DEMO.SECOND_EVENTS", 90)
    assert second.status == "checkpoint_query_failed"
    assert second.columns == set()
    assert "replication-group check failed (Snowflake query failed: boom)" in (second.warning)
    assert first.warning == second.warning
    executed = adapter._connection.cursor_obj.executed
    assert sum(1 for s in executed if s.startswith("SHOW REPLICATION GROUPS")) == 1


def test_observation_outage_keeps_columns_and_approval(tmp_path, monkeypatch, cli_runner):
    # End to end: scan 1 proves B via path 1 (observed before the
    # cutoff, LAST_DDL explained by a post-cutoff entry) and B is
    # approved. Scan 2 fails only the observation read: exit 1, a
    # recency data-source failure, every column kept, and the
    # approval still stands instead of being revoked.
    import json

    from store_harness import SqliteStore

    from dataprune.cli.app import cli

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("SNOWFLAKE_DATABASE", raising=False)
    monkeypatch.delenv("SNOWFLAKE_SCHEMA", raising=False)
    script = FakeScript(
        columns=["A", "B"],
        usage_agg_rows=[(FQN, "A", 3)],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        ddl_rows=[
            _ddl_row(
                "ALTER",
                {
                    "columns": [
                        {
                            "objectId": 24586,
                            "objectName": "A",
                            "subOperationType": "ALTER_COLUMN_ALTER_COMMENT",
                        }
                    ]
                },
                ts=_days_ago(5),
            ),
        ],
        created=_days_ago(400),
        last_ddl=_days_ago(5),
    )
    _fake_from_cli(monkeypatch, script)
    config = tmp_path / "snowflake.yml"
    config.write_text(
        "lineage_guard:\n"
        "  enabled: true\n"
        "recency_guard:\n"
        "  min_age_days: 7\n"
        "circuit_breaker:\n"
        "  max_prune_fraction: 1.0\n"
    )
    store = tmp_path / "recs.db"
    report = tmp_path / "report.md"
    scan_args = [
        "scan",
        "--adapter",
        "snowflake",
        "--table",
        TABLE,
        "--config",
        str(config),
        "--no-notify",
        "--store",
        str(store),
        "--output",
        str(report),
        "--max-prune-fraction",
        "1.0",
    ]
    scan1 = cli_runner.invoke(cli, scan_args)
    assert scan1.exit_code == 0, scan1.output
    track1 = tmp_path / "runs1.jsonl"
    exported1 = cli_runner.invoke(
        cli,
        ["runs", "export", "--latest", "--store", str(store), "--output", str(track1)],
    )
    assert exported1.exit_code == 0, exported1.output
    record1 = json.loads(track1.read_text().splitlines()[-1])
    assert "B" in record1["prunable"]
    approved = cli_runner.invoke(
        cli,
        ["approve", "--table", TABLE, "--column", "B", "--reason", "e2e", "--store", str(store)],
    )
    assert approved.exit_code == 0, approved.output
    # Only the observation read fails: this marker is unique to
    # _observed_query in statements.py (the usage and DDL reads do
    # not contain it).
    script.raise_on = "SELECT DISTINCT base.value:objectName"
    script.error_text = "boom"
    scan2 = cli_runner.invoke(cli, scan_args)
    assert scan2.exit_code == 1, scan2.output
    assert "Data-source failures" in scan2.stderr
    assert "recency" in scan2.stderr
    assert "Snowflake query failed: boom" in scan2.stderr
    assert "checkpoint unavailable (checkpoint_query_failed)" in report.read_text()
    assert "Approval revoked" not in scan2.stderr
    track2 = tmp_path / "runs2.jsonl"
    exported2 = cli_runner.invoke(
        cli,
        ["runs", "export", "--latest", "--store", str(store), "--output", str(track2)],
    )
    assert exported2.exit_code == 0, exported2.output
    record2 = json.loads(track2.read_text().splitlines()[-1])
    recency_failures = [f for f in record2["data_source_failures"] if f["check"] == "recency"]
    assert len(recency_failures) == 1
    assert "Snowflake query failed: boom" in recency_failures[0]["cause"]
    assert sorted(record2["no_refresh_columns"]) == ["A", "B"]
    with SqliteStore(str(store)) as store_db:
        rec = store_db.get("snowflake", FQN, "B")
    assert rec is not None and rec.state.value == "approved"
    assert rec.scan_verdict == "prune"


@pytest.mark.parametrize(
    ("marker", "extra"),
    [
        pytest.param("SHOW REPLICATION DATABASES", {}, id="replication-databases"),
        pytest.param("INFORMATION_SCHEMA.SCHEMATA", {}, id="schemata"),
        pytest.param("INFORMATION_SCHEMA.DATABASES", {}, id="databases"),
        pytest.param("SELECT CURRENT_ACCOUNT_NAME", {}, id="session-identity"),
        pytest.param("SHOW REPLICATION GROUPS", {}, id="replication-groups"),
        pytest.param("OBJECT_MODIFIED_BY_DDL:objectName::STRING) LIKE", {}, id="ddl-rows"),
        pytest.param("SELECT OBJECT_MODIFIED_BY_DDL FROM", {}, id="ddl-sentinel"),
        pytest.param("SHOW TABLES", {}, id="show-tables"),
        pytest.param(
            "SHOW DATABASES IN",
            {
                "replication_groups_rows": [
                    (
                        "MY_ACCOUNT1",
                        "RG9",
                        "REPLICATION",
                        False,
                        "XY12345",
                        "MYORG",
                        "DATABASES",
                    )
                ],
                "group_members_rows": {"RG9": [("OTHER_DB",)]},
            },
            id="group-members",
        ),
    ],
)
def test_recency_read_outage_keeps_columns_and_approval(
    tmp_path, monkeypatch, cli_runner, marker, extra
):
    # End to end, per failing read: scan 1 proves B via path 1 and B
    # is approved. Scan 2 fails only the marked recency read: exit 1,
    # one recency data-source failure naming the error, every column
    # kept with no refresh, and the approval still stands. The marked
    # statement must have been executed, so no case passes vacuously.
    # Fails on base with exit 0 and the approval revoked.
    import json

    from store_harness import SqliteStore

    from dataprune.cli.app import cli

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("SNOWFLAKE_DATABASE", raising=False)
    monkeypatch.delenv("SNOWFLAKE_SCHEMA", raising=False)
    script = FakeScript(
        columns=["A", "B"],
        usage_agg_rows=[(FQN, "A", 3)],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        ddl_rows=[
            _ddl_row(
                "ALTER",
                {
                    "columns": [
                        {
                            "objectId": 24586,
                            "objectName": "A",
                            "subOperationType": "ALTER_COLUMN_ALTER_COMMENT",
                        }
                    ]
                },
                ts=_days_ago(5),
            ),
        ],
        created=_days_ago(400),
        last_ddl=_days_ago(5),
        **extra,
    )
    made: list = []
    _capturing_fake_from_cli(monkeypatch, script, made)
    config = tmp_path / "snowflake.yml"
    config.write_text(
        "lineage_guard:\n"
        "  enabled: true\n"
        "recency_guard:\n"
        "  min_age_days: 7\n"
        "circuit_breaker:\n"
        "  max_prune_fraction: 1.0\n"
    )
    store = tmp_path / "recs.db"
    report = tmp_path / "report.md"
    scan_args = [
        "scan",
        "--adapter",
        "snowflake",
        "--table",
        TABLE,
        "--config",
        str(config),
        "--no-notify",
        "--store",
        str(store),
        "--output",
        str(report),
        "--max-prune-fraction",
        "1.0",
    ]
    scan1 = cli_runner.invoke(cli, scan_args)
    assert scan1.exit_code == 0, scan1.output
    track1 = tmp_path / "runs1.jsonl"
    exported1 = cli_runner.invoke(
        cli,
        ["runs", "export", "--latest", "--store", str(store), "--output", str(track1)],
    )
    assert exported1.exit_code == 0, exported1.output
    record1 = json.loads(track1.read_text().splitlines()[-1])
    assert "B" in record1["prunable"]
    approved = cli_runner.invoke(
        cli,
        ["approve", "--table", TABLE, "--column", "B", "--reason", "e2e", "--store", str(store)],
    )
    assert approved.exit_code == 0, approved.output
    script.raise_on = marker
    script.error_text = "boom"
    scan2 = cli_runner.invoke(cli, scan_args)
    assert scan2.exit_code == 1, scan2.output
    assert "Data-source failures" in scan2.stderr
    assert "recency" in scan2.stderr
    assert "Snowflake query failed: boom" in scan2.stderr
    assert "checkpoint unavailable (checkpoint_query_failed)" in report.read_text()
    assert "Approval revoked" not in scan2.stderr
    executed = made[-1]._connection.cursor_obj.executed
    assert any(marker in sql for sql in executed)
    track2 = tmp_path / "runs2.jsonl"
    exported2 = cli_runner.invoke(
        cli,
        ["runs", "export", "--latest", "--store", str(store), "--output", str(track2)],
    )
    assert exported2.exit_code == 0, exported2.output
    record2 = json.loads(track2.read_text().splitlines()[-1])
    recency_failures = [f for f in record2["data_source_failures"] if f["check"] == "recency"]
    assert len(recency_failures) == 1
    assert "Snowflake query failed: boom" in recency_failures[0]["cause"]
    assert "B" in record2["no_refresh_columns"]
    with SqliteStore(str(store)) as store_db:
        rec = store_db.get("snowflake", FQN, "B")
    assert rec is not None and rec.state.value == "approved"
    assert rec.scan_verdict == "prune"


def test_ddl_history_only_failure_still_proves_old_observations():
    # Pin, passing on base and head: with only the DDL history
    # unreadable (the observation read succeeds), old observations
    # still prove, and no data-source failure is recorded. The NULL
    # LAST_DDL skips the shortcut so path 1 decides with the failed
    # consult; a real old LAST_DDL would shortcut-prove without
    # reading DDL history at all.
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        raise_on="OBJECT_MODIFIED_BY_DDL",
        error_text="boom",
        created=_days_ago(400),
        last_ddl_is_null=True,
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == {"A", "B"}
    assert result.warning is None
    executed = adapter._connection.cursor_obj.executed
    assert any("OBJECT_MODIFIED_BY_DDL" in s for s in executed)


def test_container_lag_lookup_uses_stored_parts(monkeypatch):
    # The lag guard holds stored parts already: the SCHEMATA /
    # DATABASES lookups must use them exactly as stored — no
    # dotted-string round-trip. A quoted-lowercase schema stays
    # lowercase, a dotted schema stays one part, and a
    # mixed-case database keeps its case in the FROM clause and
    # the bound param.
    from types import SimpleNamespace

    old = _days_ago(400)

    def _seen(db, sch):
        adapter = _adapter(FakeScript())
        seen: list[tuple[str, tuple]] = []
        monkeypatch.setattr(
            adapter,
            "_access_rows",
            lambda sql, params: seen.append((sql, tuple(params))) or [(old, old)],
        )
        assert adapter._container_lag_reason(SimpleNamespace(db=db, sch=sch)) is None
        return seen

    seen = _seen("DATAPRUNE_DEMO", "demo_lc")
    assert seen[0][1] == ("demo_lc",), seen
    assert "INFORMATION_SCHEMA.SCHEMATA" in seen[0][0]
    seen = _seen("DATAPRUNE_DEMO", "A.B")
    assert seen[0][1] == ("A.B",), seen
    assert "INFORMATION_SCHEMA.SCHEMATA" in seen[0][0]
    seen = _seen("DemoDb", "DEMO")
    assert seen[0][0].startswith(
        'SELECT CREATED, LAST_ALTERED FROM "DemoDb".INFORMATION_SCHEMA.SCHEMATA'
    ), seen
    assert seen[0][1] == ("DEMO",), seen
    assert seen[1][0].startswith(
        'SELECT CREATED, LAST_ALTERED FROM "DemoDb".INFORMATION_SCHEMA.DATABASES'
    ), seen
    assert seen[1][1] == ("DemoDb",), seen


def test_quoted_lowercase_schema_is_unprovable():
    # The table lives in quoted-lowercase "demo_lc". The lag
    # lookup finds the exact stored demo_lc row (no lag veto),
    # but the quoted-name rule vetoes: DDL for quoted containers
    # may go unlogged, so a rename or swap can't be ruled out.
    table = 'DATAPRUNE_DEMO."demo_lc".WIDE_EVENTS'
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[],
        ddl_rows=[],
        container_missing={("SCHEMA", "DATAPRUNE_DEMO.DEMO_LC")},
        created=_days_ago(400),
        last_ddl=_days_ago(400),
    )
    result = _checkpoint(_adapter(script, table=table), table, 90)
    assert result.status == "ok"
    assert result.columns == set(), result
    assert "needs quoting" in result.unproven_reasons["A"], result


def test_quoted_mixed_case_database_is_unprovable():
    # A mixed-case stored database ("DemoDb") needs quoting, so
    # the table is unprovable even though the container is present
    # under its exact stored name with an old LAST_ALTERED.
    table = '"DemoDb".DEMO.WIDE_EVENTS'
    old = _days_ago(400)
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[],
        ddl_rows=[],
        container_last_altered={
            ("SCHEMA", "DemoDb.DEMO"): old,
            ("DATABASE", "DemoDb"): old,
        },
        container_missing={("SCHEMA", "DEMODB.DEMO"), ("DATABASE", "DEMODB")},
        created=_days_ago(400),
        last_ddl=_days_ago(400),
    )
    result = _checkpoint(_adapter(script, table=table), table, 90)
    assert result.status == "ok"
    assert result.columns == set(), result
    assert "needs quoting" in result.unproven_reasons["A"], result


def test_quoted_dotted_schema_is_unprovable():
    # A dotted stored schema ("A.B") is one stored part, present
    # under its exact stored name with an old LAST_ALTERED. The
    # lag lookup reads it exactly, but the name needs quoting, so
    # the table is unprovable.
    table = 'DATAPRUNE_DEMO."A.B".WIDE_EVENTS'
    old = _days_ago(400)
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[],
        ddl_rows=[],
        container_last_altered={
            ("SCHEMA", "DATAPRUNE_DEMO.A.B"): old,
            ("DATABASE", "DATAPRUNE_DEMO"): old,
        },
        created=_days_ago(400),
        last_ddl=_days_ago(400),
    )
    result = _checkpoint(_adapter(script, table=table), table, 90)
    assert result.status == "ok"
    assert result.columns == set(), result
    assert "needs quoting" in result.unproven_reasons["A"], result


def test_lag_lookup_quoted_lowercase_schema_proves_with_quoted_rule_off(monkeypatch):
    # With the quoted-name rule lifted, the lag lookup for a
    # quoted-lowercase schema reads the exact stored row: no lag
    # veto, and the table proves. This pins the lag lookup itself,
    # independent of the quoted-name policy.
    monkeypatch.setattr(
        "dataprune.adapters.snowflake.recency._QUOTED_CONTAINERS_FAIL_CLOSED", False
    )
    table = 'DATAPRUNE_DEMO."demo_lc".WIDE_EVENTS'
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[],
        ddl_rows=[],
        container_missing={("SCHEMA", "DATAPRUNE_DEMO.DEMO_LC")},
        created=_days_ago(400),
        last_ddl=_days_ago(400),
    )
    result = _checkpoint(_adapter(script, table=table), table, 90)
    assert result.status == "ok"
    assert result.columns == {"A", "B"}, result


def test_lag_lookup_mixed_case_database_proves_with_quoted_rule_off(monkeypatch):
    # With the quoted-name rule lifted, a mixed-case stored
    # database present under its exact stored name with an old
    # LAST_ALTERED gets no lag veto: the table proves.
    monkeypatch.setattr(
        "dataprune.adapters.snowflake.recency._QUOTED_CONTAINERS_FAIL_CLOSED", False
    )
    table = '"DemoDb".DEMO.WIDE_EVENTS'
    old = _days_ago(400)
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[],
        ddl_rows=[],
        container_last_altered={
            ("SCHEMA", "DemoDb.DEMO"): old,
            ("DATABASE", "DemoDb"): old,
        },
        container_missing={("SCHEMA", "DEMODB.DEMO"), ("DATABASE", "DEMODB")},
        created=_days_ago(400),
        last_ddl=_days_ago(400),
    )
    result = _checkpoint(_adapter(script, table=table), table, 90)
    assert result.status == "ok"
    assert result.columns == {"A", "B"}, result


def test_lag_lookup_dotted_schema_proves_with_quoted_rule_off(monkeypatch):
    # With the quoted-name rule lifted, a dotted stored schema
    # present under its exact stored name with an old LAST_ALTERED
    # gets no lag veto: the table proves.
    monkeypatch.setattr(
        "dataprune.adapters.snowflake.recency._QUOTED_CONTAINERS_FAIL_CLOSED", False
    )
    table = 'DATAPRUNE_DEMO."A.B".WIDE_EVENTS'
    old = _days_ago(400)
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[],
        ddl_rows=[],
        container_last_altered={
            ("SCHEMA", "DATAPRUNE_DEMO.A.B"): old,
            ("DATABASE", "DATAPRUNE_DEMO"): old,
        },
        created=_days_ago(400),
        last_ddl=_days_ago(400),
    )
    result = _checkpoint(_adapter(script, table=table), table, 90)
    assert result.status == "ok"
    assert result.columns == {"A", "B"}, result


def test_quoted_schema_named_schema_is_unprovable():
    # A schema literally named SCHEMA is a reserved keyword, so it
    # needs quoting to be referenced: unprovable on both paths.
    table = 'DATAPRUNE_DEMO."SCHEMA".WIDE_EVENTS'
    script = FakeScript(
        columns=["A"],
        observed_rows=[],
        ddl_rows=[],
        created=_days_ago(400),
        last_ddl=_days_ago(400),
    )
    result = _checkpoint(_adapter(script, table=table), table, 90)
    assert result.status == "ok"
    assert result.columns == set(), result
    assert "needs quoting" in result.unproven_reasons["A"], result


def test_quoted_uppercase_schema_stored_plain_proves():
    # A quoted-uppercase schema is stored as DEMO, a plain
    # identifier: the quoted-name rule does not veto it.
    table = 'DATAPRUNE_DEMO."DEMO".WIDE_EVENTS'
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[],
        ddl_rows=[],
        created=_days_ago(400),
        last_ddl=_days_ago(400),
    )
    result = _checkpoint(_adapter(script, table=table), table, 90)
    assert result.status == "ok"
    assert result.columns == {"A", "B"}, result


def test_unlogged_container_swap_is_unprovable_on_both_paths():
    # No DDL records at all, but the schema's LAST_ALTERED moved
    # yesterday while CREATED is old: the container may have been
    # swapped without a logged record. The shortcut is denied and
    # path 1 vetoes, so no column proves on either path.
    script = FakeScript(
        columns=["A", "B", "C", "D"],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        ddl_rows=[],
        container_created={("SCHEMA", "DATAPRUNE_DEMO.DEMO"): _days_ago(400)},
        container_last_altered={("SCHEMA", "DATAPRUNE_DEMO.DEMO"): _days_ago(1)},
        created=_days_ago(400),
        last_ddl=_days_ago(400),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == set(), result
    assert "altered" in result.unproven_reasons["A"], result
    assert "altered" in result.unproven_reasons["C"], result


def test_unlogged_database_swap_is_unprovable():
    # The database side triggers the same guard.
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        ddl_rows=[],
        container_created={("DATABASE", "DATAPRUNE_DEMO"): _days_ago(400)},
        container_last_altered={("DATABASE", "DATAPRUNE_DEMO"): _days_ago(1)},
        created=_days_ago(400),
        last_ddl=_days_ago(400),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == set(), result
    assert "altered" in result.unproven_reasons["A"], result
    assert "database" in result.unproven_reasons["A"], result


def test_container_altered_guard_missing_created_with_recent_last_altered():
    # CREATED unreadable but LAST_ALTERED 2 days ago: the guard
    # cannot tell a fresh container from an altered one, so it
    # fails closed.
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        ddl_rows=[],
        container_last_altered={("SCHEMA", "DATAPRUNE_DEMO.DEMO"): _days_ago(2)},
        created=_days_ago(400),
        last_ddl=_days_ago(10),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 7)
    assert result.status == "ok"
    assert result.columns == set(), result
    assert "CREATED could not be read" in result.unproven_reasons["A"], result


def test_container_altered_outside_lookback_is_unchanged():
    # LAST_ALTERED 100 days ago is outside the 90-day lookback:
    # no veto; the table proves as before.
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[],
        ddl_rows=[],
        container_created={("SCHEMA", "DATAPRUNE_DEMO.DEMO"): _days_ago(400)},
        container_last_altered={("SCHEMA", "DATAPRUNE_DEMO.DEMO"): _days_ago(100)},
        created=_days_ago(400),
        last_ddl=_days_ago(400),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == {"A", "B"}, result


def test_container_altered_within_threshold_is_unchanged():
    # LAST_ALTERED 3 seconds after CREATED is within the 5-second
    # threshold (the live demo shape): no veto, and the demo still
    # proves all four columns.
    from datetime import timedelta

    created_ts = _days_ago(10)
    script = FakeScript(
        columns=["A", "B", "C", "D"],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        ddl_rows=[
            _container_row(
                "CREATE",
                {"creationMode": "CREATE"},
                "DATAPRUNE_DEMO.DEMO",
                _days_ago(10),
                "SCHEMA",
            ),
        ],
        container_created={("SCHEMA", "DATAPRUNE_DEMO.DEMO"): created_ts},
        container_last_altered={
            ("SCHEMA", "DATAPRUNE_DEMO.DEMO"): created_ts + timedelta(seconds=3)
        },
        created=_days_ago(9),
        last_ddl=_days_ago(9),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 7)
    assert result.status == "ok"
    assert result.columns == {"A", "B", "C", "D"}, result


def test_window_check_skips_quoted_column_names():
    # A never-read column whose stored name needs quoting is not
    # proven via the window-check: it falls through to path 1,
    # which never proves a never-read column.
    script = FakeScript(
        columns=["A", "Quoted"],
        observed_rows=[],
        ddl_rows=[],
        created=_days_ago(400),
        last_ddl=_days_ago(10),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 7)
    assert result.status == "ok"
    assert result.columns == set(), result
    assert "needs quoting" in result.unproven_reasons["A"], result


def test_window_check_skips_quoted_table_name():
    # A table whose stored name needs quoting is not proven via
    # the window-check either.
    table = 'DATAPRUNE_DEMO.DEMO."MixedCase"'
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[],
        ddl_rows=[],
        created=_days_ago(400),
        last_ddl=_days_ago(10),
    )
    adapter = _adapter(script, table=table)
    result = _checkpoint(adapter, table, 7)
    assert result.status == "ok"
    assert result.columns == set(), result
    assert "needs quoting" in result.unproven_reasons["A"], result


def test_quoted_reserved_keyword_schema_is_unprovable():
    # A schema named ORDER (a reserved keyword) needs quoting to
    # be referenced, so the table is unprovable.
    table = 'DATAPRUNE_DEMO."ORDER".WIDE_EVENTS'
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[],
        ddl_rows=[],
        created=_days_ago(400),
        last_ddl=_days_ago(400),
    )
    result = _checkpoint(_adapter(script, table=table), table, 90)
    assert result.status == "ok"
    assert result.columns == set(), result
    assert "needs quoting" in result.unproven_reasons["A"], result


def test_fake_container_times_default_only_for_scenario_table_containers():
    # The default 400-day row is served only to the scenario
    # table's own exact containers; any other name returns no
    # row, so a wrong-cased lookup cannot read as the scenario
    # table's container. Explicitly configured rows are still
    # served for any container.
    script = FakeScript(container_last_altered={("SCHEMA", "OTHER_DB.S"): _days_ago(10)})
    assert len(fake_container_times(script, ("SCHEMA", "DATAPRUNE_DEMO.DEMO"))) == 1
    assert len(fake_container_times(script, ("DATABASE", "DATAPRUNE_DEMO"))) == 1
    assert fake_container_times(script, ("SCHEMA", "DATAPRUNE_DEMO.DEMO_LC")) == []
    assert fake_container_times(script, ("SCHEMA", "DATAPRUNE_DEMO.demo")) == []
    assert fake_container_times(script, ("DATABASE", "OTHER_DB")) == []
    assert len(fake_container_times(script, ("SCHEMA", "OTHER_DB.S"))) == 1
    assert (
        len(
            fake_container_times(
                script,
                ("SCHEMA", "DATAPRUNE_DEMO.demo_lc"),
                'DATAPRUNE_DEMO."demo_lc".WIDE_EVENTS',
            )
        )
        == 1
    )
    assert (
        fake_container_times(
            script,
            ("SCHEMA", "DATAPRUNE_DEMO.DEMO_LC"),
            'DATAPRUNE_DEMO."demo_lc".WIDE_EVENTS',
        )
        == []
    )


def test_second_table_in_other_database_proves_when_first_is_vetoed():
    # One adapter scanning two tables: the first table's schema
    # has a swap break and is vetoed, but the second table, in
    # another database, still proves. Its containers are scenario
    # containers because the adapter looked the table up through
    # the TABLES query, so the fake serves them the default row
    # instead of vetoing the second table for a missing row.
    # The container DDL read still runs only once per scan.
    rows = [
        _ddl_row(
            "ALTER",
            {"swapTargetName": "DATAPRUNE_DEMO.DEMO_BLUE"},
            object_name="DATAPRUNE_DEMO.DEMO",
            ts=_days_ago(10),
            domain="SCHEMA",
        )
    ]
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[],
        ddl_rows=rows,
        created=_days_ago(400),
        last_ddl=_days_ago(400),
    )
    adapter = _adapter(script)
    other = "OTHER_DB.DEMO.WIDE_EVENTS"
    assert _checkpoint(adapter, TABLE, 90).columns == set()
    assert _checkpoint(adapter, other, 90).columns == {"A", "B"}
    container_queries = [
        sql for sql in adapter._connection.cursor_obj.executed if "IN ('SCHEMA', 'DATABASE')" in sql
    ]
    assert len(container_queries) == 1


def test_is_truncated_table_alter_missing_properties_not_truncated():
    from dataprune.adapters.snowflake.ddl import _is_truncated_table_alter

    assert _is_truncated_table_alter({"objectDomain": "TABLE", "operationType": "ALTER"}) is False
    assert (
        _is_truncated_table_alter(
            {"objectDomain": "TABLE", "operationType": "ALTER", "properties": None}
        )
        is False
    )


def test_is_truncated_table_alter_string_properties_truncated():
    from dataprune.adapters.snowflake.ddl import _is_truncated_table_alter

    assert (
        _is_truncated_table_alter(
            {
                "objectDomain": "TABLE",
                "operationType": "ALTER",
                "properties": "TRUNCATED",
            }
        )
        is True
    )
    assert (
        _is_truncated_table_alter(
            {"objectDomain": "TABLE", "operationType": "ALTER", "properties": 123}
        )
        is True
    )


def test_truncated_alter_missing_properties_proves_in_window():
    # A TABLE ALTER in the usage window with no properties field
    # carries no columns, so it cannot hide a RENAME COLUMN: the
    # columns prove.
    row = (
        _days_ago(20),
        json.dumps(
            {
                "objectDomain": "TABLE",
                "objectName": FQN,
                "operationType": "ALTER",
            }
        ),
    )
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A")],
        ddl_rows=[row],
        created=_days_ago(400),
        last_ddl=_days_ago(20),
    )
    result = _checkpoint(_adapter(script), TABLE, 7)
    assert result.status == "ok"
    assert result.columns == {"A", "B"}, result


def test_truncated_alter_string_properties_poisons_in_window():
    # A TABLE ALTER in the usage window whose properties field is
    # the string "TRUNCATED" may hide a RENAME COLUMN: it poisons.
    row = _ddl_row("ALTER", "TRUNCATED", ts=_days_ago(20))
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A")],
        ddl_rows=[row],
        created=_days_ago(400),
        last_ddl=_days_ago(20),
    )
    result = _checkpoint(_adapter(script), TABLE, 7)
    assert result.status == "ok"
    assert result.columns == set(), result


def test_add_column_post_cutoff_proves_rest():
    # An ADD COLUMN after the cutoff (5d ago, inside the usage
    # window) proves every column except the added one: path 1
    # vetoes D, the other columns prove.
    script = FakeScript(
        columns=["A", "B", "D"],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        ddl_rows=[
            _ddl_row(
                "ALTER",
                {"columns": [{"objectId": 9, "objectName": "D", "subOperationType": "ADD"}]},
                ts=_days_ago(5),
            ),
        ],
        created=_days_ago(400),
        last_ddl=_days_ago(5),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 7)
    assert result.status == "ok"
    assert result.columns == {"A", "B"}, result


def test_column_comment_post_cutoff_touches_only_that_column():
    # A column COMMENT after the cutoff touches only its column:
    # path 1 vetoes A, B proves, and the entry explains LAST_DDL.
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        ddl_rows=[
            _ddl_row(
                "ALTER",
                {
                    "columns": [
                        {
                            "objectId": 24586,
                            "objectName": "A",
                            "subOperationType": "ALTER_COLUMN_ALTER_COMMENT",
                        }
                    ]
                },
                ts=_days_ago(5),
            ),
        ],
        created=_days_ago(400),
        last_ddl=_days_ago(5),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 7)
    assert result.status == "ok"
    assert result.columns == {"B"}, result
    assert "ALTER_COLUMN_ALTER_COMMENT" in result.unproven_reasons["A"], result


def test_column_retype_post_cutoff_touches_only_that_column():
    # A SET DATA TYPE after the cutoff touches only its column.
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        ddl_rows=[
            _ddl_row(
                "ALTER",
                {
                    "columns": [
                        {
                            "dataType": "VARCHAR(100)",
                            "objectId": 27649,
                            "objectName": "B",
                            "subOperationType": "ALTER_COLUMN_ALTER_TYPE",
                        }
                    ]
                },
                ts=_days_ago(5),
            ),
        ],
        created=_days_ago(400),
        last_ddl=_days_ago(5),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 7)
    assert result.status == "ok"
    assert result.columns == {"A"}, result
    assert "ALTER_COLUMN_ALTER_TYPE" in result.unproven_reasons["B"], result


@pytest.mark.parametrize(
    "sub_op",
    [
        "ALTER_COLUMN_SET_NOT_NULL",
        "ALTER_COLUMN_DROP_NOT_NULL",
        "ALTER_COLUMN_SET_DEFAULT",
        "ALTER_COLUMN_DROP_DEFAULT",
    ],
)
def test_column_alter_not_null_default_post_cutoff_touches_only_that_column(sub_op):
    # Live NOT NULL / DEFAULT sub-operations after the cutoff touch
    # only their column: path 1 vetoes A, B proves.
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        ddl_rows=[
            _ddl_row(
                "ALTER",
                {
                    "columns": [
                        {
                            "objectId": 33197,
                            "objectName": "A",
                            "subOperationType": sub_op,
                        }
                    ]
                },
                ts=_days_ago(5),
            ),
        ],
        created=_days_ago(400),
        last_ddl=_days_ago(5),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 7)
    assert result.status == "ok"
    assert result.columns == {"B"}, result
    assert sub_op in result.unproven_reasons["A"], result


def test_pre_cutoff_alter_not_null_default_with_post_cutoff_add_prove():
    # All four NOT NULL / DEFAULT sub-operations before the cutoff,
    # plus a post-cutoff ADD on X: they must not pre-poison, so the
    # at-cutoff gap check still proves the never-touched columns.
    pre_rows = [
        _ddl_row(
            "ALTER",
            {
                "columns": [
                    {
                        "objectId": 33197,
                        "objectName": "A",
                        "subOperationType": sub_op,
                    }
                ]
            },
            ts=_days_ago(100),
        )
        for sub_op in (
            "ALTER_COLUMN_SET_NOT_NULL",
            "ALTER_COLUMN_DROP_NOT_NULL",
            "ALTER_COLUMN_SET_DEFAULT",
            "ALTER_COLUMN_DROP_DEFAULT",
        )
    ]
    script = FakeScript(
        columns=["A", "B", "X"],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        ddl_rows=[
            *pre_rows,
            _ddl_row(
                "ALTER",
                {"columns": [{"objectId": 9, "objectName": "X", "subOperationType": "ADD"}]},
                ts=_days_ago(2),
            ),
        ],
        created=_days_ago(400),
        last_ddl=_days_ago(2),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 7)
    assert result.status == "ok"
    assert result.columns == {"A", "B"}, result


def test_alter_column_rename_without_previous_name_poisons():
    # An ALTER_COLUMN_* sub-operation naming a rename but carrying no
    # previousObjectName has no old name to veto: poison, as unknown
    # sub-operations do.
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        ddl_rows=[
            _ddl_row(
                "ALTER",
                {
                    "columns": [
                        {
                            "objectId": 33197,
                            "objectName": "A",
                            "subOperationType": "ALTER_COLUMN_RENAME",
                        }
                    ]
                },
                ts=_days_ago(5),
            ),
        ],
        created=_days_ago(400),
        last_ddl=_days_ago(5),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 7)
    assert result.status == "ok"
    assert result.columns == set(), result
    assert "unknown DDL sub-operation" in result.unproven_reasons["A"], result


def test_in_window_alter_column_entry_with_previous_name_relabels_and_vetoes():
    # An ALTER_COLUMN_* entry carrying previousObjectName inside the
    # usage window but before the cutoff is rename-class: it relabels
    # to the post-cutoff path and vetoes the new name, as today.
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        ddl_rows=[
            _ddl_row(
                "ALTER",
                {
                    "columns": [
                        {
                            "objectId": 33197,
                            "objectName": "A",
                            "previousObjectName": "A_OLD",
                            "subOperationType": "ALTER_COLUMN_SET_NOT_NULL",
                        }
                    ]
                },
                ts=_days_ago(15),
            ),
        ],
        created=_days_ago(400),
        last_ddl=_days_ago(15),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 7)
    assert result.status == "ok"
    assert result.columns == {"B"}, result
    assert "ALTER_COLUMN_SET_NOT_NULL" in result.unproven_reasons["A"], result


def test_pre_cutoff_comment_and_retype_with_post_cutoff_change_prove():
    # LAST_DDL matches the post-cutoff change (2 days ago): the
    # pre-cutoff COMMENT (20 days) and retype (15 days) entries must
    # not pre-poison, so the at-cutoff gap closes and the observed
    # columns prove.
    pre_comment = _ddl_row(
        "ALTER",
        {
            "columns": [
                {
                    "objectId": 24586,
                    "objectName": "A",
                    "subOperationType": "ALTER_COLUMN_ALTER_COMMENT",
                }
            ]
        },
        ts=_days_ago(20),
    )
    pre_retype = _ddl_row(
        "ALTER",
        {
            "columns": [
                {
                    "dataType": "VARCHAR(100)",
                    "objectId": 27649,
                    "objectName": "B",
                    "subOperationType": "ALTER_COLUMN_ALTER_TYPE",
                }
            ]
        },
        ts=_days_ago(15),
    )
    post_add = _ddl_row(
        "ALTER",
        {"columns": [{"objectId": 9, "objectName": "X", "subOperationType": "ADD"}]},
        ts=_days_ago(2),
    )
    script = FakeScript(
        columns=["A", "B", "X"],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        ddl_rows=[pre_comment, pre_retype, post_add],
        created=_days_ago(400),
        last_ddl=_days_ago(2),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 7)
    assert result.status == "ok"
    assert result.columns == {"A", "B"}, result


def test_unknown_column_sub_operation_still_poisons():
    # Any other unknown sub-operation still poisons the whole table.
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        ddl_rows=[
            _ddl_row(
                "ALTER",
                {
                    "columns": [
                        {
                            "objectId": 1,
                            "objectName": "A",
                            "subOperationType": "SOMETHING_ELSE",
                        }
                    ]
                },
                ts=_days_ago(5),
            ),
        ],
        created=_days_ago(400),
        last_ddl=_days_ago(5),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 7)
    assert result.status == "ok"
    assert result.columns == set(), result
    assert "unknown DDL sub-operation" in result.unproven_reasons["A"], result


def test_live_demo_never_altered_proves_via_rules_3_and_1():
    # Live demo scenario: WIDE_EVENTS never altered
    # (CREATED = LAST_DDL 10d ago), seed container CREATEs just
    # before the table (rule 3: table born after the row), plus a
    # later verified no-op (rule 1: container CREATED predates the
    # row). All columns prove, with rules 3 and 1 running in the
    # shortcut's container check.
    from datetime import timedelta

    row1_ts = _days_ago(11)
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[],
        ddl_rows=[
            _container_row(
                "CREATE",
                {"creationMode": "CREATE"},
                "DATAPRUNE_DEMO.DEMO",
                row1_ts,
                "SCHEMA",
            ),
            _container_row(
                "CREATE",
                {"creationMode": "CREATE"},
                "DATAPRUNE_DEMO.DEMO",
                _days_ago(5),
                "SCHEMA",
            ),
        ],
        container_created={("SCHEMA", "DATAPRUNE_DEMO.DEMO"): row1_ts - timedelta(seconds=30)},
        created=_days_ago(10),
        last_ddl=_days_ago(10),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 7)
    assert result.status == "ok"
    assert result.columns == {"A", "B"}, result


def test_ddl_scoped_sentinel_probe_cached_once_per_scan():
    # Two shortcut calls on one adapter issue one scoped probe.
    adapter = _adapter(FakeScript())
    _checkpoint(adapter, TABLE, 90)
    _checkpoint(adapter, TABLE, 90)
    probes = [
        sql
        for sql in adapter._connection.cursor_obj.executed
        if "OBJECT_MODIFIED_BY_DDL" in sql and "objectId::STRING" in sql
    ]
    assert len(probes) == 1
    assert "IN ('SCHEMA','DATABASE','TRUNCATED')" in probes[0]


def test_unreadable_swap_target_from_other_schema():
    # A swap issued from another schema whose target value
    # is unreadable (non-string) must poison every table (fail
    # closed), not be keyed only by its readable names.
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        ddl_rows=[
            _mask_ddl_row(),
            _container_row(
                "ALTER",
                {"swapTargetName": {"value": 123}},
                "OTHER_DB.S1",
                _days_ago(10),
                "SCHEMA",
            ),
        ],
        created=_days_ago(400),
        last_ddl=_days_ago(10),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == set(), result


def test_null_rename_target_from_other_schema():
    # An unreadable rename target: properties.objectName
    # present but JSON null must break (fail closed), not read as
    # a property change.
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        ddl_rows=[
            _mask_ddl_row(),
            _container_row(
                "ALTER",
                {"objectName": None},
                "OTHER_DB.S1",
                _days_ago(10),
                "SCHEMA",
            ),
        ],
        created=_days_ago(400),
        last_ddl=_days_ago(10),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == set(), result


def test_unreadable_creation_mode_breaks():
    # Rule 2: a present-but-unreadable creationMode (here the
    # number 7) counts as non-plain and breaks; it must not reach
    # rule 1 as "missing".
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        ddl_rows=[
            _mask_ddl_row(),
            _container_row(
                "CREATE",
                {"creationMode": 7},
                "DATAPRUNE_DEMO.DEMO",
                _days_ago(5),
                "SCHEMA",
            ),
        ],
        created=_days_ago(400),
        last_ddl=_days_ago(10),
        container_created={("SCHEMA", "DATAPRUNE_DEMO.DEMO"): _days_ago(400)},
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == set(), result


def test_case_variant_schemas_lookup_not_verified(monkeypatch):
    # More than one CREATED row (case-variant schemas
    # DEMO and "demo") means NOT verified; rows[0] may be another
    # schema's CREATED.
    adapter = _adapter(FakeScript())
    monkeypatch.setattr(
        adapter,
        "_access_rows",
        lambda sql, params: [(_days_ago(400),), (_days_ago(1),)],
    )
    assert adapter._container_created("SCHEMA", 'DATAPRUNE_DEMO."demo"') is None


def test_quoted_db_with_embedded_quote_sql(monkeypatch):
    # The SCHEMATA database identifier is built with
    # _quote_identifier, so "A""B" renders escaped.
    adapter = _adapter(FakeScript())
    calls: list[str] = []
    monkeypatch.setattr(adapter, "_access_rows", lambda sql, params: calls.append(sql) or [])
    adapter._container_created("SCHEMA", '"A""B".S')
    assert calls and calls[0].startswith(
        'SELECT CREATED, LAST_ALTERED FROM "A""B".INFORMATION_SCHEMA'
    ), calls


def test_flag_true_closes_clone_kept_created(monkeypatch):
    # With _REQUIRE_RULE3_FOR_VERIFIED_NOOP, a verified no-op
    # that is not also rule 3 (table born inside the container)
    # breaks: the clone that kept the source's CREATED no longer
    # reads as a no-op.
    monkeypatch.setattr("dataprune.adapters.snowflake.ddl._REQUIRE_RULE3_FOR_VERIFIED_NOOP", True)
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        ddl_rows=[
            _container_row(
                "CREATE", {"creationMode": "CREATE"}, "DATAPRUNE_DEMO.DEMO", _days_ago(5), "SCHEMA"
            ),
        ],
        created=_days_ago(400),
        last_ddl=_days_ago(400),
        container_created={("SCHEMA", "DATAPRUNE_DEMO.DEMO"): _days_ago(400)},
    )
    assert _checkpoint(_adapter(script), TABLE, 90).columns == set()


def test_flag_true_shortcut_table_born_after_create_still_proves(monkeypatch):
    # With the flag on, a table born after the CREATE row still
    # proves on the shortcut path (rule 3 is satisfied).
    monkeypatch.setattr("dataprune.adapters.snowflake.ddl._REQUIRE_RULE3_FOR_VERIFIED_NOOP", True)
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[],
        ddl_rows=[
            _container_row(
                "CREATE",
                {"creationMode": "CREATE"},
                "DATAPRUNE_DEMO.DEMO",
                _days_ago(200),
                "SCHEMA",
            ),
        ],
        created=_days_ago(150),
        last_ddl=_days_ago(150),
        container_created={("SCHEMA", "DATAPRUNE_DEMO.DEMO"): _days_ago(400)},
    )
    assert _checkpoint(_adapter(script), TABLE, 90).columns == {"A", "B"}


def test_flag_true_consult_verified_noop_breaks(monkeypatch):
    # With the flag on, the consult never verifies a no-op (it
    # passes no table_created), so every CREATE in the window
    # breaks on path 1.
    monkeypatch.setattr("dataprune.adapters.snowflake.ddl._REQUIRE_RULE3_FOR_VERIFIED_NOOP", True)
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        ddl_rows=[
            _mask_ddl_row(),
            _container_row(
                "CREATE", {"creationMode": "CREATE"}, "DATAPRUNE_DEMO.DEMO", _days_ago(5), "SCHEMA"
            ),
        ],
        created=_days_ago(400),
        last_ddl=_days_ago(10),
        container_created={("SCHEMA", "DATAPRUNE_DEMO.DEMO"): _days_ago(400)},
    )
    assert _checkpoint(_adapter(script), TABLE, 90).columns == set()


def test_allowlist_flip_moves_noop_to_verified(monkeypatch):
    # Adding CREATE_IF_NOT_EXISTS to the allowlist moves such a
    # no-op from break to verified (rule 1 still checks CREATED).
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        ddl_rows=[
            _container_row(
                "CREATE",
                {"creationMode": "CREATE_IF_NOT_EXISTS"},
                "DATAPRUNE_DEMO.DEMO",
                _days_ago(5),
                "SCHEMA",
            ),
        ],
        created=_days_ago(400),
        last_ddl=_days_ago(400),
        container_created={("SCHEMA", "DATAPRUNE_DEMO.DEMO"): _days_ago(400)},
    )
    assert _checkpoint(_adapter(script), TABLE, 90).columns == set()
    monkeypatch.setattr(
        "dataprune.adapters.snowflake.ddl._CREATE_NOOP_CREATION_MODES",
        frozenset({"CREATE", "CREATE_IF_NOT_EXISTS"}),
    )
    script2 = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        ddl_rows=[
            _container_row(
                "CREATE",
                {"creationMode": "CREATE_IF_NOT_EXISTS"},
                "DATAPRUNE_DEMO.DEMO",
                _days_ago(5),
                "SCHEMA",
            ),
        ],
        created=_days_ago(400),
        last_ddl=_days_ago(400),
        container_created={("SCHEMA", "DATAPRUNE_DEMO.DEMO"): _days_ago(400)},
    )
    assert _checkpoint(_adapter(script2), TABLE, 90).columns == {"A", "B"}


def test_lowercase_allowlist_entry_is_dead(monkeypatch):
    # A lowercase allowlist entry never matches: the record's
    # value is upper-cased before comparison, so the no-op
    # still breaks. (The module asserts entries are uppercase.)
    monkeypatch.setattr(
        "dataprune.adapters.snowflake.ddl._CREATE_NOOP_CREATION_MODES",
        frozenset({"CREATE", "create_if_not_exists"}),
    )
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        ddl_rows=[
            _container_row(
                "CREATE",
                {"creationMode": "create_if_not_exists"},
                "DATAPRUNE_DEMO.DEMO",
                _days_ago(5),
                "SCHEMA",
            ),
        ],
        created=_days_ago(400),
        last_ddl=_days_ago(400),
        container_created={("SCHEMA", "DATAPRUNE_DEMO.DEMO"): _days_ago(400)},
    )
    assert _checkpoint(_adapter(script), TABLE, 90).columns == set()


def test_top_level_creation_mode_clone_breaks():
    # Rule 2 reads creationMode (and source markers) from
    # BOTH the record's top level and properties. A top-level
    # creationMode of CLONE breaks, even with empty properties.
    row = (
        _days_ago(5),
        json.dumps(
            {
                "objectDomain": "SCHEMA",
                "objectName": "DATAPRUNE_DEMO.DEMO",
                "operationType": "CREATE",
                "creationMode": "CLONE",
                "properties": {},
            }
        ),
    )
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        ddl_rows=[row],
        created=_days_ago(400),
        last_ddl=_days_ago(400),
        container_created={("SCHEMA", "DATAPRUNE_DEMO.DEMO"): _days_ago(400)},
    )
    result = _checkpoint(_adapter(script), TABLE, 90)
    assert result.status == "ok"
    assert result.columns == set(), result


def test_case_only_container_rename_counts():
    # A case-only container rename (quoted "demo" -> unquoted
    # DEMO) counts as a rename: names compare in stored form
    # (quoted verbatim, unquoted upper-cased), not upper-folded.
    row = _ddl_row(
        "ALTER",
        {"objectName": "DATAPRUNE_DEMO.DEMO"},
        object_name='DATAPRUNE_DEMO."demo"',
        ts=_days_ago(20),
        domain="SCHEMA",
    )
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[],
        ddl_rows=[row],
        created=_days_ago(400),
        last_ddl=_days_ago(400),
    )
    result = _checkpoint(_adapter(script), TABLE, 90)
    assert result.status == "ok"
    assert result.columns == set(), result


def test_unit_fake_table_like_filter_drops_unmatched_names():
    # The unit fake emulates the TABLE read's LIKE name filters:
    # a row whose names cannot match (a non-string objectName, no
    # property targets) never reaches the consult.
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        ddl_rows=[
            _mask_ddl_row(),
            (
                _days_ago(10),
                json.dumps(
                    {
                        "objectDomain": "TABLE",
                        "objectName": 123,
                        "operationType": "ALTER",
                        "properties": {},
                    }
                ),
            ),
        ],
        created=_days_ago(400),
        last_ddl=_days_ago(10),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == {"A", "B"}, result


def test_fake_pyformat_mismatch_raises():
    # The driver interpolates pyformat params client-side.
    cursor = FakeCursor(FakeScript())
    with pytest.raises(AssertionError, match="pyformat mismatch"):
        cursor.execute("SELECT 1", ("x",))


def test_show_statements_reject_typos():
    # SHOWs are validated against their family's template.
    from snowflake_semantic_fake import ProgrammingError

    for good in (
        'SHOW TABLES LIKE \'A\' IN SCHEMA "A"."B"',
        'SHOW GRANTS ON TABLE "A"."B"."C"',
        "SHOW REPLICATION DATABASES LIKE 'A'",
        "SHOW REPLICATION GROUPS",
        'SHOW DATABASES IN REPLICATION GROUP "G"',
        'SHOW DATABASES IN FAILOVER GROUP "G"',
    ):
        check_show_statements(good)
    with pytest.raises(ProgrammingError, match="does not match"):
        check_show_statements('SHOW GRANTZ ON TABLE "A"."B"."C"')
    with pytest.raises(ProgrammingError, match="unterminated"):
        check_show_statements('SHOW GRANTS ON TABLE "A"."B"."C')


def test_undatable_container_row_in_shortcut():
    # An undatable container row counts as inside the lookback
    # (the consult treats undatable rows as post-cutoff).
    row = (
        "not-a-timestamp",
        json.dumps(
            {
                "objectDomain": "SCHEMA",
                "objectName": "DATAPRUNE_DEMO.DEMO",
                "operationType": "ALTER",
                "properties": {"swapTargetName": "DATAPRUNE_DEMO.DEMO_BLUE"},
            }
        ),
    )
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[],
        ddl_rows=[row],
        created=_days_ago(400),
        last_ddl=_days_ago(400),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == set()


def test_truncated_container_row_in_shortcut():
    # A container rename whose top-level name is TRUNCATED, with
    # the scoped container-domain sentinel present: the shortcut
    # honors the sentinel instead of proving without history.
    row = _ddl_row(
        "ALTER",
        {"objectName": "DATAPRUNE_DEMO.DEMO_OLD"},
        object_name="TRUNCATED",
        ts=_days_ago(10),
        domain="SCHEMA",
    )
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        ddl_rows=[row],
        ddl_sentinel_rows=[('{"objectName": "TRUNCATED", "objectDomain": "SCHEMA"}',)],
        created=_days_ago(400),
        last_ddl=_days_ago(400),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == set()
    assert "truncat" in result.unproven_reasons["A"].lower()


def test_usage_window_cap_days_matches_guard():
    # The shortcut window uses max(min_age_days, 30) where 30 is
    # the usage guard's window_days cap: pin the constant to the
    # guard's `le`, so a cap change can't silently narrow the window.
    import annotated_types

    from dataprune.adapters.snowflake.ddl import _USAGE_WINDOW_CAP_DAYS
    from dataprune.core.guards.usage import UsageGuardConfig

    field = UsageGuardConfig.model_fields["window_days"]
    le = [m for m in field.metadata if isinstance(m, annotated_types.Le)]
    assert len(le) == 1
    assert le[0].le == _USAGE_WINDOW_CAP_DAYS


def test_create_rule_verified_noop_is_not_a_break():
    # Rule 1: the container's current CREATED (200d) predates the
    # CREATE row (50d), so the container already existed: not a break.
    # Rule 3 does not apply (the table predates the row).
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[],
        ddl_rows=[
            _container_row("CREATE", {}, "DATAPRUNE_DEMO.DEMO", _days_ago(50), "SCHEMA"),
        ],
        container_created={("SCHEMA", "DATAPRUNE_DEMO.DEMO"): _days_ago(200)},
        created=_days_ago(100),
        last_ddl=_days_ago(100),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == {"A", "B"}


def test_shortcut_container_create_epoch_zero_unproven():
    # A container CREATE row dated epoch 0 is a placeholder, not a
    # real time: it must not count as old on the shortcut path, so
    # the table does not prove (no PRUNE).
    from datetime import datetime

    epoch = datetime(1970, 1, 1, tzinfo=UTC)
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[],
        ddl_rows=[
            _container_row("CREATE", {}, "DATAPRUNE_DEMO.DEMO", epoch, "SCHEMA"),
        ],
        container_created={("SCHEMA", "DATAPRUNE_DEMO.DEMO"): _days_ago(200)},
        created=_days_ago(400),
        last_ddl=_days_ago(400),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == set(), result


def test_observed_cutoff_container_create_epoch_zero_unproven():
    # Observed-at-cutoff path: A and B observed at the cutoff, plus
    # a CREATE OR REPLACE SCHEMA row dated epoch 0. The pre-floor
    # date reads as undatable, so the table does not prove.
    from datetime import datetime

    epoch = datetime(1970, 1, 1, tzinfo=UTC)
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        ddl_rows=[
            _container_row(
                "CREATE",
                {"creationMode": "CREATE_OR_REPLACE"},
                "DATAPRUNE_DEMO.DEMO",
                epoch,
                "SCHEMA",
            ),
        ],
        container_created={("SCHEMA", "DATAPRUNE_DEMO.DEMO"): _days_ago(3)},
        created=_days_ago(400),
        last_ddl=_days_ago(400),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == set(), result


def test_consult_container_create_year_one_unproven():
    # A year-1 CREATE row on the consult path: the pre-floor date
    # reads as undatable, so the row breaks instead of underflowing
    # the rule-1 margin subtraction. The recent last_ddl routes the
    # consult through the window check; the old created avoids the
    # young-table veto, so the row decides the outcome.
    from datetime import datetime

    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[],
        ddl_rows=[
            _container_row(
                "CREATE",
                {},
                "DATAPRUNE_DEMO.DEMO",
                datetime(1, 1, 1, tzinfo=UTC),
                "SCHEMA",
            ),
        ],
        container_created={("SCHEMA", "DATAPRUNE_DEMO.DEMO"): _days_ago(200)},
        created=_days_ago(400),
        last_ddl=_days_ago(10),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 7)
    assert result.status == "ok"
    assert result.columns == set(), result


def test_table_undrop_epoch_zero_unproven():
    # A TABLE UNDROP row dated epoch 0 reads as undatable in the
    # main DDL loop, so it poisons instead of being filed as old.
    # The recent last_ddl routes the consult through the window
    # check; the old created avoids the young-table veto, and the
    # observed columns prove only when the row is ignored.
    from datetime import datetime

    epoch = datetime(1970, 1, 1, tzinfo=UTC)
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        ddl_rows=[_ddl_row("UNDROP", {}, ts=epoch)],
        container_created={("SCHEMA", "DATAPRUNE_DEMO.DEMO"): _days_ago(4 / 24)},
        container_last_altered={("SCHEMA", "DATAPRUNE_DEMO.DEMO"): _days_ago(4 / 24)},
        created=_days_ago(400),
        last_ddl=_days_ago(10),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 7)
    assert result.status == "ok"
    assert result.columns == set(), result


def test_table_rename_column_epoch_zero_unproven():
    # A TABLE RENAME COLUMN row dated epoch 0 reads as undatable
    # in the main DDL loop, so the renamed column is touched
    # instead of the rename being filed as old.
    from datetime import datetime

    epoch = datetime(1970, 1, 1, tzinfo=UTC)
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        ddl_rows=[
            _ddl_row(
                "ALTER",
                {
                    "columns": [
                        {
                            "objectId": 5,
                            "objectName": "A",
                            "previousObjectName": "A_OLD",
                            "subOperationType": "ALTER",
                        }
                    ]
                },
                ts=epoch,
            ),
        ],
        container_created={("SCHEMA", "DATAPRUNE_DEMO.DEMO"): _days_ago(4 / 24)},
        container_last_altered={("SCHEMA", "DATAPRUNE_DEMO.DEMO"): _days_ago(4 / 24)},
        created=_days_ago(400),
        last_ddl=_days_ago(10),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 7)
    assert result.status == "ok"
    assert "A" not in result.columns, result


def test_create_rule_margin_blocks_near_simultaneous_created():
    # (a) CREATED 30s before the row time is NOT verified (the 60s
    # margin): rule 3 does not save it either (the table predates the
    # row), so it breaks.
    from datetime import timedelta

    row_ts = _days_ago(50)
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        ddl_rows=[
            _container_row("CREATE", {}, "DATAPRUNE_DEMO.DEMO", row_ts, "SCHEMA"),
        ],
        container_created={("SCHEMA", "DATAPRUNE_DEMO.DEMO"): row_ts - timedelta(seconds=30)},
        created=_days_ago(100),
        last_ddl=_days_ago(100),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == set()


def test_create_rule_noop_plus_later_swap_still_breaks():
    # Rule 1's dependency: a real CREATE at t0 (verified no-op by
    # the container's older CREATED) plus a SWAP at t0+5min moving
    # an older container into the name. Rule 1 calls the CREATE a
    # no-op (the verified-no-op test pins that alone), but the SWAP
    # row is still a break, so the table is unprovable on both the
    # shortcut and consult paths.
    from datetime import timedelta

    t0 = _days_ago(50)
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        ddl_rows=[
            _container_row("CREATE", {}, "DATAPRUNE_DEMO.DEMO", t0, "SCHEMA"),
            _container_row(
                "ALTER",
                {"swapTargetName": "DATAPRUNE_DEMO.DEMO_BLUE"},
                "DATAPRUNE_DEMO.DEMO",
                t0 + timedelta(minutes=5),
                "SCHEMA",
            ),
        ],
        container_created={("SCHEMA", "DATAPRUNE_DEMO.DEMO"): _days_ago(200)},
        created=_days_ago(400),
        last_ddl=_days_ago(400),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == set()


def test_create_rule_unverified_falls_back_to_table_created():
    # Rule 1 does not verify (the container's CREATED is too
    # recent, 30s before the row); rule 3 decides: the table
    # (10d) was born after the CREATE row (20d), so not a break.
    # LAST_ALTERED is old, so the lag guard does not veto. (A
    # failed SCHEMATA lookup now vetoes via the lag guard instead;
    # see the lag lookup-error test.)
    from datetime import timedelta

    row_ts = _days_ago(20)
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[],
        ddl_rows=[
            _container_row("CREATE", {}, "DATAPRUNE_DEMO.DEMO", row_ts, "SCHEMA"),
        ],
        container_created={("SCHEMA", "DATAPRUNE_DEMO.DEMO"): row_ts - timedelta(seconds=30)},
        container_last_altered={("SCHEMA", "DATAPRUNE_DEMO.DEMO"): _days_ago(400)},
        created=_days_ago(10),
        last_ddl=_days_ago(10),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 7)
    assert result.status == "ok"
    assert result.columns == {"A", "B"}, result


def test_create_rule_unknown_creation_mode_breaks():
    # Rule 2: a non-plain creationMode breaks. The row is post-cutoff
    # (the table predates it), so the consult poisons on it.
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        ddl_rows=[
            _container_row(
                "CREATE",
                {"creationMode": "CLONE"},
                "DATAPRUNE_DEMO.DEMO",
                _days_ago(50),
                "SCHEMA",
            ),
        ],
        created=_days_ago(400),
        last_ddl=_days_ago(400),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == set()


def test_create_rule_clone_marker_breaks():
    # Rule 2: a clone-source key in properties breaks. The row is
    # post-cutoff (the table predates it), so the consult poisons.
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        ddl_rows=[
            _container_row(
                "CREATE",
                {"cloneSource": "DATAPRUNE_DEMO.OLD"},
                "DATAPRUNE_DEMO.DEMO",
                _days_ago(50),
                "SCHEMA",
            ),
        ],
        created=_days_ago(400),
        last_ddl=_days_ago(400),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == set()


def test_create_rule_undatable_row_breaks():
    # Rule 5: an undatable CREATE row breaks on both paths.
    row = (
        "not-a-timestamp",
        json.dumps(
            {
                "objectDomain": "SCHEMA",
                "objectName": "DATAPRUNE_DEMO.DEMO",
                "operationType": "CREATE",
                "properties": {},
            }
        ),
    )
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[],
        ddl_rows=[row],
        created=_days_ago(400),
        last_ddl=_days_ago(400),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == set()


def test_ddl_shortcut_denied_falls_through_to_consult():
    # A pre-cutoff container CREATE break inside the lookback denies
    # the shortcut, but path 1 decides: the CREATE is unverified
    # (rule 4), so it sets pre_break, the pre-cutoff snapshot after
    # it closes the gap, and the post-cutoff REPLACE makes the gap
    # check run, so the columns prove. (A RENAME/SWAP break in the
    # same spot poisons on path 1 too; see the rename/swap
    # between-cutoff-and-window-start cases.)
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        ddl_rows=[
            _container_row(
                "CREATE",
                {},
                "DATAPRUNE_DEMO.DEMO",
                _days_ago(20),
                "SCHEMA",
            ),
            _replace_entry("A", "B", ts=_days_ago(10)),
            _replace_entry("A", "B", ts=_days_ago(5)),
        ],
        created=_days_ago(400),
        last_ddl=_days_ago(400),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 7)
    assert result.status == "ok"
    assert result.columns == {"A", "B"}


def test_fake_rejects_unqualified_information_schema():
    # The unit fake emulates Snowflake: an unqualified
    # INFORMATION_SCHEMA reference fails when the session has no
    # current database (the semantic fake does the same).
    cursor = FakeCursor(FakeScript())
    with pytest.raises(RuntimeError, match="does not have a current database"):
        cursor.execute(
            "SELECT CREATED FROM INFORMATION_SCHEMA.DATABASES WHERE UPPER(DATABASE_NAME) = %s",
            ("DATAPRUNE_DEMO",),
        )
    # A qualified reference answers (one row; CREATED unknown).
    cursor.execute(
        'SELECT CREATED FROM "DATAPRUNE_DEMO".INFORMATION_SCHEMA.DATABASES '
        "WHERE DATABASE_NAME = %s",
        ("DATAPRUNE_DEMO",),
    )
    rows = cursor.fetchall()
    assert len(rows) == 1 and rows[0][0] is None


def test_container_created_database_query_is_qualified():
    # The DATABASE branch must qualify INFORMATION_SCHEMA with the
    # container's own database: the session has no current database,
    # so the old unqualified query failed and rule 1 could not verify.
    # The DATABASE CREATE row (50d) is a verified no-op (CREATED 200d),
    # so the shortcut proves.
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[],
        ddl_rows=[
            _container_row("CREATE", {}, "DATAPRUNE_DEMO", _days_ago(50), "DATABASE"),
        ],
        container_created={("DATABASE", "DATAPRUNE_DEMO"): _days_ago(200)},
        created=_days_ago(100),
        last_ddl=_days_ago(100),
    )
    adapter = _adapter(script)
    result = _checkpoint(adapter, TABLE, 90)
    assert result.status == "ok"
    assert result.columns == {"A", "B"}
    cursor = adapter._connection.cursor_obj
    databases = [
        (sql, params)
        for sql, params in zip(cursor.executed, cursor.params)
        if "INFORMATION_SCHEMA.DATABASES" in sql
    ]
    assert len(databases) == 1
    assert databases[0][0] == (
        'SELECT CREATED, LAST_ALTERED FROM "DATAPRUNE_DEMO".INFORMATION_SCHEMA.DATABASES '
        "WHERE DATABASE_NAME = %s"
    )
    assert databases[0][1] == ("DATAPRUNE_DEMO",)


def test_container_created_quoted_name_is_case_sensitive():
    # A quoted "demo" and an unquoted DEMO are different containers:
    # the CREATED lookup matches the stored name exactly, not UPPER().
    lower_created = _days_ago(200)
    upper_created = _days_ago(300)
    script = FakeScript(
        container_created={
            ("SCHEMA", "demo.demo"): lower_created,
            ("SCHEMA", "DEMO.DEMO"): upper_created,
            ("DATABASE", "demo"): lower_created,
            ("DATABASE", "DEMO"): upper_created,
        },
    )
    adapter = _adapter(script)
    assert adapter._container_created("SCHEMA", '"demo"."demo"') == lower_created
    assert adapter._container_created("SCHEMA", "DEMO.DEMO") == upper_created
    assert adapter._container_created("DATABASE", '"demo"') == lower_created
    assert adapter._container_created("DATABASE", "DEMO") == upper_created


def test_ddl_sentinel_probe_cached_once_per_scan():
    # Two consults on one adapter issue one probe (not one per table).
    from datetime import datetime, timedelta

    adapter = _adapter(FakeScript())
    cutoff = datetime.now(UTC) - timedelta(days=90)
    adapter._ddl_consult(TABLE, cutoff, {"A"})
    adapter._ddl_consult(TABLE, cutoff, {"A"})
    probes = [
        sql
        for sql in adapter._connection.cursor_obj.executed
        if "OBJECT_MODIFIED_BY_DDL" in sql and "objectId::STRING" in sql
    ]
    consults = [
        sql
        for sql in adapter._connection.cursor_obj.executed
        if "OBJECT_MODIFIED_BY_DDL" in sql
        and "objectId::STRING" not in sql
        and "IN ('SCHEMA', 'DATABASE')" not in sql
    ]
    assert len(consults) == 2
    assert len(probes) == 1


def test_tag_table_for_match_returns_none_for_unparseable_table():
    """An unparseable scanned table resolves to no canonical table."""
    from dataprune.adapters.snowflake.identifiers import tag_table_for_match

    assert tag_table_for_match("T", '"unterminated', None, None) is None
    assert tag_table_for_match("T", "T", None, None) is None


def test_tag_key_matches_table_never_matches_unparseable_table():
    """An unparseable scanned table matches no stored key."""
    assert _key_matches_table("T.COL", '"unterminated', "COL") is False
