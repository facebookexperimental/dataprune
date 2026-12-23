# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Databricks recency: age proof from LAST_ALTERED.

Canonical cases use the recorded fixture rows (``fixture_rows``);
boundary cases build rows in the same recorded 10-column shape through
``on_sql`` overrides, so the inventory handler never answers the age
query with a placeholder.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from databricks_canned import fixture_rows, inventory_handler, make_adapter
from guard_contexts import make_guard_context

from dataprune.adapters.databricks import DatabricksAdapter, DatabricksAdapterError
from dataprune.adapters.databricks.connection import allowlist_refusal
from dataprune.adapters.databricks.statements import RECENCY_SQL
from dataprune.adapters.protocols import ScanContext
from dataprune.core.adapter_values import checkpoint
from dataprune.core.config import DataPruneConfig
from dataprune.core.guards.recency import RecencyGuard, RecencyGuardConfig
from dataprune.core.pipeline import DataPrunePipeline

TABLE = "main.demo.wide_events"


def _checkpoint(adapter, table, days):
    """This adapter's checkpoint in the legacy shape, through core's mapper."""
    return checkpoint(adapter.get_recency_checkpoint_columns(table, days), "databricks", table)


DAY = 86_400
NOW = datetime(2026, 11, 18, 12, 0, 0)
# The rows below are written for the instant NOW, as a warehouse computes
# ages for the bound scan instant. The adapter judges at its scan instant,
# so the helper pins that instant at NOW: no proof here depends on the
# wall clock (the moved-clock CI job runs this file decades ahead).
NOW_UTC = NOW.replace(tzinfo=UTC)


def _pinned_scan_context() -> ScanContext:
    """A scan context whose instant is NOW, the instant the rows describe."""
    return ScanContext(
        tables=(TABLE,),
        usage_window_days=30,
        min_age_days=30,
        lineage_enabled=True,
        now=NOW_UTC,
        today=NOW_UTC.astimezone().date(),
    )


def _row(
    *,
    now: datetime = NOW,
    table_type: str | None = "MANAGED",
    t_age: int | None = 40 * DAY,
    t_alt_age: int | None = 40 * DAY,
    t_gap: int | None = 0,
    s_alt_age: int | None = 6 * DAY,
    s_gap: int | None = 2,
    c_alt_age: int | None = 6 * DAY,
    c_gap: int | None = 2,
    t_created: datetime | None = None,
    t_altered: datetime | None = None,
) -> tuple:
    """One age-proof row; explicit stamps win, else they derive from ages."""

    def _ago(age: int | None) -> datetime | None:
        if isinstance(age, int) and not isinstance(age, bool):
            return now - timedelta(seconds=age)
        return None

    return (
        table_type,
        t_age,
        t_alt_age,
        t_gap,
        s_alt_age,
        s_gap,
        c_alt_age,
        c_gap,
        t_created if t_created is not None else _ago(t_age),
        t_altered if t_altered is not None else _ago(t_alt_age),
    )


def _adapter_with_row(row: tuple | None, *, table_row=None, **overrides):
    def on_sql(sql, _params):
        # Exact template: a substring match would also catch the lineage
        # view queries, which share UNIX_TIMESTAMP.
        if sql == RECENCY_SQL:
            return [row] if row is not None else []
        return None

    kwargs = {"on_sql": on_sql}
    if table_row is not None:
        kwargs["table_row"] = table_row
    adapter, connection = make_adapter(inventory_handler(**kwargs), **overrides)
    adapter.set_scan_context(_pinned_scan_context())
    return adapter, connection


def _recency_calls(connection) -> list:
    return [entry for entry in connection.executed if "UNIX_TIMESTAMP" in entry[0].upper()]


# ---------------------------------------------------------------------------
# Statement
# ---------------------------------------------------------------------------


def test_age_query_is_allowlisted_and_reads_only_system_relations():
    assert allowlist_refusal(RECENCY_SQL) is None


def test_age_query_runs_once_with_canonical_params():
    adapter, connection = _adapter_with_row(_row())
    _checkpoint(adapter, TABLE, 7)
    calls = _recency_calls(connection)
    assert len(calls) == 1
    ((sql, params),) = calls
    assert sql == RECENCY_SQL
    epoch = params.pop("scan_epoch")
    assert params == {"cat": "main", "sch": "demo", "tbl": "wide_events"}
    # The bound instant is the scan context's, exactly.
    assert epoch == int(NOW_UTC.timestamp())


# ---------------------------------------------------------------------------
# Proof and refusals
# ---------------------------------------------------------------------------


def test_proven_table_proves_every_column():
    adapter, _connection = _adapter_with_row(_row())
    result = _checkpoint(adapter, TABLE, 7)
    assert result.status == "ok"
    assert result.columns == {"user_id", "event_name", "Mixed_Case"}
    assert result.unproven_reasons == {}
    assert result.warning is None


def test_epoch_zero_created_read_as_unknown():
    adapter, _connection = _adapter_with_row(
        _row(t_age=60 * 365 * DAY, t_alt_age=40 * DAY, t_created=datetime(1970, 1, 1))
    )
    result = _checkpoint(adapter, TABLE, 7)
    assert result.columns == set()
    (reason,) = set(result.unproven_reasons.values())
    assert "placeholder" in reason and "1990-01-01" in reason


def test_epoch_zero_last_altered_read_as_unknown():
    adapter, _connection = _adapter_with_row(
        _row(t_age=40 * DAY, t_alt_age=60 * 365 * DAY, t_altered=datetime(1970, 1, 1))
    )
    result = _checkpoint(adapter, TABLE, 7)
    assert result.columns == set()
    (reason,) = set(result.unproven_reasons.values())
    assert "placeholder" in reason and "1990-01-01" in reason


def test_schema_both_epoch_zero_reads_unknown():
    # A schema whose creation and alteration are both epoch 0 has an
    # implied last-altered at epoch 0 (server clock minus the
    # alteration age), which predates the floor and reads as unknown.
    adapter, _connection = _adapter_with_row(_row(s_alt_age=60 * 365 * DAY, s_gap=0))
    result = _checkpoint(adapter, TABLE, 7)
    assert result.columns == set()
    (reason,) = set(result.unproven_reasons.values())
    assert "schema last-altered" in reason and "placeholder" in reason


def test_catalog_both_epoch_zero_reads_unknown():
    # Same for the catalog: its implied last-altered is epoch 0.
    adapter, _connection = _adapter_with_row(_row(c_alt_age=60 * 365 * DAY, c_gap=0))
    result = _checkpoint(adapter, TABLE, 7)
    assert result.columns == set()
    (reason,) = set(result.unproven_reasons.values())
    assert "catalog last-altered" in reason and "placeholder" in reason


def test_container_just_after_floor_proves():
    # An implied last-altered about 30 years ago is past the floor:
    # it proves age like any normal date.
    adapter, _connection = _adapter_with_row(
        _row(s_alt_age=30 * 365 * DAY, s_gap=0, c_alt_age=30 * 365 * DAY, c_gap=0)
    )
    result = _checkpoint(adapter, TABLE, 7)
    assert result.columns == {"user_id", "event_name", "Mixed_Case"}


def test_container_normal_ages_prove():
    # Normal container ages (40 days) prove, like the default
    # six-day ages.
    adapter, _connection = _adapter_with_row(
        _row(s_alt_age=40 * DAY, s_gap=0, c_alt_age=40 * DAY, c_gap=0)
    )
    result = _checkpoint(adapter, TABLE, 7)
    assert result.columns == {"user_id", "event_name", "Mixed_Case"}


def test_just_after_floor_created_proves():
    adapter, _connection = _adapter_with_row(
        _row(t_age=40 * DAY, t_alt_age=40 * DAY, t_created=datetime(1990, 1, 2))
    )
    result = _checkpoint(adapter, TABLE, 7)
    assert result.columns == {"user_id", "event_name", "Mixed_Case"}


def test_normal_created_date_proves():
    adapter, _connection = _adapter_with_row(
        _row(t_age=40 * DAY, t_alt_age=40 * DAY, t_created=datetime(2020, 1, 1))
    )
    result = _checkpoint(adapter, TABLE, 7)
    assert result.columns == {"user_id", "event_name", "Mixed_Case"}


def test_recorded_demo_row_proves_at_three_days():
    """Recorded demo row: never altered (gap 0), container gaps of 2 s."""
    (row,) = fixture_rows("recency-demo.json")
    adapter, _connection = _adapter_with_row(row)
    result = _checkpoint(adapter, TABLE, 3)
    assert result.status == "ok"
    assert result.columns == {"user_id", "event_name", "Mixed_Case"}


def test_recorded_demo_row_refuses_at_seven_days():
    (row,) = fixture_rows("recency-demo.json")
    adapter, _connection = _adapter_with_row(row)
    result = _checkpoint(adapter, TABLE, 7)
    assert result.columns == set()
    (reason,) = set(result.unproven_reasons.values())
    assert reason == (
        "too recent: table created 2026-11-12T19:14:43.859Z, newer than the 7d cutoff"
    )


def test_recorded_replaced_row_refuses_at_seven_days():
    """Recorded rebuild: created old, altered new, gap over 100 s."""
    (row,) = fixture_rows("recency-replaced.json")
    adapter, _connection = _adapter_with_row(row)
    result = _checkpoint(adapter, TABLE, 7)
    assert result.columns == set()
    (reason,) = set(result.unproven_reasons.values())
    assert reason == (
        "too recent: table created 2026-11-12T22:10:04.988Z, newer than the 7d cutoff"
    )


def test_recorded_renames_show_alteration_after_creation():
    """Renames, moves, and undrops all move LAST_ALTERED (recorded rows).

    Each recorded gap exceeds the 10 s never-altered tolerance, so a
    rename would deny the proof once the table is old; the recorded
    rows are minutes old, so they refuse on the cutoff instead.
    """
    rows = fixture_rows("recency-renamed.json")
    assert len(rows) == 3
    for row in rows:
        _type, _age, _alt_age, gap, *_rest, created, _altered = row
        assert gap > 10
        adapter, _connection = _adapter_with_row(row)
        result = _checkpoint(adapter, TABLE, 7)
        assert result.columns == set()
        (reason,) = set(result.unproven_reasons.values())
        assert reason == (
            f"too recent: table created {created.isoformat(timespec='milliseconds')}Z, newer than the 7d cutoff"
        )


def test_recorded_container_renames_move_last_altered():
    """Container renames move the container's LAST_ALTERED (recorded)."""
    rows = fixture_rows("recency-container-renamed.json")
    assert [row[0] for row in rows] == ["schema", "catalog"]
    for _kind, _catalog, _schema, created, altered in rows:
        assert (altered - created).total_seconds() > 10


def test_zero_days_proves_without_querying():
    adapter, connection = _adapter_with_row(_row(t_age=0, t_alt_age=0, t_gap=0))
    result = _checkpoint(adapter, TABLE, 0)
    assert result.status == "ok"
    assert result.columns == {"user_id", "event_name", "Mixed_Case"}
    assert _recency_calls(connection) == []


def test_negative_days_proves_without_querying():
    adapter, _connection = _adapter_with_row(_row())
    result = _checkpoint(adapter, TABLE, -1)
    assert result.status == "ok"
    assert result.columns == {"user_id", "event_name", "Mixed_Case"}


def test_invalid_min_age_days_raises():
    adapter, _connection = _adapter_with_row(_row())
    with pytest.raises(DatabricksAdapterError, match="min_age_days"):
        adapter.get_recency_checkpoint_columns(TABLE, True)  # type: ignore[arg-type]
    with pytest.raises(DatabricksAdapterError, match="min_age_days"):
        adapter.get_recency_checkpoint_columns(TABLE, "7")  # type: ignore[arg-type]


def test_table_created_at_cutoff_proves_one_second_younger_refuses():
    adapter, _connection = _adapter_with_row(_row(t_age=7 * DAY, t_alt_age=7 * DAY))
    assert _checkpoint(adapter, TABLE, 7).columns != set()
    adapter, _connection = _adapter_with_row(
        _row(t_age=7 * DAY - 1, t_alt_age=7 * DAY - 1, t_gap=0)
    )
    result = _checkpoint(adapter, TABLE, 7)
    assert result.columns == set()
    (reason,) = set(result.unproven_reasons.values())
    assert reason == ("too recent: table created 2026-11-11T12:00:01Z, newer than the 7d cutoff")


def test_table_altered_at_cutoff_proves_one_second_younger_refuses():
    adapter, _connection = _adapter_with_row(_row(t_age=40 * DAY, t_alt_age=7 * DAY))
    assert _checkpoint(adapter, TABLE, 7).columns != set()
    adapter, _connection = _adapter_with_row(
        _row(t_age=40 * DAY, t_alt_age=7 * DAY - 1, t_gap=40 * DAY)
    )
    result = _checkpoint(adapter, TABLE, 7)
    assert result.columns == set()
    (reason,) = set(result.unproven_reasons.values())
    assert reason == "table altered 2026-11-11T12:00:01Z, after the cutoff"


def test_create_or_replace_fails_old_created_new_altered():
    adapter, _connection = _adapter_with_row(_row(t_age=40 * DAY, t_alt_age=DAY, t_gap=39 * DAY))
    result = _checkpoint(adapter, TABLE, 7)
    assert result.columns == set()
    (reason,) = set(result.unproven_reasons.values())
    assert reason == "table altered 2026-11-17T12:00:00Z, after the cutoff"


def test_lookback_boundary_and_never_altered_tolerance():
    # Altered exactly at the 30-day lookback: proven even with a real gap.
    adapter, _connection = _adapter_with_row(
        _row(t_age=40 * DAY, t_alt_age=30 * DAY, t_gap=10 * DAY)
    )
    assert _checkpoint(adapter, TABLE, 7).columns != set()
    # One second inside the lookback, altered long after creation: refused.
    adapter, _connection = _adapter_with_row(
        _row(t_age=40 * DAY, t_alt_age=30 * DAY - 1, t_gap=10 * DAY)
    )
    result = _checkpoint(adapter, TABLE, 7)
    (reason,) = set(result.unproven_reasons.values())
    assert reason == (
        "table altered 2026-10-19T12:00:01Z, inside the 30-day usage lookback; "
        "a rename would move earlier reads to the old name"
    )
    # Same alteration, but within 10 s of creation: the creating script.
    adapter, _connection = _adapter_with_row(
        _row(t_age=30 * DAY - 1 + 10, t_alt_age=30 * DAY - 1, t_gap=10)
    )
    assert _checkpoint(adapter, TABLE, 7).columns != set()
    # 11 s after creation: a real alteration inside the lookback.
    adapter, _connection = _adapter_with_row(
        _row(t_age=30 * DAY - 1 + 11, t_alt_age=30 * DAY - 1, t_gap=11)
    )
    result = _checkpoint(adapter, TABLE, 7)
    assert result.columns == set()


def test_cutoff_wider_than_thirty_days_uses_the_cutoff():
    # min_age 60: the cutoff itself is the binding bound; a 59-day-old
    # alteration fails the cutoff check before the lookback is consulted.
    adapter, _connection = _adapter_with_row(
        _row(t_age=70 * DAY, t_alt_age=61 * DAY, t_gap=9 * DAY)
    )
    assert _checkpoint(adapter, TABLE, 60).columns != set()
    adapter, _connection = _adapter_with_row(
        _row(t_age=70 * DAY, t_alt_age=59 * DAY, t_gap=11 * DAY)
    )
    result = _checkpoint(adapter, TABLE, 60)
    (reason,) = set(result.unproven_reasons.values())
    assert reason == "table altered 2026-09-20T12:00:00Z, after the cutoff"


def test_schema_and_catalog_alterations_block():
    for field, expected in (
        ("s", "schema demo altered inside the lookback"),
        ("c", "catalog main altered inside the lookback"),
    ):
        kwargs = {f"{field}_alt_age": 29 * DAY, f"{field}_gap": 11}
        adapter, _connection = _adapter_with_row(_row(**kwargs))
        result = _checkpoint(adapter, TABLE, 7)
        assert result.columns == set()
        assert set(result.unproven_reasons.values()) == {expected}


def test_container_gap_within_ten_seconds_passes():
    adapter, _connection = _adapter_with_row(_row(s_alt_age=DAY, s_gap=10, c_alt_age=DAY, c_gap=10))
    assert _checkpoint(adapter, TABLE, 7).columns != set()


@pytest.mark.parametrize("table_type", ["EXTERNAL", "FOREIGN", None])
def test_non_managed_table_refuses(table_type):
    adapter, _connection = _adapter_with_row(_row(table_type=table_type))
    result = _checkpoint(adapter, TABLE, 7)
    assert result.columns == set()
    (reason,) = set(result.unproven_reasons.values())
    if table_type == "EXTERNAL":
        assert reason == "EXTERNAL table: schema changes can bypass Unity Catalog"
    elif table_type:
        assert reason == f"{table_type} table: schema changes can bypass Unity Catalog"
    else:
        assert reason == "table type unknown: age proof requires a MANAGED Delta table"


def test_managed_non_delta_refuses():
    # The format comes from the cached table meta, not from the age row.
    adapter, _connection = _adapter_with_row(_row(), table_row=("MANAGED", "PARQUET"))
    result = _checkpoint(adapter, TABLE, 7)
    assert result.columns == set()
    (reason,) = set(result.unproven_reasons.values())
    assert reason == "MANAGED table is not Delta: age proof requires a Delta table"


@pytest.mark.parametrize("field", ["t_age", "t_alt_age", "t_gap", "s_alt_age", "s_gap"])
def test_null_age_or_gap_means_time_missing(field):
    adapter, _connection = _adapter_with_row(_row(**{field: None}))
    result = _checkpoint(adapter, TABLE, 7)
    assert result.columns == set()
    assert result.status == "ok"
    assert set(result.unproven_reasons.values()) == {"creation or alteration time missing"}


def test_null_display_timestamp_means_time_missing():
    adapter, _connection = _adapter_with_row(
        _row(t_age=None, t_alt_age=None, t_gap=None, t_created=None, t_altered=None)
    )
    result = _checkpoint(adapter, TABLE, 7)
    assert set(result.unproven_reasons.values()) == {"creation or alteration time missing"}


# ---------------------------------------------------------------------------
# Malformed rows and read failures
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "rows",
    [
        [],
        [_row(), _row()],
        [_row()[:9]],
        [_row() + ("extra",)],
    ],
)
def test_wrong_row_count_or_shape_is_a_read_failure(rows):
    def on_sql(sql, _params):
        if "UNIX_TIMESTAMP" in sql.upper():
            return list(rows)
        return None

    adapter, _connection = make_adapter(inventory_handler(on_sql=on_sql))
    result = _checkpoint(adapter, TABLE, 7)
    assert result.status == "checkpoint_query_failed"
    assert result.columns == set()
    assert result.warning is not None


@pytest.mark.parametrize("bad_age", ["old", 1.5, True])
def test_non_integer_age_is_a_read_failure(bad_age):
    adapter, _connection = _adapter_with_row(_row(t_age=bad_age))
    result = _checkpoint(adapter, TABLE, 7)
    assert result.status == "checkpoint_query_failed"
    assert result.columns == set()


def test_negative_age_is_a_read_failure():
    adapter, _connection = _adapter_with_row(_row(t_age=-1))
    result = _checkpoint(adapter, TABLE, 7)
    assert result.status == "checkpoint_query_failed"


def test_absurd_table_age_is_a_read_failure():
    # Explicit stamps: the row builder would overflow deriving them
    # from this age. The parse names the field.
    adapter, _connection = _adapter_with_row(
        _row(t_age=10**15, t_created=datetime(1970, 1, 1), t_altered=datetime(1970, 1, 1))
    )
    result = _checkpoint(adapter, TABLE, 7)
    assert result.status == "checkpoint_query_failed"
    assert result.columns == set()
    assert "t_age" in (result.warning or "")


def test_absurd_schema_age_is_a_read_failure():
    adapter, _connection = _adapter_with_row(_row(s_alt_age=10**13))
    result = _checkpoint(adapter, TABLE, 7)
    assert result.status == "checkpoint_query_failed"
    assert result.columns == set()
    assert "s_alt_age" in (result.warning or "")


def test_huge_age_value_is_truncated_in_warning():
    adapter, _connection = _adapter_with_row(
        _row(t_age=10**100, t_created=datetime(1970, 1, 1), t_altered=datetime(1970, 1, 1))
    )
    result = _checkpoint(adapter, TABLE, 7)
    assert result.status == "checkpoint_query_failed"
    assert "…" in (result.warning or "")


def test_age_at_cap_parses_and_above_cap_fails():
    cap = 36500 * 86400
    adapter, _connection = _adapter_with_row(_row(t_age=cap))
    result = _checkpoint(adapter, TABLE, 7)
    assert result.status == "ok"
    assert result.columns == set()
    adapter, _connection = _adapter_with_row(_row(t_age=cap + 1))
    result = _checkpoint(adapter, TABLE, 7)
    assert result.status == "checkpoint_query_failed"


def test_created_near_year_9999_is_a_read_failure():
    adapter, _connection = _adapter_with_row(
        _row(t_age=40 * DAY, t_alt_age=40 * DAY, t_created=datetime(9999, 12, 31))
    )
    result = _checkpoint(adapter, TABLE, 7)
    assert result.status == "checkpoint_query_failed"
    assert result.columns == set()
    assert "t_created" in (result.warning or "")


def test_created_just_inside_max_parses():
    adapter, _connection = _adapter_with_row(
        _row(t_age=40 * DAY, t_alt_age=40 * DAY, t_created=datetime(9899, 1, 1))
    )
    result = _checkpoint(adapter, TABLE, 7)
    assert result.status == "ok"
    assert result.columns == {"user_id", "event_name", "Mixed_Case"}


def test_created_exactly_at_max_parses_and_one_second_past_fails():
    max_created = datetime(9999, 12, 31, 23, 59, 59, 999999) - timedelta(seconds=36500 * 86400)
    adapter, _connection = _adapter_with_row(
        _row(t_age=40 * DAY, t_alt_age=40 * DAY, t_created=max_created)
    )
    result = _checkpoint(adapter, TABLE, 7)
    assert result.status == "ok"
    assert result.columns == {"user_id", "event_name", "Mixed_Case"}
    adapter, _connection = _adapter_with_row(
        _row(t_age=40 * DAY, t_alt_age=40 * DAY, t_created=max_created + timedelta(seconds=1))
    )
    result = _checkpoint(adapter, TABLE, 7)
    assert result.status == "checkpoint_query_failed"
    assert "t_created" in (result.warning or "")


def test_created_plus_fourteen_hours_uses_utc():
    # An aware +14:00 t_created whose UTC value sits just under the
    # bound: the wall time is past it, but the proof normalizes to
    # UTC, so the row parses instead of overflowing.
    from datetime import timezone

    max_created = datetime(9999, 12, 31, 23, 59, 59, 999999) - timedelta(seconds=36500 * 86400)
    plus_fourteen = timezone(timedelta(hours=14))
    wall = (max_created - timedelta(seconds=1) + timedelta(hours=14)).replace(tzinfo=plus_fourteen)
    adapter, _connection = _adapter_with_row(
        _row(t_age=36500 * 86400, t_alt_age=40 * DAY, t_created=wall)
    )
    result = _checkpoint(adapter, TABLE, 7)
    assert result.status == "ok"
    assert result.columns == {"user_id", "event_name", "Mixed_Case"}


def test_scan_instant_used_not_a_module_clock(monkeypatch):
    # A module clock skewed 100 years forward must not move the
    # proof: the container's implied last-altered derives from the
    # scan context's instant (NOW, as the row describes), stays
    # pre-floor, and the table is refused.
    import datetime as _datetime

    real_now = _datetime.datetime.now(_datetime.UTC)
    skew = _datetime.timedelta(days=100 * 365)

    class _ClockMeta(type):
        def __instancecheck__(cls, instance):
            return isinstance(instance, _datetime.datetime)

    class _SkewedClock(_datetime.datetime, metaclass=_ClockMeta):
        @classmethod
        def now(cls, tz=None):
            skewed = real_now + skew
            return skewed.astimezone(tz) if tz is not None else skewed

    monkeypatch.setattr("dataprune.adapters.databricks.recency.datetime", _SkewedClock)
    adapter, _connection = _adapter_with_row(_row(s_alt_age=60 * 365 * DAY, s_gap=0))
    result = _checkpoint(adapter, TABLE, 7)
    assert result.columns == set()
    (reason,) = set(result.unproven_reasons.values())
    assert "schema last-altered" in reason and "placeholder" in reason


def test_non_timestamp_display_is_a_read_failure():
    adapter, _connection = _adapter_with_row(
        _row(t_age=None, t_alt_age=None, t_gap=None, t_created="2026-01-01")
    )
    result = _checkpoint(adapter, TABLE, 7)
    assert result.status == "checkpoint_query_failed"


def test_query_error_is_a_read_failure():
    adapter, _connection = make_adapter(
        inventory_handler(fail_on="UNIX_TIMESTAMP", fail_with=RuntimeError("boom"))
    )
    result = _checkpoint(adapter, TABLE, 7)
    assert result.status == "checkpoint_query_failed"
    assert result.columns == set()
    assert result.warning is not None


def test_missing_table_is_a_read_failure():
    adapter, _connection = make_adapter(
        inventory_handler(table_row=None, on_sql=lambda sql, p: None)
    )
    result = _checkpoint(adapter, TABLE, 7)
    assert result.status == "checkpoint_query_failed"


# ---------------------------------------------------------------------------
# Refusal wording through the guard (single prefix)
# ---------------------------------------------------------------------------


def test_refusal_reasons_carry_no_age_unknown_prefix():
    adapter, _connection = _adapter_with_row(_row(table_type="EXTERNAL"))
    result = _checkpoint(adapter, TABLE, 7)
    assert all("age unknown" not in reason for reason in result.unproven_reasons.values())


def test_guard_renders_one_age_unknown_prefix():
    from dataprune.adapters.protocols import Known, RecencyCheckpoint, Unknown

    col_old = {"old_col": "table altered 2026-11-17T12:00:00Z, after the cutoff"}
    mapped = checkpoint(
        RecencyCheckpoint(
            columns=Known({name: Unknown(reason) for name, reason in col_old.items()})
        ),
        "databricks",
        TABLE,
    )
    from dataprune.core.models import ColumnMetadata

    col = ColumnMetadata(name="old_col", table=TABLE, query_count=0, created_date="2020-01-01")
    res = RecencyGuard().run(
        [col],
        RecencyGuardConfig(min_age_days=7),
        context=make_guard_context(recency_checkpoint=mapped),
    )
    assert [c.name for c in res.failed] == ["old_col"]
    assert res.reasons["old_col"] == (
        "age unknown: table altered 2026-11-17T12:00:00Z, after the cutoff"
    )


# ---------------------------------------------------------------------------
# Disabled mode
# ---------------------------------------------------------------------------


def test_disabled_proof_proves_nothing_without_querying():
    adapter, connection = _adapter_with_row(_row(), age_proof=False)
    result = _checkpoint(adapter, TABLE, 7)
    assert result.status == "ok"
    assert result.columns == set()
    assert set(result.unproven_reasons.values()) == {"age proof disabled: age_proof option is off"}
    assert _recency_calls(connection) == []


def test_disabled_proof_still_proves_at_zero_days():
    """The vacuous proof needs no age query, so disabling the proof does
    not disable it: min_age_days 0 proves every column."""
    adapter, connection = _adapter_with_row(_row(), age_proof=False)
    result = _checkpoint(adapter, TABLE, 0)
    assert result.status == "ok"
    assert result.columns == {"user_id", "event_name", "Mixed_Case"}
    assert result.unproven_reasons == {}
    assert _recency_calls(connection) == []


def test_age_proof_option_parsing(monkeypatch):
    monkeypatch.setenv("DATABRICKS_SERVER_HOSTNAME", "example.cloud.databricks.com")
    monkeypatch.setenv("DATABRICKS_HTTP_PATH", "/sql/1.0/warehouses/abc123")
    monkeypatch.setenv("DATABRICKS_TOKEN", "token")
    assert DatabricksAdapter.from_options({"age_proof": "off"}).age_proof is False
    assert DatabricksAdapter.from_options({"age_proof": "on"}).age_proof is True
    assert DatabricksAdapter.from_options({"age_proof": "  "}).age_proof is True
    assert DatabricksAdapter.from_options({}).age_proof is True
    with pytest.raises(DatabricksAdapterError, match="age_proof"):
        DatabricksAdapter.from_options({"age_proof": "no"})


# ---------------------------------------------------------------------------
# Pipeline integration
# ---------------------------------------------------------------------------


def test_pipeline_reports_proven_checkpoint_status():
    adapter, _connection = _adapter_with_row(_row())
    config = DataPruneConfig(table=TABLE, adapter={"type": "databricks"})
    config.lineage_guard.enabled = True
    config.recency_guard.min_age_days = 7
    config.circuit_breaker.enabled = False
    pipeline = DataPrunePipeline(
        usage_provider=adapter,
        schema_provider=adapter,
        lineage_provider=adapter,
        config=config,
    )
    result = pipeline.run(TABLE)
    # Usage counts are zero, recency proves, and lineage proves no
    # consumers, so every column routes to REVIEW with no failures.
    assert sorted(result.needs_review) == sorted(["user_id", "event_name", "Mixed_Case"])
    assert result.kept == []
    assert result.data_source_failures == []
    assert result.guard_metadata["recency"]["checkpoint_status"] == "ok"


def test_pipeline_reports_refused_checkpoint_status():
    adapter, _connection = _adapter_with_row(_row(table_type="EXTERNAL"))
    config = DataPruneConfig(table=TABLE, adapter={"type": "databricks"})
    config.lineage_guard.enabled = True
    config.recency_guard.min_age_days = 7
    config.circuit_breaker.enabled = False
    pipeline = DataPrunePipeline(
        usage_provider=adapter,
        schema_provider=adapter,
        lineage_provider=adapter,
        config=config,
    )
    result = pipeline.run(TABLE)
    assert sorted(result.kept) == sorted(["user_id", "event_name", "Mixed_Case"])
    assert result.guard_metadata["recency"]["checkpoint_status"] == "ok"
