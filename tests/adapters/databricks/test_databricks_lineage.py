# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Databricks lineage: consumers from lineage events and same-catalog views.

Recorded fixture rows are the defaults: the demo table has no lineage
targets, no share membership, a visible USE SHARE grant, and one
same-catalog view (the aux view) whose definition names the base table,
not the demo table. Tests that need a different world pass explicit rows.
"""

import re

import pytest
from databricks_canned import (
    executed_sql,
    fixture_rows,
    inventory_handler,
    make_adapter,
)

from dataprune.adapters.databricks.connection import allowlist_refusal
from dataprune.adapters.databricks.statements import (
    COVERAGE_SQL,
    LINEAGE_CATALOG_VIEWS_SQL,
    LINEAGE_CONSUMERS_SQL,
    LINEAGE_VIEW_EVENTS_SQL,
    SHARE_MEMBERSHIP_SQL,
    USE_SHARE_PROOF_SQL,
)
from dataprune.adapters.protocols import Failed, Known, Unknown

TABLE = "dataprune_demo.demo.wide_events"
BASE_TABLE = "dataprune_demo.aux.wide_events_view_base"

COVERAGE_ROWS = fixture_rows("coverage-covered.json")
SHARE_PROOF_ROWS = fixture_rows("share-proof.json")
SHARE_PROOF_NONE_ROWS = fixture_rows("share-proof-none.json")
MEMBERSHIP_NONE_ROWS = fixture_rows("share-membership-none.json")
MEMBERSHIP_TABLE_ROWS = fixture_rows("share-membership-table.json")
MEMBERSHIP_SCHEMA_ROWS = fixture_rows("share-membership-schema.json")
TARGETS_EMPTY_ROWS = fixture_rows("lineage-targets-empty.json")
TARGETS_VIEW_ROWS = fixture_rows("lineage-targets-view.json")
TARGETS_CLONE_ROWS = fixture_rows("lineage-targets-clones.json")
VIEWS_ROWS = fixture_rows("lineage-views.json")
VIEW_EVENTS_ROWS = fixture_rows("lineage-view-events.json")


def _adapter(
    *,
    share_rows=None,
    membership_rows=None,
    lineage=None,
    views=None,
    view_events=None,
    fail_on_sql=None,
    fail_with=None,
):
    """Adapter answering share/lineage SQL from canned rows.

    A ``None`` row set means the recorded fixture for that query.
    """

    def override(sql, _params):
        # Routes by exact template: a substring match would also catch
        # other queries sharing a relation (for example, the read-events
        # query also reads table_lineage). Failure injection stays a
        # substring match, as in the shared handler.
        if fail_on_sql and fail_on_sql in sql.upper():
            raise fail_with or RuntimeError("canned failure")
        if sql == COVERAGE_SQL:
            return list(COVERAGE_ROWS)
        if sql == USE_SHARE_PROOF_SQL:
            return list(SHARE_PROOF_ROWS if share_rows is None else share_rows)
        if sql == SHARE_MEMBERSHIP_SQL:
            return list(MEMBERSHIP_NONE_ROWS if membership_rows is None else membership_rows)
        if sql == LINEAGE_CONSUMERS_SQL:
            return list(TARGETS_EMPTY_ROWS if lineage is None else lineage)
        if sql == LINEAGE_CATALOG_VIEWS_SQL:
            return list(VIEWS_ROWS if views is None else views)
        if sql == LINEAGE_VIEW_EVENTS_SQL:
            return list(VIEW_EVENTS_ROWS if view_events is None else view_events)
        return None

    return make_adapter(inventory_handler(on_sql=override))


def test_no_consumers_returns_empty_list():
    adapter, connection = _adapter()
    assert adapter.get_downstream_consumers(TABLE, "user_id") == Known([])
    assert all(allowlist_refusal(sql) is None for sql in executed_sql(connection))


def test_lineage_events_list_consumers_sorted_dedup_excluding_self():
    adapter, _connection = _adapter(
        lineage=[
            ("dataprune_demo.demo.other", "TABLE"),
            ("dataprune_demo.demo.other", "TABLE"),
            ("dataprune_demo.demo.wide_events", "TABLE"),
            ("DATAPRUNE_DEMO.DEMO.WIDE_EVENTS", "TABLE"),
            ("dataprune_demo.demo.zebra", "VIEW"),
            ("/some/path", "PATH"),
            ("dataprune_demo.demo.apple", "TABLE"),
        ],
    )
    assert adapter.get_downstream_consumers(TABLE, "user_id") == Known(
        [
            "/some/path",
            "dataprune_demo.demo.apple",
            "dataprune_demo.demo.other",
            "dataprune_demo.demo.zebra",
        ]
    )


def test_lineage_events_clones_are_consumers():
    adapter, _connection = _adapter(lineage=TARGETS_CLONE_ROWS)
    assert adapter.get_downstream_consumers(TABLE, "user_id") == Known(
        [
            "dataprune_a1.t.np_cor_clone",
            "dataprune_a1.t.np_dc_new",
            "dataprune_a1.t.np_sc_new",
        ]
    )


@pytest.mark.parametrize(
    "row",
    [
        (None, "TABLE"),
        ("", "TABLE"),
        (123, "TABLE"),
        ("dataprune_demo.demo.other", ""),
        ("dataprune_demo.demo.other", 123),
        ("only-consumer",),
    ],
)
def test_lineage_event_bad_row_reads_failed(row):
    adapter, _connection = _adapter(lineage=[row])
    result = adapter.get_downstream_consumers(TABLE, "user_id")
    assert isinstance(result, Failed)


def test_lineage_targetless_events_are_not_consumers():
    adapter, _connection = _adapter(
        lineage=[
            ("dataprune_demo.demo.other", "TABLE"),
            (None, None),
            ("dataprune_demo.demo.ghost", None),
        ],
    )
    assert adapter.get_downstream_consumers(TABLE, "user_id") == Known(
        ["dataprune_demo.demo.other"]
    )


def test_lineage_query_error_reads_failed():
    adapter, _connection = _adapter(
        fail_on_sql="COALESCE(",
        fail_with=RuntimeError("PERMISSION_DENIED: no grant on system.access"),
    )
    result = adapter.get_downstream_consumers(TABLE, "user_id")
    assert isinstance(result, Failed)


@pytest.mark.parametrize("membership", [MEMBERSHIP_TABLE_ROWS, MEMBERSHIP_SCHEMA_ROWS])
def test_shared_table_reads_unknown_before_lineage(membership):
    adapter, connection = _adapter(membership_rows=membership)
    result = adapter.get_downstream_consumers(TABLE, "user_id")
    assert isinstance(result, Unknown)
    assert re.search("shared", result.reason)
    assert not any("TABLE_LINEAGE" in sql.upper() for sql in executed_sql(connection))


def test_missing_share_proof_reads_failed_with_remedy():
    adapter, connection = _adapter(share_rows=SHARE_PROOF_NONE_ROWS)
    result = adapter.get_downstream_consumers(TABLE, "user_id")
    assert isinstance(result, Failed)
    assert re.search("GRANT USE SHARE ON METASTORE", result.error)
    assert not any("TABLE_LINEAGE" in sql.upper() for sql in executed_sql(connection))


def test_lineage_reuses_usage_share_proof():
    adapter, connection = _adapter()
    adapter.get_column_usage(TABLE, 7)
    assert adapter.get_downstream_consumers(TABLE, "user_id") == Known([])
    # Usage populated the shared proof cache, so lineage runs no second proof query.
    assert sum("METASTORE_PRIVILEGES" in sql.upper() for sql in executed_sql(connection)) == 1


@pytest.mark.parametrize("rows", [[], [("x",)]])
def test_share_proof_bad_shape_reads_failed(rows):
    adapter, _connection = _adapter(share_rows=rows)
    result = adapter.get_downstream_consumers(TABLE, "user_id")
    assert isinstance(result, Failed)


def test_share_membership_bad_row_reads_failed():
    adapter, _connection = _adapter(membership_rows=[(None,)])
    result = adapter.get_downstream_consumers(TABLE, "user_id")
    assert isinstance(result, Failed)


@pytest.mark.parametrize(
    ("definition", "is_consumer"),
    [
        ("SELECT * FROM dataprune_demo.demo.wide_events", True),
        ("SELECT * FROM `dataprune_demo`.`demo`.`wide_events`", True),
        ("SELECT * FROM `dataprune_demo.demo.wide_events`", True),
        ("SELECT * FROM dataprune_demo.demo.wide_events.col", True),
        ("SELECT * FROM dataprune_demo.demo.wide_events WHERE x > 1", True),
        ("select * from DATAPRUNE_DEMO.DEMO.WIDE_EVENTS", True),
        ("SELECT * FROM demo.wide_events", True),
        ("SELECT * FROM `demo`.`wide_events`", True),
        ("SELECT * FROM demo.wide_events.col", True),
        ("SELECT * FROM demo.WIDE_EVENTS", True),
        ("SELECT * FROM wide_events", True),
        ("SELECT * FROM `wide_events`", True),
        ("SELECT * FROM wide_events.col", True),
        ("SELECT * FROM`demo`.`wide_events`", True),
        ("SELECT a FROM x JOIN`wide_events` ON 1=1", True),
        ("SELECT * FROM `demo`.`wide_events`w", True),
        ("SELECT * FROM `dataprune_demo`.`demo`.`wide_events`x", True),
        (
            "SELECT customer_name, order_total, region FROM dataprune_demo.aux.wide_events_view_base",
            False,
        ),
        ("SELECT * FROM other.demo.wide_events", False),
        ("SELECT * FROM other_schema.wide_events", False),
        ("SELECT * FROM demo.wide_events2", False),
        ("SELECT * FROM dataprune_demo.demo.wide_events_other", False),
        ("SELECT * FROM demo.other_events", False),
        ("SELECT * FROM wide_events2", False),
        ("SELECT * FROM wide_events_view_base", False),
        ("SELECT * FROM dataprune_demo.demo.wide_events2", False),
        ("SELECT * FROM `other`.`wide_events`", False),
        ("SELECT * FROM x.`wide_events`", False),
        ("SELECT * FROM xwide_events", False),
        ("SELECT * FROM `main`.`demo`.`wide_events`x", False),
    ],
)
def test_readable_definition_names_table(definition, is_consumer):
    adapter, connection = _adapter(views=[("demo", "v1", definition, 1000)])
    expected = ["dataprune_demo.demo.v1"] if is_consumer else []
    assert adapter.get_downstream_consumers(TABLE, "user_id") == Known(expected)
    # A readable definition needs no view-event lookup.
    assert not any("TARGET_TYPE = 'VIEW'" in sql.upper() for sql in executed_sql(connection))


def test_backtick_adjacent_view_text_is_consumer():
    adapter, _connection = _adapter(
        views=[("demo", "v1", "SELECT * FROM`demo`.`wide_events`", 1000)],
        view_events=[],
        lineage=[],
    )
    assert adapter.get_downstream_consumers(TABLE, "user_id") == Known(["dataprune_demo.demo.v1"])


def test_same_catalog_view_with_unqualified_reference_is_consumer():
    adapter, _connection = _adapter(
        views=[
            ("demo", "v_two", "SELECT * FROM demo.wide_events", 1000),
            ("demo", "v_bare", "SELECT * FROM wide_events", 1000),
        ],
    )
    assert adapter.get_downstream_consumers(TABLE, "user_id") == Known(
        [
            "dataprune_demo.demo.v_bare",
            "dataprune_demo.demo.v_two",
        ]
    )


def test_view_definition_matches_its_true_source_table():
    adapter, _connection = _adapter()
    assert adapter.get_downstream_consumers(TABLE, "user_id") == Known([])
    assert adapter.get_downstream_consumers(BASE_TABLE, "user_id") == Known(
        [
            "dataprune_demo.aux.wide_events_view",
        ]
    )


def test_blank_definition_takes_null_path():
    adapter, _connection = _adapter(
        views=[("demo", "v1", "", 1000)],
        view_events=[],
    )
    assert adapter.get_downstream_consumers(TABLE, "user_id") == Known(["dataprune_demo.demo.v1"])


def test_whitespace_only_definition_takes_null_path():
    adapter, _connection = _adapter(
        views=[("demo", "v1", "   ", 1000)],
        view_events=[],
    )
    assert adapter.get_downstream_consumers(TABLE, "user_id") == Known(["dataprune_demo.demo.v1"])


def test_whitespace_only_definition_with_fresh_event_is_independent():
    adapter, _connection = _adapter(
        views=[("demo", "v1", " \t\n", 1000)],
        view_events=[("dataprune_demo.demo.v1", 1500)],
    )
    assert adapter.get_downstream_consumers(TABLE, "user_id") == Known([])


def test_blank_definition_with_fresh_event_is_independent():
    adapter, _connection = _adapter(
        views=[("demo", "v1", "", 1000)],
        view_events=[("dataprune_demo.demo.v1", 1500)],
    )
    assert adapter.get_downstream_consumers(TABLE, "user_id") == Known([])


def test_failing_lineage_query_runs_once_per_table():
    adapter, connection = _adapter(
        fail_on_sql="COALESCE(",
        fail_with=RuntimeError("Statement has timed out after 300 seconds."),
    )
    for column in ("user_id", "event_name"):
        result = adapter.get_downstream_consumers(TABLE, column)
        assert isinstance(result, Failed)
    assert sum("COALESCE(" in sql.upper() for sql in executed_sql(connection)) == 1


def test_failing_catalog_view_query_runs_once_per_scan():
    adapter, connection = _adapter(
        fail_on_sql="VIEW_DEFINITION",
        fail_with=RuntimeError("Statement has timed out after 300 seconds."),
    )
    for table, column in (
        (TABLE, "user_id"),
        (TABLE, "event_name"),
        ("dataprune_demo.demo.other", "user_id"),
    ):
        result = adapter.get_downstream_consumers(table, column)
        assert isinstance(result, Failed)
    assert sum("VIEW_DEFINITION" in sql.upper() for sql in executed_sql(connection)) == 1


def test_table_name_with_backtick_matches_doubled_escaping():
    table = "dataprune_demo.demo.`we``ird`"
    adapter, _connection = _adapter(
        views=[
            ("demo", "v_per_part", "SELECT * FROM dataprune_demo.demo.`we``ird`", 1000),
            ("demo", "v_whole", "SELECT * FROM `dataprune_demo.demo.we``ird`", 1000),
            ("demo", "v_two", "SELECT * FROM demo.`we``ird`", 1000),
        ],
    )
    assert adapter.get_downstream_consumers(table, "user_id") == Known(
        [
            "dataprune_demo.demo.v_per_part",
            "dataprune_demo.demo.v_two",
            "dataprune_demo.demo.v_whole",
        ]
    )


def test_null_definition_without_event_is_consumer():
    adapter, connection = _adapter(
        views=[("demo", "v1", None, 1000)],
        view_events=[],
    )
    assert adapter.get_downstream_consumers(TABLE, "user_id") == Known(["dataprune_demo.demo.v1"])
    assert any("TARGET_TYPE = 'VIEW'" in sql.upper() for sql in executed_sql(connection))


@pytest.mark.parametrize(
    ("altered", "last_event", "is_consumer"),
    [
        (1000, 990, False),  # event exactly at altered - tolerance: independent
        (1000, 989, True),  # one second before that: consumer
        (1000, 1500, False),  # event after alteration: independent
        (1000, None, True),  # no event for this view: consumer
        (None, 5000, True),  # unknown alteration time: consumer
    ],
)
def test_null_definition_event_timing(altered, last_event, is_consumer):
    events = [] if last_event is None else [("dataprune_demo.demo.v1", last_event)]
    adapter, _connection = _adapter(
        views=[("demo", "v1", None, altered)],
        view_events=events,
    )
    expected = ["dataprune_demo.demo.v1"] if is_consumer else []
    assert adapter.get_downstream_consumers(TABLE, "user_id") == Known(expected)


def test_null_definition_with_recorded_event_is_independent():
    schema, name, _definition, altered = VIEWS_ROWS[0]
    adapter, _connection = _adapter(
        views=[(schema, name, None, altered)],
        view_events=VIEW_EVENTS_ROWS,
    )
    assert adapter.get_downstream_consumers(TABLE, "user_id") == Known([])


def test_null_definition_event_for_other_view_does_not_prove_independent():
    adapter, _connection = _adapter(
        views=[("demo", "v1", None, 1000)],
        view_events=[("dataprune_demo.demo.other_view", 5000)],
    )
    assert adapter.get_downstream_consumers(TABLE, "user_id") == Known(["dataprune_demo.demo.v1"])


def test_null_definition_view_already_caught_by_lineage_events():
    schema, name, _definition, altered = VIEWS_ROWS[0]
    adapter, _connection = _adapter(
        lineage=TARGETS_VIEW_ROWS,
        views=[(schema, name, None, altered)],
        view_events=VIEW_EVENTS_ROWS,
    )
    assert adapter.get_downstream_consumers(BASE_TABLE, "user_id") == Known(
        [
            "dataprune_demo.aux.wide_events_view",
        ]
    )


def test_information_schema_views_are_excluded():
    adapter, _connection = _adapter(
        views=[("information_schema", "sys_view", None, 1000)],
        view_events=[],
    )
    assert adapter.get_downstream_consumers(TABLE, "user_id") == Known([])


def test_view_query_error_reads_failed():
    adapter, _connection = _adapter(
        fail_on_sql="VIEW_DEFINITION",
        fail_with=RuntimeError("PERMISSION_DENIED: no grant on information_schema"),
    )
    result = adapter.get_downstream_consumers(TABLE, "user_id")
    assert isinstance(result, Failed)


def test_consumers_cached_per_table_and_views_per_catalog():
    adapter, connection = _adapter(
        views=[("demo", "v1", None, 1000)],
        view_events=[],
    )

    def counts():
        sqls = executed_sql(connection)
        return {
            "proof": sum("METASTORE_PRIVILEGES" in sql.upper() for sql in sqls),
            "membership": sum("SHARE_USAGE" in sql.upper() for sql in sqls),
            "events": sum("COALESCE(" in sql.upper() for sql in sqls),
            "views": sum("VIEW_DEFINITION" in sql.upper() for sql in sqls),
            "view_events": sum("TARGET_TYPE = 'VIEW'" in sql.upper() for sql in sqls),
        }

    assert adapter.get_downstream_consumers(TABLE, "user_id") == Known(["dataprune_demo.demo.v1"])
    assert adapter.get_downstream_consumers(TABLE, "event_name") == Known(
        ["dataprune_demo.demo.v1"]
    )
    assert counts() == {
        "proof": 1,
        "membership": 1,
        "events": 1,
        "views": 1,
        "view_events": 1,
    }
    # A second table in the same catalog re-runs its own queries but
    # reuses the share proof and the per-catalog view reads.
    assert adapter.get_downstream_consumers("dataprune_demo.demo.other", "user_id") == Known(
        ["dataprune_demo.demo.v1"]
    )
    assert counts() == {
        "proof": 1,
        "membership": 2,
        "events": 2,
        "views": 1,
        "view_events": 1,
    }


def test_unknown_column_reads_unknown():
    adapter, _connection = _adapter()
    result = adapter.get_downstream_consumers(TABLE, "no_such_column")
    assert isinstance(result, Unknown)
    assert re.search("not in table", result.reason)


def test_table_refusal_converts_to_unavailable():
    adapter, _connection = make_adapter(
        inventory_handler(table_row=("VIEW", None)),
    )
    result = adapter.get_downstream_consumers(TABLE, "user_id")
    assert isinstance(result, Failed)
    assert re.search("VIEW", result.error)


def test_lineage_templates_are_allowlisted_and_system_only():
    from dataprune.adapters.databricks.statements import LINEAGE_STATEMENTS

    for sql in LINEAGE_STATEMENTS:
        assert allowlist_refusal(sql) is None
