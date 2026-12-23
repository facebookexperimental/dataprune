# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Recorded Databricks shapes: fixture decoding, values, hygiene."""

import datetime as _dt
import json
import re
from decimal import Decimal

import pytest
from databricks_canned import (
    DEFAULT_COLUMNS,
    fixture_rows,
    fixture_rows_from_file,
    load_fixture,
    load_fixture_file,
)
from helpers import TESTS_DIR

from dataprune.adapters.databricks.connection import map_driver_error

FIXTURES = TESTS_DIR / "fixtures" / "databricks_live"


class _TracedError(Exception):
    """A driver error carrying a stack trace outside ``str(exc)``."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.context = {
            "diagnostic-info": "java.lang.RuntimeException\n\tat org.example.Foo.bar(Foo.java:1)"
        }


def test_types_round_trip_decodes_connector_types():
    (row,) = fixture_rows("types-round-trip.json")
    ts, d, ts_ntz, m, s, arr, dec, n, b = row
    assert ts == _dt.datetime(2026, 11, 12, 22, 24, 6, 974560)
    assert ts.tzinfo is None
    assert d == _dt.date(2026, 11, 12)
    assert ts_ntz == _dt.datetime(2026, 11, 10, 12, 0, 0)
    assert ts_ntz.tzinfo is None
    assert json.loads(m) == {"k": 1}
    assert json.loads(s) == {"x": 1, "y": "a"}
    assert json.loads(arr) == [1, 2]
    assert dec == Decimal("1.50")
    assert n is None
    assert b == b"\xca\xfe"


def test_demo_columns_are_zero_based():
    rows = fixture_rows("columns-demo.json")
    assert len(rows) == 40
    assert [row[2] for row in rows] == list(range(40))
    assert rows[0][0] == "customer_name"
    assert rows[1] == ("order_total", "decimal(10,2)", 1, None)
    assert all(row[3] is None for row in rows)


def test_default_columns_use_recorded_ordinal_shape():
    assert [row[2] for row in DEFAULT_COLUMNS] == [0, 1, 2]


def test_stored_spellings_keep_case_and_specials():
    rows = fixture_rows("columns-spellings.json")
    assert [row[0] for row in rows] == ["order_total", "Mixed_Case", "with space", "we`ird", "ünï"]
    assert [row[1] for row in rows] == [0, 1, 2, 3, 4]


def test_reads_per_column_matches_recorded_counts():
    rows = fixture_rows("reads-per-column.json")
    assert len(rows) == 12
    counts = dict(rows)
    assert counts["order_total"] == 8
    assert counts["region"] == 8
    assert all(v == 5 for k, v in counts.items() if k not in ("order_total", "region"))
    assert "created_by" not in load_fixture("reads-per-column.json")["columns"]


def test_casefold_spellings_match_stored_names():
    stored = {row[0].casefold() for row in fixture_rows("columns-spellings.json")}
    queried = {row[0].casefold() for row in fixture_rows("reads-casefold.json")}
    assert queried == stored
    assert "ÜNÏ".casefold() == "ünï".casefold()


def test_coverage_first_event_is_recorded_instant():
    (covered, first_event, window_start) = fixture_rows("coverage-covered.json")[0]
    assert covered is True
    assert first_event == _dt.datetime(2026, 11, 11, 21, 44, 13, 122000)
    assert first_event.tzinfo is None
    assert window_start < first_event


def test_share_proof_counts():
    assert fixture_rows("share-proof.json") == [(1,)]
    assert fixture_rows("share-proof-none.json") == [(0,)]


def test_share_membership_levels():
    assert fixture_rows("share-membership-table.json") == [("dataprune_probe_share",)]
    assert fixture_rows("share-membership-schema.json") == [("dataprune_probe_share_s",)]
    assert fixture_rows("share-membership-none.json") == []


def test_read_events():
    assert fixture_rows("read-events.json") == [(8, 0)]
    assert fixture_rows("read-events-column-less.json") == [(1, 1)]


def test_recency_demo_container_gaps_pass_tolerance():
    (row,) = fixture_rows("recency-demo.json")
    table_type, _t_age, _t_alt, t_gap, _s_alt, s_gap, _c_alt, c_gap, created, altered = row
    assert table_type == "MANAGED"
    assert t_gap == 0
    assert created == altered
    assert s_gap <= 10
    assert c_gap <= 10


def test_recency_replaced_table_has_old_created_new_altered():
    (row,) = fixture_rows("recency-replaced.json")
    _table_type, t_age, t_alt_age, t_gap = row[0], row[1], row[2], row[3]
    assert t_gap > 100
    assert t_alt_age < t_age


def test_lineage_targets():
    assert fixture_rows("lineage-targets-clones.json") == [
        ("dataprune_a1.t.np_cor_clone", "TABLE"),
        ("dataprune_a1.t.np_dc_new", "TABLE"),
        ("dataprune_a1.t.np_sc_new", "TABLE"),
    ]
    assert fixture_rows("lineage-targets-view.json") == [
        ("dataprune_demo.aux.wide_events_view", "VIEW"),
    ]
    assert fixture_rows("lineage-targets-empty.json") == []


def test_lineage_views_and_view_events():
    (view,) = fixture_rows("lineage-views.json")
    schema, name, definition, altered_epoch = view
    assert (schema, name) == ("aux", "wide_events_view")
    assert "wide_events_view_base" in definition
    assert isinstance(altered_epoch, int)
    events = dict(fixture_rows("lineage-view-events.json"))
    assert len(events) == 3
    assert all(isinstance(epoch, int) for epoch in events.values())
    assert events["dataprune_demo.aux.wide_events_view"] > altered_epoch


def test_table_meta_shapes():
    assert fixture_rows("table-meta-demo.json") == [("MANAGED", "DELTA")]
    assert fixture_rows("table-meta-view.json") == [("VIEW", "UNKNOWN_DATA_SOURCE_FORMAT")]


def test_recorded_not_found_error_never_carries_trace():
    fixture = load_fixture("error-not-found.json")
    assert fixture["error_class"] == "TABLE_OR_VIEW_NOT_FOUND"
    assert fixture["sqlstate"] == "42P01"
    assert fixture["context_has_trace"] is True
    assert "org.apache" not in fixture["message"]
    assert "diagnostic-info" not in fixture["message"]
    mapped = map_driver_error(_TracedError(fixture["message"]), "query", lambda text: text)
    assert "TABLE_OR_VIEW_NOT_FOUND" in mapped
    assert "org.example" not in mapped
    assert "diagnostic-info" not in mapped


def test_recorded_timeout_maps_to_timeout_remedy():
    fixture = load_fixture("error-timeout.json")
    assert fixture["context_has_trace"] is False
    mapped = map_driver_error(Exception(fixture["message"]), "query", lambda text: text)
    assert "timed out" in mapped


def test_coverage_empty_is_null_not_false():
    (covered, first_event, _window_start) = fixture_rows("coverage-empty.json")[0]
    assert covered is None
    assert first_event is None
    assert "NULL" in load_fixture("coverage-empty.json")["notes"]


def test_permission_errors():
    schema = load_fixture("error-permission-schema.json")
    assert schema["exception_type"] == "ServerOperationError"
    assert schema["error_class"] == "INSUFFICIENT_PERMISSIONS"
    assert schema["sqlstate"] == "42501"
    assert "<principal>" in schema["message"]
    assert "dataprune-scan" not in schema["message"]
    catalog = load_fixture("error-permission-catalog.json")
    assert catalog["exception_type"] == "ServerOperationError"
    assert catalog["error_class"] is None
    assert catalog["sqlstate"] is None
    assert "<principal>" in catalog["message"]
    for fixture in (schema, catalog):
        assert fixture["context_has_trace"] is True
        mapped = map_driver_error(_TracedError(fixture["message"]), "query", lambda text: text)
        assert "permission denied" in mapped
        assert "org.example" not in mapped
        assert "diagnostic-info" not in mapped


@pytest.mark.parametrize(
    ("name", "fragment"),
    [
        ("error-connect-invalid-client.json", "authentication failed"),
        ("error-connect-invalid-token.json", "Invalid access token"),
        ("error-connect-wrong-warehouse.json", "not authorized to use the warehouse"),
    ],
)
def test_connect_errors(name, fragment):
    fixture = load_fixture(name)
    assert fixture["exception_type"] == "RequestError"
    assert fixture["context"]["method"] == "OpenSession"
    assert fixture["context"]["http-code"] in (None, 403)
    exc = Exception(fixture["message"])
    exc.context = fixture["context"]
    mapped = map_driver_error(exc, "connection", lambda text: text)
    assert fragment in mapped
    assert "00000000-0000" not in mapped


def test_no_events_shapes():
    assert fixture_rows("read-events-none.json") == [(0, 0)]
    assert fixture_rows("reads-empty.json") == []


def test_clone_source_shapes():
    assert fixture_rows("read-events-clones.json") == [(3, 0)]


def test_view_mediated_detail():
    (row,) = fixture_rows("lineage-detail-view-mediated.json")
    source, column, target, target_type, entity_type, direct = row
    assert source == "dataprune_probe.b.t11"
    assert column == "c1"
    assert target == "dataprune_probe.b.v11"
    assert target_type == "VIEW"
    assert entity_type == "DBSQL_QUERY"
    assert direct is False


def test_self_target():
    assert fixture_rows("lineage-targets-self.json") == [
        ("dataprune_a1.t.np_update", "TABLE"),
    ]


def test_tables_mixed_case():
    (row,) = fixture_rows("tables-mixed-case.json")
    assert row == ("probe-mixed", "wide-events_x")
    assert row[0] == row[0].lower()
    assert row[1] == row[1].lower()


def test_renamed_tables_move_last_altered():
    rows = fixture_rows("recency-renamed.json")
    assert len(rows) == 3
    assert all(row[3] > 100 for row in rows)


def test_renamed_containers_move_last_altered():
    rows = fixture_rows("recency-container-renamed.json")
    assert len(rows) == 2
    assert [row[0] for row in rows] == ["schema", "catalog"]
    assert all(row[4] > row[3] for row in rows)


def test_share_proof_listings_keep_underscore_spelling():
    before = fixture_rows("share-proof-listing-before.json")
    after = fixture_rows("share-proof-listing-after.json")
    assert before == [("USE_MARKETPLACE_ASSETS", False)]
    assert ("USE_SHARE", True) in after
    assert all("USE SHARE" not in privilege for privilege, _ in before + after)


def test_loader_rejects_offset_timestamps(tmp_path):
    base = {
        "probe": "bad",
        "run_utc": "2026-11-16T00:00:00",
        "sql": "SELECT 1",
        "columns": ["ts"],
        "types": ["timestamp"],
        "rows": [["2026-11-11T21:44:13Z"]],
        "notes": "",
    }
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(base))
    with pytest.raises(ValueError, match="offset"):
        fixture_rows_from_file(bad)
    base["rows"] = [["2026-11-11T21:44:13+00:00"]]
    bad.write_text(json.dumps(base))
    with pytest.raises(ValueError, match="offset"):
        fixture_rows_from_file(bad)
    base["rows"] = [["2026-11-11T21:44:13+08"]]
    bad.write_text(json.dumps(base))
    with pytest.raises(ValueError):
        fixture_rows_from_file(bad)


def test_fixture_hygiene():
    patterns = {
        "UUID": re.compile(
            r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}",
            re.IGNORECASE,
        ),
        "email": re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
        "long id": re.compile(r"\b\d{15,19}\b"),
        "workspace host": re.compile(
            r"\.cloud\.databricks\.com|azuredatabricks\.net|gcp\.databricks\.com"
        ),
        "stack frame": re.compile(r"\\tat "),
        "plan id": re.compile(r"\b(?:E|Q|A|B|C|RS|S|U|L|R|I)\d+\b"),
    }
    for path in [*sorted(FIXTURES.glob("*.json")), FIXTURES / "PROVENANCE.md"]:
        text = path.read_text()
        assert "dataprune-scan" not in text, f"{path.name} contains a principal name"
        for label, pattern in patterns.items():
            assert pattern.search(text) is None, f"{path.name} matches {label}"


@pytest.mark.parametrize("path", sorted(FIXTURES.glob("*.json")))
def test_every_fixture_loads(path):
    fixture = load_fixture_file(path)
    assert len(fixture_rows_from_file(path)) == len(fixture["rows"])


def test_loader_rejects_bad_cells(tmp_path):
    base = {
        "probe": "bad",
        "run_utc": "2026-11-16T00:00:00",
        "sql": "SELECT 1",
        "columns": ["n"],
        "types": ["bigint"],
        "rows": [["not-a-count"]],
        "notes": "",
    }
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(base))
    with pytest.raises(ValueError, match="expects an integer"):
        fixture_rows_from_file(bad)
    base["columns"] = ["a", "b"]
    bad.write_text(json.dumps(base))
    with pytest.raises(ValueError, match="2 columns but 1 types"):
        fixture_rows_from_file(bad)
    base["columns"] = ["a"]
    base["types"] = ["no-such-type"]
    base["rows"] = [[1]]
    bad.write_text(json.dumps(base))
    with pytest.raises(ValueError, match="unknown connector type"):
        fixture_rows_from_file(bad)
