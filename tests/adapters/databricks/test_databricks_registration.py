# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Databricks registration: entry point, registry, and declared hooks.

The adapter is a built-in: it registers unconditionally (its module
imports only stdlib and sqlglot), and scans fail only at connect when
the drivers are missing. The generic entry-point match is covered by
``test_builtin_adapters_match_pyproject_entry_points``; these pin the
Databricks-specific values.
"""

from __future__ import annotations

import pytest
from helpers import TESTS_DIR
from strict_cli_runner import StrictCliRunner

from dataprune.adapters import ADAPTER_REGISTRY, RESERVED_BUILTIN_ADAPTER_NAMES
from dataprune.adapters.databricks import DatabricksAdapter
from dataprune.adapters.discovery import check_adapter_contract
from dataprune.cli.app import cli

TABLE = "dataprune_demo.demo.wide_events"


def test_registered_after_snowflake_and_reserved():
    assert "databricks" in ADAPTER_REGISTRY
    assert ADAPTER_REGISTRY["databricks"] is DatabricksAdapter
    names = list(ADAPTER_REGISTRY)
    assert names.index("databricks") > names.index("snowflake")
    assert "databricks" in RESERVED_BUILTIN_ADAPTER_NAMES


def test_pyproject_entry_point_resolves_to_adapter():
    import tomllib

    repo = TESTS_DIR.parent
    with (repo / "pyproject.toml").open("rb") as handle:
        declared = tomllib.load(handle)["project"]["entry-points"]["dataprune.adapters"]
    assert declared["databricks"] == "dataprune.adapters.databricks:DatabricksAdapter"


def test_contract_passes():
    check_adapter_contract("databricks", DatabricksAdapter)


def test_list_adapters_shows_databricks():
    out = StrictCliRunner().invoke(cli, ["list-adapters"])
    assert out.exit_code == 0, out.output
    assert "- databricks: dataprune.adapters.databricks.DatabricksAdapter" in out.output


def test_list_adapters_driver_suffix(monkeypatch):
    monkeypatch.setattr(DatabricksAdapter, "driver_available", classmethod(lambda cls: False))
    out = StrictCliRunner().invoke(cli, ["list-adapters", "-a", "databricks"])
    assert out.exit_code == 0, out.output
    assert (
        'driver not installed: pip install -e ".[databricks]" from your DataPrune checkout'
        in " ".join(out.output.split())
    )
    monkeypatch.setattr(DatabricksAdapter, "driver_available", classmethod(lambda cls: True))
    out = StrictCliRunner().invoke(cli, ["list-adapters", "-a", "databricks"])
    assert out.exit_code == 0, out.output
    assert "driver not installed" not in out.output


def test_missing_connector_error_names_checkout_install(monkeypatch):
    import sys

    from dataprune.adapters.databricks import DatabricksAdapterError

    monkeypatch.setitem(sys.modules, "databricks", None)
    adapter = DatabricksAdapter(
        server_hostname="example.cloud.databricks.com",
        http_path="/sql/1.0/warehouses/abc123",
    )
    with pytest.raises(
        DatabricksAdapterError,
        match=r'pip install -e "\.\[databricks\]"` from your DataPrune checkout',
    ):
        adapter.get_all_columns(TABLE)


# ---------------------------------------------------------------------------
# Declared hooks
# ---------------------------------------------------------------------------


def test_display_name_dialect_and_lineage_default():
    assert DatabricksAdapter.display_name == "Databricks"
    assert DatabricksAdapter.emit_dialect == "databricks"
    assert DatabricksAdapter.lineage_guard_default == (
        True,
        "Unity Catalog lineage decides REVIEW routing",
    )


def test_emit_header_notes_name_caveat_prerequisite_and_removal():
    notes = DatabricksAdapter.emit_header_notes(None)
    assert len(notes) == 3
    assert "projection reads only" in notes[0]
    assert "REVIEW" in notes[0]
    assert "delta.columnMapping.mode = 'name'" in notes[1]
    assert "REORG TABLE" in notes[2]
    assert "VACUUM" in notes[2]
    assert "time travel" in notes[2]


def test_canonical_table_offline_options_beat_env(monkeypatch):
    monkeypatch.setenv("DATABRICKS_CATALOG", "ENV_CAT")
    monkeypatch.setenv("DATABRICKS_SCHEMA", "ENV_SCH")
    assert (
        DatabricksAdapter.canonical_table_offline(
            "tbl", {"database": "OPT_DB", "schema": "OPT_SCH"}
        )
        == "opt_db.opt_sch.tbl"
    )
    assert (
        DatabricksAdapter.canonical_table_offline("tbl", {"database": ""}) == "env_cat.env_sch.tbl"
    )
    assert DatabricksAdapter.canonical_table_offline("db.sch.tbl", {}) == "db.sch.tbl"
    assert DatabricksAdapter.canonical_table_offline("CAT.SCH.TBL") == "cat.sch.tbl"


def test_canonical_table_offline_needs_defaults_for_partial(monkeypatch):
    monkeypatch.delenv("DATABRICKS_CATALOG", raising=False)
    monkeypatch.delenv("DATABRICKS_SCHEMA", raising=False)
    with pytest.raises(ValueError, match="one-part name needs"):
        DatabricksAdapter.canonical_table_offline("tbl", {})


def test_offline_context_evident(monkeypatch):
    for var in (
        "DATABRICKS_SERVER_HOSTNAME",
        "DATABRICKS_HTTP_PATH",
        "DATABRICKS_CATALOG",
        "DATABRICKS_SCHEMA",
    ):
        monkeypatch.delenv(var, raising=False)
    assert DatabricksAdapter.offline_context_evident() is False
    monkeypatch.setenv("DATABRICKS_CATALOG", "cat")
    assert DatabricksAdapter.offline_context_evident() is True


# ---------------------------------------------------------------------------
# Keep-alive tag matcher
# ---------------------------------------------------------------------------


def _matches(match, key: str, table: str, column: str) -> bool:
    """Whether the pair a stored codec key names matches."""
    stored_table, dot, stored_column = key.rpartition(".")
    if not dot:
        return False
    return match(stored_table, stored_column, table, column)


def test_matcher_full_bare_and_casefolded():
    match = DatabricksAdapter.keep_alive_tag_matcher(
        {"database": "dataprune_demo", "schema": "demo"}
    )
    assert _matches(match, "dataprune_demo.demo.wide_events.unused_notes", TABLE, "unused_notes")
    assert _matches(match, "dataprune_demo.demo.wide_events.UNUSED_NOTES", TABLE, "unused_notes")
    assert _matches(match, "wide_events.unused_notes", TABLE, "unused_notes")
    assert _matches(match, "demo.wide_events.unused_notes", TABLE, "unused_notes")
    assert not _matches(match, "dataprune_demo.demo.other.unused_notes", TABLE, "unused_notes")
    assert not _matches(match, "dataprune_demo.demo.wide_events.other", TABLE, "unused_notes")
    assert not _matches(
        match, "dataprune_demo.demo.wide_events_view_base.unused_notes", TABLE, "unused_notes"
    )
    assert not _matches(match, "not a key", TABLE, "unused_notes")


def test_matcher_bare_uses_scan_table_parts():
    match = DatabricksAdapter.keep_alive_tag_matcher(None)
    assert _matches(match, "wide_events.unused_notes", TABLE, "unused_notes")
    assert not _matches(match, "other.unused_notes", TABLE, "unused_notes")


def test_matcher_options_missing_one_falls_back_to_scan_table(monkeypatch):
    monkeypatch.setenv("DATABRICKS_CATALOG", "dataprune_demo")
    monkeypatch.delenv("DATABRICKS_SCHEMA", raising=False)
    match = DatabricksAdapter.keep_alive_tag_matcher({"database": "dataprune_demo"})
    assert _matches(match, "wide_events.unused_notes", TABLE, "unused_notes")


def test_removal_matcher_lifts_only_exact_or_fully_qualified():
    match = DatabricksAdapter.keep_alive_tag_matcher(
        {"database": "dataprune_demo", "schema": "demo"}, for_removal=True
    )
    # Exact spelling lifts.
    assert _matches(match, "dataprune_demo.demo.wide_events.unused_notes", TABLE, "unused_notes")
    # A bare key never lifts: it may belong to another adapter.
    assert not _matches(match, "wide_events.unused_notes", TABLE, "unused_notes")
    assert not _matches(match, "demo.wide_events.unused_notes", TABLE, "unused_notes")
    # A fully-qualified key for another table never lifts.
    assert not _matches(match, "dataprune_demo.demo.other.unused_notes", TABLE, "unused_notes")


def test_matcher_quoted_part_with_space():
    match = DatabricksAdapter.keep_alive_tag_matcher({"database": "cat", "schema": "sch"})
    assert _matches(match, "`my table`.col", "cat.sch.`my table`", "col")
    assert not _matches(match, "`my table`.col", "cat.sch.other", "col")
