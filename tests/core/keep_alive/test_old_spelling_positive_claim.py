# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Old spellings need a positive claim from the adapter.

A stored spelling is an old spelling of a table only when the
adapter positively says so: its canonical form is that table,
or the spelling is one of the table's declared aliases. A
same-named table in another schema or database is another
table's key, never an old spelling by shared last part. When
the adapter truly cannot classify a spelling (no manifest),
the refusal names the missing information.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from dataprune.adapters._registry import ADAPTER_REGISTRY
from dataprune.core.keep_alive.holds import (
    find_old_decision_rows,
    is_old_spelling,
    old_spelling_refusal_message,
    spelling_set_for_adapter,
)
from dataprune.core.recommendations import RecommendationState

SNOW_TABLE = "DB.ANALYTICS.ORDERS"
UID = "model.demo.orders"
COLUMN = "cold"


def _snow_set(options=None):
    return spelling_set_for_adapter("snowflake", SNOW_TABLE, options=options)


def _rejected_row(table: str):
    return SimpleNamespace(
        table=table,
        column=COLUMN,
        state=RecommendationState.REJECTED,
        events=[],
    )


def test_same_named_table_in_another_schema_is_not_an_old_spelling() -> None:
    """DB.RAW.ORDERS is another table's key, not an old spelling of DB.ANALYTICS.ORDERS."""
    assert is_old_spelling("DB.RAW.ORDERS", SNOW_TABLE, _snow_set()) is False
    assert is_old_spelling("OTHERDB.PUBLIC.ORDERS", SNOW_TABLE, _snow_set()) is False
    assert is_old_spelling("DB.ANALYTICS.CUSTOMERS", SNOW_TABLE, _snow_set()) is False


def test_quoted_different_case_table_is_another_table() -> None:
    """Quoted parts keep case: "Orders" is not ORDERS under Snowflake rules."""
    assert is_old_spelling('"DB"."ANALYTICS"."Orders"', SNOW_TABLE, _snow_set()) is False


def test_other_schema_decision_row_does_not_refuse() -> None:
    """A decision on the other schema's table is not an old spelling here."""
    assert find_old_decision_rows(SNOW_TABLE, [_rejected_row("DB.RAW.ORDERS")], spelling_set=_snow_set()) == []  # fmt: skip


@pytest.mark.parametrize("spelling", ["cat.raw.orders", "othercat.analytics.orders"])
def test_databricks_same_named_table_is_not_an_old_spelling(spelling: str) -> None:
    """Databricks canonical forms place same-named tables elsewhere."""
    spelling_set = spelling_set_for_adapter(
        "databricks", "cat.analytics.orders", options={"database": "cat", "schema": "analytics"}
    )
    assert is_old_spelling(spelling, "cat.analytics.orders", spelling_set) is False


def test_partial_decision_row_under_scan_defaults_is_an_old_spelling() -> None:
    """A row stored as 'orders' canonicalizes to the table under its defaults."""
    options = {"database": "DB", "schema": "ANALYTICS"}
    found = find_old_decision_rows(
        SNOW_TABLE, [_rejected_row("orders")], spelling_set=_snow_set(options)
    )
    assert [item.table for item in found] == ["orders"]


def _manifest(path: Path) -> Path:
    path.write_text(
        json.dumps(
            {
                "metadata": {
                    "dbt_schema_version": "https://schemas.getdbt.com/dbt/manifest/v12.json"
                },
                "nodes": {
                    UID: {
                        "unique_id": UID,
                        "name": "orders",
                        "resource_type": "model",
                        "package_name": "demo",
                        "schema": "analytics",
                        "database": "prod",
                        "alias": "orders",
                        "identifier": "orders_tbl",
                        "columns": {COLUMN: {"name": COLUMN}},
                        "depends_on": {"nodes": []},
                        "compiled_code": "select 1 as cold",
                    }
                },
                "child_map": {},
            }
        )
    )
    return path


def test_declared_alias_is_an_old_spelling(tmp_path: Path) -> None:
    """With a manifest, the identifier alias positively claims the node."""
    manifest = _manifest(tmp_path / "manifest.json")
    spelling_set = spelling_set_for_adapter("dbt", UID, options={"manifest": str(manifest)})
    assert is_old_spelling("orders_tbl", UID, spelling_set) is True
    assert is_old_spelling("model.other.orders", UID, spelling_set) is False


def test_other_node_id_without_a_manifest_falls_back_to_last_part() -> None:
    """Without a manifest, canonical answers cannot place node IDs either."""
    spelling_set = spelling_set_for_adapter("dbt", UID)
    assert is_old_spelling("model.other.orders", UID, spelling_set) is True
    found = find_old_decision_rows(
        UID, [_rejected_row("model.other.orders")], spelling_set=spelling_set
    )
    assert [item.table for item in found] == ["model.other.orders"]
    assert getattr(found[0], "unclassifiable_reason", None)
    assert is_old_spelling("model.demo.customers", UID, spelling_set) is False


def test_bare_alias_without_a_manifest_refuses_naming_the_missing_information() -> None:
    """A bare alias without a manifest refuses, naming what is missing."""
    spelling_set = spelling_set_for_adapter("dbt", UID)
    found = find_old_decision_rows(UID, [_rejected_row("orders")], spelling_set=spelling_set)
    assert [item.table for item in found] == ["orders"]
    reason = getattr(spelling_set, "unclassifiable_reason", None)
    assert reason
    assert getattr(found[0], "unclassifiable_reason", None) == reason
    message = old_spelling_refusal_message("dbt", UID, found)
    assert "Some spellings cannot be classified without more information:" in message
    assert "cannot read the dbt manifest" in message


def test_case_variant_node_id_without_a_manifest_stays_refused_with_reason() -> None:
    """A case-variant node ID needs the manifest to tell it from this node."""
    spelling_set = spelling_set_for_adapter("dbt", UID)
    found = find_old_decision_rows(
        UID, [_rejected_row("model.demo.Orders")], spelling_set=spelling_set
    )
    assert [item.table for item in found] == ["model.demo.Orders"]
    assert getattr(found[0], "unclassifiable_reason", None)
    message = old_spelling_refusal_message("dbt", UID, found)
    assert "Some spellings cannot be classified without more information:" in message


class _AliasAdapter:
    """Hook-free adapter declaring aliases for one table."""

    @classmethod
    def table_aliases_offline(cls, table, options=None):
        return ["legacy_orders"] if table == "orders" else []


def test_hook_free_adapter_aliases_are_the_positive_claim(monkeypatch) -> None:
    """Declared aliases claim a spelling; a shared last part alone does not."""
    monkeypatch.setitem(ADAPTER_REGISTRY, "aliasonly", _AliasAdapter)
    spelling_set = spelling_set_for_adapter("aliasonly", "orders")
    assert is_old_spelling("legacy_orders", "orders", spelling_set) is True
    assert is_old_spelling("other.orders", "orders", spelling_set) is False


class _DefaultsAdapter:
    """Canonical hook filling the schema default, like a plugin's."""

    @classmethod
    def canonical_table_offline(cls, table, options=None):
        schema = (options or {}).get("schema") or "public"
        return table.lower() if "." in table else f"{schema.lower()}.{table.lower()}"


def test_defaults_only_claim_does_not_place_a_bare_key_elsewhere(monkeypatch) -> None:
    """A bare key the defaults place elsewhere still falls back to refusal."""
    monkeypatch.setitem(ADAPTER_REGISTRY, "defaultsplug", _DefaultsAdapter)
    spelling_set = spelling_set_for_adapter(
        "defaultsplug", "analytics.orders", options={"schema": "public"}
    )
    assert is_old_spelling("orders", "analytics.orders", spelling_set) is True
    assert is_old_spelling("public.orders", "analytics.orders", spelling_set) is False
    assert is_old_spelling('"a.b".orders', "analytics.orders", spelling_set) is False


def test_plain_spelling_set_keeps_the_last_part_fallback() -> None:
    """Legacy callers without adapter context keep today's rules exactly."""
    assert is_old_spelling("main.orders", "orders", {"orders"}) is True
    assert is_old_spelling("main.orders", "orders", None) is True
    assert is_old_spelling("other.orders", "orders", {"orders", "legacy"}) is False
    assert is_old_spelling("orders", "orders", {"orders"}) is False
