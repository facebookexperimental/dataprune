# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Hold table keys and refusals."""

import pytest
from helpers import fixture_path

from dataprune.adapters import ADAPTER_REGISTRY
from dataprune.adapters._contract import AdapterContractError
from dataprune.core.table_identity import HoldKeyRefusedError, hold_table_key

CANON = "model.jaffle_shop.stg_orders"


def _refused(fn):
    with pytest.raises(HoldKeyRefusedError) as caught:
        fn()
    assert "\n" not in caught.value.message
    return caught.value


def test_hooked():
    """Canonical, alias and case variants."""
    options = {"manifest": str(fixture_path("dbt_manifest.json"))}
    assert hold_table_key("dbt", CANON, options) == CANON
    error = _refused(lambda: hold_table_key("dbt", "stg_orders", options))
    assert error.suggested == (CANON,)
    assert error.message == (
        f"'stg_orders' is an old spelling for adapter dbt: record the hold under '{CANON}'."
    )
    assert hold_table_key("snowflake", "DB.SCH.T", {}) == "DB.SCH.T"
    assert _refused(lambda: hold_table_key("snowflake", "db.sch.t", {})).suggested == ("DB.SCH.T",)
    assert hold_table_key("databricks", "cat.sch.t", {}) == "cat.sch.t"
    assert _refused(lambda: hold_table_key("databricks", "CAT.SCH.T", {})).suggested == (
        "cat.sch.t",
    )


def test_duckdb():
    """Exact, case, partial and unrecorded."""
    recorded = ("synthetic_wide_table",)
    assert hold_table_key("duckdb", recorded[0], recorded_tables=recorded) == recorded[0]
    error = _refused(
        lambda: hold_table_key("duckdb", "SYNTHETIC_WIDE_TABLE", recorded_tables=recorded)
    )
    assert error.suggested == recorded
    assert "records this table as 'synthetic_wide_table'" in error.message
    error = _refused(
        lambda: hold_table_key("duckdb", "main.synthetic_wide_table", recorded_tables=recorded)
    )
    assert error.suggested == recorded
    assert "may name 'synthetic_wide_table'" in error.message
    assert hold_table_key("duckdb", "new_table") == "new_table"
    error = _refused(lambda: hold_table_key("duckdb", "T\nX", recorded_tables=("t\nx",)))
    assert "\\n" in error.message


def test_raising_and_declining(monkeypatch):
    """Contract propagates; declining refuses."""

    class Raising:
        @classmethod
        def canonical_table_offline(cls, table, options=None):
            raise RuntimeError("boom")

    monkeypatch.setitem(ADAPTER_REGISTRY, "holdkeyfake", Raising)
    with pytest.raises(AdapterContractError, match="boom"):
        hold_table_key("holdkeyfake", "t")

    class Declining:
        def canonical_table(self, table):
            return None

    error = _refused(lambda: hold_table_key("duckdb", "t", adapter_instance=Declining()))
    assert "declined" in error.message


def test_suffix_and_variants():
    """Only proper suffixes refuse; variants sorted."""
    assert hold_table_key("duckdb", "b.t", recorded_tables=("a.t",)) == "b.t"
    assert _refused(
        lambda: hold_table_key("duckdb", "t", recorded_tables=("main.t",))
    ).suggested == ("main.t",)
    assert _refused(
        lambda: hold_table_key("duckdb", "db.main.t", recorded_tables=("t",))
    ).suggested == ("t",)
    assert _refused(
        lambda: hold_table_key("duckdb", "t", recorded_tables=("main.t", "a.t", "x"))
    ).suggested == ("a.t", "main.t")
    error = _refused(
        lambda: hold_table_key("duckdb", "table", recorded_tables=("Table", "TABLE", '"table"'))
    )
    assert error.suggested == ('"table"', "TABLE", "Table")
    assert all(f"'{name}'" in error.message for name in error.suggested)

    class Declining:
        def canonical_table(self, table):
            return None

    error = _refused(lambda: hold_table_key("duckdb", "t", adapter_instance=Declining()))
    assert error.message == "the adapter's canonical_table hook declined to place it"


def test_quoted_parts_and_blank():
    """Quoted dots stay one part; blank/unterminated refuse."""
    assert hold_table_key("duckdb", '"a.b"', recorded_tables=("a.b",)) == '"a.b"'
    assert hold_table_key("duckdb", "a.b", recorded_tables=('"a.b"',)) == "a.b"
    assert hold_table_key("duckdb", '"my.t"', recorded_tables=("t",)) == '"my.t"'
    assert hold_table_key("duckdb", "t", recorded_tables=('"my.t"',)) == "t"
    assert hold_table_key("duckdb", "straße", recorded_tables=("STRASSE",)) == "straße"
    for typed in ("", "   ", '"t', "`t", "[t"):
        _refused(lambda typed=typed: hold_table_key("duckdb", typed))


@pytest.mark.parametrize("adapter", ["dbt", "snowflake", "databricks"])
@pytest.mark.parametrize("typed", ["", "   ", '"t', "`t"])
def test_hooked_blank_parity(adapter, typed):
    """Hooked errors exactly match resolve_table."""
    from dataprune.core.table_identity import resolve_table

    options = {"manifest": str(fixture_path("dbt_manifest.json"))} if adapter == "dbt" else {}
    with pytest.raises(Exception) as expected:
        resolve_table(adapter, typed, options)
    with pytest.raises(type(expected.value)) as caught:
        hold_table_key(adapter, typed, options)
    assert str(caught.value) == str(expected.value)
