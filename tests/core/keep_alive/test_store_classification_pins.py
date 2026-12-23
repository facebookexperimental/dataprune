# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Store-only pins for the surviving classification branches.

Quoted spellings another adapter claims still classify by their
unquoted form; adapter-less classification is always ``other``;
declared-alias members map to their table; grammar-refused sources
map only explicitly. Each pin names the branch it keeps covered.
"""

from __future__ import annotations

import json
from pathlib import Path

from dataprune.core.keep_alive.holds import (
    SpellingSet,
    _declared_alias_target,
    _quoted_claimed_classification,
    _rekey_classify,
    _rekey_target_for,
    _validate_explicit_mapping,
    classify_spelling,
)

OLD = "model.demo.orders"
QUOTED_SNOWFLAKE = '"prod"."analytics"."orders"'
QUOTED_UNCLAIMED = '"zzz"."qqq"'


def _manifest(tmp_path: Path) -> dict[str, str | None]:
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "metadata": {
                    "dbt_schema_version": "https://schemas.getdbt.com/dbt/manifest/v12.json"
                },
                "nodes": {
                    OLD: {
                        "unique_id": OLD,
                        "name": "orders",
                        "resource_type": "model",
                        "package_name": "demo",
                        "schema": "analytics",
                        "database": "prod",
                        "alias": "orders",
                        "columns": {"cold": {"name": "cold"}},
                        "depends_on": {"nodes": []},
                        "compiled_code": "select 1",
                    }
                },
                "child_map": {},
            }
        ),
        encoding="utf-8",
    )
    return {"manifest": str(manifest)}


def test_quoted_claimed_key_classifies_by_unquoted_form(tmp_path: Path) -> None:
    """A quoted key another adapter claims takes its unquoted classification."""
    options = _manifest(tmp_path)
    assert _quoted_claimed_classification("dbt", QUOTED_SNOWFLAKE, options, role="input") == (
        "old",
        "model.demo.orders",
        ("snowflake", "databricks"),
    )


def test_quoted_non_other_spelling_returns_none(tmp_path: Path) -> None:
    """A quoted spelling this adapter places needs no claimed classification."""
    options = _manifest(tmp_path)
    assert _quoted_claimed_classification("dbt", "orders", options, role="input") is None


def test_quoted_unquoted_spelling_returns_none(tmp_path: Path) -> None:
    """An unquoted spelling never takes the quoted classification."""
    options = _manifest(tmp_path)
    assert _quoted_claimed_classification("dbt", "a.b", options, role="input") is None


def test_quoted_unclaimed_spelling_returns_none(tmp_path: Path) -> None:
    """A quoted spelling no adapter claims classifies nowhere."""
    from dataprune.core.keep_alive.holds import _claimed_by_other_adapter

    options = _manifest(tmp_path)
    assert _claimed_by_other_adapter("dbt", QUOTED_UNCLAIMED) == ()
    assert _quoted_claimed_classification("dbt", QUOTED_UNCLAIMED, options, role="input") is None


def test_quoted_claimed_unplaceable_returns_none(tmp_path: Path, monkeypatch) -> None:
    """A claimed quoted spelling whose unquoted form places nowhere stays None."""
    from dataprune.adapters._registry import ADAPTER_REGISTRY
    from dataprune.core.keep_alive.holds import _claimed_by_other_adapter

    class _EchoAdapter:
        synthetic_data = False

        @classmethod
        def canonical_table_offline(cls, table, options=None):
            return table

    monkeypatch.setitem(ADAPTER_REGISTRY, "echo-fake", _EchoAdapter)
    options = _manifest(tmp_path)
    assert _claimed_by_other_adapter("dbt", QUOTED_UNCLAIMED) == ("echo-fake",)
    assert _quoted_claimed_classification("dbt", QUOTED_UNCLAIMED, options, role="input") is None


def test_classify_without_adapter_is_other() -> None:
    """With no adapter every spelling is another adapter's business."""
    assert classify_spelling(None, "whatever") == ("other", None, ())


def test_rekey_target_unclassifiable_skips() -> None:
    """An unclassifiable row plans as a skip with no target."""
    assert _rekey_target_for("xx", None, {"xx": ("unclassifiable", None, ())}, "duckdb", None) == (
        None,
        "unclassifiable",
        (),
    )


def test_declared_alias_needs_declared_member() -> None:
    """A spelling outside the table's set is never its declared alias."""
    assert _declared_alias_target("duckdb", "x", "orders", None, {}) is False


def test_declared_alias_member_maps_to_table() -> None:
    """A declared member the adapter places nowhere maps to its table."""
    cache = {
        "main.orders": SpellingSet({"main.orders", "orders"}, adapter_name="duckdb", options=None)
    }
    assert _declared_alias_target("duckdb", "orders", "main.orders", None, cache) is True


def test_rekey_classify_declared_alias_maps_old() -> None:
    """A canonical spelling that is its scope's declared alias rekeys as old."""
    cache = {
        "main.orders": SpellingSet({"main.orders", "orders"}, adapter_name="duckdb", options=None)
    }
    assert _rekey_classify(
        {"orders": ("canonical", None, ())},
        "duckdb",
        "orders",
        None,
        "main.orders",
        cache,
    ) == ("old", "main.orders", ())


def test_validate_grammar_source_maps_explicitly() -> None:
    """A grammar-refused source never raises: the operator asserts its target."""
    assert _validate_explicit_mapping("snowflake", ('"unterminated', "DB.SCH.T"), None) is None
