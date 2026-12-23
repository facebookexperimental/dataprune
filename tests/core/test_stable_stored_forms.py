# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Literal pins for stored forms stores key on.

The tag-key codec, the Snowflake, Databricks, and dbt canonical
spellings, and the ordinary schema fingerprint carry literal pins
beside their own code. These cases pin the forms without one.
"""

from __future__ import annotations

from dataprune.adapters._accessors import adapter_canonical_table_offline
from dataprune.core.models import KeepAliveTag, unknown_tag_keys
from dataprune.core.recommendations import recommendation_id_for, schema_fingerprint_for_table


def test_duckdb_canonical_key_is_the_spelling_as_given() -> None:
    assert adapter_canonical_table_offline("duckdb", "Main.Orders") == "Main.Orders"


def test_tag_entry_stores_the_stable_field_names() -> None:
    entry = KeepAliveTag(
        tag="keep",
        reason="audit",
        expires_at="2027-03-31",  # date-literal: parse-only
        actor="operator",
        created_at="2026-01-02T03:04:05+00:00",
        adapter="dbt",
        copied_from="prod.analytics.orders",
    ).model_dump(mode="json")
    assert entry == {
        "tag": "keep",
        "reason": "audit",
        "expires_at": "2027-03-31",  # date-literal: parse-only
        "actor": "operator",
        "created_at": "2026-01-02T03:04:05Z",
        "adapter": "dbt",
        "copied_from": "prod.analytics.orders",
    }
    assert unknown_tag_keys(entry) == []


def test_recommendation_id_literal_ordinary_and_escaped() -> None:
    assert (
        recommendation_id_for("snowflake", "DB.ANALYTICS.ORDERS", "AMOUNT", "abc123", 0)
        == "rec_058ad9faa2ba460a"
    )
    assert recommendation_id_for("snowflake", r"a\|b", "c|d", "fp", 2) == "rec_18b6a853c6d4b66b"


def test_schema_fingerprint_v2_literal() -> None:
    # Surrounding whitespace and a colon name take the framed form;
    # the type keeps its strip/lower normalisation, a missing type "".
    assert (
        schema_fingerprint_for_table({" x ": " VARCHAR ", "a:b": "INT", "gone": None})
        == "8c7219be0efe69de5f4ec6805baf23e6c10a3b47192448abcd34f88cbb166d88"
    )
