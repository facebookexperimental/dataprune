# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Identifier tests for the Databricks adapter."""

import pytest

from dataprune.adapters.databricks.identifiers import (
    parse_table_reference,
    validate_container_name,
    validate_stored_column_name,
)


def test_three_part_lowercases_table_parts():
    assert parse_table_reference("Main.Demo.Wide_Events", None, None) == (
        "main",
        "demo",
        "wide_events",
    )


def test_two_part_uses_catalog_default():
    assert parse_table_reference("Demo.Wide_Events", "Main", None) == (
        "main",
        "demo",
        "wide_events",
    )


def test_one_part_uses_both_defaults():
    assert parse_table_reference("Wide_Events", "Main", "Demo") == (
        "main",
        "demo",
        "wide_events",
    )


def test_partial_names_without_defaults_fail():
    with pytest.raises(ValueError, match="two-part"):
        parse_table_reference("Demo.Wide_Events", None, None)
    with pytest.raises(ValueError, match="one-part"):
        parse_table_reference("Wide_Events", "Main", None)


def test_backtick_escape_and_quoted_space():
    assert parse_table_reference("`we``ird`.Demo", "Main", None) == (
        "main",
        "we`ird",
        "demo",
    )
    assert parse_table_reference("`my table`.Demo.T", None, None) == (
        "my table",
        "demo",
        "t",
    )
    assert parse_table_reference("`main`.`demo`.`we``ird`", None, None) == (
        "main",
        "demo",
        "we`ird",
    )


def test_rejected_references():
    for bad in (
        "",
        "a.b.c.d",
        "a..b",
        "a b.c",
        "a/b.c",
        "`unterminated.c",
        "a`b.c",
        "a.\x01b",
        "x" * 256 + ".b",
    ):
        with pytest.raises(ValueError, match="Invalid table name"):
            parse_table_reference(bad, "Main", "Demo")


def test_quoted_part_with_period_is_rejected():
    # The canonical key joins parts with periods, so a part holding one
    # would make the key ambiguous.
    with pytest.raises(ValueError, match="period"):
        parse_table_reference("`a.b`.c", "Main", None)


def test_container_and_column_names():
    assert validate_container_name("Main", "catalog") == "main"
    with pytest.raises(ValueError):
        validate_container_name("my catalog", "catalog")
    assert validate_stored_column_name("Mixed_Case") == "Mixed_Case"
    assert validate_stored_column_name("with space") == "with space"
    with pytest.raises(ValueError):
        validate_stored_column_name("")
    with pytest.raises(ValueError):
        validate_stored_column_name(None)


def test_canonical_parts_returns_none_for_unparseable_reference():
    """An unparseable reference has no canonical parts."""
    from dataprune.adapters.databricks import _canonical_parts

    assert _canonical_parts("`unterminated.c", "Main", "Demo") is None


def test_tag_matches_table_never_matches_unparseable_table():
    """An unparseable scanned table matches nothing."""
    from dataprune.adapters.databricks import _tag_matches_table

    assert _tag_matches_table("wide_events", "held", "`unterminated.c", "held") is False


def test_quoted_identifier_refusal_names_unterminated_quote():
    """An unterminated backtick quote refuses with its reason."""
    from dataprune.adapters.databricks import DatabricksAdapter

    refusal = DatabricksAdapter.quoted_identifier_refusal("`unterminated")
    assert refusal is not None
    assert "unterminated" in refusal
