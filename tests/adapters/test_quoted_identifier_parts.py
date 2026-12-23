# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Quoted identifier parts for the Snowflake and Databricks adapters.

A quoted part ends at its closing quote: only a dot or the end of
the reference may follow, so a reference can never resolve to a
table other than the one its quoted part spells.
"""

import random

import pytest

from dataprune.adapters.databricks.identifiers import parse_table_reference, split_segments
from dataprune.adapters.snowflake.errors import SnowflakeAdapterError
from dataprune.adapters.snowflake.identifiers import (
    _split_identifier_parts,
    _split_table,
    canonical_table_name,
)


@pytest.mark.parametrize(
    "ref",
    [
        'DB.SCH."orders"_v2',
        '"a"b',
        '"a"x.b',
        '"a""b"c',
        '"a" .b',
    ],
)
def test_snowflake_text_after_closing_quote_is_refused(ref):
    with pytest.raises(SnowflakeAdapterError) as caught:
        _split_identifier_parts(ref)
    assert str(caught.value) == f"Invalid table name {ref!r}: text after a closing quote"


def test_snowflake_glued_text_never_names_another_table():
    with pytest.raises(SnowflakeAdapterError, match="text after a closing quote"):
        canonical_table_name('DB.SCH."orders"_v2', None, None)


@pytest.mark.parametrize(
    "ref",
    [
        "cat.sch.`orders`_v2",
        "`a`b",
        "`a``b`c",
        "`a` .b",
        "`a` ",
    ],
)
def test_databricks_text_after_closing_quote_is_refused(ref):
    with pytest.raises(ValueError) as caught:
        split_segments(ref)
    assert str(caught.value) == f"Invalid table name {ref!r}: text after a closing quote"


def test_databricks_glued_text_never_names_another_table():
    with pytest.raises(ValueError, match="text after a closing quote"):
        parse_table_reference("cat.sch.`orders`_v2", None, None)


def test_snowflake_quoted_third_part_before_a_fourth_part():
    # A dot after the closing quote starts the next part; the table
    # parser then refuses the four-part shape.
    assert _split_identifier_parts('DB.SCH."orders".x') == [
        ("DB", False),
        ("SCH", False),
        ("orders", True),
        ("x", False),
    ]
    with pytest.raises(SnowflakeAdapterError, match=r"expected \[db\.\[schema\.\]\]table"):
        _split_table('DB.SCH."orders".x', None, None)


@pytest.mark.parametrize(
    ("ref", "parts"),
    [
        ("db.sch.tbl", [("db", False), ("sch", False), ("tbl", False)]),
        ("_db$1.SCH.t2", [("_db$1", False), ("SCH", False), ("t2", False)]),
        ('DB.SCH."MixedCase"', [("DB", False), ("SCH", False), ("MixedCase", True)]),
        ('"my db"."S.CH"."Q""UOTE"', [("my db", True), ("S.CH", True), ('Q"UOTE', True)]),
        ('a."b.c".d', [("a", False), ("b.c", True), ("d", False)]),
        ('"a""b".c', [('a"b', True), ("c", False)]),
        ('"a`b".c', [("a`b", True), ("c", False)]),
        ('" a b ".c', [(" a b ", True), ("c", False)]),
        ('  DB.SCH."orders"  ', [("DB", False), ("SCH", False), ("orders", True)]),
        ("", [("", False)]),
        ("   ", [("", False)]),
        (".", [("", False), ("", False)]),
        ("a..b", [("a", False), ("", False), ("b", False)]),
        ("DB.SCH.", [("DB", False), ("SCH", False), ("", False)]),
        ('""', [("", True)]),
        ('a.""', [("a", False), ("", True)]),
    ],
)
def test_snowflake_identifier_parts(ref, parts):
    assert _split_identifier_parts(ref) == parts


@pytest.mark.parametrize(
    ("ref", "parts"),
    [
        ("cat.sch.tbl", [("cat", False), ("sch", False), ("tbl", False)]),
        ("Main.Demo.Wide_Events", [("Main", False), ("Demo", False), ("Wide_Events", False)]),
        ("cat_1.sch-2.tbl$3", [("cat_1", False), ("sch-2", False), ("tbl$3", False)]),
        ("`my cat`.`s.ch`.`we``ird`", [("my cat", True), ("s.ch", True), ("we`ird", True)]),
        ("cat.`sch`.tbl", [("cat", False), ("sch", True), ("tbl", False)]),
        ("`a``b`.c", [("a`b", True), ("c", False)]),
        ('`a"b`.c', [('a"b', True), ("c", False)]),
        ("` a b `.c", [(" a b ", True), ("c", False)]),
        ("", [("", False)]),
        (".", [("", False), ("", False)]),
        ("a..b", [("a", False), ("", False), ("b", False)]),
        ("cat.sch.", [("cat", False), ("sch", False), ("", False)]),
        ("``", [("", True)]),
        ("a.``", [("a", False), ("", True)]),
    ],
)
def test_databricks_identifier_parts(ref, parts):
    assert split_segments(ref) == parts


def test_snowflake_whitespace_handling():
    # Surrounding whitespace is stripped; bare whitespace inside the
    # reference stays in the part for the caller to refuse.
    assert _split_identifier_parts(" DB . SCH ") == [("DB ", False), (" SCH", False)]
    with pytest.raises(SnowflakeAdapterError, match="Invalid Snowflake identifier"):
        _split_table("DB .SCH.T", None, None)


def test_databricks_whitespace_handling():
    # Nothing is stripped: surrounding whitespace stays in the bare
    # parts for the caller to refuse.
    assert split_segments("  cat.sch.tbl  ") == [
        ("  cat", False),
        ("sch", False),
        ("tbl  ", False),
    ]
    assert split_segments("   ") == [("   ", False)]
    with pytest.raises(ValueError, match="space or forward slash"):
        parse_table_reference("  cat.sch.tbl  ", None, None)


@pytest.mark.parametrize(
    ("ref", "message"),
    [
        ('a"b"', "misplaced quote"),
        ('a. "b"', "misplaced quote"),
        ('"a', "unterminated quote"),
        # A doubled quote at the end is an escape, not a closing quote.
        ('"a""', "unterminated quote"),
    ],
)
def test_snowflake_misplaced_and_unterminated_quotes(ref, message):
    with pytest.raises(SnowflakeAdapterError) as caught:
        _split_identifier_parts(ref)
    assert str(caught.value) == f"Invalid table name {ref!r}: {message}"


@pytest.mark.parametrize(
    ("ref", "message"),
    [
        ("a`b`", "misplaced backtick"),
        ("a. `b`", "misplaced backtick"),
        (" `a`", "misplaced backtick"),
        ("`a", "unterminated quoted identifier"),
        ("`a``", "unterminated quoted identifier"),
    ],
)
def test_databricks_misplaced_and_unterminated_quotes(ref, message):
    with pytest.raises(ValueError) as caught:
        split_segments(ref)
    assert str(caught.value) == f"Invalid table name {ref!r}: {message}"


def test_empty_parts_are_refused_by_the_table_parsers():
    with pytest.raises(SnowflakeAdapterError, match="empty part"):
        _split_table("a..b", None, None)
    with pytest.raises(SnowflakeAdapterError, match="empty quoted part"):
        _split_table('""', None, None)
    with pytest.raises(ValueError, match="empty identifier part"):
        parse_table_reference("a..b", "Main", "Demo")
    with pytest.raises(ValueError, match="empty identifier part"):
        parse_table_reference("``", "Main", "Demo")


def test_snowflake_non_string_reference_is_refused():
    with pytest.raises(SnowflakeAdapterError, match="Invalid table name None"):
        _split_identifier_parts(None)


def _generated_references(quote):
    rng = random.Random(12345)
    bare = ["db", "SCH_1", "_t$2", "Orders", "x"]
    quoted = [
        "orders",
        "MixedCase",
        "a.b",
        "a b",
        " a ",
        "x/y",
        "%db",
        f"a{quote}b",
        f"a{quote}",
        quote,
    ]
    for _ in range(200):
        spelled = []
        parts = []
        for _ in range(rng.randint(1, 4)):
            if rng.random() < 0.5:
                text = rng.choice(bare)
                spelled.append(text)
                parts.append((text, False))
            else:
                text = rng.choice(quoted)
                spelled.append(quote + text.replace(quote, quote * 2) + quote)
                parts.append((text, True))
        yield ".".join(spelled), parts


def test_generated_valid_snowflake_references():
    for ref, parts in _generated_references('"'):
        assert _split_identifier_parts(ref) == parts


def test_generated_valid_databricks_references():
    for ref, parts in _generated_references("`"):
        assert split_segments(ref) == parts
