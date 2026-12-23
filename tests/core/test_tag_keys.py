# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""The tag-key codec separates table from column exactly."""

from dataprune.core.tag_keys import decode_tag_key, encode_tag_key, tag_key_pairs


def test_codec_round_trips_dotted_tables_and_columns() -> None:
    for table, column in [
        ("a.b", "c"),
        ("a", "b.c"),
        ("model.demo.orders.v1", "c"),
        ("model.demo.orders", "v1.c"),
        ("t", "c"),
        ("", ""),
        ("a", ""),
    ]:
        assert decode_tag_key(encode_tag_key(table, column)) == (table, column)


def test_codec_key_holds_the_table_length() -> None:
    assert encode_tag_key("a.b", "c") == "3.a.b.c"
    assert encode_tag_key("a", "b.c") == "1.a.b.c"
    assert encode_tag_key("a.b", "c") != encode_tag_key("a", "b.c")


def test_flat_key_is_not_a_codec_key() -> None:
    assert decode_tag_key("a.b.c") is None
    assert decode_tag_key("orders.cold") is None
    assert decode_tag_key("no-dot") is None


def test_codec_key_means_exactly_one_pair() -> None:
    """A codec key means its decoded pair and nothing else."""
    assert tag_key_pairs(encode_tag_key("a.b", "c")) == [("a.b", "c")]
    assert tag_key_pairs(encode_tag_key("a", "b.c")) == [("a", "b.c")]
    assert tag_key_pairs("3.foo.bar") == [("foo", "bar")]


def test_decode_is_strict_about_the_length_prefix() -> None:
    """Forms the writer never produces never decode as codec keys."""
    for key in ["+3.foo.bar", " 3.foo.bar", "3 .foo.bar", "01.orders.cold", "1_0.a.b", "-0.a.b"]:
        assert decode_tag_key(key) is None, key
    assert decode_tag_key("٣.foo.bar") is None
    assert decode_tag_key("00.orders.cold") is None
    assert decode_tag_key("0..c") == ("", "c")
    assert decode_tag_key("1.t.") == ("t", "")


def test_non_decoding_key_means_no_pair() -> None:
    """A flat key means no pair: load refuses it instead of guessing a split."""
    assert tag_key_pairs("a.b.c") == []
    assert tag_key_pairs("orders.cold") == []
    assert tag_key_pairs("nodot") == []
