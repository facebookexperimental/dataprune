# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Markdown code spans fence with more backticks than the name holds."""

from __future__ import annotations

from dataprune.core.emit import code_span


def test_plain_name_single_fence():
    assert code_span("ok_col") == "`ok_col`"


def test_angle_brackets_stay_raw_in_span():
    assert code_span("a<b") == "`a<b`"


def test_backtick_name_gets_longer_fence():
    assert code_span("a`b") == "``a`b``"


def test_backtick_edges_get_padding():
    assert code_span("`x`") == "`` `x` ``"


def test_one_sided_backtick_gets_padding():
    assert code_span("a`") == "`` a` ``"
    assert code_span("`a") == "`` `a ``"


def test_space_edges_get_padding():
    assert code_span(" a ") == "`  a  `"
    assert code_span(" a") == "` a`"
    assert code_span("a ") == "`a `"


def test_control_characters_stay_escaped():
    assert code_span("a\nb") == "`a\\nb`"
    assert code_span("a\rb") == "`a\\rb`"
    assert code_span("a\u2028b") == "`a\\u2028b`"
