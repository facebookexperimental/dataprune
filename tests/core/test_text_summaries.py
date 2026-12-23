# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Summaries for warnings that name failing items grouped by cause."""

from __future__ import annotations

import pytest

from dataprune.core.text import CauseSummary, capped_names, summarize_causes


def test_capped_names_empty() -> None:
    """No names stay empty."""
    assert capped_names([]) == []


def test_capped_names_ten_pass_through() -> None:
    """Ten names need no cap."""
    names = [f"col{i}" for i in range(10)]
    assert capped_names(names) == names


def test_capped_names_eleven_add_overflow() -> None:
    """The eleventh name becomes an overflow count."""
    names = [f"col{i}" for i in range(11)]
    assert capped_names(names) == [*names[:10], "and 1 more"]


def test_capped_names_custom_limit() -> None:
    """A custom limit caps earlier."""
    assert capped_names(["a", "b", "c"], limit=2) == ["a", "b", "and 1 more"]
    assert capped_names(["a", "b"], limit=2) == ["a", "b"]


def test_summarize_causes_empty() -> None:
    """An empty mapping summarizes to nothing shown and no overflow."""
    assert summarize_causes({}) == CauseSummary(shown=(), overflow=None)


def test_summarize_causes_few_keeps_insertion_order() -> None:
    """Three causes are all shown, in the mapping's order."""
    summary = summarize_causes({"b down": ["c1"], "a down": ["c2"], "c down": ["c3"]})
    assert summary == CauseSummary(
        shown=(
            ("b down", ("c1",)),
            ("a down", ("c2",)),
            ("c down", ("c3",)),
        ),
        overflow=None,
    )


def test_summarize_causes_five_has_no_overflow() -> None:
    """Exactly five causes are all shown."""
    causes = {f"cause{i}": [f"col{i}"] for i in range(5)}
    summary = summarize_causes(causes)
    assert [cause for cause, _ in summary.shown] == [f"cause{i}" for i in range(5)]
    assert summary.overflow is None


def test_summarize_causes_sixth_singular() -> None:
    """One hidden cause reads as one cause across one column."""
    causes = {f"cause{i}": [f"col{i}"] for i in range(6)}
    summary = summarize_causes(causes)
    assert [cause for cause, _ in summary.shown] == [f"cause{i}" for i in range(5)]
    assert summary.overflow == "and 1 more cause across 1 column"


def test_summarize_causes_sixth_plural_columns() -> None:
    """One hidden cause over two columns pluralizes only the columns."""
    causes = {f"cause{i}": [f"col{i}"] for i in range(5)}
    causes["cause5"] = ["col5", "col6"]
    summary = summarize_causes(causes)
    assert summary.overflow == "and 1 more cause across 2 columns"


def test_summarize_causes_overflow_counts_distinct_columns() -> None:
    """A name under two hidden causes counts once in the overflow."""
    causes = {f"cause{i}": [f"col{i}"] for i in range(5)}
    causes["cause5"] = ["shared", "only5"]
    causes["cause6"] = ["shared", "only6"]
    summary = summarize_causes(causes)
    assert [cause for cause, _ in summary.shown] == [f"cause{i}" for i in range(5)]
    assert summary.overflow == "and 2 more causes across 3 columns"


def test_summarize_causes_caps_names_inside_shown() -> None:
    """Shown causes carry at most ten names each."""
    causes = {"down": [f"col{i}" for i in range(12)]}
    summary = summarize_causes(causes)
    assert summary.shown == (("down", tuple(f"col{i}" for i in range(10)) + ("and 2 more",)),)
    assert summary.overflow is None


def test_summarize_causes_custom_limits() -> None:
    """Custom limits cap earlier on both axes."""
    causes = {f"cause{i}": [f"c{i}a", f"c{i}b", f"c{i}c"] for i in range(3)}
    summary = summarize_causes(causes, max_causes=2, max_names=2)
    assert summary.shown == (
        ("cause0", ("c0a", "c0b", "and 1 more")),
        ("cause1", ("c1a", "c1b", "and 1 more")),
    )
    assert summary.overflow == "and 1 more cause across 3 columns"


def test_summarize_causes_zero_limits_raise() -> None:
    """A limit below one is not a summary."""
    with pytest.raises(ValueError):
        summarize_causes({"down": ["c"]}, max_causes=0)
    with pytest.raises(ValueError):
        summarize_causes({"down": ["c"]}, max_names=0)
