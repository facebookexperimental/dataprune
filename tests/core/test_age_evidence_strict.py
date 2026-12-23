# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Age evidence: every reader uses the strict predicate.

An invalid proven age — a bool, a negative, a non-int, or above the
cap — reads as unknown age, fail-closed, and is never written.
"""

from __future__ import annotations

from datetime import UTC, date, datetime

import pytest

from dataprune.core.models import (
    AGE_FLOOR,
    MAX_PROVEN_AGE_DAYS,
    ColumnMetadata,
    EvidenceCard,
    Verdict,
    is_placeholder_timestamp,
    is_valid_proven_age,
    short_repr,
)
from dataprune.core.runs import _column_from_dict, _column_to_dict


@pytest.mark.parametrize("value", [None, 0, 1, 90, 36500])
def test_predicate_accepts_capped_non_negative_ints(value) -> None:
    assert is_valid_proven_age(value) is True


@pytest.mark.parametrize("value", [True, False, -1, -5, 1.5, "90", 36501, 10**100])
def test_predicate_rejects_invalid_ages(value) -> None:
    assert is_valid_proven_age(value) is False


def test_predicate_cap_is_100_years() -> None:
    assert MAX_PROVEN_AGE_DAYS == 36500


def test_is_placeholder_timestamp() -> None:
    assert date(1990, 1, 1) == AGE_FLOOR
    assert is_placeholder_timestamp(None) is False
    assert is_placeholder_timestamp("1970-01-01") is False
    assert is_placeholder_timestamp(date(1970, 1, 1)) is True
    assert is_placeholder_timestamp(date(1989, 12, 31)) is True
    assert is_placeholder_timestamp(date(1990, 1, 1)) is False
    assert is_placeholder_timestamp(date(1990, 1, 2)) is False
    assert is_placeholder_timestamp(datetime(1970, 1, 1, tzinfo=UTC)) is True
    assert is_placeholder_timestamp(datetime(1970, 1, 1)) is True


def _card(proven_age) -> EvidenceCard:
    return EvidenceCard(
        column=ColumnMetadata(
            name="c",
            table="t",
            query_count=0,
            created_date="",
            proven_age_ge_days=proven_age,
        ),
        verdict=Verdict.PRUNE,
        checks=[],
    )


@pytest.mark.parametrize("bad_age", [True, False, -5, 1.5, "90", 36501, 10**100])
def test_card_to_dict_never_writes_invalid_age(bad_age) -> None:
    data = _card(bad_age).to_dict()
    assert "proven_age_ge_days" not in data
    assert data["age_display"] == "unknown"


def test_card_to_dict_writes_valid_age() -> None:
    data = _card(90).to_dict()
    assert data["proven_age_ge_days"] == 90
    assert data["age_display"] == ">=90"


def _stored(proven_age) -> dict:
    return {
        "name": "c",
        "query_count": 0,
        "created_date": "",
        "proven_age_ge_days": proven_age,
    }


@pytest.mark.parametrize("bad_age", [True, False, -5, 1.5, "90", 36501, 10**100])
def test_column_from_dict_raises_on_invalid_age(bad_age) -> None:
    # A stored invalid age refuses the evidence as corrupt: reading it
    # as unknown would let a stale bogus proof survive a resume.
    with pytest.raises(TypeError, match="36500"):
        _column_from_dict(_stored(bad_age), table="t")


def test_column_from_dict_reads_valid_age() -> None:
    assert _column_from_dict(_stored(90), table="t").proven_age_ge_days == 90
    assert (
        _column_from_dict(
            {"name": "c", "query_count": 0, "created_date": ""}, table="t"
        ).proven_age_ge_days
        is None
    )


@pytest.mark.parametrize("bad_age", [True, False, -5, 1.5, "90", 36501, 10**100])
def test_column_to_dict_never_writes_invalid_age(bad_age) -> None:
    column = ColumnMetadata(
        name="c", table="t", query_count=0, created_date="", proven_age_ge_days=bad_age
    )
    assert "proven_age_ge_days" not in _column_to_dict(column)


def test_column_to_dict_writes_valid_age() -> None:
    column = ColumnMetadata(
        name="c", table="t", query_count=0, created_date="", proven_age_ge_days=90
    )
    assert _column_to_dict(column)["proven_age_ge_days"] == 90


def test_short_repr_leaves_short_values_alone() -> None:
    assert short_repr(90) == "90"
    assert short_repr("short") == "'short'"


def test_short_repr_truncates_huge_values() -> None:
    huge = "x" * 200000
    text = short_repr(huge)
    assert text.endswith("…")
    assert len(text) == 81
    assert huge not in text
    assert text.startswith("'" + "x" * 79)
