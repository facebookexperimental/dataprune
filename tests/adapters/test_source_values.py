# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Source values are explicit, frozen outcomes, never truthy or falsy."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from typing import assert_never

import pytest

from dataprune.adapters.protocols import (
    NOT_REPORTED,
    Failed,
    Known,
    SourceValue,
    Unknown,
    failed_from,
    known_or_unknown,
)


def _label(value: SourceValue[int]) -> str:
    match value:
        case Known(number):
            return f"known {number}"
        case Unknown(reason):
            return f"unknown {reason}"
        case Failed(error, code):
            return f"failed {error} {code}"
        case _:
            assert_never(value)


def test_source_values_match_exhaustively() -> None:
    assert _label(Known(3)) == "known 3"
    assert _label(Unknown("absent")) == "unknown absent"
    assert _label(Failed("down", "query_failed")) == "failed down query_failed"
    assert Unknown("not reported by the adapter") == NOT_REPORTED


@pytest.mark.parametrize("value", [Known(False), Unknown("absent"), Failed("down")])
def test_source_value_truthiness_raises(value: object) -> None:
    with pytest.raises(TypeError, match="match on Known/Unknown/Failed"):
        bool(value)


def test_source_values_are_frozen_and_slotted() -> None:
    value = Known(3)
    with pytest.raises(FrozenInstanceError):
        value.value = 4  # type: ignore[misc]
    assert not hasattr(value, "__dict__")
    assert Known[int](3) == Known(3)


def test_source_value_helpers() -> None:
    assert known_or_unknown("", "absent") == Known("")
    assert known_or_unknown(0, "absent") == Known(0)
    assert known_or_unknown(None, "absent") == Unknown("absent")
    assert failed_from(ValueError("down"), "query_failed") == Failed("down", "query_failed")


def test_adapter_types_carry_source_values() -> None:
    from datetime import date

    from dataprune.adapters._contract import AdapterContractError, validate_columns_result
    from dataprune.adapters.protocols import (
        ColumnAge,
        ColumnReport,
        ProvenAge,
        RecencyCheckpoint,
        SchemaColumn,
    )

    report = ColumnReport("cold", "t", Known(0))
    assert report.created_on == NOT_REPORTED
    assert ProvenAge(90, date(2098, 1, 1)).ge_days == 90
    checkpoint = RecencyCheckpoint(Known({"cold": Known(ColumnAge(True))}))
    assert checkpoint.max_as_of == NOT_REPORTED
    for kind in (Known("native"), Unknown("absent"), Failed("down")):
        assert validate_columns_result("fake", "t", [SchemaColumn("cold", kind)])
    for raw in ("native", None):
        with pytest.raises(AdapterContractError, match="expected a source value"):
            validate_columns_result("fake", "t", [SchemaColumn("cold", raw)])  # type: ignore[arg-type]
    with pytest.raises(AdapterContractError, match="returned int for kind; expected str"):
        validate_columns_result("fake", "t", [SchemaColumn("cold", Known(3))])  # type: ignore[arg-type]
