# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Constrained config types and the strict base config sections share."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Annotated, Any

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    TypeAdapter,
    ValidationError,
    ValidationInfo,
)


def _strict_float(value: Any, info: ValidationInfo) -> float:
    """Accept an int or a float for a float field; reject anything else.

    Booleans are integers in Python, and strings coerce in lax mode, so
    both need an explicit rejection here. The field name rides the
    error so the failure names the misconfigured field.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        field = info.field_name or "value"
        raise ValueError(
            f"{field} must be a number, got {type(value).__name__}",
        )
    try:
        return float(value)
    except OverflowError:
        field = info.field_name or "value"
        raise ValueError(
            f"{field} must be a number, got an integer too large to represent",
        ) from None


StrictFloatAllowingInt = Annotated[float, BeforeValidator(_strict_float)]

#: A fraction of a whole: finite, between 0 and 1, and a number rather
#: than a string or a boolean. The config field and its flag validate
#: through this one type, so neither path accepts what the other refuses.
UnitFraction = Annotated[
    float,
    Field(ge=0, le=1, allow_inf_nan=False),
    BeforeValidator(_strict_float),
]


class StrictModel(BaseModel):
    """Base for config sections: finite numbers, validated on assignment.

    A value that reaches a loaded config after parsing meets the same
    checks a config-file value meets, so no later write can disable a
    guard with a number its field would have refused. Each section
    keeps its own rule for unknown keys.
    """

    model_config = ConfigDict(allow_inf_nan=False, validate_assignment=True)


#: A count of things that must exist: an integer above zero, never a
#: boolean, a float or a string that lax parsing would coerce.
PositiveInt = Annotated[int, Field(gt=0, strict=True)]

_UNIT_FRACTION_ADAPTER = TypeAdapter(UnitFraction)
_POSITIVE_INT_ADAPTER = TypeAdapter(PositiveInt)


def checked_unit_fraction(field: str, value: object) -> float:
    """Validate a fraction through ``UnitFraction``, naming the field.

    Constructors that are not pydantic models check their rates here,
    so they refuse exactly what a config field refuses.

    Args:
        field: Name the error carries.
        value: Candidate fraction.

    Returns:
        The fraction as a float.

    Raises:
        ValueError: The value is not a finite number between 0 and 1.
    """
    try:
        return _UNIT_FRACTION_ADAPTER.validate_python(value)
    except ValidationError:
        raise ValueError(f"{field} must be a finite number between 0 and 1") from None


def checked_positive_int(field: str, value: object) -> int:
    """Validate a count through ``PositiveInt``, naming the field.

    Args:
        field: Name the error carries.
        value: Candidate count.

    Returns:
        The count.

    Raises:
        ValueError: The value is not a positive integer.
    """
    try:
        return _POSITIVE_INT_ADAPTER.validate_python(value)
    except ValidationError:
        raise ValueError(f"{field} must be a positive integer") from None


_ASCII_INTEGER_RE = re.compile(r"[0-9]+")


def parse_ascii_integer(raw: str) -> int:
    """Parse an unsigned integer written with ASCII digits only.

    Signs, underscores, spaces, and non-ASCII digits are refused, so a
    value has one spelling family in every locale. Leading zeros are
    accepted.

    Args:
        raw: Text to parse, without surrounding whitespace.

    Returns:
        The non-negative integer.

    Raises:
        ValueError: The text is not ASCII digits, or has too many
            digits for Python to convert.
    """
    if not isinstance(raw, str) or _ASCII_INTEGER_RE.fullmatch(raw) is None:
        raise ValueError("expected ASCII digits only")
    try:
        return int(raw)
    except ValueError:
        raise ValueError("expected ASCII digits only") from None


@dataclass(frozen=True)
class Seconds:
    """A bounded integer number of seconds, written with ASCII digits.

    Args:
        minimum: Smallest accepted value, zero or more.
        maximum: Largest accepted value, or None for no upper bound.
    """

    minimum: int
    maximum: int | None = None

    def __post_init__(self) -> None:
        if (
            type(self.minimum) is not int
            or self.minimum < 0
            or (
                self.maximum is not None
                and (type(self.maximum) is not int or self.maximum < self.minimum)
            )
        ):
            raise ValueError(
                "seconds bounds must be integers with 0 <= minimum <= maximum",
            )

    @property
    def _expected(self) -> str:
        """The accepted spelling and bounds, for a refusal message."""
        if self.maximum is None:
            return f"expected an ASCII integer number of seconds of at least {self.minimum}"
        return f"expected an ASCII integer number of seconds from {self.minimum} to {self.maximum}"

    def parse(self, raw: str) -> int:
        """Parse one value of this type.

        Args:
            raw: Text to parse, without surrounding whitespace.

        Returns:
            The seconds, inside the declared bounds.

        Raises:
            ValueError: The text is not ASCII digits or is out of bounds.
        """
        try:
            value = parse_ascii_integer(raw)
        except ValueError:
            raise ValueError(self._expected) from None
        if value < self.minimum or (self.maximum is not None and value > self.maximum):
            raise ValueError(self._expected)
        return value
