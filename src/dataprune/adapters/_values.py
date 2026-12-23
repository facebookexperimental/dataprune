# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Source values: the three outcomes of reading adapter evidence."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Generic, TypeAlias, TypeVar

T = TypeVar("T")
T_co = TypeVar("T_co", covariant=True)

_BOOL_MESSAGE = "match on Known/Unknown/Failed; truthiness is ambiguous"


@dataclass(frozen=True, slots=True)
class Known(Generic[T_co]):
    """The source answered.

    Args:
        value: The reported value.
    """

    value: T_co

    def __bool__(self) -> bool:
        raise TypeError(_BOOL_MESSAGE)


@dataclass(frozen=True, slots=True)
class Unknown:
    """The source has no answer, and nothing failed.

    Args:
        reason: Why the source cannot say.
    """

    reason: str

    def __bool__(self) -> bool:
        raise TypeError(_BOOL_MESSAGE)


@dataclass(frozen=True, slots=True)
class Failed:
    """Reading the value failed.

    Args:
        error: What failed.
        code: Optional machine code, never ``"ok"`` or ``"not applicable"``.
    """

    error: str
    code: str | None = None

    def __bool__(self) -> bool:
        raise TypeError(_BOOL_MESSAGE)


SourceValue: TypeAlias = Known[T] | Unknown | Failed

NOT_REPORTED = Unknown("not reported by the adapter")


def known_or_unknown(value: T | None, reason: str) -> SourceValue[T]:
    """``Known(value)``, or ``Unknown(reason)`` only when the value is None.

    Args:
        value: Reported value, or None when the source cannot say.
        reason: Why the source cannot say.
    """
    return Unknown(reason) if value is None else Known(value)


def failed_from(exc: BaseException, code: str | None = None) -> Failed:
    """``Failed`` carrying an exception's text.

    Args:
        exc: The failure.
        code: Optional machine code.
    """
    return Failed(str(exc), code)
