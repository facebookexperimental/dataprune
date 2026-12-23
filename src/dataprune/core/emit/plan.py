# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Emit plans: one computation decides recording and printing."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class EmitPlan:
    """One emit decision: refusal or printed text, with its columns.

    Args:
        refusal: Refusal explanation, or None when emit proceeds.
        text: Exact text to print, in the format's rendering.
        record_columns: Columns to record EMIT for, in recording
            order; empty when ``refusal`` is set.
    """

    refusal: str | None
    text: str
    record_columns: tuple[str, ...] = ()


def _refused_plan(refusal: str, text: str) -> EmitPlan:
    """Plan for a refusal: the explanation, its rendering, no columns."""
    return EmitPlan(refusal=refusal, text=text)
