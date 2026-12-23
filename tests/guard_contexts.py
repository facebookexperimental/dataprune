# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Factory for guard unit-test contexts."""

from __future__ import annotations

from typing import Any

from dataprune.core.guards.base import GuardContext


def make_guard_context(**overrides: Any) -> GuardContext:
    """Build a GuardContext for a guard unit test, naming only the fields it sets."""
    return GuardContext(**overrides)
