# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Narrow read protocols for the command layer's shared helpers.

The commands reach the store through the services bundle; these
protocols type the read surface the helpers need, never the
concrete SQLite implementation.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Protocol

from dataprune.core.recommendations import (
    DecisionEvent,
    RecommendationState,
    UnevaluatedAcknowledgement,
)
from dataprune.core.runs import StoredRun

if TYPE_CHECKING:
    from dataprune.core.recommendations import Recommendation


class RecommendationReader(Protocol):
    """The recommendation read surface the command helpers need.

    The recommendation service satisfies it.
    """

    def get(
        self,
        adapter: str,
        table: str,
        column: str,
        schema_fingerprint: str | None = None,
    ) -> Recommendation | None:
        """Latest recommendation for a column, or None."""

    def list(
        self,
        *,
        adapter: str | None = None,
        table: str | None = None,
        state: RecommendationState | str | None = None,
    ) -> Sequence[Recommendation]:
        """Recommendations matching the filters, in store order."""

    def events(
        self,
        adapter: str,
        table: str,
        column: str,
    ) -> Sequence[DecisionEvent]:
        """Decision events for a column, in recorded order."""

    def unevaluated_acknowledgements(
        self,
        *,
        adapter: str | None = None,
        table: str | None = None,
        run_id: str | None = None,
    ) -> Sequence[UnevaluatedAcknowledgement]:
        """Stored unevaluated acknowledgements matching the filters."""


class RunQueryReader(Protocol):
    """The run-read surface emit and checklist need.

    The run service satisfies it: neither needs the reader's
    ``close`` (the services bundle owns the backend).
    """

    def run_by_id(
        self,
        run_id: str,
        *,
        adapter: str | None = None,
        table: str | None = None,
    ) -> StoredRun | None:
        """Stored run for an id, or None."""

    def list_runs(
        self,
        *,
        adapter: str | None = None,
        table: str | None = None,
        limit: int | None = None,
    ) -> list[StoredRun]:
        """Stored runs, newest first, matching the filters."""

    def run_tables(self) -> list[str]:
        """Tables with stored runs."""
