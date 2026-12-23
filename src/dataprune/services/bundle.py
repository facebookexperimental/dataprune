# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""The services bundle: the run and recommendation services for one store.

The composition root opens a bundle per command (see
``open_sqlite_services`` in ``cli/app.py``); commands take the
services from the bundle and never construct a backend.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Protocol

from dataprune.services.recommendation_resolvers import RecommendationResolver
from dataprune.services.recommendations import RecommendationService
from dataprune.services.runs import RunService


@dataclass
class Services:
    """The services for one store, plus its preflight and close.

    Args:
        runs: Run service for the store.
        recommendations: Recommendation service for the store.
        check_writable: Preflight that raises when the store is read-only.
        close: Close callback for the bundle.
    """

    runs: RunService
    recommendations: RecommendationService
    check_writable: Callable[[], None]
    close: Callable[[], None]

    def __enter__(self) -> Services:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()


class ServicesFactory(Protocol):
    """Builds a Services bundle for a store path."""

    def __call__(
        self,
        path: str | Path,
        *,
        read_only: bool = False,
        busy_timeout_seconds: float | None = None,
        resolver: RecommendationResolver | None = None,
    ) -> Services:
        """Build a Services bundle for a store path.

        Args:
            path: Store file to open.
            read_only: Open without creating or migrating the store.
            busy_timeout_seconds: Store busy timeout, or None for the default.
            resolver: Decision-target resolver, or None.

        Returns:
            Services bundle for the store.
        """
        ...
