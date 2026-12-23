# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Circuit breaker guard: halt if >X% flagged in one run."""

from __future__ import annotations

from pydantic import ConfigDict, Field, StrictBool

from dataprune.core.types import StrictModel, UnitFraction


class CircuitBreakerConfig(StrictModel):
    """Circuit breaker tuning.

    The 0.2 default leaves substantial headroom above observed healthy prune
    rates while still halting quickly when usage ingestion fails and nearly
    every column appears unused. The denominator is the current schema size;
    deployments with volatile schemas should tune this value conservatively.
    """

    model_config = ConfigDict(extra="forbid")

    max_prune_fraction: UnitFraction = Field(
        default=0.2,
        description=(
            "Halt if more than this fraction of columns would be pruned (0-1). "
            "Default 0.2 provides headroom above healthy prune rates while "
            "still catching ingestion failures that make most columns appear unused."
        ),
    )
    enabled: StrictBool = Field(
        default=True,
        description=(
            "Enable the halt check; when false, the run records the breaker "
            "as not applicable and emit proceeds with a warning naming it"
        ),
    )


class CircuitBreakerGuard:
    """Halt when the prunable share of a run exceeds the threshold."""

    name = "circuit_breaker"

    @staticmethod
    def should_halt(
        prunable_count: int,
        total_count: int,
        config: CircuitBreakerConfig,
    ) -> tuple[bool, str | None]:
        """Decide whether the prunable share halts the run.

        Args:
            prunable_count: Columns that would be pruned.
            total_count: Discovered columns; the halt denominator.
            config: Breaker configuration.

        Returns:
            Whether to halt, plus the halt reason when halting.
        """
        if not config.enabled or total_count == 0:
            return False, None
        # Above 1, every ratio is within the threshold, so a threshold that
        # bypassed validation halts here; nan compares false and falls through.
        if config.max_prune_fraction > 1 or config.max_prune_fraction < 0:
            return True, (
                f"Circuit breaker tripped: threshold {config.max_prune_fraction} "
                "is outside the valid range 0 to 1. "
                "Set circuit_breaker.max_prune_fraction in the config, "
                "or pass --max-prune-fraction, as a fraction from 0 to 1."
            )
        # The denominator may change as schemas evolve, so the same candidate
        # count can produce a different percentage. An absolute-count floor
        # would be a separate design change.
        ratio = prunable_count / total_count
        # Halt unless the ratio is provably within the threshold: a
        # value that cannot be compared (nan) compares false both
        # ways, so a plain ``>`` check would leave the breaker open.
        if not ratio <= config.max_prune_fraction:
            return True, (
                f"Circuit breaker tripped: {prunable_count}/{total_count} "
                f"({ratio:.1%}) would be pruned, exceeds threshold {config.max_prune_fraction:.1%}. "
                "To allow this run, raise the limit with --max-prune-fraction "
                "or circuit_breaker.max_prune_fraction in the config."
            )
        return False, None
