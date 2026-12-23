# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Keep-alive providers: durable decisions and the adapter fallback.

`DecisionKeepAliveProvider` exposes durable keep-alive decisions
through the guard protocol; `adapter_keep_alive_provider` wires an adapter's
own keep-alive provider through, or reads as no adapter keep-alive.
Pure core: no click, no commands, no printing, no exiting.
"""

from __future__ import annotations

from datetime import date, datetime
from typing import cast

from dataprune.adapters._contract import check_keep_alive_pair, provides_protocol
from dataprune.adapters.protocols import KeepAliveProvider
from dataprune.core.adapter_values import KeepAliveView
from dataprune.core.recommendations import RecommendationGetter, live_keep_alive_hold
from dataprune.storage.keep_alive.contract import KeepAliveReader


class DecisionKeepAliveProvider:
    """Expose durable keep-alive decisions through the guard protocol.

    The recommendation database is the canonical record for a
    keep-alive decision: a decided column stays protected to every
    scan using the same store.

    Args:
        store: Recommendation reader for live decisions.
        adapter: Adapter holding the columns.
        fallback_provider: Adapter keep-alive provider, or None.
        now: Instant to judge hold expiry against; None reads the live clock.
    """

    def __init__(
        self,
        store: RecommendationGetter,
        adapter: str,
        fallback_provider: KeepAliveReader | None = None,
        *,
        now: date | datetime | None = None,
    ) -> None:
        self.store = store
        self.adapter = adapter
        self.fallback_provider = fallback_provider
        self.now = now

    def _live_decision_event(self, table: str, column: str):
        """Longest-lived KEEP_ALIVE event still holding the column, or None.

        Same rule approve and emit use: a forced approve does not lift the
        hold, so a rescan keeps the column instead of re-proposing it.
        """
        rec = self.store.get(self.adapter, table, column)
        if rec is None:
            return None
        return live_keep_alive_hold(rec, now=self.now)

    def _decision_tag(self, table: str, column: str) -> dict[str, object] | None:
        """Decision tag for a live decision, or None."""
        event = self._live_decision_event(table, column)
        if event is None:
            return None
        tag: dict[str, object] = {"tag": "keep", "reason": event.reason}
        if event.actor:
            tag["actor"] = event.actor
        if event.recorded_at:
            tag["created_at"] = event.recorded_at
        if event.expires_at:
            tag["expires_at"] = event.expires_at
        return tag

    def is_keep_alive(self, table: str, column: str) -> bool:
        """True when a live decision or the fallback provider holds the column.

        Args:
            table: Table holding the column.
            column: Column to check.

        Returns:
            True when the column is kept alive.

        Raises:
            TypeError: The fallback answer is not a bool.
        """
        if self._live_decision_event(table, column) is not None:
            return True
        if self.fallback_provider is None:
            return False
        answer = self.fallback_provider.is_keep_alive(table, column)
        if not isinstance(answer, bool):
            raise TypeError(
                f"fallback KeepAliveProvider.is_keep_alive returned "
                f"{type(answer).__name__}, expected bool"
            )
        return answer

    def get_keep_alive_tags(self, table: str, column: str) -> list[object]:
        """Keep-alive tags for a column: the decision tag plus fallback tags.

        Args:
            table: Table holding the column.
            column: Column to read tags for.

        Returns:
            Keep-alive tags, decision tag first.

        Raises:
            TypeError: The fallback answer is not a list.
        """
        # The decision tag is built independently of the adapter call, so
        # an adapter failure cannot discard it: a live decision protects
        # the column on its own, with or without adapter tags. Without a
        # decision, the adapter error propagates so the guard records a
        # provider error instead of treating the column as unprotected.
        decision_tag = self._decision_tag(table, column)
        tags: list[object] = [decision_tag] if decision_tag is not None else []
        if self.fallback_provider is not None:
            try:
                raw_tags = self.fallback_provider.get_keep_alive_tags(table, column)
                if not isinstance(raw_tags, list):
                    raise TypeError(
                        f"fallback KeepAliveProvider.get_keep_alive_tags returned "
                        f"{type(raw_tags).__name__}, expected list"
                    )
                tags.extend(raw_tags)
            except Exception:
                if decision_tag is not None:
                    return tags
                raise
        return tags


def adapter_keep_alive_provider(
    adapter_instance: object, adapter_name: str
) -> KeepAliveReader | None:
    """Wire the adapter keep-alive fallback: full providers pass through.

    Anything else reads as no adapter keep-alive. A half adapter
    (exactly one keep-alive method) is refused outright — registration
    normally refuses it, but a test double inserted straight into the
    registry bypasses that check, so the backstop raises here instead
    of silently dropping the hold.

    Args:
        adapter_instance: Adapter instance to wire.
        adapter_name: Adapter name.

    Returns:
        Adapter keep-alive provider, or None.
    """
    check_keep_alive_pair(adapter_name, adapter_instance)
    if provides_protocol(adapter_instance, KeepAliveProvider):
        return cast(KeepAliveReader, KeepAliveView(adapter_instance, adapter_name))
    return None
