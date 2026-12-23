# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Lineage: downstream consumers from Unity Catalog lineage and views.

A consumer blocks every column of its source table. The consumer list is
empty only when the evidence proves there are no consumers; any failure
to determine that raises instead of returning an empty list.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from dataprune.adapters._contract import LineageUnavailableError, LineageUndeterminableError
from dataprune.adapters.databricks._scope import _ScanScope
from dataprune.adapters.databricks.connection import DatabricksAdapterError
from dataprune.adapters.databricks.safety import SafetyMixin
from dataprune.adapters.databricks.schema import TableMeta
from dataprune.adapters.databricks.statements import (
    LINEAGE_CATALOG_VIEWS_SQL,
    LINEAGE_CONSUMERS_SQL,
    LINEAGE_VIEW_EVENTS_SQL,
)
from dataprune.adapters.protocols import Failed, Known, SourceValue, Unknown

# A view without a readable definition proves independent only when a
# lineage event targeting it was recorded at or after its last
# alteration, less this tolerance for clock and commit skew.
_VIEW_ALTERED_TOLERANCE_SECONDS = 10
_USE_SHARE_REMEDY = "GRANT USE SHARE ON METASTORE TO <principal>"


@dataclass(frozen=True)
class CatalogView:
    """One view in the scanned table's catalog."""

    schema: str
    name: str
    definition: str | None
    altered_epoch: int | None


def _part_pattern(part: str) -> str:
    """One identifier part, backticked or bare."""
    escaped = re.escape(part)
    # A backtick inside a quoted identifier is written doubled.
    quoted = "`" + re.escape(part.replace("`", "``")) + "`"
    return f"(?:{quoted}|{escaped})"


def _quoted_dotted(*parts: str) -> str:
    """A whole dotted name, backticked, with doubled backticks inside."""
    return "`" + re.escape(".".join(part.replace("`", "``") for part in parts)) + "`"


def _view_mentions_table(definition: str, meta: TableMeta) -> bool:
    """True when a view definition may reference the table.

    Matches the table's name as an identifier part whose qualifiers,
    where present, are the table's: ``catalog.schema.table``,
    ``schema.table``, or bare ``table``, each part backticked or bare,
    case-insensitive, with identifier boundaries. A longer dotted chain
    counts: ``catalog.schema.table.column`` is a column of the table.
    A match must not start inside a longer name or a longer dotted
    chain, so ``catalog.schema.table_base`` and
    ``other.catalog.schema.table`` (a column of another table) do not
    match, and neither does ``other_schema.table``: only references
    explicitly qualified to another schema or catalog are excluded.
    A word-character boundary applies only on a side where the match
    is bare: a backtick already delimits a quoted part, so a quoted
    part may touch a word character, but a backtick start may not
    follow another backtick or a dot. Over-matching is safe: an
    unqualified reference may read the table, so it counts as a
    possible consumer.
    """
    three_part = (
        f"{_part_pattern(meta.catalog)}\\s*\\.\\s*"
        f"{_part_pattern(meta.schema)}\\s*\\.\\s*{_part_pattern(meta.name)}"
    )
    three_part_quoted = _quoted_dotted(meta.catalog, meta.schema, meta.name)
    two_part = f"{_part_pattern(meta.schema)}\\s*\\.\\s*{_part_pattern(meta.name)}"
    two_part_quoted = _quoted_dotted(meta.schema, meta.name)
    bare = _part_pattern(meta.name)
    pattern = (
        f"(?:(?<![\\w`.])(?!`)|(?<![`.])(?=`))"
        f"(?:{three_part}|{three_part_quoted}|{two_part}|{two_part_quoted}|{bare})"
        "(?:(?<=`)|(?![\\w]))"
    )
    return re.search(pattern, definition, flags=re.IGNORECASE) is not None


class LineageMixin(SafetyMixin):
    """Downstream consumers from Unity Catalog lineage.

    Host attributes: the per-scan evidence caches in ``_scope``.
    """

    _scope: _ScanScope

    def get_downstream_consumers(self, table: str, column: str) -> SourceValue[list[str]]:
        """Downstream consumer ids; ``[]`` only when proven no consumers.

        ``Known`` consumers; a column outside the table or a shared
        table is ``Unknown``; any other lookup failure is ``Failed``.
        Any other exception propagates.
        """
        try:
            return Known(self._downstream_consumers(table, column))
        # Order matters: Undeterminable subclasses Unavailable, so the
        # Unknown clause comes first.
        except LineageUndeterminableError as exc:
            return Unknown(str(exc))
        except LineageUnavailableError as exc:
            return Failed(str(exc))

    def _downstream_consumers(self, table: str, column: str) -> list[str]:
        try:
            columns = [c.name for c in self.get_all_columns(table)]
        except DatabricksAdapterError as exc:
            raise LineageUnavailableError(str(exc)) from exc
        if column not in columns:
            # The artifacts do not cover this column; no call failed.
            raise LineageUndeterminableError(f"Column {column!r} is not in table {table!r}")
        meta = self._table_meta(table)
        cached = self._scope.lineage.get(meta.canonical)
        if cached is not None:
            return list(cached)
        failure = self._scope.lineage_failures.get(meta.canonical)
        if failure is not None:
            raise failure
        try:
            self._require_share_proof()
            if self._table_is_shared(meta):
                # A shared table can have readers outside this metastore;
                # a by-design gap with no failed call, so the scan exits 0.
                raise LineageUndeterminableError(
                    f"Table {meta.canonical} is shared; downstream consumers cannot be determined."
                )
            consumers = self._lineage_event_consumers(meta)
            consumers |= self._catalog_view_consumers(meta)
        except LineageUndeterminableError:
            raise
        except LineageUnavailableError as exc:
            # A failed query runs once per table: re-raise the cached
            # failure instead of retrying it for every column.
            self._scope.lineage_failures[meta.canonical] = exc
            raise
        ordered = sorted(consumers)
        self._scope.lineage[meta.canonical] = ordered
        return list(ordered)

    def _require_share_proof(self) -> None:
        """Raise unless the principal can see share membership.

        Reuses the usage gates' proof: in a pipeline scan usage already
        populated the shared cache, so lineage runs the proof query only
        when it runs standalone.
        """
        proof = self._cached_share_proof()
        if proof is None:
            failure = self._scope.use_share_failure
            if failure is not None:
                raise failure
            try:
                proof = self._query_share_proof()
            except DatabricksAdapterError as exc:
                failure = LineageUnavailableError(str(exc))
                self._scope.use_share_failure = failure
                raise failure from exc
            self._scope.use_share = proof
        if not proof:
            raise LineageUnavailableError(
                "No USE SHARE grant is visible for the scan principal, so share "
                f"membership cannot be verified; run {_USE_SHARE_REMEDY}."
            )

    def _table_is_shared(self, meta: TableMeta) -> bool:
        """True when the table or its schema belongs to any share."""
        cached = self._scope.shared.get(meta.canonical)
        if cached is not None:
            return cached
        try:
            shared = bool(self._query_share_names(meta))
        except DatabricksAdapterError as exc:
            raise LineageUnavailableError(str(exc)) from exc
        self._scope.shared[meta.canonical] = shared
        return shared

    def _lineage_event_consumers(self, meta: TableMeta) -> set[str]:
        """Targets of lineage events sourced at the table, except itself."""
        try:
            rows = self._fetch(
                LINEAGE_CONSUMERS_SQL,
                {"fqn": meta.canonical, "scan_epoch": self._scan_epoch()},
            )
        except DatabricksAdapterError as exc:
            raise LineageUnavailableError(str(exc)) from exc
        consumers: set[str] = set()
        for row in rows:
            if len(row) < 2:
                raise LineageUnavailableError(
                    "Lineage query returned an unusable row; downstream consumers unknown."
                )
            consumer, target_type = row[0], row[1]
            if target_type is None:
                # Re-applies the query's target filter: a target-less
                # event (a read with no target) is not a consumer.
                continue
            if not isinstance(target_type, str) or not target_type:
                raise LineageUnavailableError(
                    "Lineage query returned an unusable target type; downstream consumers unknown."
                )
            if not isinstance(consumer, str) or not consumer:
                raise LineageUnavailableError(
                    "Lineage query returned an unusable consumer; downstream consumers unknown."
                )
            if consumer.lower() == meta.canonical:
                continue
            consumers.add(consumer)
        return consumers

    def _catalog_views(self, meta: TableMeta) -> list[CatalogView]:
        """Views in the table's catalog, cached per catalog."""
        cached = self._scope.catalog_views.get(meta.catalog)
        if cached is not None:
            return cached
        failure = self._scope.catalog_views_failures.get(meta.catalog)
        if failure is not None:
            raise failure
        try:
            views = self._fetch_catalog_views(meta)
        except LineageUnavailableError as exc:
            self._scope.catalog_views_failures[meta.catalog] = exc
            raise
        self._scope.catalog_views[meta.catalog] = views
        return views

    def _fetch_catalog_views(self, meta: TableMeta) -> list[CatalogView]:
        """Views in the table's catalog, uncached."""
        try:
            rows = self._fetch(LINEAGE_CATALOG_VIEWS_SQL, {"cat": meta.catalog})
        except DatabricksAdapterError as exc:
            raise LineageUnavailableError(str(exc)) from exc
        views: list[CatalogView] = []
        for row in rows:
            if len(row) < 4:
                raise LineageUnavailableError(
                    "View query returned an unusable row; downstream consumers unknown."
                )
            schema, name, definition, altered = row[0], row[1], row[2], row[3]
            if not isinstance(schema, str) or not schema or not isinstance(name, str) or not name:
                raise LineageUnavailableError(
                    "View query returned an unusable view name; downstream consumers unknown."
                )
            if schema.lower() == "information_schema":
                continue
            if definition is not None and not isinstance(definition, str):
                raise LineageUnavailableError(
                    "View query returned a non-text definition; downstream consumers unknown."
                )
            if altered is not None and (isinstance(altered, bool) or not isinstance(altered, int)):
                raise LineageUnavailableError(
                    "View query returned an unusable alteration time; downstream consumers unknown."
                )
            views.append(
                CatalogView(schema=schema, name=name, definition=definition, altered_epoch=altered)
            )
        return views

    def _catalog_view_events(self, meta: TableMeta) -> dict[str, int | None]:
        """Newest lineage event per view in the catalog, cached per catalog."""
        cached = self._scope.catalog_view_events.get(meta.catalog)
        if cached is not None:
            return cached
        failure = self._scope.catalog_view_events_failures.get(meta.catalog)
        if failure is not None:
            raise failure
        try:
            events = self._fetch_catalog_view_events(meta)
        except LineageUnavailableError as exc:
            self._scope.catalog_view_events_failures[meta.catalog] = exc
            raise
        self._scope.catalog_view_events[meta.catalog] = events
        return events

    def _fetch_catalog_view_events(self, meta: TableMeta) -> dict[str, int | None]:
        """Newest lineage event per view in the catalog, uncached."""
        try:
            rows = self._fetch(
                LINEAGE_VIEW_EVENTS_SQL,
                {"cat": meta.catalog, "scan_epoch": self._scan_epoch()},
            )
        except DatabricksAdapterError as exc:
            raise LineageUnavailableError(str(exc)) from exc
        events: dict[str, int | None] = {}
        for row in rows:
            if len(row) < 2:
                raise LineageUnavailableError(
                    "View-event query returned an unusable row; downstream consumers unknown."
                )
            view_name, epoch = row[0], row[1]
            if not isinstance(view_name, str) or not view_name:
                raise LineageUnavailableError(
                    "View-event query returned an unusable view name; downstream consumers unknown."
                )
            if epoch is not None and (isinstance(epoch, bool) or not isinstance(epoch, int)):
                raise LineageUnavailableError(
                    "View-event query returned an unusable event time; "
                    "downstream consumers unknown."
                )
            events[view_name.lower()] = epoch
        return events

    def _catalog_view_consumers(self, meta: TableMeta) -> set[str]:
        """Same-catalog views that cannot be proven independent of the table.

        A readable definition makes the view a consumer when it names the
        table. A view without a readable definition is independent only
        when a lineage event targeting it was recorded at or after its
        last alteration (less the tolerance), and no event lists this
        table as a source; the event consumers above already caught
        those, so the event check alone decides here.
        """
        consumers: set[str] = set()
        events: dict[str, int | None] | None = None
        for view in self._catalog_views(meta):
            view_id = f"{meta.catalog}.{view.schema}.{view.name}".lower()
            # A blank or whitespace-only definition proves nothing: take the NULL path.
            if view.definition and view.definition.strip():
                if _view_mentions_table(view.definition, meta):
                    consumers.add(view_id)
                continue
            if events is None:
                events = self._catalog_view_events(meta)
            last_event = events.get(view_id)
            if (
                view.altered_epoch is None
                or last_event is None
                or last_event < view.altered_epoch - _VIEW_ALTERED_TOLERANCE_SECONDS
            ):
                consumers.add(view_id)
        return consumers
