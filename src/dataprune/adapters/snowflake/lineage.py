# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Dependent and lineage helpers for the Snowflake adapter."""

from __future__ import annotations

import re
from typing import Any

from dataprune.adapters._contract import LineageUnavailableError, LineageUndeterminableError
from dataprune.adapters.protocols import Failed, Known, ScanContext, SourceValue, Unknown
from dataprune.adapters.snowflake.connection import (
    _row_is_current_account,
    _SessionIdentity,
    _strict_flag,
)
from dataprune.adapters.snowflake.errors import SnowflakeAdapterError
from dataprune.adapters.snowflake.identifiers import (
    _canonical_fqn,
    _quote_part_minimal,
)
from dataprune.adapters.snowflake.schema import SchemaMixin, _TableMeta
from dataprune.adapters.snowflake.statements import (
    _dependency_query,
    _group_databases_query,
    _replication_groups_query,
    _show_grants_query,
    _view_text_query,
)


def _dependent_label(db: str, sch: str, name: str, domain: str) -> str:
    """Display label for a dependent: minimal-quote FQN plus object domain."""
    fqn = ".".join(_quote_part_minimal(p) for p in (db, sch, name))
    return f"{fqn} ({domain.strip().upper() or 'OBJECT'})"


def _view_mentions_table(definition: str, meta: _TableMeta) -> bool:
    """True when view text mentions the table (case-insensitive).

    Conservative: the text is upper-folded, so a quoted lowercase name
    can match an unquoted table. Over-matching only keeps columns; the
    lineage guard names the view in its reason either way. A bare
    reference matches on identifier boundaries that also work when
    the name starts or ends in a non-word character: a word boundary
    needs a word character on one side, so ``ORDERS$`` at the end of
    ``FROM orders$`` has none. The non-word-boundary test beside it
    (not preceded or followed by a word character) covers those
    edges and only adds matches. A stored name containing ``"`` is
    written doubled in SQL (``"a""b"``), and the doubled-quote
    needle matches it under any qualification.
    """
    text = definition.upper()
    db, sch, name = meta.db.upper(), meta.sch.upper(), meta.name.upper()
    needles = [
        f"{db}.{sch}.{name}",
        f"{sch}.{name}",
        f'"{db}"."{sch}"."{name}"',
        f'"{sch}"."{name}"',
        '"' + name.replace('"', '""') + '"',
    ]
    if any(needle in text for needle in needles):
        return True
    if re.search(rf"\b{re.escape(name)}\b", text) is not None:
        return True
    return re.search(rf"(?<!\w){re.escape(name)}(?!\w)", text) is not None


def _filter_current_account_groups(
    rows: list[tuple[Any, ...]],
    columns: list[str],
    ident: _SessionIdentity,
) -> list[tuple[str, str, bool | None, frozenset[str]]]:
    """(kind, name, is_primary, object_types) of our account's groups.

    ``is_primary`` is tri-state: an unreadable flag parses to
    None and is decided per table by the consumption sites (a
    damaged flag on a group that cannot hold the scanned
    database must not fail the scan). Parse-time damage to the
    listing's shape (names, kinds, object types) still raises.
    """
    sql = "SHOW REPLICATION GROUPS"
    lowered = [column.lower() for column in columns]
    name_idx = lowered.index("name") if "name" in lowered else None
    primary_idx = lowered.index("is_primary") if "is_primary" in lowered else None
    type_idx = lowered.index("type") if "type" in lowered else None
    object_types_idx = lowered.index("object_types") if "object_types" in lowered else None
    acct_idx = lowered.index("account_name") if "account_name" in lowered else None
    loc_idx = lowered.index("account_locator") if "account_locator" in lowered else None
    org_idx = lowered.index("organization_name") if "organization_name" in lowered else None
    if (
        name_idx is None
        or primary_idx is None
        or type_idx is None
        or object_types_idx is None
        or (acct_idx is None and loc_idx is None)
    ):
        raise SnowflakeAdapterError(f"{sql} output is missing expected columns")
    out: list[tuple[str, str, bool | None, frozenset[str]]] = []
    for row in rows:
        if not _row_is_current_account(row, acct_idx, loc_idx, org_idx, ident):
            continue
        name = row[name_idx] if len(row) > name_idx else None
        kind = row[type_idx] if len(row) > type_idx else None
        object_types_raw = row[object_types_idx] if len(row) > object_types_idx else None
        if not isinstance(name, str) or not name:
            raise SnowflakeAdapterError(f"{sql} returned an unnamed group")
        if not isinstance(kind, str) or kind.strip().upper() not in (
            "REPLICATION",
            "FAILOVER",
        ):
            raise SnowflakeAdapterError(f"{sql} returned an unknown group type")
        if not isinstance(object_types_raw, str):
            raise SnowflakeAdapterError(f"{sql} returned an unreadable object_types for {name}")
        primary = _strict_flag(row[primary_idx] if len(row) > primary_idx else None)
        out.append(
            (
                kind.strip().upper(),
                name,
                primary,
                frozenset(
                    part.strip().upper() for part in object_types_raw.split(",") if part.strip()
                ),
            )
        )
    return out


class LineageMixin(SchemaMixin):
    """Dependent lineage: table dependents count as consumers of every column.

    Host attributes: caches _dependents_cache, _shared_check_cache,
    _group_members_cache, _replication_groups_cache,
    _replication_groups_error;
    scan context _scan_context.
    """

    _dependents_cache: dict[tuple[str, str, str], list[str]]
    _shared_check_cache: dict[tuple[str, str, str], tuple[bool, str | None]]
    _group_members_cache: dict[tuple[str, str], list[str]]
    _replication_groups_cache: list[tuple[str, str, bool | None, frozenset[str]]] | None
    _replication_groups_error: str | None
    _failover_groups_cache: list[tuple[str, str, bool | None, frozenset[str]]] | None
    _failover_groups_error: str | None
    _failover_members_cache: dict[tuple[str, str], list[str]]
    _failover_members_error: dict[tuple[str, str], str]
    _scan_context: ScanContext | None

    def _failover_groups(self) -> list[tuple[str, str, bool | None, frozenset[str]]]:
        """Current account's replication groups, for the usage failover check.

        Separate from the recency caches: the usage check reads
        membership at usage time, and the recency proof reads it at
        recency entry. Sharing a cache would widen the recency
        window (see _prefetch_recency_entry). A failed listing is
        cached too: every table would otherwise re-query and pay
        the timeout again.
        """
        if self._failover_groups_cache is not None:
            return self._failover_groups_cache
        if self._failover_groups_error is not None:
            raise SnowflakeAdapterError(self._failover_groups_error)
        try:
            ident = self._fetch_session_identity()
            rows, columns = self._fetch_with_columns(*_replication_groups_query())
            out = _filter_current_account_groups(rows, columns, ident)
        except SnowflakeAdapterError as exc:
            self._failover_groups_error = str(exc)
            raise
        self._failover_groups_cache = out
        return out

    def _failover_group_members(self, kind: str, name: str) -> list[str]:
        """Group member databases, for the usage failover check (separate cache).

        A failed read is cached too, so the usage hook re-raises the
        failure get_column_usage saw instead of re-reading a list
        that may now come back empty.
        """
        key = (kind, name)
        if key in self._failover_members_error:
            raise SnowflakeAdapterError(self._failover_members_error[key])
        if key not in self._failover_members_cache:
            try:
                members = self._fetch_group_members(kind, name)
            except SnowflakeAdapterError as exc:
                self._failover_members_error[key] = str(exc)
                raise
            self._failover_members_cache[key] = members
        return self._failover_members_cache[key]

    def _failover_membership(self, db: str) -> Known[str | None] | Unknown:
        """Primary-failover membership of db, as a source value.

        ``Known(<reason>)`` when db is in a primary FAILOVER group
        holding DATABASES: the group may have promoted, and reads on
        the old primary before the promotion are invisible to this
        account's ACCESS_HISTORY, so usage counts may under-count
        for every column — including columns with visible reads. The
        condition is permanent and structural, not a transient gap,
        so the pipeline routes survivors to REVIEW for a human
        decision instead of pruning them. ``Known(None)`` when the
        database is in no such group. An empty member list for a
        group holding DATABASES is ``Unknown``: SHOW DATABASES IN
        FAILOVER GROUP lists only databases the role can MONITOR, so
        emptiness means "cannot see", not "not a member", and the
        table's usage is unknown instead of failed. A later group
        with verified membership still wins over a remembered
        Unknown. An unreadable is_primary is scoped the same way:
        only a failover group holding this database raises
        (membership is then unverifiable as primary or secondary);
        a damaged flag on any other group cannot affect this table.
        A group listing or member-list failure propagates as a
        data-source failure, never a silent pass and never a REVIEW
        reason: REVIEW is for positively verified membership.
        """
        groups = self._failover_groups()
        unknown: str | None = None
        for kind, name, primary, object_types in groups:
            if kind != "FAILOVER" or primary is False or "DATABASES" not in object_types:
                continue
            members = self._failover_group_members(kind, name)
            if not members:
                if unknown is None:
                    unknown = (
                        f"failover group {name} has no readable member list "
                        "(SHOW DATABASES IN FAILOVER GROUP lists only databases "
                        "the role can MONITOR), so whether database "
                        f"{db} is in a primary failover group, whose pre-promotion "
                        "reads would be invisible, cannot be told; grant the scan "
                        f"role MONITOR on failover group {name}"
                    )
                continue
            if db.casefold() in (member.casefold() for member in members):
                if primary is None:
                    raise SnowflakeAdapterError(
                        f"SHOW REPLICATION GROUPS returned an unreadable is_primary "
                        f"for {name}, a failover group holding database {db}"
                    )
                return Known(
                    f"database {db} belongs to primary failover group {name}; "
                    "reads made on the old primary before a promotion are "
                    "invisible to this account's ACCESS_HISTORY, so usage "
                    "counts may under-count; human review required"
                )
        if unknown is not None:
            return Unknown(unknown)
        return Known(None)

    # ------------------------------------------------------------------
    # Lineage: table-level dependents. Any dependent of the table counts
    # as a consumer of every column (conservative); per-column view
    # parsing is future work.
    # ------------------------------------------------------------------
    def get_downstream_consumers(self, table: str, column: str) -> SourceValue[list[str]]:
        """Downstream consumer identifiers for one column.

        ``Known`` dependents; a shared table is ``Unknown`` (consumer
        reads are invisible there); any other lookup failure is
        ``Failed``. Any other exception propagates.
        """
        try:
            return Known(self._downstream_consumers(table, column))
        # First: Undeterminable subclasses Unavailable, so the order
        # decides Unknown vs Failed.
        except LineageUndeterminableError as exc:
            return Unknown(str(exc))
        except LineageUnavailableError as exc:
            return Failed(str(exc))

    def _downstream_consumers(self, table: str, column: str) -> list[str]:
        try:
            columns = [c.name for c in self.get_all_columns(table)]
        except SnowflakeAdapterError as exc:
            raise LineageUnavailableError(str(exc)) from exc
        if column not in columns:
            raise LineageUnavailableError(f"Column {column!r} is not in table {table!r}")
        try:
            return list(self._table_dependents(table))
        except LineageUnavailableError:
            raise
        except SnowflakeAdapterError as exc:
            raise LineageUnavailableError(str(exc)) from exc

    def _table_shared_out(self, table: str) -> tuple[bool, str | None]:
        """Whether ``table`` is granted to any share (cached per table).

        Consumer-side reads and dependents are invisible to the provider
        account, so a shared table reads usage UNKNOWN and lineage
        unknown. One SHOW GRANTS ON TABLE per table; any granted_to
        containing SHARE, any DATABASE_ROLE grantee (roles can be
        granted to shares, and SHOW only sees entitled grants, so
        unshared is unprovable) all refuse to claim the table is
        unshared. A failed or malformed check (empty answer,
        missing granted_to column, short row, NULL or blank
        granted_to) raises as a data-source failure, never the
        same shape as a confirmed shared table.
        """
        meta = self._table_meta(table)
        # Keyed on the tuple of stored parts, not a dot-joined name:
        # quoted parts can contain dots, so two tables can render
        # the same dotted string while being different tables.
        key = (meta.db, meta.sch, meta.name)
        display = f"{meta.db}.{meta.sch}.{meta.name}"
        cached = self._shared_check_cache.get(key)
        if cached is not None:
            return cached
        rows, columns = self._fetch_with_columns(*_show_grants_query(meta))
        lowered = [column.lower() for column in columns]
        if "granted_to" not in lowered:
            raise SnowflakeAdapterError(
                "SHOW GRANTS output is missing the granted_to column; sharing status unreadable"
            )
        if not rows:
            raise SnowflakeAdapterError(
                "SHOW GRANTS returned no rows; a real table always has "
                "the OWNERSHIP grant, so sharing status is unreadable"
            )
        idx = lowered.index("granted_to")
        name_idx = lowered.index("grantee_name") if "grantee_name" in lowered else None
        # Validate every row before concluding anything: a SHARE
        # row must not let a malformed row later in the answer
        # pass as unshared.
        for row in rows:
            if len(row) <= idx:
                raise SnowflakeAdapterError(
                    "SHOW GRANTS returned a short row with no granted_to cell; "
                    "sharing status unreadable"
                )
            if not isinstance(row[idx], str):
                raise SnowflakeAdapterError(
                    "SHOW GRANTS returned a non-string granted_to; sharing status unreadable"
                )
            if not row[idx].strip():
                raise SnowflakeAdapterError(
                    "SHOW GRANTS returned a blank granted_to; sharing status unreadable"
                )
        for row in rows:
            grantee = row[idx].strip().upper()
            if "SHARE" in grantee:
                result: tuple[bool, str | None] = (
                    True,
                    f"usage unknown: table {display} is granted to a share; "
                    "consumer reads are invisible to this account",
                )
                self._shared_check_cache[key] = result
                return result
            if grantee == "DATABASE_ROLE":
                role = ""
                if name_idx is not None and len(row) > name_idx and row[name_idx]:
                    role = f" {row[name_idx]}"
                result = (
                    True,
                    f"usage unknown: table {display} is granted to database role{role}, "
                    "which may itself be granted to a share; consumer reads may hide",
                )
                self._shared_check_cache[key] = result
                return result
        result = (False, None)
        self._shared_check_cache[key] = result
        return result

    def _table_dependents(self, table: str) -> list[str]:
        """Dependents of ``table``: OBJECT_DEPENDENCIES ∪ same-DB view text.

        Cached per table: one query set per scan, not one per column.
        """
        shared, shared_reason = self._table_shared_out(table)
        if shared:
            raise LineageUndeterminableError(
                (shared_reason or "table is shared").replace("usage unknown: ", "")
                + " — consumer-side dependents are invisible to this account"
            )
        meta = self._table_meta(table)
        key = (meta.db, meta.sch, meta.name)
        cached = self._dependents_cache.get(key)
        if cached is not None:
            return cached
        # Unshared: submit the lineage reads now (a repeat submit is a
        # no-op when usage already submitted them); consumption below
        # still happens in today's order.
        self._prefetch_lineage(meta)
        dependents = self._dependency_dependents(meta) | self._view_text_dependents(meta)
        ordered = sorted(dependents)
        self._dependents_cache[key] = ordered
        return ordered

    def _dependency_dependents(self, meta: _TableMeta) -> set[str]:
        """Objects Snowflake records as depending on this table, any database."""
        rows = self._fetch(*_dependency_query(meta))
        dependents: set[str] = set()
        for row in rows:
            if len(row) < 4 or not all(isinstance(part, str) and part for part in row[:4]):
                raise LineageUnavailableError(
                    "OBJECT_DEPENDENCIES returned an unparseable row; dependents unknown",
                )
            ref_db, ref_sch, ref_name, ref_domain = (
                str(row[0]),
                str(row[1]),
                str(row[2]),
                str(row[3]),
            )
            if (ref_db, ref_sch, ref_name) == (meta.db, meta.sch, meta.name):
                continue
            dependents.add(_dependent_label(ref_db, ref_sch, ref_name, ref_domain))
        return dependents

    def _view_text_dependents(self, meta: _TableMeta) -> set[str]:
        """Same-database views whose definition mentions this table.

        A NULL or empty definition cannot prove the view is
        independent, so it counts as a dependent (conservative).
        """
        rows = self._fetch(*_view_text_query(meta))
        dependents: set[str] = set()
        for row in rows:
            if len(row) < 3 or not isinstance(row[0], str) or not row[0]:
                raise LineageUnavailableError(
                    "INFORMATION_SCHEMA.VIEWS returned an unparseable row; dependents unknown",
                )
            if not isinstance(row[1], str) or not row[1]:
                raise LineageUnavailableError(
                    "INFORMATION_SCHEMA.VIEWS returned an unparseable row; dependents unknown",
                )
            definition = row[2]
            if definition is None or definition == "":
                dependents.add(_dependent_label(meta.db, str(row[0]), str(row[1]), "VIEW"))
            elif isinstance(definition, str):
                if _view_mentions_table(definition, meta):
                    dependents.add(_dependent_label(meta.db, str(row[0]), str(row[1]), "VIEW"))
            else:
                raise LineageUnavailableError(
                    "INFORMATION_SCHEMA.VIEWS returned a non-text definition; dependents unknown",
                )
        return dependents

    def _prefetch_lineage(self, meta: _TableMeta) -> None:
        """Lineage reads for an unshared table with lineage enabled.

        The dependents read is per-table; the view-text read is
        scan-wide (same rows for every table in the database), so it
        is retained for exact-key dedupe across tables. A view
        created mid-scan that references a later table is missed
        until the next scan (see docs/snowflake.md). A shared table
        never reaches here, so its dependents are never read
        speculatively; a table whose lineage guard is off never
        reaches here either.
        """
        context = self._scan_context
        if context is None or not context.lineage_enabled:
            return
        table = _canonical_fqn(meta.db, meta.sch, meta.name)
        self._prefetch_reads([_dependency_query(meta)], table=table)
        self._prefetch_reads([_view_text_query(meta)], table=table, retain=True)

    def _current_account_groups(self) -> list[tuple[str, str, bool | None, frozenset[str]]]:
        """(kind, name, is_primary, object_types) of our account's groups.

        SHOW REPLICATION GROUPS already includes FAILOVER rows, so
        SHOW FAILOVER GROUPS (Business Critical only) is never
        issued: on Enterprise it could error and refuse every table.
        One listing per scan. A failed listing is cached too: every
        table would otherwise re-query and pay the timeout again.
        """
        if self._replication_groups_cache is not None:
            return self._replication_groups_cache
        if self._replication_groups_error is not None:
            raise SnowflakeAdapterError(self._replication_groups_error)
        try:
            ident = self._session_identity()
            rows, columns = self._fetch_with_columns(*_replication_groups_query())
            out = _filter_current_account_groups(rows, columns, ident)
        except SnowflakeAdapterError as exc:
            self._replication_groups_error = str(exc)
            raise
        self._replication_groups_cache = out
        return out

    def _group_databases(self, kind: str, name: str) -> list[str]:
        """Database names in a replication or failover group."""
        key = (kind, name)
        if key in self._group_members_cache:
            return self._group_members_cache[key]
        members = self._fetch_group_members(kind, name)
        self._group_members_cache[key] = members
        return members

    def _fetch_group_members(self, kind: str, name: str) -> list[str]:
        """Database names in a group, uncached.

        Every row must be well-formed: a short row, a non-string
        name, or a blank name is a malformed answer, never a row
        to drop silently — a dropped row could hide this database.
        """
        rows, columns = self._fetch_with_columns(*_group_databases_query(kind, name))
        lowered = [column.lower() for column in columns]
        if "name" not in lowered:
            raise SnowflakeAdapterError(
                f"SHOW DATABASES IN {kind} GROUP output is missing the name column"
            )
        idx = lowered.index("name")
        members: list[str] = []
        for row in rows:
            if len(row) <= idx:
                raise SnowflakeAdapterError(
                    f"SHOW DATABASES IN {kind} GROUP returned a short row; member list unreadable"
                )
            if not isinstance(row[idx], str):
                raise SnowflakeAdapterError(
                    f"SHOW DATABASES IN {kind} GROUP returned a non-string member name; "
                    "member list unreadable"
                )
            if not row[idx].strip():
                raise SnowflakeAdapterError(
                    f"SHOW DATABASES IN {kind} GROUP returned a blank member name; "
                    "member list unreadable"
                )
            members.append(row[idx])
        return members

    def _prefetch_group_members(
        self, meta: _TableMeta, groups: list[tuple[str, str, bool | None, frozenset[str]]]
    ) -> None:
        """Group-member reads, once the group listing names the groups.

        ``SHOW DATABASES IN GROUP`` takes a group name from the listing,
        so it cannot be prefetched earlier; submitting the member
        reads of every group the recency check would consult
        together overlaps them instead of walking the groups one by
        one. Only groups the consumption site would fetch (not
        known primary, holding DATABASES, not already cached per
        scan) are submitted.
        """
        self._prefetch_reads(
            [
                _group_databases_query(kind, name)
                for kind, name, primary, object_types in groups
                if primary is not True
                and "DATABASES" in object_types
                and (kind, name) not in self._group_members_cache
            ],
            table=_canonical_fqn(meta.db, meta.sch, meta.name),
        )
