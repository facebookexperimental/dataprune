# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""DDL consult and recency machinery for the Snowflake adapter."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta

from dataprune.adapters.protocols import (
    ColumnAge,
    Failed,
    Known,
    RecencyCheckpoint,
    SourceValue,
    Unknown,
)
from dataprune.adapters.snowflake.connection import (
    _SESSION_IDENTITY_SQL,
    _flag_on,
    _row_is_current_account,
    _strict_flag,
)
from dataprune.adapters.snowflake.ddl import (
    _CREATE_NOOP_MARGIN_SECONDS,
    _USAGE_WINDOW_CAP_DAYS,
    DdlMixin,
    _container_break_reason,
    _DdlConsult,
    _snapshot_lists,
)
from dataprune.adapters.snowflake.errors import SnowflakeAdapterError
from dataprune.adapters.snowflake.identifiers import (
    _canonical_fqn,
    _match_object_name,
    _needs_quoting,
    _normalized_column_name,
    _parse_created,
    _split_identifier_parts,
    _stored_column_name,
    _stored_part,
)
from dataprune.adapters.snowflake.schema import _parse_tables_row, _TableMeta
from dataprune.adapters.snowflake.statements import (
    _container_times_query,
    _ddl_container_sentinel_query,
    _observed_query,
    _Query,
    _replication_databases_query,
    _replication_groups_query,
    _schema_evolution_query,
    _table_meta_query,
)
from dataprune.core.models import is_placeholder_timestamp


@dataclass
class _SentinelResult:
    """One cached object-sentinel probe: sample ids plus first reporter."""

    query_ids: tuple[str, ...] = ()
    reported_by: str | None = None


def _proved(proven: set[str], reasons: dict[str, str] | None = None) -> RecencyCheckpoint:
    """A proven checkpoint: proven columns win over unproven reasons.

    The guard denies only columns outside the proven set, so a
    proven column overwrites any reason the same column carries.
    """
    return RecencyCheckpoint(
        columns=Known(
            {
                **{n: Unknown(r) for n, r in (reasons or {}).items()},
                **{n: Known(ColumnAge(True)) for n in proven},
            }
        )
    )


def _query_failed(warning: str) -> RecencyCheckpoint:
    """A checkpoint whose read failed, carrying today's warning text."""
    return RecencyCheckpoint(columns=Failed(warning, code="checkpoint_query_failed"))


class _RecencyReadFailed(Exception):
    """A recency-path read failed; the checkpoint cannot decide.

    Caught only at the top of ``get_recency_checkpoint_columns``,
    which reports it as a checkpoint query failure. Deliberately
    not a ``SnowflakeAdapterError``: the many ``except
    SnowflakeAdapterError`` blocks on the path must never swallow
    it. No ``except Exception`` between the raise sites and the top
    catches it: the broad handlers in ``connection.py`` wrap driver
    calls only, and every raise happens after its read returned.
    """


# ACCESS_HISTORY lags real time by ~3h (same basis as the usage-latency
# note): a LAST_DDL inside this window may reflect DDL the history
# cannot show yet, so it proves nothing.
_DDL_HISTORY_LAG = timedelta(hours=3)


# An unknown LAST_DDL (a placeholder or unparseable TABLES cell)
# vetoes every column on the observation path: the DDL that moved
# it may still sit inside the history lag, so no history reading
# can rule a post-cutoff touch out.
_UNKNOWN_LAST_DDL_REASON = (
    "LAST_DDL is unreadable (a placeholder or unparseable value); "
    "a post-cutoff DDL, possibly still inside the ~3h history lag, "
    "cannot be ruled out, so column age is unknown"
)


# A container whose LAST_ALTERED exceeds its CREATED by more than
# this was altered after creation (rename, swap, undrop, or a
# property change): its tables may be different objects now.
_CONTAINER_ALTERED_THRESHOLD_SECONDS = 5


# Tables in a schema or database whose stored name needs quoting fail
# closed until a live probe shows DDL for quoted containers is logged.
_QUOTED_CONTAINERS_FAIL_CLOSED = True


def _container_name_parts(kind: str, container_name: str) -> tuple[str, tuple[str, ...]] | None:
    """Stored parts for a DDL-written container name, or None when unparseable.

    ``container_name`` is a written DDL name (quotes honored,
    unquoted parts upper-folded). Shared by the string round-trip
    reads, so the parse stays identical everywhere.
    """
    try:
        kind_upper = kind.strip().upper()
        if kind_upper == "SCHEMA":
            parts = _split_identifier_parts(container_name)
            if len(parts) != 2:
                return None
            return kind_upper, tuple(
                _stored_part(text, quoted, container_name) for text, quoted in parts
            )
        if kind_upper == "DATABASE":
            parts = _split_identifier_parts(container_name)
            if len(parts) != 1:
                return None
            return kind_upper, (_stored_part(parts[0][0], parts[0][1], container_name),)
        return None
    except SnowflakeAdapterError:
        return None


class RecencyMixin(DdlMixin):
    """Recency proof: observed history and the DDL consult.

    Host attributes: caches _container_times_cache,
    _ddl_container_sentinel_cache, _secondary_db_cache (plus the
    DDL consult caches and the lineage and connection caches from
    the base mixins).
    Host methods: _now (frozen scan-start time).
    """

    _container_times_cache: dict[
        tuple[str, tuple[str, ...]], SourceValue[tuple[datetime | None, datetime | None]]
    ]
    _secondary_db_cache: dict[str, str | None]

    def _now(self) -> datetime:
        """Host-provided now."""
        raise NotImplementedError

    def _observed_old_columns(self, table: str, min_age_days: int) -> set[str]:
        """Columns observed in ACCESS_HISTORY within [now-365d, cutoff]."""
        meta = self._table_meta(table)
        cutoff = self._now() - timedelta(days=min_age_days)
        retention_start = self._now() - timedelta(days=365)
        rows = self._access_rows(*_observed_query(meta, retention_start, cutoff))
        observed: set[str] = set()
        for row in rows:
            if len(row) < 2:
                continue
            if not _match_object_name(row[0], meta.db, meta.sch, meta.name):
                continue
            stored = _stored_column_name(row[1])
            if stored is not None:
                observed.add(stored)
        return observed

    def _container_created(self, kind: str, container_name: str) -> datetime | None:
        """Current CREATED for a schema/database container, re-read per table.

        None when the name is unparseable, the container is
        missing, or the lookup returns more than one row (not a
        verified no-op). A failed lookup raises
        ``_RecencyReadFailed`` instead: rule 1 cannot verify the
        no-op without it. Used by the container CREATE rule
        (rule 1): a container whose current CREATED predates the
        CREATE row already existed.
        """
        parsed = _container_name_parts(kind, container_name)
        if parsed is None:
            return None
        kind_upper, stored = parsed
        outcome = self._container_times_outcome(kind_upper, stored)
        if isinstance(outcome, Failed):
            raise _RecencyReadFailed(
                f"{kind_upper.lower()} {container_name} CREATED could not be read "
                f"(lookup failed: {outcome.error}); container age unknown"
            )
        if isinstance(outcome, Known):
            return outcome.value[0]
        return None

    def _container_last_altered(self, kind: str, container_name: str) -> datetime | None:
        """Current LAST_ALTERED for a schema/database container, re-read per table.

        None when the lookup fails, the name is unparseable, the
        container is missing, or the lookup returns more than one
        row.
        """
        return self._container_times(kind, container_name)[1]

    def _container_last_altered_stored(self, kind: str, stored: tuple[str, ...]) -> datetime | None:
        """Current LAST_ALTERED for a container given its stored parts.

        Same as ``_container_last_altered`` without the string
        round-trip: the lag guard already holds stored parts.
        """
        return self._container_times_stored(kind, stored)[1]

    def _container_times_stored(
        self, kind: str, stored: tuple[str, ...]
    ) -> tuple[datetime | None, datetime | None]:
        """Current (CREATED, LAST_ALTERED) for a container, re-read per table.

        ``stored`` holds the container's stored parts: (database,
        schema) for a SCHEMA, (database,) for a DATABASE. (None,
        None) unless the lookup verified exactly one row; reason
        renderers that need the cause use
        ``_container_times_outcome`` instead.
        """
        outcome = self._container_times_outcome(kind, stored)
        if isinstance(outcome, Known):
            return outcome.value
        return (None, None)

    def _container_times_outcome(
        self, kind: str, stored: tuple[str, ...]
    ) -> SourceValue[tuple[datetime | None, datetime | None]]:
        """Typed container-times outcome, cached per table.

        ``stored`` holds the container's stored parts: (database,
        schema) for a SCHEMA, (database,) for a DATABASE. The parts
        are used exactly as stored — never joined into a dotted
        string and re-parsed, which would upper-fold a
        quoted-lowercase part and split a dotted part. ``Known``
        for exactly one row (whose parts may still be None
        individually when unparseable or placeholders);
        ``Unknown("container not found")`` for zero rows;
        ``Unknown("more than one row for the container")`` for
        several; ``Failed`` for a read failure. Unparseable shapes
        return ``Unknown("unparseable container name")`` uncached.
        Both reads qualify INFORMATION_SCHEMA with the container's
        own database: the session has no current database
        (``database`` is None unless SNOWFLAKE_DATABASE is set, and
        nothing runs ``USE DATABASE``), so an unqualified reference
        fails. Both match the stored name exactly, like
        ``_table_meta``'s catalog match: an UPPER() match would
        confuse a quoted "demo" with DEMO. Exactly one row
        verifies: several rows (e.g. case-variant containers) mean
        rows[0] may be another container's times, so nothing is
        verified.
        """
        kind_upper = kind.strip().upper()
        if kind_upper == "SCHEMA" and len(stored) != 2:
            return Unknown("unparseable container name")
        if kind_upper == "DATABASE" and len(stored) != 1:
            return Unknown("unparseable container name")
        if kind_upper not in ("SCHEMA", "DATABASE"):
            return Unknown("unparseable container name")
        key = (kind_upper, stored)
        if key in self._container_times_cache:
            return self._container_times_cache[key]
        try:
            rows = self._access_rows(*_container_times_query(kind_upper, stored))
        except SnowflakeAdapterError as exc:
            outcome: SourceValue[tuple[datetime | None, datetime | None]] = Failed(str(exc))
        else:
            if len(rows) == 1:
                created = _parse_created(rows[0][0])
                altered = _parse_created(rows[0][1]) if len(rows[0]) > 1 else None
                # Epoch 0 and similar sentinels read as unknown, never
                # proof: a placeholder CREATED/LAST_ALTERED must not
                # support a container-age conclusion.
                if is_placeholder_timestamp(created):
                    created = None
                if is_placeholder_timestamp(altered):
                    altered = None
                outcome = Known((created, altered))
            elif len(rows) == 0:
                outcome = Unknown("container not found")
            else:
                outcome = Unknown("more than one row for the container")
        self._container_times_cache[key] = outcome
        return outcome

    def _prefetch_recency_entry(self, meta: _TableMeta) -> None:
        """Recency setup reads, submitted at recency entry (their serial point).

        Session identity, replication listings, and container times
        are proof inputs: reading them in wave 2 would widen their
        windows (a replication-group change or a container
        alteration during the table's evaluation would be missed).
        Container times are skipped under a cached secondary
        refusal, which returns before consuming them.
        Lineage reads join this wave when the table already passed
        the shared check in usage (recorded in
        ``_unshared_tables``): submitting them here, not at usage,
        narrows the lineage window to recency evaluation plus guard
        evaluation, while they still overlap each other and the
        recency reads. Direct lineage calls without a prior usage
        submit in ``_table_dependents`` instead.
        """
        # Container times live per table, not per scan: evict this
        # table's containers so its lag and alteration guards read
        # fresh values (a swap landing mid-scan must veto). Before
        # the context check, so serial callers without a context
        # re-read too.
        for kind, stored in (
            ("SCHEMA", (meta.db, meta.sch)),
            ("DATABASE", (meta.db,)),
        ):
            self._container_times_cache.pop((kind, stored), None)
        context = self._scan_context
        if context is None:
            return
        table = _canonical_fqn(meta.db, meta.sch, meta.name)
        if 0 < context.min_age_days <= 365:
            # Only reads the consumption sites would fetch: the
            # setup reads are cached per scan (or per database),
            # so a repeat submission would re-execute a read
            # nobody consumes. Container times were just evicted
            # above, so theirs always submit.
            setup: list[_Query] = []
            if meta.db not in self._secondary_db_cache:
                # The refusal is cached per database: a cached refusal
                # short-circuits before any of these three runs.
                if self._session_identity_cache is None:
                    setup.append((_SESSION_IDENTITY_SQL, ()))
                setup.append(_replication_databases_query(meta.db))
                if self._replication_groups_cache is None:
                    setup.append(_replication_groups_query())
            if not self._has_cached_refusal(meta.db):
                # A cached refusal returns before anything consumes
                # these; unchecked or checked-not-secondary still
                # submit them.
                for kind, stored in (
                    ("SCHEMA", (meta.db, meta.sch)),
                    ("DATABASE", (meta.db,)),
                ):
                    if (kind, stored) not in self._container_times_cache:
                        setup.append(_container_times_query(kind, stored))
            self._prefetch_reads(setup, table=table)
        if (
            table in self._unshared_tables
            and (
                meta.db,
                meta.sch,
                meta.name,
            )
            not in self._dependents_cache
        ):
            self._prefetch_lineage(meta)

    def _container_times(
        self, kind: str, container_name: str
    ) -> tuple[datetime | None, datetime | None]:
        """Current (CREATED, LAST_ALTERED) for a container named in DDL.

        ``container_name`` is a written DDL name (quotes honored,
        unquoted parts upper-folded), so it is parsed to stored parts
        first. Callers that already hold stored parts (the lag guard
        reads ``_TableMeta``) use ``_container_times_stored`` and
        skip the string round-trip.
        """
        parsed = _container_name_parts(kind, container_name)
        if parsed is None:
            return (None, None)
        kind_upper, stored = parsed
        return self._container_times_stored(kind_upper, stored)

    def _has_cached_refusal(self, db: str) -> bool:
        """Whether a secondary-database refusal is cached for ``db``.

        Missing means unchecked, None means checked and not a
        secondary: only a cached refusal string counts.
        """
        return self._secondary_db_cache.get(db) is not None

    def _secondary_refusal(self, table: str) -> str | None:
        """Refusal reason when the database is a replica, else None.

        LAST_DDL is not maintained on secondary (replica) databases,
        so the DDL proof is unsound there. Detection is SHOW
        REPLICATION DATABASES (legacy replication) plus the
        replication/failover group listings, all matched to the
        current account: the listings span the organization, so a
        first-name match can read a secondary as its primary. A
        lookup failure or an unreadable shape fails the recency
        checkpoint; ambiguity refuses. Group rows
        are only visible with MONITOR on the group, so group replicas
        are detected only for visible groups (see docs/snowflake.md).
        Only verdicts are cached per database; a lookup failure is
        used for this table and not cached, so the next table
        re-reads. The reason always renders the current table's
        name, never a cached one. A lookup failure raises
        ``_RecencyReadFailed`` instead: the checkpoint cannot decide
        without the verdict.
        """
        meta = self._table_meta(table)
        canonical = f"{meta.db}.{meta.sch}.{meta.name}"
        if meta.db in self._secondary_db_cache:
            detail = self._secondary_db_cache[meta.db]
            return None if detail is None else f"{canonical}: {detail}"
        outcome = self._legacy_replica_refusal(meta.db)
        if isinstance(outcome, Known) and outcome.value is None:
            outcome = self._group_replica_refusal(meta)
        if isinstance(outcome, Known):
            self._secondary_db_cache[meta.db] = outcome.value
            if outcome.value is None:
                return None
            return f"{canonical}: {outcome.value}"
        raise _RecencyReadFailed(outcome.error)

    def _at_cutoff_gap(
        self, stored: str, consult: _DdlConsult, recreated: bool = True
    ) -> str | None:
        """Reason when an old observation lacks at-cutoff evidence.

        A post-cutoff CREATE/REPLACE — or a rename into a dropped
        name, which leaves no entry under this name — starts a new
        incarnation, so an old observation only counts with evidence
        the column existed at the cutoff: the (timeless) observation
        plus a pre-cutoff history with no DROP of the column, no
        CREATE/REPLACE list omitting it, and no table-identity
        break, or a sighting (a pre-cutoff snapshot listing it, or
        an exact pre-cutoff ADD of it) after any break and later
        than every drop. An omission counts as a drop at the
        snapshot's time: a replace that leaves the column out
        dropped it, whatever sub-operations it records. None when
        evidenced.
        """
        if consult.pre_poison is not None:
            if recreated:
                return (
                    "post-cutoff CREATE/REPLACE re-created the table but "
                    f"pre-cutoff evidence is unusable ({consult.pre_poison}); age unknown"
                )
            return (
                "table DDL since the cutoff with unusable pre-cutoff "
                f"evidence ({consult.pre_poison}); age unknown"
            )
        key = stored.casefold()
        normalized_key = _normalized_column_name(stored)
        drops = consult.pre_drops.get(key, []) + (
            consult.pre_drops.get(normalized_key, []) if normalized_key != key else []
        )
        # Presence evidence is exact (see _snapshot_lists): a
        # snapshot listing a trimmed, unquoted, or case-variant twin
        # is not evidence that this column existed, and a snapshot
        # not listing it omits it. Folded forms may only add vetoes
        # (explicit drops above), never count as presence. Omission
        # evidence also comes from fold-only lists
        # (pre_veto_snapshots); sightings below never do.
        omissions = [
            when
            for when, snapshot in consult.pre_snapshots + consult.pre_veto_snapshots
            if not _snapshot_lists(snapshot, stored)
        ]
        if not drops and not omissions and consult.pre_break is None:
            return None
        sightings = [
            when
            for when, snapshot in consult.pre_snapshots
            if _snapshot_lists(snapshot, stored)
            and (consult.pre_break is None or when > consult.pre_break)
        ] + [
            when
            for when in consult.pre_adds.get(stored, [])
            if consult.pre_break is None or when > consult.pre_break
        ]
        all_drops = drops + omissions
        if sightings and (not all_drops or max(sightings) > max(all_drops)):
            return None
        if all_drops:
            if omissions and max(omissions) == max(all_drops):
                return (
                    "column absent from a pre-cutoff CREATE/REPLACE column list "
                    "with no later sighting before the cutoff; age unknown"
                )
            if recreated:
                return (
                    "column dropped pre-cutoff and re-created by post-cutoff "
                    "CREATE/REPLACE with no at-cutoff sighting after the drop; age unknown"
                )
            return (
                "column dropped pre-cutoff with no at-cutoff sighting after the drop; age unknown"
            )
        return (
            "table identity broke pre-cutoff (drop/swap) and the column has "
            "no pre-cutoff snapshot sighting after it; age unknown"
        )

    def _schema_evolution_refusal(self, table: str) -> str | None:
        """Refusal reason when schema evolution voids the age proof, else None.

        Automatic schema evolution can add columns with no DDL at all,
        so neither proof path is sound for such tables. The flag lives
        only in SHOW TABLES output: a valid LIKE-narrowed SHOW plus an
        exact client-side NAME match (SHOW LIKE is case-insensitive).
        A failed or malformed read raises ``_RecencyReadFailed`` — an
        unknown flag cannot prove age.
        """
        meta = self._table_meta(table)
        canonical = f"{meta.db}.{meta.sch}.{meta.name}"
        if meta.schema_evolution is False:
            return None
        if meta.schema_evolution is True:
            return f"{canonical}: schema evolution is enabled; columns may appear with no DDL"
        try:
            rows, columns = self._fetch_with_columns(*_schema_evolution_query(meta))
        except SnowflakeAdapterError as exc:
            raise _RecencyReadFailed(f"schema-evolution check failed ({exc}); column age unknown")
        lowered = [column.lower() for column in columns]
        if "name" not in lowered or "enable_schema_evolution" not in lowered:
            raise _RecencyReadFailed(
                "SHOW TABLES output is missing the schema-evolution flag; column age unknown"
            )
        name_idx = lowered.index("name")
        evo_idx = lowered.index("enable_schema_evolution")
        for row in rows:
            if len(row) > name_idx and row[name_idx] == meta.name:
                cell = row[evo_idx] if len(row) > evo_idx else None
                enabled = _strict_flag(cell)
                if enabled is None:
                    # Unknown evidence raises and is never cached:
                    # a later clean read must still decide.
                    raise _RecencyReadFailed(
                        "schema-evolution flag is unreadable; column age unknown"
                    )
                meta.schema_evolution = enabled
                if enabled:
                    return (
                        f"{canonical}: schema evolution is enabled; columns may appear with no DDL"
                    )
                return None
        return f"{canonical}: table not listed by SHOW TABLES; schema-evolution status unknown"

    def _legacy_replica_refusal(self, db: str) -> Known[str | None] | Failed:
        """Legacy replication verdict, matched to our account, without the table name.

        ``Known(None)`` is not a replica; ``Known(detail)`` is a
        definite verdict; ``Failed(detail)`` is a lookup failure or
        an unreadable answer. The caller renders the current table's
        name and caches verdicts only.
        """
        try:
            ident = self._session_identity()
            rows, columns = self._fetch_with_columns(*_replication_databases_query(db))
        except SnowflakeAdapterError as exc:
            return Failed(
                f"replica check failed ({exc}); secondary status unknown, so column age is unknown"
            )
        lowered = [column.lower() for column in columns]
        name_idx = lowered.index("name") if "name" in lowered else None
        primary_idx = lowered.index("is_primary") if "is_primary" in lowered else None
        acct_idx = lowered.index("account_name") if "account_name" in lowered else None
        loc_idx = lowered.index("account_locator") if "account_locator" in lowered else None
        org_idx = lowered.index("organization_name") if "organization_name" in lowered else None
        if name_idx is None or primary_idx is None or (acct_idx is None and loc_idx is None):
            return Failed(
                "replica check is unreadable; secondary status unknown, so column age is unknown"
            )
        db_rows = [row for row in rows if len(row) > name_idx and row[name_idx] == db]
        matched = False
        for row in db_rows:
            if not _row_is_current_account(row, acct_idx, loc_idx, org_idx, ident):
                continue
            matched = True
            if not _flag_on(row[primary_idx] if len(row) > primary_idx else None):
                return Known(
                    f"database {db} is a secondary (replica); "
                    "LAST_DDL is not maintained there, so column age is unknown"
                )
        if db_rows and not matched:
            return Known(
                f"replication rows exist for {db} but none "
                "belongs to the current account; secondary status unknown, "
                "so column age is unknown"
            )
        return Known(None)

    def _group_replica_refusal(self, meta: _TableMeta) -> Known[str | None] | Failed:
        """Group-membership verdict, without the table name.

        Known primary groups and groups whose object_types lack
        DATABASES cannot make this database a replica and are
        skipped. An unreadable is_primary is treated like a
        possible secondary, with its own verdict texts.
        ``Known(None)`` is not a replica; ``Known(detail)`` is a
        definite verdict; ``Failed(detail)`` is a lookup failure.
        The caller renders the current table's name and caches
        verdicts only.
        """
        db = meta.db
        try:
            groups = self._current_account_groups()
        except SnowflakeAdapterError as exc:
            return Failed(
                f"replication-group check failed ({exc}); group "
                "membership unknown, so column age is unknown"
            )
        # Member reads for every consulted group at once; the loop
        # below still consumes them one group at a time, in order.
        self._prefetch_group_members(meta, groups)
        for kind, name, primary, object_types in groups:
            if primary is True or "DATABASES" not in object_types:
                continue
            try:
                members = self._group_databases(kind, name)
            except SnowflakeAdapterError as exc:
                return Failed(
                    f"member list of {kind.lower()} group {name} "
                    f"unreadable ({exc}); group membership unknown, so column "
                    "age is unknown"
                )
            if not members:
                if primary is None:
                    return Known(
                        f"member list of {kind.lower()} group {name} "
                        "(is_primary unreadable) is empty; SHOW DATABASES IN GROUP "
                        "only returns databases the role can MONITOR, so membership "
                        "is unknown and column age is unknown"
                    )
                return Known(
                    f"member list of secondary {kind.lower()} group {name} "
                    "is empty; SHOW DATABASES IN GROUP only returns databases the role "
                    "can MONITOR, so membership is unknown and column age is unknown"
                )
            if db.casefold() in (member.casefold() for member in members):
                if primary is None:
                    return Known(
                        f"database {db} is a member of {kind.lower()} "
                        f"group {name} whose is_primary flag is unreadable; it may "
                        "be a secondary, where LAST_DDL is not maintained, so "
                        "column age is unknown"
                    )
                return Known(
                    f"database {db} is a member of secondary "
                    f"{kind.lower()} group {name}; LAST_DDL is not maintained "
                    "on replicas, so column age is unknown"
                )
        return Known(None)

    def _container_lag_reason(self, meta: _TableMeta) -> str | None:
        """Reason when the table's schema or database is in the history lag window.

        Live data: a schema RENAME/SWAP/UNDROP or a database SWAP
        does not move the contained tables' timestamps, and
        ACCESS_HISTORY lags about 3h. But the container's own
        LAST_ALTERED moves in real time on rename, swap (both
        sides) and undrop, and does NOT move on table DDL inside
        the container, schema DDL inside a database, or a no-op
        CREATE IF NOT EXISTS. So if either LAST_ALTERED is within
        _DDL_HISTORY_LAG of now, a swap is still invisible and
        pre-swap observations under the current name may belong
        to the other object: veto every column. A missing or
        multiple row also vetoes (fail closed); a lookup error
        raises ``_RecencyReadFailed`` instead.
        No "newer than the newest explaining record" variant: the
        container read filters out GRANT and other column-free
        ops, so it could deny indefinitely. None when neither
        container is in lag. The stored parts from ``_TableMeta``
        go straight to the lookups: no dotted-string round-trip,
        so a quoted-lowercase or dotted stored name is compared
        exactly as stored.
        """
        now = self._now()
        lag_start = now - _DDL_HISTORY_LAG
        for kind, stored, label in (
            ("SCHEMA", (meta.db, meta.sch), f"schema {meta.db}.{meta.sch}"),
            ("DATABASE", (meta.db,), f"database {meta.db}"),
        ):
            outcome = self._container_times_outcome(kind, stored)
            last_altered = outcome.value[1] if isinstance(outcome, Known) else None
            if last_altered is None:
                if isinstance(outcome, Failed):
                    raise _RecencyReadFailed(
                        f"{label} LAST_ALTERED could not be read "
                        f"(lookup failed: {outcome.error}); container age unknown"
                    )
                detail = outcome.reason if isinstance(outcome, Unknown) else "unreadable value"
                return f"{label} LAST_ALTERED could not be read ({detail}); container age unknown"
            if last_altered > lag_start:
                return (
                    f"{label} LAST_ALTERED {last_altered.isoformat()} is within "
                    "the ~3h access-history lag window; a rename/swap/undrop "
                    "may be invisible, so column age is unknown"
                )
        return None

    def _container_altered_reason(self, meta: _TableMeta, usage_lookback: datetime) -> str | None:
        """Reason when the table's schema or database was altered in the lookback.

        Live data: a container rename, swap (both sides), or undrop
        moves the container's own LAST_ALTERED in real time, while
        table DDL inside the container, schema DDL inside a
        database, no-op creates, and the database-role create do
        not. So when LAST_ALTERED exceeds CREATED by more than the
        threshold and is inside the usage-window lookback, the
        container may have been swapped or renamed without a
        logged record (an unlogged swap is invisible once the
        history lag window passes): veto every column. A missing
        LAST_ALTERED is left to the lag guard, which already vetoes
        it; a missing CREATED with LAST_ALTERED inside the lookback
        also vetoes, since a fresh container cannot be told from an
        altered one. None when neither container was altered in the
        lookback.
        """
        threshold = timedelta(seconds=_CONTAINER_ALTERED_THRESHOLD_SECONDS)
        for kind, stored, label in (
            ("SCHEMA", (meta.db, meta.sch), f"schema {meta.db}.{meta.sch}"),
            ("DATABASE", (meta.db,), f"database {meta.db}"),
        ):
            outcome = self._container_times_outcome(kind, stored)
            if isinstance(outcome, Known):
                created, last_altered = outcome.value
            else:
                created, last_altered = None, None
            if last_altered is None:
                # A missing LAST_ALTERED is the lag guard's veto.
                continue
            if created is None:
                # CREATED unreadable while LAST_ALTERED is inside
                # the lookback: a fresh container cannot be told
                # from an altered one, so fail closed. A
                # LAST_ALTERED outside the lookback proves no
                # alteration in the lookback, whatever CREATED is.
                if last_altered > usage_lookback:
                    return (
                        f"{label} CREATED could not be read, but "
                        f"LAST_ALTERED {last_altered.isoformat()} is inside "
                        "the lookback: a fresh container cannot be told "
                        "from an altered one, so column age is unknown"
                    )
                continue
            if last_altered - created > threshold and last_altered > usage_lookback:
                return (
                    f"{label} CREATED {created.isoformat()} LAST_ALTERED "
                    f"{last_altered.isoformat()}: the container was altered "
                    "after it was created; a rename/swap/undrop may have "
                    "moved it, so column age is unknown"
                )
        return None

    def _container_quoted_reason(self, meta: _TableMeta) -> str | None:
        """Reason when the table's schema or database name needs quoting.

        Live data: a CREATE SCHEMA for a quoted-lowercase name
        produced no DDL record at all, so DDL for quoted
        containers may go unlogged: a rename or swap of one cannot
        be ruled out from history. While the quoted-containers
        rule is on, a table in a schema or database whose stored
        name needs quoting is unprovable. Evaluated on the stored
        parts, with no string round-trip. None when both names are
        plain identifiers.
        """
        if not _QUOTED_CONTAINERS_FAIL_CLOSED:
            return None
        for label, part in (
            (f"schema {meta.db}.{meta.sch}", meta.sch),
            (f"database {meta.db}", meta.db),
        ):
            if _needs_quoting(part):
                return (
                    f"the {label} name needs quoting; Snowflake may not "
                    "log DDL for quoted containers, so a rename or swap "
                    "can't be ruled out"
                )
        return None

    def get_recency_checkpoint_columns(
        self,
        table: str,
        min_age_days: int,
    ) -> RecencyCheckpoint:
        """Columns proven older than ``min_age_days`` (observed or DDL-proven).

        Proof path 1: the column was observed in ACCESS_HISTORY at or
        before the cutoff, minus any column a post-cutoff DDL touch or
        reintroduction vetoes. Proof path 2: the table and its LAST_DDL
        predate the cutoff (LAST_DDL is real time, so no history read),
        otherwise the DDL history must show no touching DDL. Columns
        with neither proof are unproven ("age unknown", never
        "too recent").

        A zero (or negative) threshold is vacuous: every column in the
        current schema has existed for at least 0 days, so the whole schema
        qualifies without consulting ACCESS_HISTORY.

        Returns a ``RecencyCheckpoint``: a ``Known`` map with
        ``Known(ColumnAge(True))`` per proven column and
        ``Unknown(<reason>)`` per unproven column, or
        ``Failed(code="checkpoint_query_failed")`` when a read fails.
        """
        try:
            return self._checkpoint_inner(table, min_age_days)
        except _RecencyReadFailed as exc:
            return _query_failed(f"recency checkpoint unavailable — {exc}")

    def _checkpoint_inner(self, table: str, min_age_days: int) -> RecencyCheckpoint:
        """Checkpoint body: a failed read raises ``_RecencyReadFailed``."""
        early, names = self._checkpoint_early(table, min_age_days)
        if early is not None:
            return early
        meta = self._table_meta(table)
        cutoff = self._now() - timedelta(days=min_age_days)
        # The usage-window lookback: the shortcut and the consult
        # both use it, so the two paths agree. For min_age_days >=
        # 30 it equals the cutoff.
        usage_lookback = min(cutoff, self._now() - timedelta(days=_USAGE_WINDOW_CAP_DAYS))
        # Why the table's schema or database is in the history
        # lag window, if it is: vetoes every column on both
        # paths (the shortcut is denied below, path 1 vetoes).
        # Computed once per table; the lookups were re-read at
        # recency entry.
        container_lag_reason = self._container_lag_reason(meta)
        # Why the table's schema or database name needs quoting, if
        # it does: quoted containers may go unlogged, so the table
        # is unprovable on both paths.
        container_quoted_reason = self._container_quoted_reason(meta)
        # Why the table's schema or database was altered in the
        # usage-window lookback, if it was: a rename/swap/undrop
        # may have moved it without a logged record. Independent
        # of the lag guard above.
        container_altered_reason = self._container_altered_reason(meta, usage_lookback)
        # Why the shortcut's window-check failed, for the
        # never-read reason below. None when the window-check did
        # not run or proved.
        window_consult_outcome: str | None = None
        # Why the shortcut's container check denied it (break
        # reason, scoped sentinel hit, or unparseable row), for
        # the never-read reason below. None when the container
        # check did not deny it.
        container_denial_reason: str | None = None
        # The window consult's read error, when the window outcome
        # cites it: only a never-read column that depended on the
        # failed read fails the checkpoint.
        window_read_error: str | None = None
        (
            shortcut,
            window_consult_outcome,
            container_denial_reason,
            window_read_error,
        ) = self._checkpoint_shortcut(
            table,
            names,
            meta,
            cutoff,
            usage_lookback,
            min_age_days,
            container_lag_reason,
            container_quoted_reason,
            container_altered_reason,
        )
        if shortcut is not None:
            return shortcut
        return self._checkpoint_path1(
            table,
            names,
            meta,
            cutoff,
            min_age_days,
            container_lag_reason,
            container_quoted_reason,
            container_altered_reason,
            window_consult_outcome,
            container_denial_reason,
            window_read_error,
        )

    def _checkpoint_early(
        self, table: str, min_age_days: int
    ) -> tuple[RecencyCheckpoint | None, set[str]]:
        """Early checkpoint returns, or (None, names) to continue."""
        if min_age_days <= 0:
            try:
                return (
                    _proved({c.name for c in self.get_all_columns(table)}),
                    set(),
                )
            except SnowflakeAdapterError as exc:
                return (
                    _query_failed(f"recency checkpoint unavailable — table lookup failed: {exc}"),
                    set(),
                )
        canonical = self.canonical_table(table)
        if min_age_days > 365:
            # Refusal, not failure: no query can prove age past the
            # retention, so every column reports age unknown and the
            # scan continues without a data-source failure.
            message = (
                f"{canonical}: min_age_days={min_age_days} exceeds the 365-day "
                "ACCESS_HISTORY retention, so column age is unknown"
            )
            self._warn(table, message)
            try:
                names = {c.name for c in self.get_all_columns(table)}
            except SnowflakeAdapterError as exc:
                return (
                    _query_failed(f"recency checkpoint unavailable — table lookup failed: {exc}"),
                    set(),
                )
            return (
                _proved(
                    set(),
                    {
                        name: (
                            f"min_age_days={min_age_days} exceeds the 365-day "
                            "ACCESS_HISTORY retention"
                        )
                        for name in names
                    },
                ),
                names,
            )
        try:
            names = {c.name for c in self.get_all_columns(table)}
        except SnowflakeAdapterError as exc:
            return (
                _query_failed(f"recency checkpoint unavailable — table lookup failed: {exc}"),
                set(),
            )
        refusal = self._schema_evolution_refusal(table)
        if refusal is not None:
            return (
                _proved(set(), dict.fromkeys(names, refusal)),
                names,
            )
        # Recency entry: the setup and lineage waves start here, at
        # their serial point (see _prefetch_recency_entry) — after
        # the schema-evolution refusal, which would skip them.
        self._prefetch_recency_entry(self._table_meta(table))
        refusal = self._secondary_refusal(table)
        if refusal is not None:
            return (
                _proved(set(), dict.fromkeys(names, refusal)),
                names,
            )
        reread = self._tables_reread_outcome(self._table_meta(table), names)
        if reread is not None:
            return reread, names
        return None, names

    def _tables_reread_outcome(self, meta: _TableMeta, names: set[str]) -> RecencyCheckpoint | None:
        """Re-read outcome: None to proceed, else the checkpoint result.

        The cached meta predates the column read, so a column added
        between the two reads would pair a fresh column list with a
        stale LAST_DDL and prove old. The TABLES row is re-read
        synchronously (bypassing the prefetch queue and the meta
        cache) at recency entry: unchanged, the cached meta
        postdates the column read and the proof proceeds; changed,
        every column is unproven; a failed or empty re-read fails
        the checkpoint.
        """
        try:
            rows, _columns = self._execute_with_columns(
                *_table_meta_query(meta.db, meta.sch, meta.name)
            )
        except SnowflakeAdapterError as exc:
            return _query_failed(
                f"recency checkpoint unavailable — table metadata re-read failed: {exc}"
            )
        if not rows or not rows[0]:
            return _query_failed(
                "recency checkpoint unavailable — table metadata re-read failed: "
                f"Table {meta.db}.{meta.sch}.{meta.name} not found in "
                "INFORMATION_SCHEMA.TABLES"
            )
        current = (
            meta.table_type,
            meta.created,
            meta.created_unknown,
            meta.last_ddl,
            meta.last_ddl_unknown,
        )
        if _parse_tables_row(rows[0]) == current:
            return None
        return _proved(
            set(),
            dict.fromkeys(
                names,
                "the table's metadata changed while the scan read it, so the "
                "column list may predate the change and column age is unknown",
            ),
        )

    def _checkpoint_shortcut(
        self,
        table: str,
        names: set[str],
        meta: _TableMeta,
        cutoff: datetime,
        usage_lookback: datetime,
        min_age_days: int,
        container_lag_reason: str | None,
        container_quoted_reason: str | None,
        container_altered_reason: str | None,
    ) -> tuple[RecencyCheckpoint | None, str | None, str | None, str | None]:
        """The no-DDL shortcut: (result, window outcome, denial reason, read error).

        Returns (None, None, None, None) when the shortcut does not
        apply. A result of None with a denial reason means the
        shortcut was denied and path 1 decides. The read error is
        the window consult's error when the outcome cites it, else
        None.
        """
        if not (
            meta.created is not None
            and not meta.created_unknown
            and meta.created <= cutoff
            and meta.last_ddl is not None
            and not meta.last_ddl_unknown
            and meta.last_ddl <= cutoff
            and container_lag_reason is None
            and container_quoted_reason is None
            and container_altered_reason is None
        ):
            return None, None, None, None
        # LAST_DDL is real time, so no DDL since the cutoff proves
        # every current column old with no history read. A NULL
        # LAST_DDL proves nothing. A rename/swap may not move
        # LAST_DDL, so the container check below looks for an
        # identity break in the lookback. When LAST_DDL is inside
        # the usage window, the window check runs first; only a
        # clean consult proves. A denied shortcut falls through
        # to path 1, which decides with its own checks. The DDL
        # truncation sentinel applies here too, scoped to
        # container rows in the lookback; an undatable row
        # counts as inside it.
        lookback_days = max(min_age_days, _USAGE_WINDOW_CAP_DAYS)
        lookback = usage_lookback
        early, denied, denial = self._shortcut_container_check(meta, lookback, lookback_days)
        if early is not None:
            return early, None, None, None
        if denied:
            return None, None, denial, None
        if meta.last_ddl is not None and meta.last_ddl > usage_lookback:
            result, outcome, read_error = self._shortcut_window_check(
                table, names, meta, cutoff, lookback, lookback_days
            )
            return result, outcome, None, read_error
        return _proved(set(names)), None, None, None

    def _shortcut_container_check(
        self, meta: _TableMeta, lookback: datetime, lookback_days: int
    ) -> tuple[RecencyCheckpoint | None, bool, str | None]:
        """Sentinel probe plus container rows: (early result, denied, reason)."""
        # Only the shortcut consumes this probe: submit it here,
        # once the shortcut branch is actually entered (and only
        # when the consumption site would fetch: it is cached per
        # scan per lookback days).
        if lookback_days not in self._ddl_container_sentinel_cache:
            self._prefetch_reads(
                [_ddl_container_sentinel_query(lookback)],
                table=_canonical_fqn(meta.db, meta.sch, meta.name),
            )
        try:
            sentinel_hit = self._ddl_container_sentinel_hit(lookback, lookback_days)
        except SnowflakeAdapterError as exc:
            return (
                _query_failed(
                    f"recency checkpoint unavailable — DDL truncation-sentinel probe failed ({exc})"
                ),
                False,
                None,
            )
        denied = sentinel_hit
        reason: str | None = None
        if sentinel_hit:
            reason = (
                "DDL truncation sentinel hit: a container-domain row "
                "in the lookback carries a truncation marker"
            )
        if not denied:
            try:
                container_index = self._container_rows(meta)
            except SnowflakeAdapterError as exc:
                return (
                    _query_failed(
                        f"recency checkpoint unavailable — container history unreadable ({exc})"
                    ),
                    False,
                    None,
                )
            for started, payload in container_index.rows_for(meta):
                # An undatable row counts as inside the lookback.
                if started is not None and started < lookback:
                    continue
                if not isinstance(payload, dict):
                    denied = True
                    reason = "unparseable container DDL row in the lookback"
                    break
                break_reason = _container_break_reason(
                    payload,
                    meta,
                    started=started,
                    table_created=meta.created,
                    created_lookup=self._container_created,
                )
                if break_reason is not None:
                    denied = True
                    reason = break_reason
                    break
        return None, denied, reason

    def _shortcut_window_check(
        self,
        table: str,
        names: set[str],
        meta: _TableMeta,
        cutoff: datetime,
        lookback: datetime,
        lookback_days: int,
    ) -> tuple[RecencyCheckpoint | None, str | None, str | None]:
        """Window-checked shortcut: (proven-old result, outcome, read error).

        The read error is the window consult's error when the
        outcome cites it, else None: path 1 raises only for a
        never-read column that depended on the failed read.
        """
        # Window check: DDL inside the usage
        # window. The consult runs first (with the
        # window-scoped sentinel, not the consult's
        # 365-day probe). Only a clean consult proves,
        # minus touched and reintroduced columns;
        # otherwise fall through to path 1, which runs
        # its own consult with the full probe. The
        # container check above already ran: a container
        # denial falls through to path 1, never here.
        self._prefetch_window_consult(meta, lookback, lookback_days)
        window_consult = self._ddl_consult(
            table,
            cutoff,
            names,
            sentinel_window=(lookback, lookback_days),
        )
        # The window-check does not prove tables with a
        # quoted table or column name: history renders
        # quoted names inconsistently, so a rename of
        # such a name could hide. Fall through to path 1
        # instead, which never proves a never-read column.
        quoted_names = _needs_quoting(meta.name) or any(_needs_quoting(name) for name in names)
        created_explains = (
            meta.created is not None
            and meta.last_ddl is not None
            and abs((meta.last_ddl - meta.created).total_seconds()) <= _CREATE_NOOP_MARGIN_SECONDS
        )
        explained = window_consult.window_matched or created_explains
        if (
            not quoted_names
            and window_consult.error is None
            and window_consult.poison is None
            and not window_consult.recreated
            and window_consult.window_blocked is None
            and not window_consult.window_dict_alter
            and not window_consult.window_rename_no_previous
            and explained
        ):
            merged = {
                **window_consult.touched,
                **window_consult.reintroduced,
            }
            return (
                _proved(
                    {n for n in names if n not in merged},
                    {n: merged[n] for n in sorted(set(names) & set(merged))},
                ),
                None,
                None,
            )
        window_read_error: str | None = None
        if quoted_names:
            outcome = (
                "table or column name needs quoting; the window-check does not prove quoted names"
            )
        elif window_consult.error is not None:
            # The error outcome falls through to path 1 with the
            # read error flagged: only a never-read column that
            # depended on the failed read fails the checkpoint.
            outcome = f"consult error: {window_consult.error}"
            window_read_error = window_consult.error
        elif window_consult.poison is not None:
            outcome = window_consult.poison
        elif window_consult.window_blocked is not None:
            outcome = window_consult.window_blocked
        elif window_consult.window_dict_alter:
            outcome = (
                "dict-shape ALTER entry in the usage window with no "
                "previous column name; it may hide a rename"
            )
        elif window_consult.window_rename_no_previous:
            outcome = (
                "RENAME sub-operation in the usage window with no "
                "previous column name; it may hide a rename"
            )
        elif not explained:
            outcome = (
                "no DDL entry in the usage window explains the "
                f"LAST_DDL {meta.last_ddl.isoformat() if meta.last_ddl else 'unknown'}"
            )
        else:
            outcome = "table re-created since the cutoff (CREATE/REPLACE)"
        return None, outcome, window_read_error

    def _checkpoint_path1(
        self,
        table: str,
        names: set[str],
        meta: _TableMeta,
        cutoff: datetime,
        min_age_days: int,
        container_lag_reason: str | None,
        container_quoted_reason: str | None,
        container_altered_reason: str | None,
        window_consult_outcome: str | None,
        container_denial_reason: str | None,
        window_read_error: str | None,
    ) -> RecencyCheckpoint:
        """Path 1: observed history plus the full DDL consult."""
        observed: set[str] = set()
        observed_error: str | None = None
        # Path 1 consults three independent reads at once; the consult
        # consumes them in today's order below.
        self._prefetch_consult(meta, cutoff)
        try:
            observed = self._observed_old_columns(table, min_age_days)
        except SnowflakeAdapterError as exc:
            observed_error = str(exc)
        consult = self._ddl_consult(table, cutoff, names)
        ddl_error = consult.error
        lag_reason: str | None = None
        if (
            meta.last_ddl is not None
            and meta.last_ddl > cutoff
            and self._now() - meta.last_ddl < _DDL_HISTORY_LAG
        ):
            # The causing DDL may still hide in the history lag: even an
            # old observation cannot vouch for the current column.
            lag_reason = (
                f"LAST_DDL {meta.last_ddl.isoformat()} is within the ~3h "
                "access-history lag window; the causing DDL may be invisible, "
                "so column age is unknown"
            )
        # A young table counts like a newer LAST_DDL: a NULL LAST_DDL
        # must not skip the unexplained-change veto or the at-cutoff
        # gate when CREATED is past the cutoff. An unknown CREATED
        # counts as possibly changed the same way: the table may be
        # young. An unknown LAST_DDL needs no term here: it vetoes
        # every observed column in the first veto slot below,
        # before these checks run. A genuine NULL LAST_DDL stays
        # known-absent and does not count here.
        changed_since_cutoff = (
            (meta.last_ddl is not None and meta.last_ddl > cutoff)
            or (meta.created is not None and meta.created > cutoff)
            or meta.created_unknown
        )
        if observed_error is not None and ddl_error is not None:
            return _query_failed(f"recency checkpoint unavailable — {observed_error}; {ddl_error}")
        if observed_error is not None:
            # Path 1 proves only observed columns, so a failed
            # observation read can never prove anything: report the
            # outage instead of a silent map of unknowns.
            return _query_failed(f"recency checkpoint unavailable — {observed_error}")
        if ddl_error is not None and changed_since_cutoff:
            # The history is unreadable and the schema changed since
            # the cutoff (or the table is younger than it): unvetoed
            # observations prove nothing. Only an old table with
            # LAST_DDL at or before the cutoff lets observations stand
            # without the veto check.
            if meta.last_ddl is not None and meta.last_ddl > cutoff:
                newer = f"LAST_DDL {meta.last_ddl.isoformat()} is newer than the cutoff"
            elif meta.created is not None:
                newer = f"table created {meta.created.isoformat()}, newer than the cutoff"
            else:
                newer = "table age unknown"
            raise _RecencyReadFailed(
                f"DDL history unreadable ({ddl_error}); {newer}, "
                "so a post-cutoff touch cannot be ruled out"
            )
        veto_reasons = self._path1_veto_reasons(
            observed,
            consult,
            ddl_error,
            lag_reason,
            _UNKNOWN_LAST_DDL_REASON if meta.last_ddl_unknown else None,
            changed_since_cutoff,
            meta,
            cutoff,
            container_quoted_reason,
            container_lag_reason,
            container_altered_reason,
        )
        proven_path1 = observed - set(veto_reasons)
        # Conservative path 2: none. A LAST_DDL newer than the cutoff
        # means the schema changed, and name-keyed history cannot prove
        # what it never saw: a rename into place records the ADD under
        # the old name, tolerance windows hide near-miss renames, and
        # ACCESS_HISTORY does not record every query. Only the shortcut
        # above proves a never-observed column old.
        proven = proven_path1 & names
        reasons: dict[str, str] = {}
        for name in sorted(names - proven):
            if name in veto_reasons:
                reasons[name] = veto_reasons[name]
            elif meta.last_ddl_unknown:
                # The unknown-LAST_DDL veto covers never-read
                # columns too (observed ones get it via
                # veto_reasons above).
                reasons[name] = _UNKNOWN_LAST_DDL_REASON
            elif meta.created is None or meta.created > cutoff:
                created = meta.created.isoformat() if meta.created else "unknown"
                reasons[name] = (
                    f"table created {created}, newer than the {min_age_days}d "
                    "cutoff (or creation time unknown)"
                )
            elif meta.last_ddl is not None and meta.last_ddl > cutoff:
                reasons[name] = "table schema changed since the cutoff"
            elif (
                name not in observed
                and meta.last_ddl is not None
                and (container_denial_reason is not None or window_consult_outcome is not None)
            ):
                # Never read, and the shortcut could not prove it:
                # say why, with the denial reason (the container
                # check's reason takes precedence: it runs first)
                # and the LAST_DDL.
                if container_denial_reason is not None:
                    reasons[name] = (
                        "never read before the cutoff; the shortcut's container "
                        "check denied it ("
                        f"{container_denial_reason}; LAST_DDL {meta.last_ddl.isoformat()})"
                    )
                elif window_read_error is not None:
                    # The window-check was this column's only proof
                    # path: a read error there fails the checkpoint.
                    raise _RecencyReadFailed(f"consult error: {window_read_error}")
                else:
                    reasons[name] = (
                        "never read before the cutoff; the window-checked shortcut "
                        "could not prove it ("
                        f"{window_consult_outcome}; LAST_DDL {meta.last_ddl.isoformat()})"
                    )
            elif container_quoted_reason is not None:
                # The quoted-name veto applies to never-read
                # columns too (observed ones get it via
                # veto_reasons above).
                reasons[name] = container_quoted_reason
            elif container_lag_reason is not None:
                # The container lag veto applies to never-read
                # columns too (observed ones get it via
                # veto_reasons above).
                reasons[name] = container_lag_reason
            elif container_altered_reason is not None:
                # The container alteration veto applies to never-read
                # columns too (observed ones get it via
                # veto_reasons above).
                reasons[name] = container_altered_reason
            else:
                # No own "age unknown: " prefix: the recency guard
                # adds it, so including it would render doubled
                # ("age unknown: age unknown: ...").
                reasons[name] = "column age could not be proven"
        return _proved(proven, reasons)

    def _path1_veto_reasons(
        self,
        observed: set[str],
        consult: _DdlConsult,
        ddl_error: str | None,
        lag_reason: str | None,
        unknown_last_ddl_reason: str | None,
        changed_since_cutoff: bool,
        meta: _TableMeta,
        cutoff: datetime,
        container_quoted_reason: str | None,
        container_lag_reason: str | None,
        container_altered_reason: str | None,
    ) -> dict[str, str]:
        """Vetoes for observed columns on path 1."""
        veto_reasons: dict[str, str] = {}
        if unknown_last_ddl_reason is not None:
            # First slot, where the lag reason sits: with LAST_DDL
            # unknown, a DDL inside the history lag cannot be
            # ruled out even when the history shows an explaining
            # entry, so no later check can rescue the observation.
            veto_reasons = dict.fromkeys(sorted(observed), unknown_last_ddl_reason)
        elif lag_reason is not None:
            veto_reasons = dict.fromkeys(sorted(observed), lag_reason)
        elif container_quoted_reason is not None:
            veto_reasons = dict.fromkeys(sorted(observed), container_quoted_reason)
        elif container_lag_reason is not None:
            veto_reasons = dict.fromkeys(sorted(observed), container_lag_reason)
        elif container_altered_reason is not None:
            veto_reasons = dict.fromkeys(sorted(observed), container_altered_reason)
        elif ddl_error is None:
            if consult.poison is not None:
                veto_reasons = dict.fromkeys(sorted(observed), consult.poison)
            elif changed_since_cutoff and not consult.matched_post_cutoff:
                # The schema changed since the cutoff but no history
                # entry under this name explains it (a rename into a
                # dropped name records under the old name, and history
                # need not record every query): old observations prove
                # nothing.
                if meta.last_ddl is not None and meta.last_ddl > cutoff:
                    detail = f"LAST_DDL {meta.last_ddl.isoformat()} is newer than the cutoff"
                elif meta.created is not None:
                    detail = f"table created {meta.created.isoformat()}, newer than the cutoff"
                else:
                    detail = "table creation time unknown"
                veto_reasons = dict.fromkeys(
                    sorted(observed),
                    f"{detail} but no post-cutoff DDL entry for this table explains it; "
                    "column age unknown",
                )
            else:
                vetoes = {**consult.touched, **consult.reintroduced}
                veto_reasons = {name: vetoes[name] for name in sorted(observed & set(vetoes))}
                if consult.recreated or changed_since_cutoff:
                    # A rename into a dropped name leaves no post-cutoff
                    # entry under this name, so the at-cutoff evidence
                    # runs whenever a DDL happened since the cutoff.
                    for name in sorted(observed - set(veto_reasons)):
                        gap = self._at_cutoff_gap(name, consult, recreated=consult.recreated)
                        if gap is not None:
                            veto_reasons[name] = gap
        # A DDL error with changed_since_cutoff raises before this
        # runs (see _checkpoint_path1); with an old unchanged table
        # the observations stand without the veto check.
        return veto_reasons
