# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Decision transaction over a SQLite connection.

Holds the decision transaction; the backend owns the connection
and the transaction boundaries.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Collection, Sequence
from typing import Any, Protocol

from dataprune.core.expiry import utc_now_iso
from dataprune.core.recommendations import (
    DecisionAction,
    DecisionEvent,
    DecisionOrigin,
    Recommendation,
    RecommendationState,
    UnevaluatedAcknowledgement,
    canonical_blockers,
    normalize_adapter_name,
    recommendation_id_for,
)
from dataprune.core.runs import StoredRunError
from dataprune.storage.contracts import (
    NewDecisionEvent,
    NewRecommendation,
    RecommendationIdClashError,
    RekeyIdClashError,
    RunKey,
    StaleVersionError,
    UnknownRecommendationError,
)


class _ConnectionHolder(Protocol):
    """Connection and event-column cache a decision transaction reads through."""

    _conn: sqlite3.Connection
    _event_cols: tuple[sqlite3.Connection, str] | None


def _decode_blockers(value: Any) -> list[str]:
    """Blocker list from storage; malformed or absent values mean unknown."""
    if value is None:
        return []
    try:
        decoded = json.loads(value)
    except (ValueError, TypeError):
        return []
    if not isinstance(decoded, list):
        return []
    return [str(item) for item in decoded if isinstance(item, str) and item.strip()]


def _encode_blockers(blockers: Sequence[str] | None) -> str | None:
    """JSON list of blocking guard names, or None when unknown."""
    if blockers is None:
        return None
    return json.dumps(canonical_blockers(blockers))


def _stored_enum(cls: Any, value: str, field: str, recommendation_id: str) -> Any:
    """Decode a stored enum value; unknown values fail closed with a clean store error."""
    try:
        return cls(value)
    except ValueError:
        raise sqlite3.DatabaseError(
            f"unknown stored {field} {value!r} in decision_events "
            f"for recommendation {recommendation_id}"
        ) from None


class SqliteDecisionTx:
    """One decision transaction over a SQLite connection.

    Reads see the transaction's own writes. The caller owns the
    transaction (the backend opens and commits it); this class never
    begins, commits, or rolls back.
    """

    def __init__(self, backend: _ConnectionHolder) -> None:
        self._backend = backend

    @property
    def _conn(self) -> sqlite3.Connection:
        return self._backend._conn

    def _event_columns(self) -> str:
        """Events SELECT list, defaulting columns a store may lack.

        A store missing ``expires_at``/``force`` still reads: the
        missing columns default to the values a fresh row would
        carry. This is robustness for a damaged store, not
        compatibility with an older schema (old versions are
        refused at open) — except ``owner``, which a v5 store
        lacks by design: a read-only open of v5 reads it as
        unset. Cached once per connection on the backend; a
        write transaction that migrates, or that observes a
        newer stamp than the cache was built on, resets it, so
        the next read recomputes. A long-lived read-only
        connection opened on v5 keeps reading owner as NULL
        after another process migrates, because the cache is
        per connection.
        """
        cached = self._backend._event_cols
        if cached is not None and cached[0] is self._conn:
            return cached[1]
        cols = {row["name"] for row in self._conn.execute("PRAGMA table_info(decision_events)")}
        expires = "expires_at" if "expires_at" in cols else "NULL AS expires_at"
        force = "force" if "force" in cols else "0 AS force"
        request_id = "request_id" if "request_id" in cols else "NULL AS request_id"
        request_hash = "request_hash" if "request_hash" in cols else "NULL AS request_hash"
        owner = "owner" if "owner" in cols else "NULL AS owner"
        value = (
            "seq, recommendation_id, actor, recorded_at, action, reason,"
            f" prev_state, new_state, {expires}, {force}, {request_id}, {request_hash},"
            f" origin, carried_from_seq, {owner}"
        )
        self._backend._event_cols = (self._conn, value)
        return value

    def _event_from_row(self, r: sqlite3.Row) -> DecisionEvent:
        return DecisionEvent(
            recommendation_id=r["recommendation_id"],
            actor=r["actor"],
            recorded_at=r["recorded_at"],
            action=_stored_enum(DecisionAction, r["action"], "action", r["recommendation_id"]),
            reason=r["reason"],
            prev_state=_stored_enum(
                RecommendationState, r["prev_state"], "prev_state", r["recommendation_id"]
            )
            if r["prev_state"] is not None
            else None,
            new_state=_stored_enum(
                RecommendationState, r["new_state"], "new_state", r["recommendation_id"]
            ),
            seq=r["seq"],
            expires_at=r["expires_at"],
            force=bool(r["force"]),
            request_id=r["request_id"],
            request_hash=r["request_hash"],
            origin=_stored_enum(DecisionOrigin, r["origin"], "origin", r["recommendation_id"]),
            carried_from_seq=r["carried_from_seq"],
            owner=r["owner"],
        )

    def _events_for(self, recommendation_id: str) -> list[DecisionEvent]:
        rows = self._conn.execute(
            f"SELECT {self._event_columns()} FROM decision_events"
            " WHERE recommendation_id = ? ORDER BY seq",
            (recommendation_id,),
        ).fetchall()
        return [self._event_from_row(r) for r in rows]

    def absent_since_run_id(self, adapter: str, table: str, column: str) -> str | None:
        """Run that first noticed the column missing, or None."""
        adapter = normalize_adapter_name(adapter)
        row = self._conn.execute(
            "SELECT absent_since_run_id FROM column_presence"
            " WHERE adapter = ? AND table_name = ? AND column_name = ?",
            (adapter, table, column),
        ).fetchone()
        if row is None:
            return None
        return row["absent_since_run_id"] or None

    def known_columns(self, adapter: str, table: str) -> Collection[str]:
        """Columns known for a table, present or absent."""
        adapter = normalize_adapter_name(adapter)
        return {
            row["column_name"]
            for row in self._conn.execute(
                "SELECT column_name FROM ("
                " SELECT DISTINCT column_name FROM recommendations"
                " WHERE adapter = ? AND table_name = ?"
                " UNION"
                " SELECT column_name FROM column_presence"
                " WHERE adapter = ? AND table_name = ?)",
                (adapter, table, adapter, table),
            ).fetchall()
        }

    def _row_to_recommendation(self, row: sqlite3.Row) -> Recommendation:
        events = self._events_for(row["id"])
        # Last event wins; an empty log fails closed as PROPOSED.
        state = events[-1].new_state if events else RecommendationState.PROPOSED
        # A store created before places were recorded has no place
        # columns: its rows read as unknown place, never as an error.
        keys = row.keys()
        return Recommendation(
            id=row["id"],
            adapter=row["adapter"],
            table=row["table_name"],
            column=row["column_name"],
            schema_fingerprint=row["schema_fingerprint"],
            generation=row["generation"],
            state=state,
            run_id=row["run_id"],
            candidate_commit=row["candidate_commit"],
            created_at=row["created_at"],
            last_seen_run_id=row["last_seen_run_id"],
            scan_verdict=row["scan_verdict"],
            scan_verdict_blockers=_decode_blockers(row["scan_verdict_blockers"]),
            scan_scheduled_source=row["scan_scheduled_source"],
            events=events,
            absent_since_run_id=self.absent_since_run_id(
                row["adapter"], row["table_name"], row["column_name"]
            ),
            version=int(row["version"]),
            relation_name=row["relation_name"] if "relation_name" in keys else None,
            source_digest=row["source_digest"] if "source_digest" in keys else None,
        )

    def _latest_row(
        self,
        adapter: str,
        table: str,
        column: str,
    ) -> sqlite3.Row | None:
        adapter = normalize_adapter_name(adapter)
        row: sqlite3.Row | None = self._conn.execute(
            "SELECT * FROM recommendations"
            " WHERE adapter = ? AND table_name = ? AND column_name = ?"
            " ORDER BY generation DESC LIMIT 1",
            (adapter, table, column),
        ).fetchone()
        return row

    def latest_recommendation(self, adapter: str, table: str, column: str) -> Recommendation | None:
        """Latest generation for a column, or None."""
        row = self._latest_row(adapter, table, column)
        return self._row_to_recommendation(row) if row is not None else None

    def recommendation(
        self,
        adapter: str,
        table: str,
        column: str,
        schema_fingerprint: str,
    ) -> Recommendation | None:
        """Recommendation for the exact fingerprint, or None."""
        adapter = normalize_adapter_name(adapter)
        row = self._conn.execute(
            "SELECT * FROM recommendations"
            " WHERE adapter = ? AND table_name = ? AND column_name = ?"
            " AND schema_fingerprint = ? ORDER BY generation DESC LIMIT 1",
            (adapter, table, column, schema_fingerprint),
        ).fetchone()
        return self._row_to_recommendation(row) if row is not None else None

    def recommendations(
        self,
        adapter: str | None = None,
        table: str | None = None,
    ) -> list[Recommendation]:
        """Recommendations, optionally filtered."""
        clauses = []
        params: list[Any] = []
        if adapter is not None:
            clauses.append("adapter = ?")
            params.append(normalize_adapter_name(adapter))
        if table is not None:
            clauses.append("table_name = ?")
            params.append(table)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self._conn.execute(
            f"SELECT * FROM recommendations {where} ORDER BY table_name, column_name, generation",
            params,
        ).fetchall()
        return [self._row_to_recommendation(r) for r in rows]

    def recommendation_tables(self, adapter: str) -> list[str]:
        """Distinct table spellings with recommendations for an adapter, sorted."""
        adapter = normalize_adapter_name(adapter)
        rows = self._conn.execute(
            "SELECT DISTINCT table_name FROM recommendations WHERE adapter = ? ORDER BY table_name",
            (adapter,),
        ).fetchall()
        return [row["table_name"] for row in rows]

    def events_for_column(self, adapter: str, table: str, column: str) -> list[DecisionEvent]:
        """Audit events for a column across generations, oldest first."""
        adapter = normalize_adapter_name(adapter)
        rows = self._conn.execute(
            f"SELECT {self._event_columns()} FROM decision_events"
            " WHERE recommendation_id IN (SELECT id FROM recommendations"
            " WHERE adapter = ? AND table_name = ? AND column_name = ?)"
            " ORDER BY seq",
            (adapter, table, column),
        ).fetchall()
        return [self._event_from_row(r) for r in rows]

    def event_by_request_id(self, request_id: str) -> DecisionEvent | None:
        """Event recorded under this request id, or None."""
        row = self._conn.execute(
            f"SELECT {self._event_columns()} FROM decision_events"
            " WHERE request_id = ? ORDER BY seq LIMIT 1",
            (request_id,),
        ).fetchone()
        return self._event_from_row(row) if row is not None else None

    def max_event_seq(self) -> int | None:
        """Highest decision-event seq, for acknowledgement stamping.

        None when no event exists yet.
        """
        row = self._conn.execute("SELECT MAX(seq) FROM decision_events").fetchone()
        if row is None or row[0] is None:
            return None
        return int(row[0])

    def refreshed_by_newer_run(self, adapter: str, table: str, run_seq: int) -> bool:
        """Whether a newer run already refreshed recommendations for the table."""
        adapter = normalize_adapter_name(adapter)
        row = self._conn.execute(
            "SELECT 1 FROM recommendations_refreshed"
            " WHERE adapter = ? AND table_name = ? AND run_seq > ? LIMIT 1",
            (adapter, table, run_seq),
        ).fetchone()
        return row is not None

    def recommendations_refreshed(self, key: RunKey) -> bool:
        """Whether recommendations were already refreshed for this run key."""
        adapter = normalize_adapter_name(key.adapter)
        row = self._conn.execute(
            "SELECT 1 FROM recommendations_refreshed"
            " WHERE run_id = ? AND adapter = ? AND table_name = ? LIMIT 1",
            (key.run_id, adapter, key.table),
        ).fetchone()
        return row is not None

    def refreshed_run_seq(self, key: RunKey) -> int | None:
        """Seq of the attempt that refreshed this run key, or None."""
        adapter = normalize_adapter_name(key.adapter)
        row = self._conn.execute(
            "SELECT run_seq FROM recommendations_refreshed"
            " WHERE run_id = ? AND adapter = ? AND table_name = ? LIMIT 1",
            (key.run_id, adapter, key.table),
        ).fetchone()
        return int(row["run_seq"]) if row is not None else None

    def refreshed_runs(self, adapter: str, table: str) -> dict[str, int]:
        """Every run that refreshed the table's recommendations: run id to attempt seq."""
        adapter = normalize_adapter_name(adapter)
        rows = self._conn.execute(
            "SELECT run_id, run_seq FROM recommendations_refreshed"
            " WHERE adapter = ? AND table_name = ?",
            (adapter, table),
        ).fetchall()
        return {row["run_id"]: int(row["run_seq"]) for row in rows}

    def mark_absent(
        self, adapter: str, table: str, column: str, absent_since_run_id: str | None
    ) -> None:
        """Mark a column absent; the first absence wins."""
        if absent_since_run_id is None:
            return
        if not absent_since_run_id.strip():
            raise ValueError("run_id must be a non-blank scan run id")
        adapter = normalize_adapter_name(adapter)
        self._conn.execute(
            "INSERT INTO column_presence"
            " (adapter, table_name, column_name, absent_since_run_id)"
            " VALUES (?, ?, ?, ?)"
            " ON CONFLICT (adapter, table_name, column_name) DO NOTHING",
            (adapter, table, column, absent_since_run_id),
        )

    def take_absent_marker(self, adapter: str, table: str, column: str) -> str | None:
        """Read and delete the absence marker.

        Returns its raw run id, or None when no row exists.
        """
        adapter = normalize_adapter_name(adapter)
        row = self._conn.execute(
            "SELECT absent_since_run_id FROM column_presence"
            " WHERE adapter = ? AND table_name = ? AND column_name = ?",
            (adapter, table, column),
        ).fetchone()
        if row is None:
            return None
        self._conn.execute(
            "DELETE FROM column_presence WHERE adapter = ? AND table_name = ? AND column_name = ?",
            (adapter, table, column),
        )
        value: str | None = row["absent_since_run_id"]
        return value

    def record_recommendations_refreshed(self, key: RunKey, run_seq: int) -> None:
        """Ledger that recommendations refreshed; keeps the highest run seq."""
        adapter = normalize_adapter_name(key.adapter)
        self._conn.execute(
            "INSERT INTO recommendations_refreshed"
            " (run_id, adapter, table_name, run_seq, recorded_at)"
            " VALUES (?, ?, ?, ?, ?)"
            " ON CONFLICT (run_id, adapter, table_name) DO UPDATE SET"
            " run_seq = MAX(run_seq, excluded.run_seq),"
            " recorded_at = CASE WHEN excluded.run_seq > run_seq"
            " THEN excluded.recorded_at ELSE recorded_at END",
            (key.run_id, adapter, key.table, run_seq, utc_now_iso()),
        )

    def append_event(
        self,
        rec_id: str,
        event: NewDecisionEvent,
        *,
        expected_version: int | None = None,
    ) -> DecisionEvent:
        """Append one event and bump the row version, checking it first.

        An owner equal to the actor normalizes to NULL, except on a
        carried event, which keeps its owner. The schema CHECK refuses
        an owner on any other action and an empty owner.

        Raises StaleVersionError on a version mismatch.
        """
        if expected_version is not None:
            row = self._conn.execute(
                "SELECT version FROM recommendations WHERE id = ?",
                (rec_id,),
            ).fetchone()
            current_version = int(row["version"]) if row is not None else None
            if current_version != expected_version:
                raise StaleVersionError(current_version)
        action_value = (
            event.action.value if isinstance(event.action, DecisionAction) else event.action
        )
        prev_value = (
            event.prev_state.value
            if isinstance(event.prev_state, RecommendationState)
            else event.prev_state
        )
        new_value = (
            event.new_state.value
            if isinstance(event.new_state, RecommendationState)
            else event.new_state
        )
        origin_value = event.origin.value
        owner_value = (
            event.owner
            if event.owner != event.actor or event.carried_from_seq is not None
            else None
        )
        cursor = self._conn.execute(
            "INSERT INTO decision_events"
            " (recommendation_id, actor, recorded_at, action, reason, prev_state, new_state,"
            " expires_at, force, request_id, request_hash, origin, carried_from_seq, owner)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                rec_id,
                event.actor,
                event.recorded_at,
                action_value,
                event.reason,
                prev_value,
                new_value,
                event.expires_at,
                1 if event.force else 0,
                event.request_id,
                event.request_hash,
                origin_value,
                event.carried_from_seq,
                owner_value,
            ),
        )
        updated = self._conn.execute(
            "UPDATE recommendations SET version = version + 1 WHERE id = ?",
            (rec_id,),
        )
        if updated.rowcount == 0:
            raise UnknownRecommendationError(rec_id)
        return DecisionEvent(
            recommendation_id=rec_id,
            actor=event.actor,
            recorded_at=event.recorded_at,
            action=event.action,
            reason=event.reason,
            prev_state=event.prev_state,
            new_state=event.new_state,
            seq=cursor.lastrowid,
            expires_at=event.expires_at,
            force=event.force,
            origin=event.origin,
            carried_from_seq=event.carried_from_seq,
            owner=owner_value,
        )

    def rekey_column(self, adapter: str, table: str, column: str, target_table: str) -> None:
        """Move every generation of a column, with its absence marker."""
        adapter = normalize_adapter_name(adapter)
        rows = self._conn.execute(
            "SELECT id, schema_fingerprint, generation FROM recommendations"
            " WHERE adapter = ? AND table_name = ? AND column_name = ?",
            (adapter, table, column),
        ).fetchall()
        planned = [
            (
                old_id,
                recommendation_id_for(adapter, target_table, column, fingerprint, generation),
            )
            for old_id, fingerprint, generation in rows
        ]
        for old_id, new_id in planned:
            holder = self._conn.execute(
                "SELECT table_name FROM recommendations WHERE id = ?", (new_id,)
            ).fetchone()
            if holder is not None and new_id != old_id:
                raise RekeyIdClashError(adapter, table, column, target_table, new_id, holder[0])
        for old_id, new_id in planned:
            self._conn.execute(
                "UPDATE recommendations SET id = ?, table_name = ? WHERE id = ?",
                (new_id, target_table, old_id),
            )
            self._conn.execute(
                "UPDATE decision_events SET recommendation_id = ? WHERE recommendation_id = ?",
                (new_id, old_id),
            )
        self._conn.execute(
            "UPDATE OR IGNORE column_presence SET table_name = ?"
            " WHERE adapter = ? AND table_name = ? AND column_name = ?",
            (target_table, adapter, table, column),
        )
        self._conn.execute(
            "DELETE FROM column_presence WHERE adapter = ? AND table_name = ? AND column_name = ?",
            (adapter, table, column),
        )

    def insert_recommendation(self, row: NewRecommendation) -> Recommendation:
        """Insert the recommendation row only, at version 0.

        Returns the row as built from the input, without a re-read:
        it has no events yet and no absence marker.
        """
        adapter = normalize_adapter_name(row.adapter)
        rec_id = recommendation_id_for(
            adapter, row.table, row.column, row.schema_fingerprint, row.generation
        )
        try:
            self._insert_recommendation_row(row, adapter, rec_id)
        except sqlite3.IntegrityError as exc:
            holder = self._conn.execute(
                "SELECT table_name, column_name FROM recommendations WHERE id = ?", (rec_id,)
            ).fetchone()
            if holder is not None and tuple(holder) != (row.table, row.column):
                raise RecommendationIdClashError(
                    adapter, row.table, row.column, rec_id, holder[0]
                ) from exc
            raise
        return self._inserted_recommendation(row, adapter, rec_id)

    def _insert_recommendation_row(self, row: NewRecommendation, adapter: str, rec_id: str) -> None:
        self._conn.execute(
            "INSERT INTO recommendations"
            " (id, adapter, table_name, column_name, schema_fingerprint,"
            "  generation, run_id, candidate_commit, created_at, last_seen_run_id,"
            "  scan_verdict, scan_verdict_blockers, scan_scheduled_source,"
            "  relation_name, source_digest)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                rec_id,
                adapter,
                row.table,
                row.column,
                row.schema_fingerprint,
                row.generation,
                row.run_id,
                row.candidate_commit,
                row.created_at,
                row.last_seen_run_id,
                row.scan_verdict,
                _encode_blockers(row.scan_verdict_blockers),
                row.scan_scheduled_source,
                row.relation_name,
                row.source_digest,
            ),
        )

    def _inserted_recommendation(
        self, row: NewRecommendation, adapter: str, rec_id: str
    ) -> Recommendation:
        return Recommendation(
            id=rec_id,
            adapter=adapter,
            table=row.table,
            column=row.column,
            schema_fingerprint=row.schema_fingerprint,
            generation=row.generation,
            state=RecommendationState.PROPOSED,
            run_id=row.run_id,
            candidate_commit=row.candidate_commit,
            created_at=row.created_at,
            last_seen_run_id=row.last_seen_run_id,
            scan_verdict=row.scan_verdict,
            # Canonical form, as stored: the caller may pass unsorted,
            # duplicated or whitespace-padded blockers.
            scan_verdict_blockers=canonical_blockers(row.scan_verdict_blockers),
            scan_scheduled_source=row.scan_scheduled_source,
            events=[],
            absent_since_run_id=None,
            relation_name=row.relation_name,
            source_digest=row.source_digest,
        )

    def update_scan_fields(
        self,
        rec_id: str,
        *,
        last_seen_run_id: str,
        verdict: str | None,
        blockers: Sequence[str] | None,
        scheduled_source: str | None,
    ) -> None:
        """Refresh scan fields; a None verdict moves only the last-seen run."""
        if verdict is None:
            self._conn.execute(
                "UPDATE recommendations SET last_seen_run_id = ? WHERE id = ?",
                (last_seen_run_id, rec_id),
            )
        else:
            self._conn.execute(
                "UPDATE recommendations SET last_seen_run_id = ?, scan_verdict = ?,"
                " scan_verdict_blockers = ?, scan_scheduled_source = ? WHERE id = ?",
                (
                    last_seen_run_id,
                    verdict,
                    _encode_blockers(blockers),
                    scheduled_source,
                    rec_id,
                ),
            )

    def insert_acknowledgement(self, ack: UnevaluatedAcknowledgement) -> UnevaluatedAcknowledgement:
        """Record one acknowledgement and return it stored.

        The caller validates and trims first. Stamps
        ``recorded_at`` when empty and always stamps
        ``max_decision_seq`` from the current MAX(seq): a
        caller-supplied value is ignored, so the store never accepts
        a seq from the future.
        """
        adapter = normalize_adapter_name(ack.adapter)
        recorded_at = ack.recorded_at.strip() or utc_now_iso()
        max_decision_seq = self.max_event_seq()
        self._conn.execute(
            "INSERT INTO unevaluated_acknowledgements"
            " (guard, reason, actor, recorded_at, run_id, adapter, table_name,"
            " columns_json, max_decision_seq)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                ack.guard,
                ack.reason,
                ack.actor,
                recorded_at,
                ack.run_id,
                adapter,
                ack.table,
                json.dumps(sorted(set(ack.columns))),
                max_decision_seq,
            ),
        )
        return UnevaluatedAcknowledgement(
            guard=ack.guard,
            reason=ack.reason,
            actor=ack.actor,
            run_id=ack.run_id,
            adapter=adapter,
            table=ack.table,
            columns=sorted(set(ack.columns)),
            recorded_at=recorded_at,
            max_decision_seq=max_decision_seq,
        )

    def acknowledgements(
        self,
        *,
        adapter: str | None = None,
        table: str | None = None,
        run_id: str | None = None,
    ) -> list[UnevaluatedAcknowledgement]:
        """Acknowledgements, oldest first, optionally filtered."""
        clauses = []
        params: list[Any] = []
        if adapter is not None:
            clauses.append("adapter = ?")
            params.append(normalize_adapter_name(adapter))
        if table is not None:
            clauses.append("table_name = ?")
            params.append(table)
        if run_id is not None:
            clauses.append("run_id = ?")
            params.append(run_id)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self._conn.execute(
            "SELECT id, guard, reason, actor, recorded_at, run_id, adapter, table_name,"
            " columns_json, max_decision_seq FROM unevaluated_acknowledgements"
            f" {where} ORDER BY id",
            params,
        ).fetchall()
        out = []
        for row in rows:
            try:
                columns = json.loads(row["columns_json"])
            except (ValueError, TypeError, RecursionError) as exc:
                raise StoredRunError(
                    f"stored acknowledgement {row['id']} is corrupt: {exc}"
                ) from exc
            if not isinstance(columns, list):
                raise StoredRunError(
                    f"stored acknowledgement {row['id']} is corrupt: columns_json is "
                    f"{type(columns).__name__}, not a list"
                )
            seq = row["max_decision_seq"]
            out.append(
                UnevaluatedAcknowledgement(
                    guard=row["guard"],
                    reason=row["reason"],
                    actor=row["actor"],
                    run_id=row["run_id"],
                    adapter=row["adapter"],
                    table=row["table_name"],
                    columns=[str(c) for c in columns if isinstance(c, str)],
                    recorded_at=row["recorded_at"],
                    max_decision_seq=(
                        seq if isinstance(seq, int) and not isinstance(seq, bool) else None
                    ),
                )
            )
        return out
