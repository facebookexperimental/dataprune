# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Storage contracts: row types and the backend interfaces services use.

Services talk to storage only through these protocols, never through a
concrete backend. The SQLite backend implements them; tests use
in-memory fakes with the same shapes.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import Any, Literal, NamedTuple, Protocol

from dataprune.core.recommendations import (
    DecisionAction,
    DecisionEvent,
    DecisionOrigin,
    Recommendation,
    RecommendationState,
    UnevaluatedAcknowledgement,
)
from dataprune.core.runs import EvidencePayload, RunRecord, RunStepStatus, StoredEvidence, StoredRun

# The stable surface (docs/adapter-protocol.md): the row and step
# types, the run and decision protocols, and the storage errors.
__all__ = [
    "RunKey",
    "Step",
    "WriteStepStatus",
    "NewRecommendation",
    "NewDecisionEvent",
    "RunLog",
    "RunQuery",
    "DecisionTx",
    "DecisionRepo",
    "StorageError",
    "StoreUnavailableError",
    "StoreBusyError",
    "StoreReadOnlyError",
    "StoreUnreadableError",
    "StoreTooNewError",
    "StaleVersionError",
]


class RunKey(NamedTuple):
    """One scan identity: a run id for one adapter and canonical table.

    ``adapter`` is lower-cased for lookups; ``table`` is the canonical
    table name.
    """

    run_id: str
    adapter: str
    table: str


#: One save step of a table scan.
Step = Literal["evidence", "recommendations", "notify"]

#: A step status a write may append. ``pending`` is read-only: it means
#: no step row exists, so the run_steps CHECK refuses it here.
WriteStepStatus = Literal["saved", "skipped", "failed", "superseded"]


@dataclass(frozen=True)
class NewRecommendation:
    """Columns a proposal writes, without the derived id."""

    adapter: str
    table: str
    column: str
    schema_fingerprint: str
    generation: int
    run_id: str
    candidate_commit: str | None
    created_at: str
    last_seen_run_id: str
    scan_verdict: str | None
    scan_verdict_blockers: tuple[str, ...] | None
    scan_scheduled_source: str | None
    relation_name: str | None = None
    source_digest: str | None = None


@dataclass(frozen=True)
class NewDecisionEvent:
    """One decision event to append, without the recommendation id."""

    actor: str
    recorded_at: str
    action: DecisionAction
    reason: str | None
    prev_state: RecommendationState | None
    new_state: RecommendationState
    expires_at: str | None
    origin: DecisionOrigin
    force: bool = False
    request_id: str | None = None
    request_hash: str | None = None
    carried_from_seq: int | None = None
    owner: str | None = None


class RunLog(Protocol):
    """Append-only run writes. Every method appends; none updates."""

    def append_run(
        self,
        rec: RunRecord,
        *,
        notify_status: WriteStepStatus | None = None,
        notify_error: str | None = None,
        notify_owed: Sequence[str] | None = None,
    ) -> StoredRun:
        """Append a new attempt row for the run key, with its step rows, in one transaction.

        Never updates. A non-crash run with a notify outcome also
        writes its first notify step here; a crash record never has
        one, and None leaves the step pending.
        """
        ...

    def append_evidence(self, run: StoredRun, payload: EvidencePayload | None) -> RunStepStatus:
        """Store the run's cards in one transaction with its evidence step row.

        The newest run wins. A None payload appends a skipped step
        row instead of storing evidence.
        """
        ...

    def append_step(
        self,
        run: StoredRun,
        step: Step,
        status: WriteStepStatus,
        *,
        error: str | None = None,
        columns: Sequence[str] | None = None,
    ) -> None:
        """Append one step row for the run.

        Joins the caller's transaction. For evidence and
        recommendations, a no-op when the newest row for that step
        already has that status, and ``failed`` lands only when no
        row exists yet for that run and step. For notify, every
        outcome lands: each send is a fact, so a repeated failure
        records its own error and owed set.
        Raises ``RuntimeError`` outside a transaction: an insert
        there would silently leave one open. ``columns`` names the
        notify step's still-owed columns; other steps leave it None.
        """
        ...

    def append_step_standalone(
        self,
        run: StoredRun,
        step: Step,
        status: WriteStepStatus,
        *,
        error: str | None = None,
        columns: Sequence[str] | None = None,
    ) -> None:
        """Append one step row in its own transaction.

        The owned entry point: opens, writes, and commits, or rolls
        back when nothing changed. For one step row written outside
        any surrounding transaction.
        """
        ...


class RunQuery(Protocol):
    """Read side for stored runs and evidence, with the reader's names and signatures.

    Adapter lookups normalize (strip, lowercase); the stored record
    payload keeps the adapter as the scan wrote it.
    """

    def latest_run(self, adapter: str, table: str) -> StoredRun | None:
        """Newest stored run for (adapter, table) by commit order, or None."""
        ...

    def run_by_id(
        self,
        run_id: str,
        *,
        adapter: str | None = None,
        table: str | None = None,
    ) -> StoredRun | None:
        """Stored run by run id, optionally narrowed to (adapter, table).

        Raises StoredRunError when the run spans several tables and
        no table was given; use runs_for_id for the whole run.
        """
        ...

    def run_by_seq(self, seq: int) -> StoredRun | None:
        """Stored run by seq, or None. Steps bind by seq, never by lookup."""
        ...

    def list_runs(
        self,
        *,
        adapter: str | None = None,
        table: str | None = None,
        limit: int | None = None,
    ) -> list[StoredRun]:
        """Stored runs, newest first, optionally filtered and limited.

        A negative limit raises ValueError.
        """
        ...

    def runs_for_id(self, run_id: str) -> list[StoredRun]:
        """Every stored run row for a run id, newest first.

        One row per table, and one per attempt once rescans
        append attempts under one run key.
        """
        ...

    def run_tables(self) -> list[str]:
        """Distinct table names with stored runs, sorted."""
        ...

    def evidence_for_run(self, run: StoredRun) -> StoredEvidence | None:
        """Stored evidence for one run, or None when that run stored none.

        The evidence row must be bound to this run by seq: an older
        run's evidence never serves a newer run. Raises
        EvidenceUndecodableError when a bound row exists but is
        undecodable or its payload names another run; callers fall
        back to a fresh scan.
        """
        ...


class DecisionTx(Protocol):
    """One decision transaction: reads see its own writes."""

    def latest_recommendation(self, adapter: str, table: str, column: str) -> Recommendation | None:
        """Latest generation for a column, or None."""
        ...

    def recommendation(
        self,
        adapter: str,
        table: str,
        column: str,
        schema_fingerprint: str,
    ) -> Recommendation | None:
        """Recommendation for the exact fingerprint, or None."""
        ...

    def recommendations(
        self,
        adapter: str | None = None,
        table: str | None = None,
    ) -> list[Recommendation]:
        """Recommendations, optionally filtered."""
        ...

    def recommendation_tables(self, adapter: str) -> list[str]:
        """Distinct table spellings with recommendations for an adapter, sorted."""
        ...

    def events_for_column(self, adapter: str, table: str, column: str) -> list[DecisionEvent]:
        """Audit events for a column across generations, oldest first."""
        ...

    def known_columns(self, adapter: str, table: str) -> Collection[str]:
        """Columns known for a table, present or absent."""
        ...

    def absent_since_run_id(self, adapter: str, table: str, column: str) -> str | None:
        """Run that first noticed the column missing, or None."""
        ...

    def event_by_request_id(self, request_id: str) -> DecisionEvent | None:
        """Event recorded under this request id, or None."""
        ...

    def max_event_seq(self) -> int | None:
        """Highest decision-event seq, for acknowledgement stamping.

        None when no event exists yet.
        """
        ...

    def refreshed_by_newer_run(self, adapter: str, table: str, run_seq: int) -> bool:
        """Whether a newer run already refreshed recommendations for the table."""
        ...

    def recommendations_refreshed(self, key: RunKey) -> bool:
        """Whether recommendations were already refreshed for this run key."""
        ...

    def refreshed_run_seq(self, key: RunKey) -> int | None:
        """Seq of the attempt that refreshed this run key, or None."""
        ...

    def refreshed_runs(self, adapter: str, table: str) -> dict[str, int]:
        """Every run that refreshed the table's recommendations: run id to attempt seq."""
        ...

    def acknowledgements(
        self,
        *,
        adapter: str | None = None,
        table: str | None = None,
        run_id: str | None = None,
    ) -> list[UnevaluatedAcknowledgement]:
        """Acknowledgements, oldest first, optionally filtered."""
        ...

    def insert_recommendation(self, row: NewRecommendation) -> Recommendation:
        """Insert the recommendation row only, at version 0."""
        ...

    def rekey_column(self, adapter: str, table: str, column: str, target_table: str) -> None:
        """Move every generation of a column to another table spelling.

        Each row takes the id its new table gives it, and its
        events move with it, so every stored id follows the
        documented id rule. The column's absence marker moves
        with its rows; an existing target marker wins and the
        source marker is dropped. The caller checks the target first: moving onto
        existing rows would violate the table uniqueness.
        """
        ...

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
        ...

    def append_event(
        self,
        rec_id: str,
        event: NewDecisionEvent,
        *,
        expected_version: int | None = None,
    ) -> DecisionEvent:
        """Append one event and bump the row version, checking it first.

        Raises StaleVersionError on a version mismatch.
        """
        ...

    def mark_absent(
        self, adapter: str, table: str, column: str, absent_since_run_id: str | None
    ) -> None:
        """Mark a column absent; the first absence wins."""
        ...

    def take_absent_marker(self, adapter: str, table: str, column: str) -> str | None:
        """Read and delete the absence marker, returning its raw run id.

        Returns None when no row exists. Unlike
        ``absent_since_run_id``, an empty run id stays ``''``
        instead of becoming None, so a marker written under an
        empty run id is not mistaken for no marker.
        """
        ...

    def record_recommendations_refreshed(self, key: RunKey, run_seq: int) -> None:
        """Ledger that recommendations refreshed; keeps the highest run seq."""
        ...

    def insert_acknowledgement(self, ack: UnevaluatedAcknowledgement) -> UnevaluatedAcknowledgement:
        """Record one emit-time acknowledgement and return it stored."""
        ...


class DecisionRepo(Protocol):
    """Opens decision transactions for the recommendation service."""

    def transaction(self, *, write: bool) -> AbstractContextManager[DecisionTx]:
        """A decision transaction; writes lock from the first read.

        Any exception rolls back. A lock held past the busy timeout
        raises StoreBusyError. With write=False, reads are not a
        snapshot: each read is its own statement.
        """
        ...


class StorageError(Exception):
    """A storage failure, wrapping the backend's original exception."""

    def __init__(self, cause: Exception | str) -> None:
        self.wrapped: Exception | None = cause if isinstance(cause, Exception) else None
        if isinstance(cause, Exception):
            super().__init__(str(cause))
            self.__cause__ = cause
        else:
            super().__init__(cause)


class UnknownRecommendationError(StorageError):
    """No recommendation row has the given id."""

    def __init__(self, rec_id: str) -> None:
        self.rec_id = rec_id
        super().__init__(f"no recommendation row has id {rec_id}")


class RecommendationIdClashError(StorageError):
    """A recommendation id already used by a row stored under another table.

    Only a store an earlier build rekeyed can hold one: older
    builds kept a row's id when they moved it to another table.
    Commands name the cause and the remedy from these fields.

    Attributes:
        adapter: Adapter of the row.
        table: Table the row is for.
        column: Column the row is for.
        rec_id: The id the table gives the row.
        holder_table: Table of the stored row already using it.
    """

    def __init__(
        self,
        adapter: str,
        table: str,
        column: str,
        rec_id: str,
        holder_table: str,
    ) -> None:
        self.adapter, self.table, self.column = adapter, table, column
        self.rec_id, self.holder_table = rec_id, holder_table
        super().__init__(
            f"recommendation id {rec_id} for {table}.{column} is already used by "
            f"the row stored under {holder_table}.{column}"
        )


class RekeyIdClashError(RecommendationIdClashError):
    """A rekeyed row's new id is already used by another stored row.

    Only a store an earlier build rekeyed can hold one: older
    builds kept a row's id when they moved it to another table.

    Attributes:
        adapter: Adapter of the moving rows.
        table: Table the rows move from.
        column: Column of the moving rows.
        target: Table the rows move to.
        rec_id: The id the target table gives the row.
        holder_table: Table of the stored row already using it.
    """

    def __init__(
        self,
        adapter: str,
        table: str,
        column: str,
        target: str,
        rec_id: str,
        holder_table: str,
    ) -> None:
        self.target = target
        super().__init__(adapter, table, column, rec_id, holder_table)


class StoreUnavailableError(StorageError):
    """An operational storage failure (busy, read-only, I/O)."""


class StoreBusyError(StoreUnavailableError):
    """The store is locked by another writer."""


class StoreReadOnlyError(StoreUnavailableError):
    """The store cannot be written.

    ``definitive`` is True when the backend proved the store read-only;
    a failure to open that merely looks read-only passes False.
    """

    def __init__(self, cause: Exception | str, *, definitive: bool) -> None:
        super().__init__(cause)
        self.definitive = definitive


class StoreUnreadableError(StorageError):
    """The store file is corrupt, foreign, or refused."""


class StoreIntegrityError(StorageError):
    """A write broke a foreign key or CHECK: a code bug, never a bad file."""


class StoreDamagedError(StoreUnreadableError):
    """The store lost a required table or place column.

    Damage, never healed: restore a backup or move the file aside.
    ``missing`` names the lost parts, sorted.

    Attributes:
        missing: The lost parts (``table <name>``,
            ``column recommendations.<name>``).
    """

    def __init__(self, cause: Exception | str, *, missing: tuple[str, ...]) -> None:
        super().__init__(cause)
        self.missing = missing


class StoreTooNewError(StorageError):
    """The store was written by a newer build."""


class StaleVersionError(Exception):
    """The caller acted on a recommendation version since superseded."""

    def __init__(self, current: Any) -> None:
        super().__init__(f"stale version: current is {current!r}")
        self.current = current
