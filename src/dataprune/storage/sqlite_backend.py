# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""SQLite backend for development and pilots.

Single connection, synchronous commits; state folds from the append-only
event log on every read. Only the composition root names this module
(see tests/repo/test_layering.py).
"""

from __future__ import annotations

import functools
import gzip
import json
import logging
import os
import sqlite3
import zlib
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, ParamSpec, TypeVar, cast
from urllib.parse import quote

import dataprune.storage.sqlite_decisions as _sqlite_decisions
import dataprune.storage.sqlite_schema as _sqlite_schema
from dataprune.core.busy import busy_timeout_seconds as _busy_timeout_seconds
from dataprune.core.expiry import utc_now_iso
from dataprune.core.recommendations import (
    normalize_adapter_name,
)
from dataprune.core.runs import (
    _EXPORT_ONLY_KEYS,
    EVIDENCE_VERSION,
    RUN_STEP_FAILED,
    RUN_STEP_PENDING,
    RUN_STEP_SAVED,
    RUN_STEP_SKIPPED,
    RUN_STEP_STATUSES,
    RUN_STEP_SUPERSEDED,
    EvidencePayload,
    EvidenceTooNewError,
    EvidenceUndecodableError,
    RunRecord,
    RunStepStatus,
    StoredEvidence,
    StoredRun,
    StoredRunError,
    encode_evidence_payload_json,
    encode_run_record_json,
)
from dataprune.storage.contracts import (
    Step,
    StoreBusyError,
    StoreDamagedError,
    StoreIntegrityError,
    StoreReadOnlyError,
    StoreTooNewError,
    StoreUnavailableError,
    StoreUnreadableError,
    WriteStepStatus,
)
from dataprune.storage.sqlite_schema import (
    APPLICATION_ID,
    CURRENT_SCHEMA_VERSION,
    NotAStoreError,
)

__all__ = [
    "APPLICATION_ID",
    "CURRENT_SCHEMA_VERSION",
    "NotAStoreError",
    "SqliteBackend",
]

logger = logging.getLogger(__name__)


@contextmanager
def _write_txn(conn: sqlite3.Connection, *, rollback_if_unchanged: bool = False) -> Iterator[None]:
    """One write transaction: BEGIN IMMEDIATE, commit, rollback on any failure.

    Catches BaseException, not Exception: a KeyboardInterrupt (Ctrl-C
    mid-scan, a host timeout signal) must still roll back. The CLI
    process exits and the OS releases the lock, but a host that
    catches the interrupt and keeps the backend would otherwise hold
    the write lock with an open transaction, failing its next write
    with "cannot start a transaction within a transaction" and
    blocking every other writer until it exits.

    One try covers everything from BEGIN to commit: CPython runs a
    pending signal handler between any two bytecodes, and BEGIN can
    sit in the busy timeout — exactly when a user hits Ctrl-C — so
    an interrupt landing after BEGIN returns, or between the body's
    end and commit, must still roll back. The rollback is guarded
    by ``in_transaction``, so a BEGIN that itself failed rolls back
    nothing.

    ``rollback_if_unchanged`` rolls back instead of committing when
    the body changed nothing (compared with ``total_changes``): a
    COMMIT with nothing written still waits for readers to release
    SHARED. A body that already rolled back (the loser's re-check, a
    writability probe) simply has nothing to commit. A failed COMMIT
    rolls back and re-raises, as before.
    """
    try:
        conn.execute("BEGIN IMMEDIATE")
        changed_at = conn.total_changes
        yield
        if rollback_if_unchanged and conn.total_changes == changed_at:
            if conn.in_transaction:
                conn.rollback()
            return
        if conn.in_transaction:
            conn.commit()
    except BaseException:
        if conn.in_transaction:
            conn.rollback()
        raise


def _encode_run_record(rec: RunRecord) -> bytes:
    """Canonical record JSON, gzipped.

    The gzip header carries mtime 0, so identical records encode
    identically. Validated by the strict reader first: a record it
    rejects raises ``RecordInvalidError`` before anything is written.
    """
    payload = encode_run_record_json(rec)
    return gzip.compress(payload, compresslevel=6, mtime=0)


def _stored_blob_bytes(blob: Any, what: str) -> bytes:
    """Stored blob as bytes; a non-bytes value is corrupt storage.

    A stored integer or text value must never reach ``bytes()``:
    an integer would allocate that many zero bytes.
    """
    if isinstance(blob, (bytes, bytearray, memoryview)):
        return bytes(blob)
    raise ValueError(f"{what} blob is {type(blob).__name__}, not bytes")


def _decode_run_record(blob: Any, run_id: Any = None) -> RunRecord:
    """Run record from a stored gzip blob; corrupt storage fails closed."""
    try:
        data = json.loads(gzip.decompress(_stored_blob_bytes(blob, "run record")).decode("utf-8"))
    except (OSError, EOFError, ValueError, zlib.error, RecursionError) as exc:
        raise StoredRunError(f"stored run record is corrupt: {exc} (run_id={run_id!r})") from exc
    if not isinstance(data, dict):
        raise StoredRunError(
            f"stored run record is corrupt: payload is {type(data).__name__}, "
            f"not an object (run_id={run_id!r})"
        )
    export_keys = sorted(_EXPORT_ONLY_KEYS.intersection(data))
    if export_keys:
        raise StoredRunError(
            f"stored run record carries export-only key(s): {', '.join(export_keys)} "
            f"(run_id={run_id!r})"
        )
    try:
        return RunRecord.from_dict(data)
    except (TypeError, ValueError, KeyError, AttributeError) as exc:
        raise StoredRunError(f"stored run record is corrupt: {exc} (run_id={run_id!r})") from exc


def _run_outcome(rec: RunRecord) -> str:
    """Row outcome from a record: crashed, halted, or ok."""
    if rec.error is not None:
        return "crashed"
    if rec.halted:
        return "halted"
    return "ok"


def _derived_run_columns(rec: RunRecord) -> dict[str, Any]:
    """``scan_runs`` columns derived from a record, for insert and cross-check.

    One function maps the record to its row columns, used by both the
    insert and the read, so they cannot drift. The run log is
    append-only, so a stored row that disagrees with its blob can
    only be damage or tampering.
    """
    return {
        "run_id": rec.run_id,
        "adapter": normalize_adapter_name(rec.adapter),
        "table_name": rec.table,
        "recorded_at": rec.recorded_at,
        "record_version": rec.record_version,
        "dataprune_version": rec.dataprune_version,
        "evidence_fingerprint": rec.evidence_fingerprint,
        "outcome": _run_outcome(rec),
        "error": rec.error,
        "failed_stage": rec.failed_stage,
        "data_source_failure_count": len(rec.data_source_failures),
        "total_columns": rec.total_columns,
        "prunable_count": len(rec.prunable),
        "needs_review_count": len(rec.needs_review),
    }


def _row_to_stored_run(row: sqlite3.Row) -> StoredRun:
    record = _decode_run_record(row["record_gzip"], row["run_id"])
    statuses: dict[str, RunStepStatus] = {}
    for field in ("evidence_status", "recommendations_status", "notify_status"):
        status = str(row[field])
        if status not in RUN_STEP_STATUSES:
            raise StoredRunError(f"stored run {row['run_id']} has an unknown {field}: {status!r}")
        statuses[field] = cast("RunStepStatus", status)
    owed_json = row["notify_owed_json"]
    if owed_json is None:
        owed: list[str] = []
    else:
        try:
            parsed = json.loads(owed_json)
        except ValueError as exc:
            raise StoredRunError(
                f"stored run {row['run_id']} has a corrupt notify owed list: {exc}"
            ) from exc
        if not isinstance(parsed, list) or not all(isinstance(item, str) for item in parsed):
            raise StoredRunError(
                f"stored run {row['run_id']} has a corrupt notify owed list: {owed_json!r}"
            )
        owed = list(parsed)
    derived = _derived_run_columns(record)
    for column, expected in derived.items():
        actual = row[column]
        if actual != expected:
            raise StoredRunError(
                f"stored run {row['run_id']} column {column!r} disagrees with its record: "
                f"row has {actual!r}, record has {expected!r}"
            )
    return StoredRun(
        seq=int(row["seq"]),
        record=record,
        attempt=int(row["attempt"]),
        evidence_status=statuses["evidence_status"],
        proposals_status=statuses["recommendations_status"],
        notify_status=statuses["notify_status"],
        notify_error=row["notify_error"],
        notify_owed=owed,
    )


def _path_unwritable(path: Path) -> bool:
    """Whether the store file or its directory is not writable on disk."""
    if path.exists() and not os.access(path, os.W_OK):
        return True
    parent = path.parent
    return parent.exists() and not os.access(parent, os.W_OK)


# SQLite primary result codes for lock failures (the low byte of an
# extended code): 5 is BUSY, 6 is LOCKED. Extended codes (snapshot,
# shared-cache, recovery) fold to the same primaries.
_BUSY_PRIMARY_CODES = frozenset({5, 6})


def _is_busy_error(exc: sqlite3.OperationalError) -> bool:
    """True for SQLite busy/locked failures: a lock holder, not corruption.

    Classify by the SQLite error code: the primary code is the low
    byte of ``sqlite_errorcode``. Never substring-match: a path such
    as ``unlocked/`` or ``busybox/`` inside a "not a store" message
    is not a busy failure, and retrying it never helps. An error
    without a code (raised in Python rather than by SQLite) reads
    as not busy.
    """
    try:
        code = exc.sqlite_errorcode
    except AttributeError:
        return False
    try:
        return (int(code) & 0xFF) in _BUSY_PRIMARY_CODES
    except (TypeError, ValueError):
        return False


def _is_definitive_read_only_error(exc: sqlite3.OperationalError) -> bool:
    """True only for SQLite errors that say read-only on their face.

    "attempt to write a readonly database" needs no path to interpret.
    "unable to open database file" is not definitive: it also covers
    paths that are simply unopenable (a directory, a broken symlink),
    so only callers that know the path — and can check it is actually
    unwritable — may treat it as read-only.
    """
    text = str(exc).lower()
    return "readonly" in text or "read-only" in text


def _is_read_only_error(exc: sqlite3.OperationalError) -> bool:
    """True for SQLite failures caused by a read-only store file or directory.

    "attempt to write a readonly database" is definitive. "unable to open
    database file" is the same failure when the store's journal cannot be
    created (read-only directory); callers that cannot tell that case
    apart from a genuinely missing file pair this with a writability
    check on the path before treating it as read-only.
    """
    return _is_definitive_read_only_error(exc) or (
        isinstance(exc, sqlite3.OperationalError)
        and "unable to open database file" in str(exc).lower()
    )


@contextmanager
def _translate_errors(path: Path | None) -> Iterator[None]:
    """Translate sqlite3 errors at the backend boundary into storage errors.

    ``str()`` is the original SQLite message and ``__cause__`` is the
    original exception. Non-SQLite errors pass through untouched.
    """
    try:
        yield
    except sqlite3.OperationalError as exc:
        if _is_busy_error(exc):
            raise StoreBusyError(exc)
        if _is_definitive_read_only_error(exc):
            raise StoreReadOnlyError(exc, definitive=True)
        if _is_read_only_error(exc) and path is not None and _path_unwritable(path):
            raise StoreReadOnlyError(exc, definitive=False)
        raise StoreUnavailableError(exc)
    except _sqlite_schema.DamagedStoreError as exc:
        raise StoreDamagedError(exc, missing=exc.missing)
    except sqlite3.IntegrityError as exc:
        raise StoreIntegrityError(exc)
    except sqlite3.DatabaseError as exc:
        if str(exc).startswith(_sqlite_schema.NEWER_STORE_PREFIX):
            raise StoreTooNewError(exc)
        raise StoreUnreadableError(exc)


_P = ParamSpec("_P")
_R = TypeVar("_R")


def _translated(func: Callable[_P, _R]) -> Callable[_P, _R]:
    """Run a backend method with sqlite3 errors translated at the boundary.

    The path comes off the backend once set; ``__init__`` has not set
    it yet, so its path is its first argument. Signature-preserving:
    the wrapper returns the function's type, not ``Any``.
    """

    @functools.wraps(func)
    def wrapper(*args: _P.args, **kwargs: _P.kwargs) -> _R:
        self = args[0] if args else None
        path = getattr(self, "path", None)
        if path is None:
            path = kwargs.get("path", args[1] if len(args) > 1 else None)
        resolved: Any = path
        with _translate_errors(Path(resolved) if resolved is not None else None):
            return func(*args, **kwargs)

    return wrapper


class SqliteBackend:
    """SQLite storage backend: owns the connection, translates errors."""

    @_translated
    def __init__(
        self,
        path: str | Path,
        *,
        read_only: bool = False,
        busy_timeout_seconds: float | None = None,
    ):
        self.path = Path(path)
        self.read_only = read_only
        self._event_cols: tuple[sqlite3.Connection, str] | None = None
        # Whether the store is known current (v6): set when the
        # stamp reads 6, or after a committed migration. A v6
        # stamp never regresses, so write transactions skip the
        # version re-check once set.
        self._store_current = False
        if read_only:
            # Open without creating the file or running schema DDL: a
            # missing store reads as absent, an existing one stays
            # byte-identical. Raises sqlite3.DatabaseError if absent
            # or unreadable as a DataPrune store.
            # mode=ro still leaves -shm/-wal files next to a WAL-mode
            # store; it only keeps the database file itself unmodified.
            # immutable=1 would avoid even those, but the live store can
            # be written concurrently, and a frozen view of it could
            # silently go stale. Database errors propagate unwrapped:
            # the caller reports them with its own "could not be opened".
            # A newer store is refused even read-only: its schema may
            # hold tables, columns, or states this build cannot interpret,
            # so reading it could silently misreport decisions.
            # Quote the raw filesystem bytes: a non-UTF-8 path
            # (surrogate-escaped) cannot encode as UTF-8 text,
            # and SQLite decodes the percent-escapes back to the
            # same bytes. Ordinary paths encode identically.
            uri = "file:" + quote(os.fsencode(self.path.resolve()), safe="/") + "?mode=ro"
            self._conn = sqlite3.connect(
                uri, uri=True, timeout=_busy_timeout_seconds(busy_timeout_seconds)
            )
            self._conn.row_factory = sqlite3.Row
            self._conn.execute("PRAGMA foreign_keys = ON")
            try:
                self._check_read_only_open()
            except BaseException:
                # BaseException too: an interrupt must not leak the connection.
                self._conn.close()
                raise
            return
        if self.path.parent != Path(""):
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(
            str(self.path), timeout=_busy_timeout_seconds(busy_timeout_seconds)
        )
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        try:
            self._open_writable()
        except BaseException:
            # BaseException too: an interrupt must not leak the connection.
            self._conn.close()
            raise

    @contextmanager
    def _single_snapshot(self) -> Iterator[None]:
        """Hold one read snapshot unless already in a transaction.

        Classification reads tables and then the stamp: in
        autocommit each read can see a different committed state,
        so a concurrent first create committing between them shows
        no tables with our stamp — damage with nothing missing.
        One deferred read transaction keeps every read on the same
        committed state. The re-check under BEGIN IMMEDIATE is
        already consistent and skips the wrapper.
        """
        if self._conn.in_transaction:
            yield
            return
        self._conn.execute("BEGIN")
        try:
            yield
        finally:
            self._conn.execute("ROLLBACK")

    def _check_read_only_open(self) -> None:
        """Refuse stores this build cannot read, without writing anything.

        An unstamped store (DataPrune tables, no stamp) gets the one
        unsupported-store refusal. Any other unrecognized file is
        foreign: the stamp is what distinguishes another application's
        database from a DataPrune store, so a foreign stamp (or none)
        with no DataPrune tables is foreign, not unsupported. A
        stamped store older than v5 is refused as unsupported; a v5
        store reads with the owner unset, neither migrated nor
        refused. A current-version store missing a required table or
        place column is damaged and refused, the same rule as the
        writable open. Every read sees one committed state.
        """
        with self._single_snapshot():
            tables = _sqlite_schema.table_names(self._conn)
            user_tables = {t for t in tables if not t.startswith("sqlite_")}
            if _sqlite_schema.application_id(self._conn) == APPLICATION_ID:
                _sqlite_schema.check_version(_sqlite_schema.user_version(self._conn))
                missing = _sqlite_schema.damaged_parts(self._conn)
                if missing:
                    raise _sqlite_schema.damaged_store_error(self.path, missing)
                return
            if user_tables and (user_tables & _sqlite_schema.STORE_TABLES):
                raise _sqlite_schema.unsupported_store_error()
            raise NotAStoreError(f"{self.path} is not a DataPrune store")

    def _classify_store(self) -> str:
        """Return "current", "meta", "fresh", "migrate", or "recheck"; refuse else.

        No writes: safe to call before taking the write lock and
        again under it (a concurrent opener may have created
        meanwhile). A stamped file with no user tables lost every
        table: damage, never a fresh store. A file with DataPrune
        tables but no stamp is unsupported; any other unrecognized
        file is foreign. The stamp is checked before the version: a
        foreign stamp is not a DataPrune claim, so a foreign file
        stamped with a high version must not be misreported as a
        newer DataPrune schema. "meta" is current except for the
        exempt store_meta table, which the writable open re-creates.
        "migrate" is a healthy v5 store, opened without writing:
        the first write transaction upgrades it (see
        ``_write_transaction``); a v5 store missing a required
        table is damaged and refused, never migrated. "recheck"
        is a listing gone stale under a concurrent first create:
        the damage re-read found every table.
        """
        tables = _sqlite_schema.table_names(self._conn)
        user_tables = {t for t in tables if not t.startswith("sqlite_")}
        application_id = _sqlite_schema.application_id(self._conn)
        if not user_tables:
            # No user tables: fresh only when the stamp is absent
            # (0) — a file another application created with its own
            # application_id (no tables yet) is foreign, never
            # initialized or overwritten. Our stamp with no tables
            # is decided below, from a fresh listing.
            if application_id not in (0, APPLICATION_ID):
                raise NotAStoreError(f"{self.path} is not a DataPrune store")
            if application_id == 0:
                return "fresh"
        if application_id != APPLICATION_ID:
            if user_tables & _sqlite_schema.STORE_TABLES:
                raise _sqlite_schema.unsupported_store_error()
            raise NotAStoreError(f"{self.path} is not a DataPrune store")
        version = _sqlite_schema.user_version(self._conn)
        _sqlite_schema.check_version(version)
        missing = _sqlite_schema.damaged_parts(self._conn)
        if missing:
            raise _sqlite_schema.damaged_store_error(self.path, missing)
        if version < CURRENT_SCHEMA_VERSION:
            return "migrate"
        if not user_tables:
            # The listing is stale: a concurrent first create
            # committed after it (the re-read above found every
            # table). Re-decide under the lock, on one view.
            return "recheck"
        if "store_meta" in tables:
            return "current"
        return "meta"

    def _create_schema(self) -> None:
        """Create the one schema in a fresh file, then stamp it.

        Fresh files only: a stamped store missing a table is
        damaged and refused before this runs, so CREATE IF NOT
        EXISTS never rebuilds one. The application_id stamp and
        the version stamp land in the same transaction.
        """
        _sqlite_schema.apply_schema(self._conn)
        if _sqlite_schema.application_id(self._conn) != APPLICATION_ID:
            self._conn.execute(f"PRAGMA application_id = {APPLICATION_ID}")
        if _sqlite_schema.user_version(self._conn) != CURRENT_SCHEMA_VERSION:
            self._conn.execute(f"PRAGMA user_version = {CURRENT_SCHEMA_VERSION}")

    @contextmanager
    def _write_transaction(self, *, rollback_if_unchanged: bool = False) -> Iterator[None]:
        """One write transaction, migrating a v5 store first when needed.

        Every backend write path goes through here. After BEGIN
        IMMEDIATE the version re-checks under the lock: at 5 the
        owner column lands and the stamp moves to 6 (creating
        store_meta when it is missing), in the same transaction
        as the body; at 6 nothing happens; anything else refuses.
        A migrating transaction whose body changes nothing rolls
        back instead of committing — ALTER and the version stamp
        don't count in ``total_changes``, so a migration never
        commits alone. Non-migrating transactions commit exactly
        as before, or roll back when the call site passes
        ``rollback_if_unchanged``.
        Any failure rolls the migration back with the body. Once
        the stamp reads 6, or a migration commits, later
        transactions skip the re-check: a v6 stamp never
        regresses. A transaction that migrates resets the
        per-connection event-column cache however it ends, as
        does one that observes a newer stamp than the cache was
        built on, so the next read recomputes instead of
        selecting a column that is not there.
        """
        migrated = False
        try:
            with _write_txn(self._conn, rollback_if_unchanged=rollback_if_unchanged):
                if not self._store_current:
                    version = _sqlite_schema.user_version(self._conn)
                    _sqlite_schema.check_version(version)
                    if version < CURRENT_SCHEMA_VERSION:
                        _sqlite_schema.migrate_v5_to_v6(self._conn)
                        if "store_meta" not in _sqlite_schema.table_names(self._conn):
                            self._conn.execute(_sqlite_schema.store_meta_statement())
                        migrated = True
                        # Reads later in this transaction recompute
                        # against the migrated schema; the finally
                        # below resets again, so a rollback also
                        # recomputes.
                        self._event_cols = None
                    else:
                        self._store_current = True
                        self._event_cols = None
                changed_after_migration = self._conn.total_changes
                yield
                rolled_back = False
                if (
                    migrated
                    and self._conn.total_changes == changed_after_migration
                    and self._conn.in_transaction
                ):
                    self._conn.rollback()
                    rolled_back = True
            if migrated and not rolled_back:
                self._store_current = True
        finally:
            if migrated:
                self._event_cols = None

    def _open_writable(self) -> None:
        """Open for writing, creating once.

        Fast path: a store already at the current version with all
        tables present opens with reads only — no write lock,
        no file change. A healthy v5 store likewise opens with
        reads only: the first write transaction migrates it (see
        ``_write_transaction``), so a refused command never
        upgrades a shared store. Otherwise one BEGIN IMMEDIATE
        transaction covers the re-read and the create. The
        re-read matters: a concurrent opener may have created
        while this one waited on the lock, in which case the
        loser rolls back without writing anything. Any failure
        rolls the whole transaction back (schema and stamps
        alike) and the open fails closed. Stores without this
        build's stamp are refused before any lock, as are
        damaged ones. A store missing only the exempt store_meta
        table has that one table re-created; nothing else is
        touched. A "recheck" pre-check (a listing gone stale
        under a concurrent first create) is re-decided under
        the lock; the fast path issues no extra statements.
        """
        classified = self._classify_store()
        if classified == "current":
            self._store_current = True
            return
        if classified == "migrate":
            return
        with _write_txn(self._conn):
            classified = self._classify_store()
            if classified == "current":
                # A concurrent opener created while this one
                # waited on the lock: nothing is left to do. Roll
                # back instead of re-stamping — re-stamping the same
                # values still rewrites the header and costs an fsync
                # per opener.
                self._conn.execute("ROLLBACK")
                self._store_current = True
                return
            if classified == "migrate":
                # A healthy v5, whose upgrade waits for the first
                # write: roll back without writing anything.
                self._conn.execute("ROLLBACK")
                return
            if classified == "meta":
                self._conn.execute(_sqlite_schema.store_meta_statement())
            else:
                self._create_schema()
            self._store_current = True

    @_translated
    def check_writable(self) -> None:
        """Fail fast when the store cannot be written, before work starts.

        Opens a write transaction and rolls it back: no data changes,
        but a read-only file or directory fails here instead of after
        a scan has run or a decision has been validated. Callers
        translate the sqlite error into a clean message. The probe
        skips the v5 migration: it writes and rolls back, so
        migrating here would run an ALTER and a rollback on every
        call without ever committing either.
        """
        if self.read_only:
            raise sqlite3.OperationalError("attempt to write a readonly database")
        # BEGIN IMMEDIATE alone does not touch the file: SQLite only
        # creates the journal on the first actual write, so a read-only
        # file passes a bare BEGIN. Write a probe row and roll it back:
        # the row never lands, but the write attempt fails on a
        # read-only file or directory.
        with _write_txn(self._conn):
            # A store missing the exempt store_meta (a v5 store
            # opened without writing) still probes: create it
            # inside the rolled-back transaction, so nothing lands.
            self._conn.execute(_sqlite_schema.store_meta_statement())
            self._conn.execute(
                "INSERT OR REPLACE INTO store_meta (key, value) VALUES ('__writable_probe__', '1')"
            )
            self._conn.execute("ROLLBACK")

    @_translated
    def close(self) -> None:
        """Close the store connection."""
        self._conn.close()

    def __enter__(self) -> SqliteBackend:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    # --- Run reads (RunQuery) ---

    # Run rows with computed step statuses: a step's status is the
    # newest run_steps row for that run and step, or pending when
    # no row exists yet. Every run read shares this select.
    _RUN_SELECT = (
        "SELECT r.*, "
        "COALESCE((SELECT s.status FROM run_steps s"
        " WHERE s.run_seq = r.seq AND s.step = 'evidence'"
        " ORDER BY s.id DESC LIMIT 1), 'pending') AS evidence_status, "
        "COALESCE((SELECT s.status FROM run_steps s"
        " WHERE s.run_seq = r.seq AND s.step = 'recommendations'"
        " ORDER BY s.id DESC LIMIT 1), 'pending') AS recommendations_status, "
        "COALESCE((SELECT s.status FROM run_steps s"
        " WHERE s.run_seq = r.seq AND s.step = 'notify'"
        " ORDER BY s.id DESC LIMIT 1), 'pending') AS notify_status, "
        "(SELECT s.error FROM run_steps s"
        " WHERE s.run_seq = r.seq AND s.step = 'notify'"
        " ORDER BY s.id DESC LIMIT 1) AS notify_error, "
        "(SELECT s.columns_json FROM run_steps s"
        " WHERE s.run_seq = r.seq AND s.step = 'notify'"
        " ORDER BY s.id DESC LIMIT 1) AS notify_owed_json "
        "FROM scan_runs r"
    )

    def _newest_run_row(self, adapter: str, table: str) -> sqlite3.Row | None:
        """Newest run row for (adapter, table) by commit order (seq)."""
        row: sqlite3.Row | None = self._conn.execute(
            f"{self._RUN_SELECT} WHERE r.adapter = ? AND r.table_name = ?"
            " ORDER BY r.seq DESC LIMIT 1",
            (normalize_adapter_name(adapter), table),
        ).fetchone()
        return row

    @_translated
    def latest_run(self, adapter: str, table: str) -> StoredRun | None:
        """Newest stored run for (adapter, table) by commit order, or None."""
        row = self._newest_run_row(adapter, table)
        return _row_to_stored_run(row) if row is not None else None

    @_translated
    def run_by_id(
        self,
        run_id: str,
        *,
        adapter: str | None = None,
        table: str | None = None,
    ) -> StoredRun | None:
        """Stored run by run id, optionally narrowed to (adapter, table)."""
        clauses = ["r.run_id = ?"]
        params: list[Any] = [run_id]
        if adapter is not None:
            clauses.append("r.adapter = ?")
            params.append(normalize_adapter_name(adapter))
        if table is not None:
            clauses.append("r.table_name = ?")
            params.append(table)
        rows = self._conn.execute(
            f"{self._RUN_SELECT} WHERE {' AND '.join(clauses)} ORDER BY r.seq DESC",
            params,
        ).fetchall()
        if not rows:
            return None
        if table is None and len({row["table_name"] for row in rows}) > 1:
            raise StoredRunError(f"run {run_id} spans several tables; pass --table to select one")
        return _row_to_stored_run(rows[0])

    @_translated
    def run_by_seq(self, seq: int) -> StoredRun | None:
        """Stored run by seq: steps bind by seq, never by lookup."""
        row = self._conn.execute(
            f"{self._RUN_SELECT} WHERE r.seq = ?",
            (seq,),
        ).fetchone()
        return _row_to_stored_run(row) if row is not None else None

    @_translated
    def runs_for_id(self, run_id: str) -> list[StoredRun]:
        """Every stored run row for a run id, newest first."""
        rows = self._conn.execute(
            f"{self._RUN_SELECT} WHERE r.run_id = ? ORDER BY r.seq DESC",
            (run_id,),
        ).fetchall()
        return [_row_to_stored_run(row) for row in rows]

    @_translated
    def list_runs(
        self,
        *,
        adapter: str | None = None,
        table: str | None = None,
        limit: int | None = None,
    ) -> list[StoredRun]:
        """Stored runs, newest first, optionally filtered and limited."""
        if limit is not None and limit < 0:
            raise ValueError(f"list_runs limit must be >= 0, got {limit}")
        if limit is not None and limit > 2**63 - 1:
            raise ValueError(f"list_runs limit must be <= {2**63 - 1}, got {limit}")
        clauses: list[str] = []
        params: list[Any] = []
        if adapter is not None:
            clauses.append("r.adapter = ?")
            params.append(normalize_adapter_name(adapter))
        if table is not None:
            clauses.append("r.table_name = ?")
            params.append(table)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"{self._RUN_SELECT} {where} ORDER BY r.seq DESC"
        if limit is not None:
            sql += " LIMIT ?"
            params.append(limit)
        rows = self._conn.execute(sql, params).fetchall()
        return [_row_to_stored_run(row) for row in rows]

    @_translated
    def run_tables(self) -> list[str]:
        """Distinct table names with stored runs, sorted."""
        rows = self._conn.execute(
            "SELECT DISTINCT table_name FROM scan_runs ORDER BY table_name"
        ).fetchall()
        return [str(row[0]) for row in rows]

    def _run_row_by_seq(self, seq: int) -> sqlite3.Row | None:
        """Run row by seq: steps bind by seq, never by lookup."""
        row: sqlite3.Row | None = self._conn.execute(
            f"{self._RUN_SELECT} WHERE r.seq = ?",
            (seq,),
        ).fetchone()
        return row

    def _require_prior_step(self, row: sqlite3.Row | None, *, step: str, seq: int) -> sqlite3.Row:
        """Row for a step, requiring the prior step saved or skipped.

        Raises StoredRunError when the row is missing or the prior
        step never finished: a step must not write on a run whose
        earlier step is pending or failed. The run row itself is
        the run step: it exists only after its insert committed.
        """
        if row is None:
            raise StoredRunError(f"no stored run with seq {seq}")
        if step == "recommendations" and row["evidence_status"] not in (
            RUN_STEP_SAVED,
            RUN_STEP_SKIPPED,
            RUN_STEP_SUPERSEDED,
        ):
            # Superseded counts as finished: a newer run finished the
            # evidence step, so recommendations may proceed to their own
            # newest-wins check instead of raising.
            raise StoredRunError(
                f"run seq {seq} has evidence step {row['evidence_status']},"
                " not saved, skipped, or superseded"
            )
        return row

    @_translated
    def evidence_for_run(self, run: StoredRun) -> StoredEvidence | None:
        """Stored evidence for one run, or None when that run stored none."""
        adapter = normalize_adapter_name(run.record.adapter)
        table = run.record.table
        row = self._conn.execute(
            "SELECT * FROM scan_evidence WHERE adapter = ? AND table_name = ?",
            (adapter, table),
        ).fetchone()
        if row is None:
            return None
        run_seq = int(row["run_seq"])
        if run_seq != run.seq:
            # Bound to another run (older or newer): never serve it
            # for this run.
            return None
        # run_seq == run.seq: the row is this run's row, and the
        # caller's record is already decoded — no re-read, no
        # re-decode.
        try:
            data = json.loads(
                gzip.decompress(_stored_blob_bytes(row["evidence_gzip"], "evidence")).decode(
                    "utf-8"
                )
            )
        except (OSError, EOFError, ValueError, zlib.error, RecursionError) as exc:
            raise EvidenceUndecodableError(
                f"stored evidence for {adapter}.{table} is corrupt: {exc}"
            ) from exc
        if not isinstance(data, dict):
            raise EvidenceUndecodableError(
                f"stored evidence for {adapter}.{table} is corrupt: payload is "
                f"{type(data).__name__}, not an object"
            )
        try:
            payload = EvidencePayload.from_dict(data)
        except EvidenceTooNewError as exc:
            raise EvidenceTooNewError(
                f"stored evidence for {adapter}.{table} was written by a newer "
                f"DataPrune (evidence version {exc.version}; this DataPrune reads "
                f"version {EVIDENCE_VERSION})",
                version=exc.version,
            ) from exc
        except (TypeError, ValueError, KeyError, AttributeError) as exc:
            raise EvidenceUndecodableError(
                f"stored evidence for {adapter}.{table} is corrupt: {exc}"
            ) from exc
        if (
            payload.run_id != run.record.run_id
            or payload.table != run.record.table
            or normalize_adapter_name(payload.adapter) != normalize_adapter_name(run.record.adapter)
        ):
            raise EvidenceUndecodableError(
                f"stored evidence for {adapter}.{table} is bound to a different run"
            )
        # Per-card usage partitions ride the run record, not the card:
        # restore them so callers get usable cards.
        for card in payload.evidence_cards:
            card.usage_as_of = run.record.usage_as_of
            card.checkpoint_max_as_of = run.record.checkpoint_max_as_of
        return StoredEvidence(run_seq=run_seq, payload=payload)

    # --- Run writes (RunLog) ---

    @_translated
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
        if not self._conn.in_transaction:
            raise RuntimeError("append_step joins the caller's transaction; called outside one")
        row = self._conn.execute(
            "SELECT status FROM run_steps WHERE run_seq = ? AND step = ? ORDER BY id DESC LIMIT 1",
            (run.seq, step),
        ).fetchone()
        if step != "notify":
            if status == RUN_STEP_FAILED:
                if row is not None:
                    return
            elif row is not None and row["status"] == status:
                return
        self._conn.execute(
            "INSERT INTO run_steps (run_seq, step, status, recorded_at, error, columns_json)"
            " VALUES (?, ?, ?, ?, ?, ?)",
            (
                run.seq,
                step,
                status,
                utc_now_iso(),
                error,
                json.dumps(list(columns)) if columns is not None else None,
            ),
        )

    @_translated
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
        back when nothing changed.
        """
        with self._write_transaction(rollback_if_unchanged=True):
            self.append_step(run, step, status, error=error, columns=columns)

    @_translated
    def append_run(
        self,
        rec: RunRecord,
        *,
        notify_status: WriteStepStatus | None = None,
        notify_error: str | None = None,
        notify_owed: Sequence[str] | None = None,
    ) -> StoredRun:
        """Append a new attempt row for the run key, with its step rows, in one transaction.

        Never updates. A crash record writes only the run row: its
        evidence and recommendations steps start out skipped, and it
        never has a notify step. A non-crash run with a notify
        outcome writes its first notify step here; without one the
        step stays pending. The StoredRun is built from the insert
        before COMMIT, so a busy re-read can never report a
        committed step as failed.
        """
        blob = _encode_run_record(rec)
        evidence_status: RunStepStatus
        recommendations_status: RunStepStatus
        if rec.error is not None:
            evidence_status = recommendations_status = RUN_STEP_SKIPPED
        else:
            evidence_status = recommendations_status = RUN_STEP_PENDING
        with self._write_transaction():
            attempt_row = self._conn.execute(
                "SELECT COALESCE(MAX(attempt), 0) FROM scan_runs"
                " WHERE run_id = ? AND adapter = ? AND table_name = ?",
                (rec.run_id, normalize_adapter_name(rec.adapter), rec.table),
            ).fetchone()
            attempt = int(attempt_row[0]) + 1
            cols = _derived_run_columns(rec)
            cursor = self._conn.execute(
                "INSERT INTO scan_runs (run_id, adapter, table_name, attempt, recorded_at,"
                " record_version, dataprune_version, evidence_fingerprint, outcome,"
                " error, failed_stage, data_source_failure_count,"
                " total_columns, prunable_count, needs_review_count,"
                " record_gzip)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    cols["run_id"],
                    cols["adapter"],
                    cols["table_name"],
                    attempt,
                    cols["recorded_at"],
                    cols["record_version"],
                    cols["dataprune_version"],
                    cols["evidence_fingerprint"],
                    cols["outcome"],
                    cols["error"],
                    cols["failed_stage"],
                    cols["data_source_failure_count"],
                    cols["total_columns"],
                    cols["prunable_count"],
                    cols["needs_review_count"],
                    blob,
                ),
            )
            seq = cursor.lastrowid
            if seq is None:
                raise sqlite3.DatabaseError("recorded run row has no seq")
            if notify_status is not None and rec.error is None:
                first_notify_status: RunStepStatus = notify_status
                first_notify_error = notify_error
                first_notify_owed = list(notify_owed or [])
            else:
                first_notify_status = RUN_STEP_PENDING
                first_notify_error = None
                first_notify_owed = []
            stored = StoredRun(
                seq=int(seq),
                record=rec,
                attempt=attempt,
                evidence_status=evidence_status,
                proposals_status=recommendations_status,
                notify_status=first_notify_status,
                notify_error=first_notify_error,
                notify_owed=first_notify_owed,
            )
            if rec.error is not None:
                self.append_step(stored, "evidence", RUN_STEP_SKIPPED)
                self.append_step(stored, "recommendations", RUN_STEP_SKIPPED)
            elif notify_status is not None:
                self.append_step(
                    stored,
                    "notify",
                    notify_status,
                    error=notify_error,
                    columns=notify_owed,
                )
        return stored

    @_translated
    def append_evidence(self, run: StoredRun, payload: EvidencePayload | None) -> RunStepStatus:
        """Store the run's cards in one transaction with its evidence step row.

        The newest run wins. A None payload appends a skipped step
        row instead of storing evidence. Encode before BEGIN:
        encoding holds no lock.
        """
        rec = run.record
        blob: bytes | None = None
        if payload is not None:
            blob = gzip.compress(
                encode_evidence_payload_json(payload),
                compresslevel=6,
                mtime=0,
            )
        with self._write_transaction():
            self._require_prior_step(self._run_row_by_seq(run.seq), step="evidence", seq=run.seq)
            if payload is None or blob is None:
                status: WriteStepStatus = RUN_STEP_SKIPPED
            else:
                existing = self._conn.execute(
                    "SELECT run_seq FROM scan_evidence WHERE adapter = ? AND table_name = ?",
                    (normalize_adapter_name(rec.adapter), rec.table),
                ).fetchone()
                if existing is not None and int(existing["run_seq"]) >= run.seq:
                    # A newer run's evidence, or this run's own re-save.
                    status = (
                        RUN_STEP_SAVED
                        if int(existing["run_seq"]) == run.seq
                        else RUN_STEP_SUPERSEDED
                    )
                else:
                    cursor = self._conn.execute(
                        "INSERT INTO scan_evidence"
                        " (adapter, table_name, run_seq, evidence_version, evidence_gzip)"
                        " VALUES (?, ?, ?, ?, ?)"
                        " ON CONFLICT (adapter, table_name) DO UPDATE SET"
                        " run_seq = excluded.run_seq,"
                        " evidence_version = excluded.evidence_version,"
                        " evidence_gzip = excluded.evidence_gzip"
                        " WHERE excluded.run_seq > scan_evidence.run_seq",
                        (
                            normalize_adapter_name(rec.adapter),
                            rec.table,
                            run.seq,
                            EVIDENCE_VERSION,
                            blob,
                        ),
                    )
                    # Defense in depth with the pre-check above:
                    # under BEGIN IMMEDIATE no newer run can land
                    # between them, but the WHERE keeps the
                    # newest-wins rule true even if the pre-check
                    # is bypassed. A filtered-out upsert supersedes.
                    status = RUN_STEP_SAVED if cursor.rowcount else RUN_STEP_SUPERSEDED
            self.append_step(run, "evidence", status)
            return status

    @contextmanager
    def transaction(self, *, write: bool) -> Iterator[_sqlite_decisions.SqliteDecisionTx]:
        """A decision transaction over this backend's connection.

        Writes take BEGIN IMMEDIATE before the first read and commit
        on exit, or roll back when nothing changed; any exception
        rolls back. Reads issue no BEGIN, so each read is its own
        statement. All errors translate at the boundary.
        """
        with _translate_errors(self.path):
            if not write:
                yield _sqlite_decisions.SqliteDecisionTx(self)
                return
            with self._write_transaction(rollback_if_unchanged=True):
                yield _sqlite_decisions.SqliteDecisionTx(self)
