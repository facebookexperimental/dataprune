# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""SQLite store schema: baseline DDL, identity stamps, and version checks.

Holds the text of the store schema and the open-time stamp checks; the
backend applies the schema when it opens a store.
"""

from __future__ import annotations

import sqlite3

# The one schema, created whole for every fresh store: no migration
# steps, no legacy shapes. This DDL is the store.
SCHEMA = """
CREATE TABLE IF NOT EXISTS recommendations (
  id TEXT PRIMARY KEY,
  adapter TEXT NOT NULL CHECK (adapter <> ''),
  table_name TEXT NOT NULL CHECK (table_name <> ''),
  column_name TEXT NOT NULL CHECK (column_name <> ''),
  schema_fingerprint TEXT NOT NULL,
  generation INTEGER NOT NULL DEFAULT 0 CHECK (generation >= 0),
  run_id TEXT NOT NULL CHECK (run_id <> ''),
  candidate_commit TEXT,
  created_at TEXT NOT NULL,
  last_seen_run_id TEXT,
  scan_verdict TEXT,
  scan_scheduled_source TEXT,
  scan_verdict_blockers TEXT,
  relation_name TEXT,
  source_digest TEXT,
  version INTEGER NOT NULL DEFAULT 0 CHECK (version >= 0),
  UNIQUE (adapter, table_name, column_name, schema_fingerprint, generation)
);
CREATE INDEX IF NOT EXISTS idx_rec_lookup
  ON recommendations (adapter, table_name, column_name, generation DESC);
CREATE TABLE IF NOT EXISTS decision_events (
  seq INTEGER PRIMARY KEY AUTOINCREMENT,
  recommendation_id TEXT NOT NULL REFERENCES recommendations(id) DEFERRABLE INITIALLY DEFERRED,
  actor TEXT NOT NULL CHECK (actor <> ''),
  recorded_at TEXT NOT NULL,
  action TEXT NOT NULL CHECK (action IN ('propose', 'approve', 'reject', 'keep_alive', 'reopen', 'emit', 'lift')),
  reason TEXT,
  prev_state TEXT CHECK (prev_state IS NULL OR prev_state IN ('proposed', 'approved', 'rejected', 'emitted')),
  new_state TEXT NOT NULL CHECK (new_state IN ('proposed', 'approved', 'rejected', 'emitted')),
  expires_at TEXT,
  force INTEGER NOT NULL DEFAULT 0 CHECK (force IN (0, 1)),
  request_id TEXT,
  request_hash TEXT,
  origin TEXT NOT NULL CHECK (origin IN ('human', 'scan', 'expiry', 'rekey')),
  carried_from_seq INTEGER REFERENCES decision_events(seq) DEFERRABLE INITIALLY DEFERRED,
  owner TEXT,
  CHECK ((request_id IS NULL) = (request_hash IS NULL)),
  CHECK (carried_from_seq IS NULL OR action IN ('reject', 'keep_alive', 'approve', 'emit')),
  CHECK (owner IS NULL OR (owner <> '' AND action = 'keep_alive'))
);
CREATE INDEX IF NOT EXISTS idx_events_rec
  ON decision_events (recommendation_id, seq);
CREATE UNIQUE INDEX IF NOT EXISTS idx_events_request
  ON decision_events (request_id) WHERE request_id IS NOT NULL;
CREATE TABLE IF NOT EXISTS column_presence (
  adapter TEXT NOT NULL,
  table_name TEXT NOT NULL,
  column_name TEXT NOT NULL,
  absent_since_run_id TEXT,
  PRIMARY KEY (adapter, table_name, column_name)
);
CREATE TABLE IF NOT EXISTS store_meta (
  key TEXT PRIMARY KEY,
  value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS unevaluated_acknowledgements (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  guard TEXT NOT NULL,
  reason TEXT NOT NULL,
  actor TEXT NOT NULL,
  recorded_at TEXT NOT NULL,
  run_id TEXT NOT NULL,
  adapter TEXT NOT NULL,
  table_name TEXT NOT NULL,
  columns_json TEXT NOT NULL,
  max_decision_seq INTEGER REFERENCES decision_events(seq) DEFERRABLE INITIALLY DEFERRED
);
CREATE TABLE IF NOT EXISTS scan_runs (
  seq INTEGER PRIMARY KEY AUTOINCREMENT,
  run_id TEXT NOT NULL CHECK (run_id <> ''),
  adapter TEXT NOT NULL,
  table_name TEXT NOT NULL,
  attempt INTEGER NOT NULL CHECK (attempt >= 1),
  recorded_at TEXT NOT NULL,
  record_version INTEGER NOT NULL,
  dataprune_version TEXT,
  evidence_fingerprint TEXT,
  outcome TEXT NOT NULL CHECK (outcome IN ('crashed', 'halted', 'ok')),
  error TEXT,
  failed_stage TEXT,
  data_source_failure_count INTEGER NOT NULL DEFAULT 0,
  total_columns INTEGER,
  prunable_count INTEGER,
  needs_review_count INTEGER,
  record_gzip BLOB NOT NULL,
  UNIQUE (run_id, adapter, table_name, attempt)
);
CREATE INDEX IF NOT EXISTS idx_scan_runs_table ON scan_runs (table_name, adapter, seq);
CREATE INDEX IF NOT EXISTS idx_scan_runs_run ON scan_runs (run_id);
CREATE TABLE IF NOT EXISTS run_steps (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  run_seq INTEGER NOT NULL REFERENCES scan_runs(seq) DEFERRABLE INITIALLY DEFERRED,
  step TEXT NOT NULL CHECK (step IN ('evidence', 'recommendations', 'notify')),
  status TEXT NOT NULL CHECK (status IN ('saved', 'skipped', 'failed', 'superseded')),
  recorded_at TEXT NOT NULL,
  error TEXT,
  columns_json TEXT,
  CHECK (columns_json IS NULL OR step = 'notify')
);
CREATE INDEX IF NOT EXISTS idx_run_steps_run ON run_steps (run_seq, step, id);
CREATE TABLE IF NOT EXISTS recommendations_refreshed (
  run_id TEXT NOT NULL,
  adapter TEXT NOT NULL,
  table_name TEXT NOT NULL,
  run_seq INTEGER NOT NULL REFERENCES scan_runs(seq) DEFERRABLE INITIALLY DEFERRED,
  recorded_at TEXT NOT NULL,
  PRIMARY KEY (run_id, adapter, table_name)
);
CREATE INDEX IF NOT EXISTS idx_recommendations_refreshed_table
  ON recommendations_refreshed (adapter, table_name, run_seq);
CREATE TABLE IF NOT EXISTS scan_evidence (
  adapter TEXT NOT NULL,
  table_name TEXT NOT NULL,
  run_seq INTEGER NOT NULL REFERENCES scan_runs(seq) DEFERRABLE INITIALLY DEFERRED,
  evidence_version INTEGER NOT NULL,
  evidence_gzip BLOB NOT NULL,
  PRIMARY KEY (adapter, table_name)
);
"""


# Store identity stamp: ASCII "DPRN", written with PRAGMA application_id
# at creation. A store without this stamp is refused, never migrated.
APPLICATION_ID = 0x4450524E

# The store schema version: 6, stamped at creation. A store stamped
# by a newer DataPrune is refused, as is a store stamped older than
# 5 or without the stamp; none is migrated. A v5 store upgrades in
# place on the first write.
CURRENT_SCHEMA_VERSION = 6


class NotAStoreError(sqlite3.DatabaseError):
    """The file is a SQLite database but not a DataPrune store.

    Deliberately a DatabaseError, not an OperationalError: busy
    classification checks for OperationalError, so a path such as
    unlocked/ or busybox/ inside this message can never read as a
    busy failure, and retrying it never helps.
    """


class DamagedStoreError(NotAStoreError):
    """A stamped store lost a required table or place column.

    Damage, never healed: rebuilding would restart AUTOINCREMENT
    event numbers and read recorded keeps and rejections as never
    recorded. ``missing`` names the lost parts, sorted.

    Attributes:
        missing: The lost parts (``table <name>``,
            ``column recommendations.<name>``).
    """

    def __init__(self, message: str, *, missing: tuple[str, ...]) -> None:
        super().__init__(message)
        self.missing = missing


def application_id(conn: sqlite3.Connection) -> int:
    """PRAGMA application_id: 0 for every store created before stamping."""
    return int(conn.execute("PRAGMA application_id").fetchone()[0])


def unsupported_store_error() -> sqlite3.DatabaseError:
    """Refusal for a store this build cannot read, never migrated."""
    return sqlite3.DatabaseError(
        "store created by an older DataPrune version; this version can't read it, "
        "and decisions recorded in it (holds, approvals and rejections) don't "
        "carry over to a new store. Before moving it aside, list its holds with "
        "the older DataPrune: run `dataprune history --table <table> --store <path>` "
        "for each scanned table (it shows the adapter and column, and each "
        "keep_alive and reject event's reason and expiry; `dataprune removal-report --json "
        "--store <path>`, when available, names the recommended tables). Then move "
        "it aside, re-scan with this version, and re-add each hold with "
        "`dataprune hold add --table <table> --column <column> --adapter <adapter> "
        "--reason '<reason>' [--expires-at <expiry>] --store <path>`, and each "
        "rejection with `dataprune reject --table <table> --column <column> "
        "--adapter <adapter> --reason '<reason>' [--expires-at <expiry>] --store <path>`."
    )


def user_version(conn: sqlite3.Connection) -> int:
    """Schema version stamp (PRAGMA user_version)."""
    return int(conn.execute("PRAGMA user_version").fetchone()[0])


def table_names(conn: sqlite3.Connection) -> set[str]:
    """Names of tables in the store."""
    return {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}


# Prefix of the newer-store refusal; the translator matches it to tell a
# newer stamp from any other database failure.
NEWER_STORE_PREFIX = "this store was created by a newer DataPrune"


def newer_store_error(version: int) -> sqlite3.DatabaseError:
    """Refusal for a store created by a newer DataPrune."""
    return sqlite3.DatabaseError(
        f"{NEWER_STORE_PREFIX} (schema v{version}); upgrade DataPrune to open it",
    )


def check_version(version: int) -> None:
    """Fail closed on a version this build cannot have written.

    Versions 5 and 6 read: a v5 store upgrades in place on the
    first write, and reads with the owner unset on a
    read-only open. Anything older is refused, never migrated.
    """
    if version < 0:
        raise sqlite3.DatabaseError(f"invalid store schema version {version}")
    if version > CURRENT_SCHEMA_VERSION:
        raise newer_store_error(version)
    if version < CURRENT_SCHEMA_VERSION - 1:
        raise unsupported_store_error()


def migrate_v5_to_v6(conn: sqlite3.Connection) -> None:
    """Upgrade a v5 store to v6 in place: the owner column, then the stamp.

    The caller holds the write lock in one transaction and re-checked
    the version under it. The added column lands last with the same
    CHECK the fresh baseline carries, so a migrated store and a
    fresh store read the same.

    Args:
        conn: Open store connection at version 5.
    """
    conn.execute(
        "ALTER TABLE decision_events ADD COLUMN owner TEXT"
        " CHECK (owner IS NULL OR (owner <> '' AND action = 'keep_alive'))"
    )
    conn.execute(f"PRAGMA user_version = {CURRENT_SCHEMA_VERSION}")


#: Place columns on ``recommendations``: every build that stamps the
#: current version creates them, so a stamped store missing them is
#: damaged and refused.
RECOMMENDATION_PLACE_COLUMNS: tuple[tuple[str, str], ...] = (
    ("relation_name", "TEXT"),
    ("source_digest", "TEXT"),
)


def recommendations_place_columns(conn: sqlite3.Connection) -> set[str]:
    """Place columns present on the ``recommendations`` table."""
    return {
        row[1]
        for row in conn.execute("PRAGMA table_info(recommendations)")
        if row[1] in dict(RECOMMENDATION_PLACE_COLUMNS)
    }


def schema_statements() -> list[str]:
    """The base schema as single statements (executescript commits first).

    Split on statement completeness, not on semicolons: a future
    statement carrying a semicolon inside a string literal must still
    come out whole.
    """
    statements: list[str] = []
    pending = ""
    for line in SCHEMA.splitlines():
        pending += line + "\n"
        if sqlite3.complete_statement(pending):
            statements.append(pending.strip())
            pending = ""
    if pending.strip():
        statements.append(pending.strip())
    return statements


def apply_schema(conn: sqlite3.Connection) -> None:
    """Create every baseline table/index that is missing, one statement at a time.

    executescript() is not usable here: it commits any open transaction
    first, which would split the open into several transactions.
    """
    for statement in schema_statements():
        conn.execute(statement)


# Tables that mark a file as a DataPrune store for foreign detection:
# the five core tables. A foreign database that happens to hold a
# ``scan_runs`` table is still foreign, so the run tables stay out of
# this set.
STORE_TABLES = {
    "recommendations",
    "decision_events",
    "column_presence",
    "store_meta",
    "unevaluated_acknowledgements",
}

# Tables a current store must hold for the fast path to trust it:
# the five core tables plus the run tables. A stamped store missing
# any of them (other than the exempt store_meta) is damaged, never
# healed: rebuilding would restart event numbers and erase recorded
# decisions.
REQUIRED_TABLES = STORE_TABLES | {
    "scan_runs",
    "scan_evidence",
    "run_steps",
    "recommendations_refreshed",
}


def damaged_parts(conn: sqlite3.Connection) -> tuple[str, ...]:
    """Required tables and place columns missing from the file, sorted.

    ``store_meta`` is exempt: it holds only the always-rolled-back
    write probe, so losing it loses no data; the probe and the
    first write create that one table.
    """
    tables = table_names(conn)
    missing = [f"table {name}" for name in REQUIRED_TABLES - {"store_meta"} if name not in tables]
    if "recommendations" in tables:
        have = recommendations_place_columns(conn)
        missing.extend(
            f"column recommendations.{name}"
            for name in sorted(set(dict(RECOMMENDATION_PLACE_COLUMNS)) - have)
        )
    if "decision_events" in tables and user_version(conn) >= CURRENT_SCHEMA_VERSION:
        event_cols = {row["name"] for row in conn.execute("PRAGMA table_info(decision_events)")}
        if "owner" not in event_cols:
            missing.append("column decision_events.owner")
    return tuple(sorted(missing))


def damaged_store_error(path: object, missing: tuple[str, ...]) -> DamagedStoreError:
    """Refusal for a damaged store, naming the file and the missing parts."""
    if not missing:
        raise AssertionError("damaged_store_error with no missing parts")
    return DamagedStoreError(
        f"{path} is a damaged DataPrune store (missing: {', '.join(missing)}). "
        "DataPrune does not rebuild a damaged store: a rebuilt one would read "
        "its holds and rejections as never recorded. Restore it from a backup, "
        "or move it aside and re-scan with a new store; a new store starts with "
        "no holds, so re-add them with `dataprune hold add`.",
        missing=missing,
    )


def store_meta_statement() -> str:
    """The ``store_meta`` CREATE TABLE, taken from the baseline schema."""
    for statement in schema_statements():
        if statement.startswith("CREATE TABLE IF NOT EXISTS store_meta"):
            return statement
    raise AssertionError("baseline schema has no store_meta table")
