# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""SQL text builders and pattern-filter helpers for the Snowflake adapter."""

from __future__ import annotations

import logging
import re
from datetime import datetime
from typing import TYPE_CHECKING, Any

from dataprune.adapters.snowflake.identifiers import (
    _quote_identifier,
    _quote_identifier_pyformat,
    _quote_part_minimal,
)

if TYPE_CHECKING:
    from dataprune.adapters.snowflake.schema import _TableMeta

logger = logging.getLogger(__name__)


# How long _cancel_inflight waits for a worker cursor's request id to
# be assigned (the connector assigns it just before sending). A
# cursor that never assigns is left to run out.
_CANCEL_ID_WAIT_SECONDS = 0.25


# Total deadline for the cancel round-trip in _cancel_inflight: the
# cancels run concurrently on daemon threads and are joined against
# this one deadline, then close() moves on. The connector's cancel
# POST has no timeout of its own, so without this a degraded network
# would stall Ctrl-C for the connector's retry budget.
_CANCEL_DEADLINE_SECONDS = 2.0


# One wait slice for the cancel-round join in _cancel_inflight: short
# enough that a pending interrupt is noticed promptly, long enough
# not to spin. A single join up to the deadline would only notice an
# interrupt that landed on another thread when the deadline expired.
_CANCEL_JOIN_SLICE_SECONDS = 0.25


# The connector's DESC-table rewrite (cursor.py: DESC_TABLE_RE):
# execute() rewrites a bare ``DESC <name>`` / ``DESCRIBE <name>`` to
# ``describe table <name>`` after interpolation, and its own SIGINT
# cancel sends the rewritten text. Mirror it so the cancel text is
# exactly what the connector sent.
_DESC_TABLE_RE = re.compile(r"desc(?:ribe)?\s+([\w_]+)\s*;?\s*$", re.IGNORECASE)


ACCESS_HISTORY_TABLE = "SNOWFLAKE.ACCOUNT_USAGE.ACCESS_HISTORY"


def _cancel_sql_text(cursor: Any, conn: Any, sql: str, params: tuple[Any, ...]) -> str | None:
    """Exact SQL text the connector sent for one read, or None.

    ``connection._cancel_query`` matches on the exact SQL query
    plus the request id, and the connector interpolates pyformat
    params client-side before sending (``cursor.execute`` ->
    ``_preprocess_pyformat_query``; cursor.py). Sending the ``%s``
    template would silently match nothing for every parameterized
    read, so the cancel text is computed with the connector's own
    routine on the worker cursor, before ``execute`` — never
    guessed:

    * ``connection.is_pyformat`` False (qmark/numeric): the
      connector sends the template plus server-side bindings, so
      the template IS the sent text.
    * True: ``cursor._preprocess_pyformat_query(sql, params)``.
    * Either attribute missing, or preprocessing raises: None —
      no cancel text is registered for the read, and close()
      falls back to the bounded wait without cancelling it.

    The connector's DESC-table rewrite is mirrored, so a bare
    ``DESC <name>`` cancels as ``describe table <name>``.
    The command is stripped first, then preprocessed, then
    DESC-rewritten — the same order ``execute()`` applies.
    """
    # execute() strips the command first, with exactly this
    # character set (cursor.py:978), before preprocessing — a
    # builder with leading/trailing whitespace would otherwise
    # cancel with a text the server never saw.
    sql = sql.strip(" \t\n\r")
    try:
        is_pyformat = getattr(conn, "is_pyformat", None)
    except Exception:
        return None
    if is_pyformat is None:
        return None
    if not is_pyformat:
        query = sql
    else:
        preprocess = getattr(cursor, "_preprocess_pyformat_query", None)
        if not callable(preprocess):
            return None
        try:
            query = preprocess(sql, params)
        except Exception as exc:
            logger.debug("Could not preprocess SQL for cancel: %s", exc)
            return None
    match = _DESC_TABLE_RE.match(query)
    if match:
        query = f"describe table {match.group(1)}"
    return query


_Query = tuple[str, tuple[Any, ...]]
"""One warehouse read: exact SQL text plus bound params.

The prefetch key is the ``(sql, params)`` pair itself, so the builders
below are the single source of truth for both prefetch submission and
consumption: a builder that drifted from its consumption site would
miss the cache and re-execute, never change a verdict. Params are
always tuples of hashable values."""


def _escape_like_literal(name: str) -> str:
    """A stored name embedded in a SHOW LIKE '...' literal.

    Backslash starts an escape inside Snowflake string literals, so it
    is doubled; single quotes double too. ``%``/``_`` stay wildcards:
    SHOW LIKE is case-insensitive, and the caller exact-matches NAME.
    """
    return name.replace("\\", "\\\\").replace("'", "''")


def _escaped_like(name: str) -> str:
    """A stored name for a LIKE pattern: wildcards escaped, unfolded.

    The pattern bind goes through ``UPPER(%s)`` server-side, so the
    server folds it with its own UPPER (UPPER never produces or
    changes a wildcard or the escape character, so the escaping
    stays valid).
    """
    return name.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _usage_name_pattern(meta: _TableMeta) -> str:
    """Server-side LIKE pattern matching names containing this table.

    Contains (not ends-with) so quoted endings match too; the client
    attributes exact rows, ignores other tables, and calls 1-/2-part
    endings UNKNOWN instead of dropping them.
    """
    return f"%{_escaped_like(meta.name)}%"


def _extra_raw_binds(values: list[str]) -> list[str]:
    """Python-folded copies of the non-ASCII values, deduped in order.

    A raw (unwrapped) bind compares Python-folded, so in either
    server mode the filter returns at least the rows the old
    Python-folded filter returned. ASCII values fold the same under
    every mapping, so they need no copy.
    """
    out = []
    for value in values:
        if not value.isascii():
            folded = value.upper()
            if folded not in out:
                out.append(folded)
    return out


def _like_pair(lhs: str, pattern: str, raw_pattern: str | None) -> tuple[str, list[str]]:
    """A LIKE arm over a server-folded field, plus its Python-folded twin.

    The twin keeps the rows only Python's full fold conflates (a
    sharp s spelled ``SS``); it is emitted only for non-ASCII
    patterns, so ASCII tables keep today's SQL byte-identical.
    Returns the arm and its binds (the unfolded pattern first).
    """
    arm = f"{lhs} LIKE UPPER(%s) ESCAPE '\\\\'"
    binds = [pattern]
    if raw_pattern is not None:
        arm = f"({arm} OR {lhs} LIKE %s ESCAPE '\\\\')"
        binds.append(raw_pattern)
    return arm, binds


def _object_name_spellings(meta: _TableMeta) -> list[str]:
    """Plausible ACCESS_HISTORY objectName spellings for this stored table.

    Snowflake's serialization of quoted names in access history is
    undocumented, so the server-side filter takes the bare, minimal-quote
    and fully-quoted forms; rows are re-matched exactly client-side.
    """
    bare = f"{meta.db}.{meta.sch}.{meta.name}"
    minimal = ".".join(_quote_part_minimal(p) for p in (meta.db, meta.sch, meta.name))
    full = ".".join(f'"{p}"' for p in (meta.db, meta.sch, meta.name))
    spellings = []
    for spelling in (bare, minimal, full):
        if spelling not in spellings:
            spellings.append(spelling)
    return spellings


def _flatten_filters(meta: _TableMeta) -> tuple[str, str, list[str]]:
    """Server-side domain/name filters plus unfolded spellings.

    Snowflake's ``=``/``IN`` are case-sensitive but history casing varies
    (the docs show ``"objectDomain": "Table"``), so the server folds
    both sides with its own UPPER while rows are re-matched exactly
    client-side. A LIKE-OR also fetches 1-/2-part endings and quoted
    variants: the client attributes what it can and calls the rest
    UNKNOWN instead of silently dropping their reads. Non-ASCII
    spellings and patterns carry a Python-folded twin bind, so the
    read returns at least the old rows in either server mode.
    """
    spellings = _object_name_spellings(meta)
    raw = _extra_raw_binds(spellings)
    placeholders = ", ".join(["UPPER(%s)"] * len(spellings) + ["%s"] * len(raw))
    pattern = _usage_name_pattern(meta)
    raw_pattern = None if pattern.isascii() else f"%{_escaped_like(meta.name.upper())}%"
    like_arm, like_binds = _like_pair("UPPER(base.value:objectName::STRING)", pattern, raw_pattern)
    domain_filter = "UPPER(base.value:objectDomain::STRING) = 'TABLE'"
    object_filter = f"(UPPER(base.value:objectName::STRING) IN ({placeholders}) OR {like_arm})"
    return domain_filter, object_filter, [*spellings, *raw, *like_binds]


def _ddl_table_exact_names(meta: _TableMeta) -> list[str]:
    """Unfolded exact forms the client treats as unattributable or ambiguous.

    A bare 1-part name equal to the table (bare or quoted, any case)
    cannot be attributed to a database, so the client poisons; a
    2-part schema.name in any quoting mix resolves against the
    entry's own database or poisons. Single quotes, no doubling:
    the doubled-quote renderings only match through the full-path
    IN spellings below. Compared against trimmed upper text via
    binds, merged with the spellings into one IN list.
    """
    sch = meta.sch
    name = meta.name
    return [
        name,
        f'"{name}"',
        f"{sch}.{name}",
        f'"{sch}"."{name}"',
        f'{sch}."{name}"',
        f'"{sch}".{name}',
    ]


# Whitespace the trimmed arms strip, matching Python's str.strip over
# ASCII whitespace (the client strips before parsing). Snowflake's
# TRIM only strips spaces unless told otherwise, so the characters
# are listed: space plus tab, LF, VT, FF and CR.
_DDL_TRIM_CHARS = "' ' || CHAR(9) || CHAR(10) || CHAR(11) || CHAR(12) || CHAR(13)"


def _ddl_trimmed_upper(path: str) -> str:
    """Upper-folded ``::STRING`` with edge whitespace stripped."""
    return f"TRIM(UPPER({path}), {_DDL_TRIM_CHARS})"


def _ddl_table_name_filter(meta: _TableMeta) -> tuple[str, list[str]]:
    """Server-side name filter for the TABLE DDL read.

    Each of objectName, properties.objectName and
    properties.swapTargetName matches when its trimmed upper text
    is a plausible spelling (the bare, minimal-quote and
    fully-quoted 3-part paths, which carry doubled quotes), the
    bare or quoted table name, or a 2-part schema.name rendering,
    or ends in ``.NAME``. A row the old contains match returned
    but no narrow arm matches is still kept when some name field
    is unattributable (blank or NULL, holding a character outside
    the unquoted-identifier set, holding 3+ dots, or a non-string)
    while some field contains the name, except that a missing
    rename/swap target is not unattributable (the client skips
    it): those are exactly the rows whose client verdict can be a
    poison or veto the narrow arms cannot see (a blank entry
    name, a misplaced or unterminated quote, a 4+-part name, a
    dict-shaped rename target casting to NULL or JSON text, or
    whitespace the SQL trim cannot see).
    Every arm implies the old contains match, so the narrowed
    read returns a subset of the old rows; the client re-matches
    every row exactly. Returns the parenthesised filter and its
    binds: per field the IN entries (the distinct spellings plus
    the 6 exacts, each with a Python-folded twin when non-ASCII)
    and the anchored LIKE (twinned the same way), then the 3 gate
    contains binds (twinned the same way).
    """
    spellings = _object_name_spellings(meta)
    exacts = _ddl_table_exact_names(meta)
    in_names = [*spellings, *exacts]
    raw_names = _extra_raw_binds(in_names)
    placeholders = ", ".join(["UPPER(%s)"] * len(in_names) + ["%s"] * len(raw_names))
    pat = _escaped_like(meta.name)
    raw_pat = None if pat.isascii() else _escaped_like(meta.name.upper())
    like_end = f"%.{pat}"
    like_contains = f"%{pat}%"
    raw_end = None if raw_pat is None else f"%.{raw_pat}"
    raw_contains = None if raw_pat is None else f"%{raw_pat}%"
    fields = (
        "objectName",
        "properties:objectName",
        "properties:swapTargetName",
    )
    arms = []
    binds: list[str] = []
    gate_binds: list[str] = []
    unattributable = []
    gate_contains = []
    for field in fields:
        vpath = f"OBJECT_MODIFIED_BY_DDL:{field}"
        path = f"{vpath}::STRING"
        trimmed = _ddl_trimmed_upper(path)
        anchored, anchored_binds = _like_pair(trimmed, like_end, raw_end)
        arms.append(f"({trimmed} IN ({placeholders}) OR {anchored})")
        binds.extend([*in_names, *raw_names, *anchored_binds])
        # Blank-or-NULL (COALESCE), a character outside the
        # unquoted-identifier set (which subsumes the quote check:
        # every unparseable value holds a quote, and the client
        # strips Unicode whitespace the SQL trim cannot see), 3+
        # dots (a 4+-part name poisons whatever its folds), or a
        # non-string (a dict-shaped rename target, a number). Each
        # implies keeping the row only together with a contains hit
        # below, so the gate stays a subset of the old filter. A
        # missing top-level name is unattributable but a missing
        # target is not (skipped, never a poison), so the target
        # blank arm needs the field present: without that, every
        # plain ALTER row would keep itself through its missing
        # targets. REGEXP_INSTR, not REGEXP_LIKE (anchored at both
        # ends, so .* would stop at an embedded newline).
        blank = f"COALESCE({trimmed}, '') = ''"
        if field != "objectName":
            blank = f"({vpath} IS NOT NULL AND {blank})"
        unattributable.append(
            f"({blank} "
            f"OR REGEXP_INSTR(UPPER({path}), '[^A-Z0-9_$.]') > 0 "
            f"OR (LENGTH(UPPER({path})) - LENGTH(REPLACE(UPPER({path}), '.', ''))) >= 3 "
            f"OR TYPEOF({vpath}) NOT IN ('VARCHAR', 'NULL'))"
        )
        gate_arm, gate_arm_binds = _like_pair(f"UPPER({path})", like_contains, raw_contains)
        gate_contains.append(gate_arm)
        gate_binds.extend(gate_arm_binds)
    arms.append(f"(({' OR '.join(unattributable)}) AND ({' OR '.join(gate_contains)}))")
    binds.extend(gate_binds)
    return "(" + " OR ".join(arms) + ")", binds


def _table_meta_query(db: str, sch: str, name: str) -> _Query:
    # Spliced identifiers beside pyformat placeholders escape ``%``:
    # the connector interpolates the whole statement client-side.
    return (
        "SELECT TABLE_TYPE, CREATED, LAST_DDL, IS_DYNAMIC, IS_HYBRID, IS_ICEBERG FROM "
        f"{_quote_identifier_pyformat(db)}.INFORMATION_SCHEMA.TABLES "
        "WHERE TABLE_CATALOG = %s AND TABLE_SCHEMA = %s AND TABLE_NAME = %s",
        (db, sch, name),
    )


def _account_usage_probe_query(db: str, sch: str, name: str) -> _Query:
    return (
        "SELECT 1 FROM SNOWFLAKE.ACCOUNT_USAGE.TABLES "
        "WHERE TABLE_CATALOG = %s AND TABLE_SCHEMA = %s AND TABLE_NAME = %s "
        "AND DELETED IS NULL "
        "LIMIT 1",
        (db, sch, name),
    )


def _columns_query(meta: _TableMeta) -> _Query:
    return (
        "SELECT COLUMN_NAME, DATA_TYPE FROM "
        f"{_quote_identifier_pyformat(meta.db)}.INFORMATION_SCHEMA.COLUMNS "
        "WHERE TABLE_CATALOG = %s AND TABLE_SCHEMA = %s AND TABLE_NAME = %s "
        "ORDER BY ORDINAL_POSITION",
        (meta.db, meta.sch, meta.name),
    )


def _usage_sentinel_query(window_start: datetime, window_filter: str, source_filter: str) -> _Query:
    return (
        "SELECT DISTINCT QUERY_ID "
        f"FROM {ACCESS_HISTORY_TABLE}, "
        "LATERAL FLATTEN(BASE_OBJECTS_ACCESSED) base "
        f"WHERE {window_filter} AND {source_filter} "
        "AND (base.value:objectName::STRING = 'TRUNCATED' "
        # TRY_CAST is documented string-only, so it cannot take a
        # VARIANT path; the ::STRING cast is valid on VARIANT and
        # compares the same -1 sentinel (NULL stays NULL).
        "OR base.value:objectId::STRING = '-1' "
        "OR base.value:objectId::STRING = 'TRUNCATED' "
        "OR UPPER(base.value:objectDomain::STRING) = 'TRUNCATED') "
        "LIMIT 11",
        (window_start,),
    )


def _usage_probe_query(
    window_start: datetime,
    window_filter: str,
    source_filter: str,
    domain_filter: str,
    object_filter: str,
    spellings: list[str],
) -> _Query:
    return (
        "SELECT DISTINCT QUERY_ID "
        f"FROM {ACCESS_HISTORY_TABLE}, "
        "LATERAL FLATTEN(BASE_OBJECTS_ACCESSED) base, "
        "LATERAL FLATTEN(base.value:columns, OUTER => TRUE) col "
        f"WHERE {window_filter} AND {source_filter} "
        f"AND {domain_filter} AND {object_filter} "
        "AND (base.value:columns IS NULL "
        "OR NOT IS_ARRAY(base.value:columns) "
        "OR col.value:columnName::STRING = 'TRUNCATED' "
        "OR col.value:columnName::STRING = '' "
        # The id casts to STRING, not INT: the history can carry
        # the 'TRUNCATED' sentinel string, which ::INT rejects.
        "OR col.value:columnId::STRING IN ('-1', 'TRUNCATED') "
        "OR (col.value IS NOT NULL "
        "AND col.value:columnName::STRING IS NULL)) "
        "LIMIT 1",
        (window_start, *spellings),
    )


def _usage_aggregate_query(
    window_start: datetime,
    window_filter: str,
    source_filter: str,
    domain_filter: str,
    object_filter: str,
    spellings: list[str],
) -> _Query:
    return (
        "SELECT base.value:objectName::STRING, "
        "col.value:columnName::STRING, COUNT(DISTINCT QUERY_ID) "
        f"FROM {ACCESS_HISTORY_TABLE}, "
        "LATERAL FLATTEN(BASE_OBJECTS_ACCESSED) base, "
        "LATERAL FLATTEN(base.value:columns) col "
        f"WHERE {window_filter} AND {source_filter} "
        f"AND {domain_filter} AND {object_filter} "
        "GROUP BY base.value:objectName::STRING, "
        "col.value:columnName::STRING",
        (window_start, *spellings),
    )


def _observed_query(meta: _TableMeta, retention_start: datetime, cutoff: datetime) -> _Query:
    domain_filter, object_filter, spellings = _flatten_filters(meta)
    return (
        "SELECT DISTINCT base.value:objectName::STRING, "
        "col.value:columnName::STRING "
        f"FROM {ACCESS_HISTORY_TABLE}, "
        "LATERAL FLATTEN(BASE_OBJECTS_ACCESSED) base, "
        "LATERAL FLATTEN(base.value:columns) col "
        "WHERE QUERY_START_TIME >= %s "
        "AND QUERY_START_TIME <= %s "
        "AND EVENT_SOURCE = 'snowflake_sql' "
        f"AND {domain_filter} "
        f"AND {object_filter}",
        (retention_start, cutoff, *spellings),
    )


def _show_grants_query(meta: _TableMeta) -> _Query:
    return (
        "SHOW GRANTS ON TABLE "
        f"{_quote_identifier(meta.db)}.{_quote_identifier(meta.sch)}"
        f".{_quote_identifier(meta.name)}",
        (),
    )


def _schema_evolution_query(meta: _TableMeta) -> _Query:
    return (
        f"SHOW TABLES LIKE '{_escape_like_literal(meta.name)}' "
        f"IN SCHEMA {_quote_identifier(meta.db)}.{_quote_identifier(meta.sch)}",
        (),
    )


def _replication_databases_query(db: str) -> _Query:
    return (f"SHOW REPLICATION DATABASES LIKE '{_escape_like_literal(db)}'", ())


def _replication_groups_query() -> _Query:
    return ("SHOW REPLICATION GROUPS", ())


def _group_databases_query(kind: str, name: str) -> _Query:
    return (f"SHOW DATABASES IN {kind} GROUP {_quote_identifier(name)}", ())


def _container_times_query(kind: str, stored: tuple[str, ...]) -> _Query:
    if kind.strip().upper() == "SCHEMA":
        return (
            f"SELECT CREATED, LAST_ALTERED FROM {_quote_identifier_pyformat(stored[0])}"
            ".INFORMATION_SCHEMA.SCHEMATA "
            "WHERE SCHEMA_NAME = %s",
            (stored[1],),
        )
    return (
        f"SELECT CREATED, LAST_ALTERED FROM {_quote_identifier_pyformat(stored[0])}"
        ".INFORMATION_SCHEMA.DATABASES "
        "WHERE DATABASE_NAME = %s",
        (stored[0],),
    )


def _ddl_container_sentinel_query(lookback: datetime) -> _Query:
    return (
        "SELECT OBJECT_MODIFIED_BY_DDL "
        f"FROM {ACCESS_HISTORY_TABLE} "
        "WHERE QUERY_START_TIME >= %s AND OBJECT_MODIFIED_BY_DDL IS NOT NULL "
        "AND UPPER(OBJECT_MODIFIED_BY_DDL:objectDomain::STRING) IN ('SCHEMA','DATABASE','TRUNCATED') "
        "AND (UPPER(OBJECT_MODIFIED_BY_DDL:objectName::STRING) = 'TRUNCATED' "
        "OR OBJECT_MODIFIED_BY_DDL:objectId::STRING = '-1' "
        "OR OBJECT_MODIFIED_BY_DDL:objectId::STRING = 'TRUNCATED' "
        "OR UPPER(OBJECT_MODIFIED_BY_DDL:objectDomain::STRING) = 'TRUNCATED') "
        "LIMIT 11",
        (lookback,),
    )


def _ddl_sentinel_query(bound: datetime) -> _Query:
    return (
        "SELECT OBJECT_MODIFIED_BY_DDL "
        f"FROM {ACCESS_HISTORY_TABLE} "
        "WHERE QUERY_START_TIME >= %s AND OBJECT_MODIFIED_BY_DDL IS NOT NULL "
        "AND (UPPER(OBJECT_MODIFIED_BY_DDL:objectName::STRING) = 'TRUNCATED' "
        "OR OBJECT_MODIFIED_BY_DDL:objectId::STRING = '-1' "
        "OR OBJECT_MODIFIED_BY_DDL:objectId::STRING = 'TRUNCATED' "
        "OR UPPER(OBJECT_MODIFIED_BY_DDL:objectDomain::STRING) = 'TRUNCATED') "
        "LIMIT 11",
        (bound,),
    )


def _container_db_renders(db: str) -> list[str]:
    """LIKE-escaped contains renders of a stored database name, unfolded.

    The plain form plus the doubled-quote form (a stored quote
    renders doubled inside quotes); deduped when the name holds no
    quote. A container name filed under this database contains one
    of them: bare and quoted renderings keep the plain text, apart
    from the doubling.
    """
    plain = _escaped_like(db)
    doubled = _escaped_like(db.replace('"', '""'))
    return [plain] if doubled == plain else [plain, doubled]


def _container_db_raw_renders(db: str) -> list[str]:
    """Python-folded twin renders, or nothing when the name is ASCII.

    Same length and order as ``_container_db_renders`` when present,
    so each unfolded render pairs with its twin.
    """
    if db.isascii():
        return []
    return _container_db_renders(db.upper())


def _container_part_mismatch(path: str, domain_path: str) -> str:
    """True when a quoteless name cannot be a well-formed container name.

    A SCHEMA name is DB.SCHEMA (2 parts); a DATABASE name is one
    part (a 2-part name keys by its first part). Quoteless text has
    dots+1 parts, so the dot count decides; quoted text is kept by
    the quote arm instead.
    """
    dots = f"(LENGTH(UPPER({path})) - LENGTH(REPLACE(UPPER({path}), '.', '')))"
    return (
        f"((UPPER({domain_path}) = 'SCHEMA' AND {dots} <> 1) "
        f"OR (UPPER({domain_path}) = 'DATABASE' AND {dots} >= 2))"
    )


def _container_rows_query(retention_start: datetime, dbs: tuple[str, ...] = ()) -> _Query:
    """SCHEMA/DATABASE DDL rows, optionally narrowed to scanned databases.

    With no databases (a direct call without a scan context) this
    is today's unfiltered read. Otherwise a row is kept when some
    name field (the top-level name or a rename/swap target)
    contains a scanned database in a plausible rendering, or some
    field is unattributable: blank or NULL, a character outside
    the unquoted-identifier set (every unparseable value holds a
    quote, and the client strips Unicode whitespace the SQL trim
    cannot see), a part-count mismatch, or a present-but-unplain
    value. Those are exactly the rows the container
    index files under a scanned bucket or lists as unattributable,
    so every table sees the same rows as the unfiltered read.
    """
    # Op filter NULL handling (Snowflake semi-structured docs):
    # a MISSING operationType is SQL NULL (IS NULL TRUE); a JSON
    # null is VARIANT null (IS NULL FALSE, ::STRING is SQL
    # NULL), so without COALESCE the NOT IN would drop the row
    # server-side. COALESCE maps it to '' (not listed), so the
    # row reaches the client, which poisons on unknown operation.
    base = (
        "SELECT QUERY_START_TIME, OBJECT_MODIFIED_BY_DDL "
        f"FROM {ACCESS_HISTORY_TABLE} "
        "WHERE QUERY_START_TIME >= %s AND OBJECT_MODIFIED_BY_DDL IS NOT NULL "
        "AND UPPER(OBJECT_MODIFIED_BY_DDL:objectDomain::STRING) IN ('SCHEMA', 'DATABASE') "
        "AND (OBJECT_MODIFIED_BY_DDL:operationType IS NULL "
        "OR COALESCE(UPPER(OBJECT_MODIFIED_BY_DDL:operationType::STRING), '') "
        "NOT IN ('GRANT','REVOKE','DESCRIBE','SHOW','REFRESH','SUSPEND','RESUME'))"
    )
    if not dbs:
        return base, (retention_start,)
    fields = (
        "objectName",
        "properties:objectName",
        "properties:swapTargetName",
    )
    domain_path = "OBJECT_MODIFIED_BY_DDL:objectDomain::STRING"
    contains: list[str] = []
    binds: list[str] = []
    unattributable: list[str] = []
    for field in fields:
        vpath = f"OBJECT_MODIFIED_BY_DDL:{field}"
        path = f"{vpath}::STRING"
        trimmed = _ddl_trimmed_upper(path)
        is_top = field == "objectName"
        for db in dbs:
            renders = _container_db_renders(db)
            raws = _container_db_raw_renders(db)
            for index, render in enumerate(renders):
                raw = None if not raws else f"%{raws[index]}%"
                arm, arm_binds = _like_pair(f"UPPER({path})", f"%{render}%", raw)
                contains.append(arm)
                binds.extend(arm_binds)
        # Blank-or-NULL (a missing top-level name is
        # unattributable; a missing target is not, so the target
        # arms need the field present), a character outside the
        # unquoted-identifier set, a part-count mismatch, or a
        # present non-string. The target charset/dots arms stay
        # ungated by type: the unwrapped value
        # of a {"value": ...} target can itself be blank,
        # unparseable or part-mismatched, and reading inside the
        # wrapper would cost more arms than the docs-shape-only
        # rows it would drop. The top-level arms gate on VARCHAR
        # instead: the index never unwraps the top name, so a
        # top-level object is already kept by the non-string arm.
        # REGEXP_INSTR, not REGEXP_LIKE (anchored at both ends, so
        # .* would stop at an embedded newline).
        unplain = f"TYPEOF({vpath}) NOT IN ('VARCHAR', 'NULL')"
        charset = f"REGEXP_INSTR(UPPER({path}), '[^A-Z0-9_$.]') > 0"
        if is_top:
            charset = f"(TYPEOF({vpath}) = 'VARCHAR' AND {charset})"
            dots = (
                f"(TYPEOF({vpath}) = 'VARCHAR' AND {_container_part_mismatch(path, domain_path)})"
            )
        else:
            dots = _container_part_mismatch(path, domain_path)
        arms = f"COALESCE({trimmed}, '') = '' OR {charset} OR {dots} OR {unplain}"
        if is_top:
            unattributable.append(f"({arms})")
        else:
            unattributable.append(f"({vpath} IS NOT NULL AND ({arms}))")
    filt = f" AND (({' OR '.join(contains)}) OR ({' OR '.join(unattributable)}))"
    return base + filt, (retention_start, *binds)


def _ddl_table_rows_query(meta: _TableMeta, retention_start: datetime) -> _Query:
    name_filter, name_binds = _ddl_table_name_filter(meta)
    return (
        "SELECT QUERY_START_TIME, OBJECT_MODIFIED_BY_DDL "
        f"FROM {ACCESS_HISTORY_TABLE} "
        "WHERE QUERY_START_TIME >= %s AND OBJECT_MODIFIED_BY_DDL IS NOT NULL"
        " AND UPPER(OBJECT_MODIFIED_BY_DDL:objectDomain::STRING) = 'TABLE'"
        f" AND {name_filter}",
        (retention_start, *name_binds),
    )


def _dependency_query(meta: _TableMeta) -> _Query:
    return (
        "SELECT DISTINCT REFERENCING_DATABASE, REFERENCING_SCHEMA, "
        "REFERENCING_OBJECT_NAME, REFERENCING_OBJECT_DOMAIN "
        "FROM SNOWFLAKE.ACCOUNT_USAGE.OBJECT_DEPENDENCIES "
        "WHERE REFERENCED_DATABASE = %s AND REFERENCED_SCHEMA = %s "
        "AND REFERENCED_OBJECT_NAME = %s AND REFERENCED_OBJECT_DOMAIN = 'TABLE'",
        (meta.db, meta.sch, meta.name),
    )


def _view_text_query(meta: _TableMeta) -> _Query:
    # Exclude the INFORMATION_SCHEMA schema server-side: live Snowflake
    # lists its ~63 system views here with NULL definitions, and a
    # NULL definition counts as a dependent below (secure views hide
    # their text), so without this every column would appear consumed.
    # TABLE_SCHEMA is the stored (uppercase) schema name, so the
    # case-sensitive exclusion only drops the system schema.
    return (
        "SELECT TABLE_SCHEMA, TABLE_NAME, VIEW_DEFINITION "
        f"FROM {_quote_identifier_pyformat(meta.db)}.INFORMATION_SCHEMA.VIEWS "
        "WHERE TABLE_SCHEMA <> %s",
        ("INFORMATION_SCHEMA",),
    )
