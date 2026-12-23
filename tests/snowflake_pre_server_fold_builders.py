# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Python-folded DDL query forms, for the head-superset check.

These queries bind Python-folded values with plain ``%s`` placeholders. The
corpus differential evaluates them in each UPPER mode and asserts the current
read returns every row they return: the twin binds keep the rows only Python's
full fold conflates. Nothing here is imported by production code.
"""

from __future__ import annotations

from dataprune.adapters.snowflake.statements import (
    ACCESS_HISTORY_TABLE,
    _object_name_spellings,
)


def _pre_server_fold_escaped_like_upper(name: str) -> str:
    """A stored name for a LIKE pattern: upper-folded, wildcards escaped."""
    return name.upper().replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _pre_server_fold_ddl_table_exact_names(meta) -> list[str]:
    """Upper-folded exact forms the client treats as unattributable or ambiguous."""
    sch = meta.sch.upper()
    name = meta.name.upper()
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
_PRE_SERVER_FOLD_DDL_TRIM_CHARS = "' ' || CHAR(9) || CHAR(10) || CHAR(11) || CHAR(12) || CHAR(13)"


def _pre_server_fold_ddl_trimmed_upper(path: str) -> str:
    """Upper-folded ``::STRING`` with edge whitespace stripped."""
    return f"TRIM(UPPER({path}), {_PRE_SERVER_FOLD_DDL_TRIM_CHARS})"


def _pre_server_fold_ddl_table_name_filter(meta) -> tuple[str, list[str]]:
    """Server-side name filter for the TABLE DDL read, pre-server-fold."""
    spellings = [s.upper() for s in _object_name_spellings(meta)]
    exacts = _pre_server_fold_ddl_table_exact_names(meta)
    in_names = [*spellings, *exacts]
    placeholders = ", ".join(["%s"] * len(in_names))
    pat = _pre_server_fold_escaped_like_upper(meta.name)
    like_end = f"%.{pat}"
    like_contains = f"%{pat}%"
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
        trimmed = _pre_server_fold_ddl_trimmed_upper(path)
        arms.append(f"({trimmed} IN ({placeholders}) OR {trimmed} LIKE %s ESCAPE '\\\\')")
        binds.extend(in_names)
        binds.append(like_end)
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
        gate_contains.append(f"UPPER({path}) LIKE %s ESCAPE '\\\\'")
        gate_binds.append(like_contains)
    arms.append(f"(({' OR '.join(unattributable)}) AND ({' OR '.join(gate_contains)}))")
    binds.extend(gate_binds)
    return "(" + " OR ".join(arms) + ")", binds


def _pre_server_fold_ddl_table_rows_query(meta, retention_start):
    """The pre-server-fold TABLE DDL read."""
    name_filter, name_binds = _pre_server_fold_ddl_table_name_filter(meta)
    return (
        "SELECT QUERY_START_TIME, OBJECT_MODIFIED_BY_DDL "
        f"FROM {ACCESS_HISTORY_TABLE} "
        "WHERE QUERY_START_TIME >= %s AND OBJECT_MODIFIED_BY_DDL IS NOT NULL"
        " AND UPPER(OBJECT_MODIFIED_BY_DDL:objectDomain::STRING) = 'TABLE'"
        f" AND {name_filter}",
        (retention_start, *name_binds),
    )


def _pre_server_fold_container_db_renders(db: str) -> list[str]:
    """Upper-folded LIKE-escaped contains renders of a stored database name."""
    plain = _pre_server_fold_escaped_like_upper(db)
    doubled = _pre_server_fold_escaped_like_upper(db.replace('"', '""'))
    return [plain] if doubled == plain else [plain, doubled]


def _pre_server_fold_container_part_mismatch(path: str, domain_path: str) -> str:
    """True when a quoteless name cannot be a well-formed container name."""
    dots = f"(LENGTH(UPPER({path})) - LENGTH(REPLACE(UPPER({path}), '.', '')))"
    return (
        f"((UPPER({domain_path}) = 'SCHEMA' AND {dots} <> 1) "
        f"OR (UPPER({domain_path}) = 'DATABASE' AND {dots} >= 2))"
    )


def _pre_server_fold_container_rows_query(retention_start, dbs=()):
    """SCHEMA/DATABASE DDL rows, optionally narrowed, pre-server-fold."""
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
        trimmed = _pre_server_fold_ddl_trimmed_upper(path)
        is_top = field == "objectName"
        for db in dbs:
            for render in _pre_server_fold_container_db_renders(db):
                contains.append(f"UPPER({path}) LIKE %s ESCAPE '\\\\'")
                binds.append(f"%{render}%")
        unplain = f"TYPEOF({vpath}) NOT IN ('VARCHAR', 'NULL')"
        charset = f"REGEXP_INSTR(UPPER({path}), '[^A-Z0-9_$.]') > 0"
        if is_top:
            charset = f"(TYPEOF({vpath}) = 'VARCHAR' AND {charset})"
            dots = f"(TYPEOF({vpath}) = 'VARCHAR' AND {_pre_server_fold_container_part_mismatch(path, domain_path)})"
        else:
            dots = _pre_server_fold_container_part_mismatch(path, domain_path)
        arms = f"COALESCE({trimmed}, '') = '' OR {charset} OR {dots} OR {unplain}"
        if is_top:
            unattributable.append(f"({arms})")
        else:
            unattributable.append(f"({vpath} IS NOT NULL AND ({arms}))")
    filt = f" AND (({' OR '.join(contains)}) OR ({' OR '.join(unattributable)}))"
    return base + filt, (retention_start, *binds)
