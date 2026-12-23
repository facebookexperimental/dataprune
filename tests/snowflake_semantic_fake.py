# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Logic harness emulating snowflake.connector for adapter tests (stdlib only).

This is a LOGIC harness, not a SQL validator. Unlike the canned-row unit
fake, it answers the adapter's SQL the way Snowflake documents it, using
the bound params:
- case-sensitive string '=' / IN (default collation);
- VARIANT path access: missing key -> SQL NULL; JSON null -> VARIANT null
  (IS NULL is FALSE for it); ':' on a non-object -> SQL NULL;
- FLATTEN: arrays -> elements, objects -> values, scalars/JSON null/SQL NULL
  -> zero rows; OUTER => TRUE emits one all-NULL row for zero-row expansions;
- ACCOUNT_USAGE latency: rows newer than now-latency_hours are invisible,
  while INFORMATION_SCHEMA (CREATED/LAST_DDL) stays real time;
- UPPER()/LIKE filters in the SQL text are evaluated against the rows,
  honoring the SQL's ESCAPE clause; the ``upper_mode`` scenario key
  selects the full mapping (default) or the simple mapping, which
  keeps multi-character folds (``ß``, ``ﬁ``, ``ŉ``) as they are;
- SHOW TABLES: no ESCAPE clause in the documented grammar and '\\' starts an
  escape in single-quoted literals, so strict mode raises a syntax error;
- INFORMATION_SCHEMA.VIEWS answers include the database's
  INFORMATION_SCHEMA system views (NULL definitions); a
  TABLE_SCHEMA <> %s filter excludes them;
- ``check_sql_functions`` rejects unknown functions and TRY_CAST on
  non-strings (allowlist gate; the emulator itself does not type-check);
- the ``grants`` scenario key parameterizes SHOW GRANTS (default: one
  OWNERSHIP row), so database roles and partial visibility are exercisable;
- ``last_ddl_null`` serves a NULL LAST_DDL (docs: stays NULL until a DDL
  operation executes);
- the ``replication`` key serves SHOW REPLICATION DATABASES rows
  ([account_name, name, is_primary], default none; optional 4th/5th
  fields override the locator and organization), ``replication_groups``
  / ``failover_groups`` serve the group listings (optional 5th/6th
  fields override the locator and organization; optional 7th
  field overrides object_types, default "DATABASES"),
  and ``group_members``
  maps a group name to its database names;
- the ``session`` key answers the CURRENT_ACCOUNT_NAME() /
  CURRENT_ACCOUNT() / CURRENT_ORGANIZATION_NAME() identity read
  (default: my_account1 / XY12345 / myorg, doc-shaped);
- the ``server_now`` key answers SELECT CURRENT_TIMESTAMP(): a
  datetime served as-is, an ISO string parsed to one, or any other
  value as-is (garbage for the unreadable-clock tests); otherwise
  the client clock as the product sees it, plus the
  ``server_skew_minutes`` offset (default zero). The default reads
  through the product's own datetime binding, so the pinned-clock
  fixtures and the moved-clock CI job move the fake and the
  product together (no skew by default).
- an unqualified ``INFORMATION_SCHEMA.`` reference fails like live
  Snowflake with no current database ("This session does not have a
  current database..."); every adapter query must qualify it.
- the ``containers`` key serves the container CREATED lookups:
  {"SCHEMA:<DB>.<SCH>": created_days_ago, "DATABASE:<DB>":
  created_days_ago} (stored forms, exact match; an ISO timestamp
  string is also accepted; a list means several rows, e.g.
  case-variant containers). The ``container_last_altered`` key
  serves the container LAST_ALTERED lookups the same way
  (default CREATED; absent with CREATED absent means the row
  exists with CREATED unknown and LAST_ALTERED 400d old for a
  scenario table's own exact containers only — any other
  container name returns no row).
Every server-side predicate the adapter adds is emulated here, with
a doc-cited note on its NULL and case behavior. Sentinel probes are
canned: the scenario lists the rows that hit; the scoped probe
additionally emulates the domain filter and the time window for
rows that carry timestamps (timeless rows count as inside).
Known limits:
semantics key off SQL substrings, so a wrong literal or param order
that keeps the trigger text still passes; the sqlglot check in
test_adapter_sql_parses_as_snowflake is syntax only. Role visibility
and warehouse/session context are not modeled: every read
succeeds as if the role saw it and a warehouse were active. A live
smoke scan per release is the only end-to-end SQL validation.
Scenario JSON comes from $FAKE_SF_SCENARIO; SHOW strictness from
$FAKE_SF_SHOW_STRICT; SQL is logged to $FAKE_SF_LOG.
"""

from __future__ import annotations

import datetime as _dt
import json
import os
import re
import threading

from dataprune.core import clock as _product_clock

# Representative subset of the ~63 INFORMATION_SCHEMA system views
# every database lists in INFORMATION_SCHEMA.VIEWS (all with NULL
# definitions, like live Snowflake). The roster varies by version;
# the count is not load-bearing, their presence is.
_INFORMATION_SCHEMA_SYSTEM_VIEWS = (
    "COLUMNS",
    "DOMAINS",
    "KEY_COLUMN_USAGE",
    "PARAMETERS",
    "REFERENTIAL_CONSTRAINTS",
    "ROUTINES",
    "SCHEMATA",
    "STATISTICS",
    "TABLES",
    "TABLE_CONSTRAINTS",
    "VIEWS",
)


class Error(Exception):
    def __init__(self, msg=None, errno=None, sqlstate=None, sfqid=None, **kwargs):
        self.errno = errno if errno is not None else -1
        self.sqlstate = sqlstate
        self.sfqid = sfqid
        self.raw_msg = msg or ""
        code = f"{self.errno:06d}" if isinstance(self.errno, int) and self.errno >= 0 else "------"
        state = f" ({sqlstate})" if sqlstate else ""
        self.msg = f"{code}{state}: {self.raw_msg}" if self.raw_msg else ""
        super().__init__(self.msg)

    def __str__(self):
        return self.msg


class InterfaceError(Error):
    pass


class DatabaseError(Error):
    pass


class ProgrammingError(DatabaseError):
    pass


class OperationalError(DatabaseError):
    pass


paramstyle = "pyformat"
apilevel = "2.0"
_MISSING = object()  # SQL NULL
_STATS = {"connects": 0, "closes": 0}


def _scenario() -> dict:
    path = os.environ.get("FAKE_SF_SCENARIO")
    if not path:
        return {}
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


# Serializes the shared test-only state below (log file, _STATS, closed
# cursors). Cursors are per-call and the scenario dict is read-only, so
# concurrent warehouse reads are otherwise independent.
_LOCK = threading.Lock()


def _log(line: str) -> None:
    path = os.environ.get("FAKE_SF_LOG")
    if path:
        with _LOCK, open(path, "a", encoding="utf-8") as fh:
            fh.write(line.replace("\n", " ") + "\n")


def _make_error(spec: dict):
    cls = {
        "DatabaseError": DatabaseError,
        "ProgrammingError": ProgrammingError,
        "OperationalError": OperationalError,
        "InterfaceError": InterfaceError,
    }[spec.get("type", "DatabaseError")]
    return cls(msg=spec.get("msg"), errno=spec.get("errno"), sqlstate=spec.get("sqlstate"))


def _path(v, key):
    """v:key -> value, VARIANT null (None), or _MISSING (SQL NULL)."""
    if v is _MISSING or not isinstance(v, dict):
        return _MISSING
    if key not in v:
        return _MISSING
    return v[key]  # may be None == VARIANT null


def _as_str(v):
    """::STRING; VARIANT null and SQL NULL both cast to SQL NULL."""
    if v is _MISSING or v is None:
        return _MISSING
    if isinstance(v, str):
        return v
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return str(v)
    return json.dumps(v, separators=(",", ":"))


def _as_int(v):
    if v is _MISSING or v is None:
        return _MISSING
    if isinstance(v, bool):
        raise ProgrammingError(
            msg="Boolean value is not recognized as number", errno=100037, sqlstate="22018"
        )
    if isinstance(v, (int, float)):
        return int(v)
    try:
        return int(str(v).strip())
    except ValueError:
        raise ProgrammingError(
            msg=f"Numeric value '{v}' is not recognized", errno=100038, sqlstate="22018"
        )


def _flatten(v, outer=False):
    if isinstance(v, list):
        out = list(v)
    elif isinstance(v, dict):
        out = list(v.values())
    else:
        out = []
    if not out and outer:
        return [_MISSING]
    return out


def _eq(a, b):
    """SQL '=' with 3-valued logic: None means UNKNOWN."""
    if a is _MISSING or b is _MISSING:
        return None
    return a == b


def _escape_char_from_sql(sql: str) -> str:
    """The LIKE ESCAPE character the SQL declares (default backslash).

    The adapter always emits ``ESCAPE '\\\\'``; the default only covers
    hypothetical SQL without a clause. A multi-character escape is
    invalid on Snowflake, so it fails here too.
    """
    match = re.search(r"ESCAPE\s+'((?:[^']|'')*)'", sql, re.IGNORECASE)
    if match is None:
        return "\\"
    char = match.group(1).replace("''", "'").replace("\\\\", "\\")
    if len(char) != 1:
        raise ProgrammingError(msg="emulator: ESCAPE must be a single character.")
    return char


def _bind_roles(sql, rest, mode, skip=1):
    """Split name-filter binds into (like_patterns, exact_names) by SQL position.

    Binds fill the SQL's ``%s`` slots in order (after the ``skip``
    leading time bounds: one window bound or cutoff, two for the
    observed read's lower and upper bounds): a bind inside an
    ``IN (...)`` group is an exact name, anything else fills a
    LIKE. Positional, not shape-based, so exact names starting with
    ``%`` or ``_`` never misclassify as patterns. A bind wrapped in
    ``UPPER(...)`` is folded with the scenario's server mapping; an
    unwrapped bind arrives already folded. Shared by the DDL and
    FLATTEN reads, whose name filters have the same shape.
    """
    slots = [m.start() for m in re.finditer("%s", sql)]
    in_item = r"(?:UPPER\(%s\)|%s)"
    in_spans = [
        (m.start(), m.end()) for m in re.finditer(rf"IN \({in_item}(?:, {in_item})*\)", sql)
    ]
    likes = []
    exacts = set()
    for pos, bind in zip(slots[skip:], rest):
        folded = (
            _server_upper(bind, mode)
            if isinstance(bind, str) and sql[max(0, pos - 6) : pos] == "UPPER("
            else bind
        )
        if any(start <= pos < end for start, end in in_spans):
            exacts.add(folded)
        else:
            likes.append(folded)
    return likes, exacts


# Whitespace the narrowed DDL read's TRIM strips (statements.py
# _DDL_TRIM_CHARS): space plus tab, LF, VT, FF and CR.
_DDL_TRIM_WS = " \t\n\x0b\x0c\r"


# A character outside the unquoted-identifier set, as the narrowed
# DDL reads' REGEXP_INSTR arm tests it on upper-folded text.
_NON_IDENTIFIER_RE = re.compile(r"[^A-Z0-9_$.]")


def _upper_mode(sc) -> str:
    """The scenario's server UPPER mapping: "full" or "simple".

    The full mapping is Python's ``str.upper()``; the simple mapping
    keeps characters whose full fold is multi-character (``ß``,
    ``ﬁ``, ``ŉ``) as they are, modelling a server UPPER that uses
    the Unicode simple uppercase mapping.
    """
    mode = sc.get("upper_mode", "full")
    if mode not in ("full", "simple"):
        raise ProgrammingError(
            msg=f"emulator: unknown upper_mode {mode!r}",
            errno=1003,
            sqlstate="42000",
        )
    return mode


def _server_upper(text: str, mode: str) -> str:
    """Snowflake UPPER under the scenario's case mapping."""
    if mode == "full":
        return text.upper()
    out = []
    for char in text:
        folded = char.upper()
        out.append(folded if len(folded) == 1 else char)
    return "".join(out)


def _typeof(value):
    """Snowflake TYPEOF for a raw VARIANT value.

    A JSON null is ``'NULL_VALUE'`` (``'NULL'`` never occurs); a
    missing path is SQL NULL, modelled as None.
    """
    if value is _MISSING:
        return None
    if value is None:
        return "NULL_VALUE"
    if isinstance(value, str):
        return "VARCHAR"
    if isinstance(value, bool):
        return "BOOLEAN"
    if isinstance(value, int):
        return "INTEGER"
    if isinstance(value, float):
        return "FLOAT"
    if isinstance(value, dict):
        return "OBJECT"
    return "ARRAY"


def _table_gate_u(index, raw_value, text, mode):
    """True when one TABLE name field keeps its row through the gate.

    Mirrors the TABLE keep-gate's per-field arms: blank-or-NULL, a
    character outside the unquoted-identifier set, 3+ dots, or a
    non-string. A missing top-level name counts; a missing target
    does not (the client skips it, so it never poisons). ``index``
    0 is the top-level name; 1 and 2 are the rename/swap targets.
    """
    if raw_value is _MISSING:
        return index == 0
    if raw_value is None:
        return True
    if text.strip(_DDL_TRIM_WS) == "":
        return True
    if _NON_IDENTIFIER_RE.search(_server_upper(text, mode)) or text.count(".") >= 3:
        return True
    return _typeof(raw_value) not in ("VARCHAR", "NULL_VALUE")


def _container_unattributable(raw, texts, dom, mode):
    """True when a container row's name fields keep it server-side.

    Mirrors the filtered container read's keep arms: blank-or-NULL
    text, a character outside the unquoted-identifier set, a
    part-count mismatch for the row's domain (a SCHEMA name is
    2-part, a DATABASE name at most 2-part), or a present
    non-string. A missing target keeps nothing; the top-level
    charset/dots arms gate on strings (a top-level object is
    already kept as a non-string) while the target arms stay
    ungated, since an unwrapped ``{"value": ...}`` target can
    itself be blank, unparseable or part-mismatched.
    """
    for index, (v, t) in enumerate(zip(raw, texts)):
        is_top = index == 0
        type_of = _typeof(v)
        if v is _MISSING:
            if is_top:
                return True
            continue
        s = "" if t is _MISSING else t
        if s.strip(_DDL_TRIM_WS) == "":
            return True
        if type_of == "VARCHAR" or not is_top:
            if _NON_IDENTIFIER_RE.search(_server_upper(s, mode)):
                return True
            dots = s.count(".")
            if (dom == "SCHEMA" and dots != 1) or (dom == "DATABASE" and dots >= 2):
                return True
        if type_of not in ("VARCHAR", "NULL_VALUE"):
            return True
    return False


def _ddl_like_trimmed(sql):
    """Per LIKE-slot trimmed flag, in slot order, from each arm's LHS.

    A LIKE over ``TRIM(UPPER(...))`` (the narrowed anchored arm)
    compares trimmed text; a LIKE over bare ``UPPER(...)`` (the old
    contains arm, the keep-gate's contains) compares untrimmed.
    Read from the SQL, not the binds, so odd stored names never
    misclassify. The TRIM character list is matched exactly, so the
    match can never span arm boundaries into a later LIKE.
    """
    chars = (
        r"' ' \|\| CHAR\(9\) \|\| CHAR\(10\) \|\| "
        r"CHAR\(11\) \|\| CHAR\(12\) \|\| CHAR\(13\)"
    )
    out = []
    for match in re.finditer(
        r"(TRIM\(UPPER\(OBJECT_MODIFIED_BY_DDL:[A-Za-z:]+::STRING\), " + chars + r"\)"
        r"|UPPER\(OBJECT_MODIFIED_BY_DDL:[A-Za-z:]+::STRING\)) LIKE (?:UPPER\(%s\)|%s)",
        sql,
    ):
        out.append(match.group(1).startswith("TRIM("))
    return out


def _like_to_regex(pattern: str, escape: str = "\\"):
    """LIKE pattern compiled against an upper-cased value."""
    out = []
    i, n = 0, len(pattern)
    while i < n:
        ch = pattern[i]
        if ch == escape and i + 1 < n:
            out.append(re.escape(pattern[i + 1]))
            i += 2
        elif ch == "%":
            out.append(".*")
            i += 1
        elif ch == "_":
            out.append(".")
            i += 1
        else:
            out.append(re.escape(ch))
            i += 1
    return re.compile("".join(out) + "$")


def _or(*vals):
    if any(v is True for v in vals):
        return True
    if any(v is None for v in vals):
        return None
    return False


# Function gate: this harness emulates documented behavior, so it also
# rejects misuse it can check statically. Every function the adapter or
# seed emits must be allowlisted here; anything else (a typo, a
# nonexistent function, a TRY_ on a non-string) raises the compilation
# error Snowflake would give, failing CI instead of a live scan.
_SQL_KEYWORDS = frozenset(
    {
        "SELECT",
        "FROM",
        "WHERE",
        "AND",
        "OR",
        "NOT",
        "IN",
        "LIKE",
        "IS",
        "NULL",
        "BETWEEN",
        "CASE",
        "WHEN",
        "THEN",
        "ELSE",
        "END",
        "EXISTS",
        "DISTINCT",
        "ALL",
        "AS",
        "ON",
        "JOIN",
        "INNER",
        "OUTER",
        "LEFT",
        "RIGHT",
        "FULL",
        "CROSS",
        "NATURAL",
        "GROUP",
        "ORDER",
        "BY",
        "LIMIT",
        "ASC",
        "DESC",
        "UNION",
        "WITH",
        "VALUES",
        "TABLE",
        "INTO",
        "SET",
        "ESCAPE",
        "EXTRACT",
        "OVER",
        "PARTITION",
        "HAVING",
    }
)

# DDL type names take parens (NUMBER(10,2)) without being functions.
_SQL_TYPE_NAMES = frozenset(
    {
        "NUMBER",
        "NUMERIC",
        "DECIMAL",
        "VARCHAR",
        "CHAR",
        "CHARACTER",
        "TEXT",
        "STRING",
        "DATE",
        "TIME",
        "TIMESTAMP",
        "TIMESTAMP_NTZ",
        "TIMESTAMP_LTZ",
        "TIMESTAMP_TZ",
        "FLOAT",
        "DOUBLE",
        "REAL",
        "INT",
        "INTEGER",
        "BIGINT",
        "SMALLINT",
        "BOOLEAN",
        "BOOL",
        "VARIANT",
        "OBJECT",
        "ARRAY",
        "BINARY",
        "VARBINARY",
        "GEOGRAPHY",
        "GEOMETRY",
    }
)

_KNOWN_FUNCTIONS = frozenset(
    {
        "UPPER",
        "LOWER",
        "COUNT",
        "AVG",
        "SUM",
        "MIN",
        "MAX",
        "DATEADD",
        "DATEDIFF",
        "DATE_TRUNC",
        "CURRENT_TIMESTAMP",
        "CURRENT_DATE",
        "CURRENT_TIME",
        "CURRENT_ACCOUNT_NAME",
        "CURRENT_ACCOUNT",
        "CURRENT_ORGANIZATION_NAME",
        "FLATTEN",
        "IS_ARRAY",
        "IS_OBJECT",
        "TYPEOF",
        "COALESCE",
        "NULLIF",
        "IFF",
        "LENGTH",
        "LEN",
        "TRIM",
        "LTRIM",
        "RTRIM",
        "CONCAT",
        "POSITION",
        "REGEXP_INSTR",
        "REPLACE",
        "CAST",
        "TO_VARCHAR",
        "TO_NUMBER",
        "TO_DATE",
        "TO_TIMESTAMP",
        "GET",
        "GET_PATH",
        "PARSE_JSON",
        "ARRAY_SIZE",
        "OBJECT_KEYS",
        "ZEROIFNULL",
        "NULLIFZERO",
        "GREATEST",
        "LEAST",
        "ROW_NUMBER",
        "RANK",
        "DENSE_RANK",
    }
)

# TRY_CAST targets per the docs (VARCHAR/NUMBER/DOUBLE/BOOLEAN/DATE
# plus synonyms); the source must be a string expression.
_TRY_TARGETS = frozenset(
    {
        "VARCHAR",
        "CHAR",
        "CHARACTER",
        "STRING",
        "TEXT",
        "NUMBER",
        "NUMERIC",
        "DECIMAL",
        "INT",
        "INTEGER",
        "BIGINT",
        "SMALLINT",
        "DOUBLE",
        "FLOAT",
        "REAL",
        "BOOLEAN",
        "BOOL",
        "DATE",
    }
)

_STRING_FUNCTIONS = frozenset(
    {"UPPER", "LOWER", "TRIM", "LTRIM", "RTRIM", "CONCAT", "TO_VARCHAR", "COALESCE"}
)

_CAST_TARGETS = _SQL_TYPE_NAMES


def _strip_quoted(sql: str) -> str:
    """SQL with string literals and quoted identifiers blanked."""
    out = re.sub(r"'(?:[^']|'')*'", "''", sql)
    return re.sub(r'"(?:[^"]|"")*"', '""', out)


def check_sql_functions(sql: str) -> None:
    """Reject unknown functions and non-string TRY_ arguments.

    Raises ProgrammingError mirroring Snowflake's compilation errors
    (002023 unknown function; 001044 bad TRY_CAST use). Shared by the
    fake's execute path and the sqlglot validity tests so adapter and
    seed SQL are both gated.
    """
    bare = _strip_quoted(sql)
    # `TABLE [IF NOT EXISTS] name (...)` / `INTO name (...)` are DDL
    # column lists, not calls.
    ddl_spans = [
        match.span()
        for match in re.finditer(
            r"\bTABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?[^\s()\",]+(?:\s*\.\s*[^\s()\",]+)*\s*\("
            r"|\bINTO\s+[^\s()\",]+(?:\s*\.\s*[^\s()\",]+)*\s*\(",
            bare,
        )
    ]

    def _in_ddl(pos: int) -> bool:
        return any(start <= pos < end for start, end in ddl_spans)

    for match in re.finditer(r"([A-Za-z_][A-Za-z0-9_]*)\s*\(", bare):
        if _in_ddl(match.start()):
            continue
        name = match.group(1).upper()
        if name in _SQL_KEYWORDS or name in _SQL_TYPE_NAMES:
            continue
        if name in ("TRY_CAST", "TRY_TO_NUMBER", "TRY_TO_DATE", "TRY_TO_TIMESTAMP"):
            _check_try_call(sql, match)
            continue
        if name not in _KNOWN_FUNCTIONS:
            raise ProgrammingError(
                msg=f"SQL compilation error:\nUnknown function {match.group(1).upper()}",
                errno=2023,
                sqlstate="42000",
            )
    for match in re.finditer(r"::\s*([A-Za-z_][A-Za-z0-9_]*)", bare):
        if match.group(1).upper() not in _CAST_TARGETS:
            raise ProgrammingError(
                msg=f"SQL compilation error:\nUnknown data type {match.group(1).upper()}",
                errno=1003,
                sqlstate="42000",
            )


# SHOW families the adapter emits, as regex templates of the
# documented grammar (SHOW is string-built, so a keyword or quoting
# slip would otherwise pass silently: sqlglot treats most SHOWs as
# opaque Commands, and only SHOW TABLES parses structurally).
_QUOTED_IDENT = r'"(?:[^"]|"")*"'
_SHOW_TEMPLATES = (
    (
        "SHOW GRANTS ON TABLE",
        rf"SHOW GRANTS ON TABLE {_QUOTED_IDENT}\.{_QUOTED_IDENT}\.{_QUOTED_IDENT}",
    ),
    ("SHOW REPLICATION DATABASES LIKE", r"SHOW REPLICATION DATABASES LIKE '(?:[^']|'')*'"),
    ("SHOW REPLICATION GROUPS", r"SHOW REPLICATION GROUPS"),
    ("SHOW FAILOVER GROUPS", r"SHOW FAILOVER GROUPS"),
    ("SHOW DATABASES IN", rf"SHOW DATABASES IN (?:REPLICATION|FAILOVER) GROUP {_QUOTED_IDENT}"),
)


def _check_show_quotes(sql: str) -> None:
    """Unterminated-quote check for a SHOW statement.

    Snowflake doubles quotes ('' / "") and escapes inside
    single-quoted literals with a backslash; a doubled quote is not
    a terminator.
    """
    i = 0
    while i < len(sql):
        ch = sql[i]
        if ch == "'":
            i += 1
            closed = False
            while i < len(sql):
                if sql[i] == "\\" and i + 1 < len(sql):
                    i += 2
                    continue
                if sql[i] == "'":
                    if i + 1 < len(sql) and sql[i + 1] == "'":
                        i += 2
                        continue
                    closed = True
                    i += 1
                    break
                i += 1
            if not closed:
                raise ProgrammingError(
                    msg="SQL compilation error:\nunterminated quoted string",
                    errno=1003,
                    sqlstate="42000",
                )
        elif ch == '"':
            i += 1
            closed = False
            while i < len(sql):
                if sql[i] == '"':
                    if i + 1 < len(sql) and sql[i + 1] == '"':
                        i += 2
                        continue
                    closed = True
                    i += 1
                    break
                i += 1
            if not closed:
                raise ProgrammingError(
                    msg="SQL compilation error:\nunterminated quoted identifier",
                    errno=1003,
                    sqlstate="42000",
                )
        else:
            i += 1


def check_show_statements(sql: str) -> None:
    """Validate a SHOW statement against its family's template.

    No-op for non-SHOW SQL. SHOW TABLES is structure-checked by
    sqlglot's parse_one in the parse test; the other families get
    an exact regex template here, plus the quote check above.
    Raises ProgrammingError mirroring Snowflake's compilation
    errors (001003).
    """
    stripped = sql.strip()
    if not stripped.upper().startswith("SHOW "):
        return
    _check_show_quotes(stripped)
    if stripped.startswith("SHOW TABLES"):
        return
    for _family, template in _SHOW_TEMPLATES:
        if re.fullmatch(template, stripped):
            return
    raise ProgrammingError(
        msg=f"SQL compilation error:\nSHOW statement does not match its family's grammar: {sql}",
        errno=1003,
        sqlstate="42000",
    )


def _check_try_call(sql: str, match: re.Match[str]) -> None:
    """A TRY_ call takes a string expression and a documented target."""
    rest = sql[match.end() :]
    arg = re.match(r"\s*(.+?)\s+AS\s+([A-Za-z_][A-Za-z0-9_]*)\s*\)", rest, re.DOTALL)
    if arg is None:
        raise ProgrammingError(
            msg="SQL compilation error:\nmalformed TRY_ call",
            errno=1003,
            sqlstate="42000",
        )
    source, target = arg.group(1), arg.group(2).upper()
    if target not in _TRY_TARGETS:
        raise ProgrammingError(
            msg=f"SQL compilation error:\nTRY_ target {target} is not supported",
            errno=1044,
            sqlstate="42P13",
        )
    text = _strip_quoted(source).strip().upper()
    string_ok = (
        not text
        or text == "''"
        or "::STRING" in text
        or "::VARCHAR" in text
        or "::TEXT" in text
        or any(text.startswith(fn + "(") or text.startswith(fn + " ") for fn in _STRING_FUNCTIONS)
    )
    if not string_ok:
        raise ProgrammingError(
            msg="SQL compilation error:\nFunction TRY_CAST cannot be used with "
            "arguments of types VARIANT and NUMBER(38,0)",
            errno=1044,
            sqlstate="42P13",
        )


def _and(*vals):
    if any(v is False for v in vals):
        return False
    if any(v is None for v in vals):
        return None
    return True


def _format_pyformat_param(value) -> str:
    if value is None:
        return "NULL"
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, _dt.datetime):
        return "'" + value.strftime("%Y-%m-%d %H:%M:%S") + "'"
    if isinstance(value, _dt.date):
        return "'" + value.isoformat() + "'"
    return "'" + str(value).replace("\\", "\\\\").replace("'", "\\'") + "'"


def _interpolate_pyformat(sql: str, params) -> str:
    """Client-side pyformat interpolation, as the real connector does it.

    The server (and a strict cancel) sees this text, never the %s
    template. This fake's quoting only needs to be self-consistent
    (a cancel compares against this same output), not byte-identical
    to the connector's converter.
    """
    if not params:
        return sql
    parts = sql.split("%s")
    out = [parts[0]]
    for index, value in enumerate(params):
        out.append(_format_pyformat_param(value))
        out.append(parts[index + 1])
    return "".join(out)


class Cursor:
    def __init__(self, conn: Connection) -> None:
        self._conn = conn
        self._rows: list[tuple] = []
        self.description = None

    def _preprocess_pyformat_query(self, sql, params=None):
        return _interpolate_pyformat(sql, params)

    def execute(self, sql, params=None):
        sc = self._conn.scenario
        check_sql_functions(sql)
        check_show_statements(sql)
        # The driver interpolates pyformat params client-side.
        if params:
            try:
                sql % tuple(params)
            except (TypeError, ValueError) as exc:
                raise ProgrammingError(
                    msg=f"SQL compilation error:\npyformat mismatch for {sql!r}: {exc}",
                    errno=1003,
                    sqlstate="42000",
                ) from exc
        _log(f"SQL {sql} PARAMS {params!r}")
        self._conn.executed.append((sql, params))
        for marker, spec in (sc.get("raise_on") or {}).items():
            if marker in sql:
                raise _make_error(spec)
        self.description = None
        self._rows = self._dispatch(sql, tuple(params or ()), sc)
        return self

    # -- helpers -----------------------------------------------------------
    def _now(self):
        # One epoch per connection: the real catalog stores
        # timestamps, so repeated reads return identical values
        # (a per-read now would make every re-read look changed).
        return self._conn._epoch

    def _visible_history(self, sc):
        now = self._now()
        lat = _dt.timedelta(hours=float(sc.get("latency_hours", 0)))
        out = []
        for start, row in self._all_history(sc, now):
            if start > now - lat:
                continue
            out.append((start, row))
        return out

    def _all_history(self, sc, now):
        # Unfiltered workload: INFORMATION_SCHEMA is real-time, so LAST_DDL
        # reflects DDL that ACCESS_HISTORY latency still hides.
        out = []
        for row in sc.get("access_history", []):
            start = now - _dt.timedelta(days=float(row.get("days_ago", 0)))
            out.append((start, row))
        return out

    def _last_ddl(self, sc, tdb, tsch, tname, now, created):
        # LAST_DDL is the newest DDL touching the table (docs: last
        # modification time), else CREATED. Explicit scenario keys win.
        t = (sc.get("tables") or {}).get(f"{tdb}\x1f{tsch}\x1f{tname}") or (
            sc.get("tables") or {}
        ).get(f"{tdb}.{tsch}.{tname}")
        if t is not None and t.get("last_ddl_null"):
            # Docs: LAST_DDL stays NULL until a DDL operation executes.
            return None
        if t is not None and t.get("last_ddl_days_ago") is not None:
            return now - _dt.timedelta(days=float(t["last_ddl_days_ago"]))
        newest = None
        for start, row in self._all_history(sc, now):
            ddl = row.get("ddl")
            if not isinstance(ddl, dict):
                continue
            oname = str(ddl.get("objectName") or "")
            if oname.split(".")[-1].upper() != tname.upper():
                continue
            if newest is None or start > newest:
                newest = start
        return newest if newest is not None else created

    def _table(self, sc, db, sch, name):
        return (sc.get("tables") or {}).get(f"{db}\x1f{sch}\x1f{name}") or (
            sc.get("tables") or {}
        ).get(f"{db}.{sch}.{name}")

    def _scenario_container_keys(self, sc):
        """Exact containers of the scenario's tables, as lookup keys.

        Each ``tables`` key names a table: the ``\\x1f`` form carries
        the stored parts exactly (a dotted stored name stays one
        part); the dotted form is split only when it has exactly
        three parts. A container key is ("SCHEMA", "DB.SCH") or
        ("DATABASE", "DB").
        """
        keys = set()
        for table_key in sc.get("tables") or {}:
            if "\x1f" in table_key:
                parts = table_key.split("\x1f")
                if len(parts) != 3:
                    continue
                db, sch = parts[0], parts[1]
            elif table_key.count(".") == 2:
                db, sch, _name = table_key.split(".")
            else:
                continue
            keys.add(("SCHEMA", f"{db}.{sch}"))
            keys.add(("DATABASE", db))
        return keys

    def _container_times_rows(self, created_raw, last_raw, now, is_own=True):
        """(CREATED, LAST_ALTERED) rows for a container lookup.

        LAST_ALTERED defaults to CREATED (an unaltered container);
        when neither is set, the row exists with CREATED unknown
        and LAST_ALTERED old (400d) for a scenario table's own
        exact container only, so the lag check passes and rule 1
        does not verify. Any other container name returns no row.
        Explicitly configured rows are served for any container;
        only the default is restricted.
        """
        if created_raw is None and last_raw is None and not is_own:
            return []
        if created_raw is None and last_raw is None:
            last_raw = 400
        if isinstance(created_raw, list):
            if isinstance(last_raw, list):
                return [
                    (self._created_value(c, now), self._created_value(la, now))
                    for c, la in zip(created_raw, last_raw)
                ]
            return [
                (self._created_value(c, now), self._created_value(last_raw, now))
                for c in created_raw
            ]
        return [(self._created_value(created_raw, now), self._created_value(last_raw, now))]

    def _created_value(self, value, now):
        """A ``containers`` entry as a datetime: days-ago, ISO, or as-is."""
        if isinstance(value, (int, float)):
            return now - _dt.timedelta(days=float(value))
        if isinstance(value, str):
            return _dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
        return value

    # -- dispatch ----------------------------------------------------------
    def _dispatch(self, sql: str, p: tuple, sc: dict) -> list[tuple]:
        now = self._now()
        # The session has no current database: an unqualified
        # INFORMATION_SCHEMA reference fails on live Snowflake.
        if re.search(r"(?<![\w\".])INFORMATION_SCHEMA\.", sql):
            raise ProgrammingError(
                msg="This session does not have a current database. "
                "Call 'USE DATABASE', or use a fully-qualified name.",
                errno=2003,
                sqlstate="02000",
            )
        if sql.startswith("ALTER SESSION"):
            return []
        if sql.startswith("USE SECONDARY ROLES"):
            return []
        if sql.startswith("SHOW GRANTS"):
            m = re.search(
                r"ON TABLE \"((?:[^\"]|\"\")*)\"\.\"((?:[^\"]|\"\")*)\"\.\"((?:[^\"]|\"\")*)\"", sql
            )
            db, sch, name = (g.replace('""', '"') for g in m.groups())
            self.description = [
                (c,)
                for c in (
                    "created_on",
                    "privilege",
                    "granted_on",
                    "name",
                    "granted_to",
                    "grantee_name",
                    "grant_option",
                    "granted_by",
                )
            ]
            if "grants" in sc:
                # Explicit SHOW GRANTS rows: [privilege, granted_to,
                # grantee_name] per row, replacing the default answer.
                return [
                    (None, g[0], "TABLE", name, g[1], g[2], False, "SYSADMIN") for g in sc["grants"]
                ]
            t = self._table(sc, db, sch, name)
            if t is None:
                return []
            rows = [(None, "OWNERSHIP", "TABLE", name, "ROLE", "SYSADMIN", False, "SYSADMIN")]
            if t.get("shared_out"):
                rows.append(
                    (None, "SELECT", "TABLE", name, "SHARE", "ANALYTICS_SHARE", False, "SYSADMIN")
                )
            return rows
        if sql.startswith("SHOW TABLES"):
            if "ESCAPE" in sql.upper():
                raise ProgrammingError(
                    msg="SQL compilation error:\nsyntax error line 1 at position 0 unexpected 'ESCAPE'.",
                    errno=1003,
                    sqlstate="42000",
                )
            if os.environ.get("FAKE_SF_SHOW_STRICT") == "1" and "LIKE" not in sql.upper():
                raise ProgrammingError(
                    msg="emulator: strict mode requires a LIKE-narrowed SHOW TABLES.",
                    errno=1003,
                    sqlstate="42000",
                )
            m = re.search(r"IN SCHEMA \"((?:[^\"]|\"\")*)\"\.\"((?:[^\"]|\"\")*)\"", sql)
            db, sch = (g.replace('""', '"') for g in m.groups())
            self.description = [
                (c,)
                for c in (
                    "created_on",
                    "name",
                    "kind",
                    "database_name",
                    "schema_name",
                    "is_hybrid",
                    "is_iceberg",
                    "enable_schema_evolution",
                )
            ]
            rows = []
            for key, t in (sc.get("tables") or {}).items():
                tdb, tsch, tname = key.split("\x1f") if "\x1f" in key else key.split(".")
                if (tdb, tsch) == (db, sch) and t.get("type", "BASE TABLE") == "BASE TABLE":
                    rows.append(
                        (
                            None,
                            tname,
                            "TABLE",
                            tdb,
                            tsch,
                            "Y" if t.get("is_hybrid") else "N",
                            "Y" if t.get("is_iceberg") else "N",
                            "Y" if t.get("evolution") else "N",
                        )
                    )
            return rows
        if sql.startswith("SELECT CURRENT_ACCOUNT_NAME()"):
            self.description = [
                ("CURRENT_ACCOUNT_NAME()",),
                ("CURRENT_ACCOUNT()",),
                ("CURRENT_ORGANIZATION_NAME()",),
            ]
            sess = sc.get("session", {})
            # Doc-shaped default: lowercase name and org, name !=
            # locator, so name/locator/org handling stay distinguishable.
            return [
                (
                    sess.get("account_name", "my_account1"),
                    sess.get("account_locator", "XY12345"),
                    sess.get("organization_name", "myorg"),
                )
            ]
        if sql.startswith("SELECT CURRENT_TIMESTAMP()"):
            self.description = [("CURRENT_TIMESTAMP()",)]
            if sc.get("server_now") is not None:
                fixed = sc["server_now"]
                if isinstance(fixed, str):
                    try:
                        fixed = _dt.datetime.fromisoformat(fixed.replace("Z", "+00:00"))
                    except ValueError:
                        fixed = sc["server_now"]
                return [(fixed,)]
            now = _product_clock.datetime.now(_dt.UTC)
            return [(now + _dt.timedelta(minutes=float(sc.get("server_skew_minutes", 0))),)]
        if sql.startswith("SHOW REPLICATION DATABASES"):
            self.description = [
                (c,)
                for c in (
                    "snowflake_region",
                    "created_on",
                    "account_name",
                    "name",
                    "comment",
                    "is_primary",
                    "primary",
                    "replication_allowed_to_accounts",
                    "failover_allowed_to_accounts",
                    "organization_name",
                    "account_locator",
                )
            ]
            # Scenario rows: [account_name, name, is_primary]; without
            # the key the account has no legacy replication.
            return [
                (
                    "AWS_US_EAST_1",
                    None,
                    r[0],
                    r[1],
                    None,
                    r[2],
                    f"ORG.{r[0]}.{r[1]}",
                    "",
                    "",
                    r[4] if len(r) > 4 else "ORG",
                    r[3] if len(r) > 3 else r[0],
                )
                for r in sc.get("replication", [])
            ]
        if sql.startswith("SHOW REPLICATION GROUPS"):
            self.description = [
                (c,)
                for c in (
                    "account_name",
                    "name",
                    "type",
                    "is_primary",
                    "account_locator",
                    "organization_name",
                    "object_types",
                )
            ]
            # Scenario rows: [account_name, name, type, is_primary];
            # optional 5th/6th fields override the locator and
            # organization, optional 7th overrides object_types.
            return [
                (
                    r[0],
                    r[1],
                    r[2],
                    r[3],
                    r[4] if len(r) > 4 else r[0],
                    r[5] if len(r) > 5 else "ORG",
                    r[6] if len(r) > 6 else "DATABASES",
                )
                for r in sc.get("replication_groups", [])
            ]
        if sql.startswith("SHOW FAILOVER GROUPS"):
            self.description = [
                (c,)
                for c in (
                    "account_name",
                    "name",
                    "type",
                    "is_primary",
                    "account_locator",
                    "organization_name",
                    "object_types",
                )
            ]
            return [
                (
                    r[0],
                    r[1],
                    r[2],
                    r[3],
                    r[4] if len(r) > 4 else r[0],
                    r[5] if len(r) > 5 else "ORG",
                    r[6] if len(r) > 6 else "DATABASES",
                )
                for r in sc.get("failover_groups", [])
            ]
        if sql.startswith("SHOW DATABASES IN"):
            self.description = [("name",)]
            m = re.search(r'GROUP "((?:[^"]|"")*)"', sql)
            group = m.group(1).replace('""', '"') if m else ""
            return [(name,) for name in (sc.get("group_members") or {}).get(group, [])]
        if "INFORMATION_SCHEMA.TABLES" in sql:
            db, sch, name = p
            t = self._table(sc, db, sch, name)
            self.description = [
                ("TABLE_TYPE",),
                ("CREATED",),
                ("LAST_DDL",),
                ("IS_DYNAMIC",),
                ("IS_HYBRID",),
                ("IS_ICEBERG",),
            ]
            if t is None:
                return []
            created = now - _dt.timedelta(days=float(t.get("created_days_ago", 400)))
            last_ddl = self._last_ddl(sc, db, sch, name, now, created)

            def flag_cell(key):
                # A scenario flag cell as served: a string (or an
                # explicit NULL) verbatim, so damaged values reach
                # the adapter; otherwise YES/NO by truthiness.
                value = t.get(key)
                if isinstance(value, str) or (value is None and key in t):
                    return value
                return "YES" if value else "NO"

            return [
                (
                    t.get("type", "BASE TABLE"),
                    created,
                    last_ddl,
                    flag_cell("is_dynamic"),
                    flag_cell("is_hybrid"),
                    flag_cell("is_iceberg"),
                )
            ]
        if "ACCOUNT_USAGE.TABLES" in sql:
            db, sch, name = p
            t = self._table(sc, db, sch, name)
            return [(1,)] if (t is not None and t.get("in_account_usage", True)) else []
        if "INFORMATION_SCHEMA.COLUMNS" in sql:
            db, sch, name = p
            t = self._table(sc, db, sch, name)
            if t is None:
                return []
            out = []
            for c in t.get("columns", []):
                if isinstance(c, list):
                    out.append((c[0], c[1]))
                else:
                    out.append((c, "TEXT"))
            return out
        if "INFORMATION_SCHEMA.SCHEMATA" in sql:
            # Strict FROM parse: quoted with "" escapes, or bare;
            # a malformed qualifier errors instead of mis-matching.
            m = re.match(r'SELECT .* FROM "((?:[^"]|"")*)"\.INFORMATION_SCHEMA\.SCHEMATA', sql)
            if m is not None:
                db = m.group(1).replace('""', '"')
            else:
                m = re.match(
                    r"SELECT .* FROM ([A-Za-z_][A-Za-z0-9_$]*)\.INFORMATION_SCHEMA\.SCHEMATA",
                    sql,
                )
                if m is None:
                    raise ProgrammingError(
                        msg=f"emulator: malformed FROM identifier in {sql!r}",
                        errno=1003,
                        sqlstate="42000",
                    )
                db = m.group(1)
            self.description = [("CREATED",), ("LAST_ALTERED",)]
            created = (sc.get("containers") or {}).get(f"SCHEMA:{db}.{p[0]}")
            last = (sc.get("container_last_altered") or {}).get(f"SCHEMA:{db}.{p[0]}", created)
            is_own = ("SCHEMA", f"{db}.{p[0]}") in self._scenario_container_keys(sc)
            return self._container_times_rows(created, last, now, is_own)
        if "INFORMATION_SCHEMA.DATABASES" in sql:
            # Strict FROM parse; the row is picked by the
            # DATABASE_NAME param (any database's DATABASES view
            # lists all visible databases).
            if (
                re.match(
                    r'SELECT .* FROM ("(?:[^"]|"")*"|[A-Za-z_][A-Za-z0-9_$]*)\.INFORMATION_SCHEMA\.DATABASES',
                    sql,
                )
                is None
            ):
                raise ProgrammingError(
                    msg=f"emulator: malformed FROM identifier in {sql!r}",
                    errno=1003,
                    sqlstate="42000",
                )
            self.description = [("CREATED",), ("LAST_ALTERED",)]
            created = (sc.get("containers") or {}).get(f"DATABASE:{p[0]}")
            last = (sc.get("container_last_altered") or {}).get(f"DATABASE:{p[0]}", created)
            is_own = ("DATABASE", p[0]) in self._scenario_container_keys(sc)
            return self._container_times_rows(created, last, now, is_own)
        if "OBJECT_DEPENDENCIES" in sql:
            db, sch, name = p
            out = []
            for d in sc.get("dependencies", []):
                rdb, rsch, rname, rdom = d["referenced"]
                if (rdb, rsch, rname) == (db, sch, name) and rdom == "TABLE":
                    out.append(tuple(d["referencing"]))
            return sorted(set(out))
        if "INFORMATION_SCHEMA.VIEWS" in sql:
            m = re.match(r'SELECT .* FROM "((?:[^"]|"")*)"\.INFORMATION_SCHEMA\.VIEWS', sql)
            db = m.group(1).replace('""', '"')
            rows = [tuple(v) for v in (sc.get("views") or {}).get(db, [])]
            # The database's INFORMATION_SCHEMA system views are
            # listed too (NULL definitions, like live Snowflake).
            rows += [
                ("INFORMATION_SCHEMA", name, None) for name in _INFORMATION_SCHEMA_SYSTEM_VIEWS
            ]
            # A TABLE_SCHEMA <> %s filter (the adapter's system-schema
            # exclusion) drops them again, case-sensitively like
            # Snowflake's default collation.
            if "TABLE_SCHEMA <> %s" in sql and p:
                rows = [row for row in rows if row[0] != p[0]]
            return rows
        if "OBJECT_MODIFIED_BY_DDL" in sql and "objectId::STRING" in sql:
            # The DDL truncation sentinel probe: only sentinel rows.
            # Canned rows are (payload,) timeless, or (started,
            # payload) timestamped. The probe's QUERY_START_TIME >=
            # %s bound drops timestamped rows outside the window;
            # timeless rows count as inside (fail closed).
            bound = p[0] if p else None
            rows = []
            for row in sc.get("ddl_sentinel_rows", []):
                if len(row) == 2:
                    started, payload = row
                    if isinstance(started, str):
                        try:
                            started = _dt.datetime.fromisoformat(started.replace("Z", "+00:00"))
                        except ValueError:
                            started = None
                    if (
                        isinstance(started, _dt.datetime)
                        and isinstance(bound, _dt.datetime)
                        and started < bound
                    ):
                        continue
                    rows.append((payload,))
                else:
                    rows.append(row)
            if "IN ('SCHEMA','DATABASE','TRUNCATED')" in sql:
                # The shortcut's scoped probe: only
                # container-domain rows hit; a TABLE-domain
                # truncation elsewhere must not block the shortcut.
                scoped = []
                for row in rows:
                    payload = row[0] if row else None
                    try:
                        parsed = json.loads(payload) if isinstance(payload, str) else payload
                    except (ValueError, TypeError):
                        continue
                    if isinstance(parsed, dict) and _server_upper(
                        str(parsed.get("objectDomain") or "").strip(), _upper_mode(sc)
                    ) in ("SCHEMA", "DATABASE", "TRUNCATED"):
                        scoped.append(row)
                return scoped
            return rows
        if "OBJECT_MODIFIED_BY_DDL" in sql:
            cutoff, *rest = p
            mode = _upper_mode(sc)
            want_domain = "UPPER(OBJECT_MODIFIED_BY_DDL:objectDomain" in sql
            like_binds, exact_names = _bind_roles(sql, rest, mode)
            # TRIM(UPPER(...)) arms (the narrowed table read) strip
            # the listed whitespace; the old contains arms compare
            # untrimmed. Stripping also applies to the IN check
            # below. LIKE roles come from each arm's own LHS, so a
            # bound pattern's shape never decides its comparison.
            strip_ws = "TRIM(" in sql
            like_trimmed = _ddl_like_trimmed(sql)
            if like_binds and len(like_trimmed) != len(like_binds):
                raise ProgrammingError(
                    msg="emulator: DDL LIKE arms do not match their binds",
                    errno=1003,
                    sqlstate="42000",
                )
            wants_containers = "'SCHEMA', 'DATABASE'" in sql
            has_exact_container = "properties:swapTargetName::STRING) IN (" in sql
            is_container_query = wants_containers and "LIKE" not in sql
            is_filtered_container = wants_containers and "LIKE" in sql
            has_keep_gate = "REGEXP_INSTR(" in sql
            like_pats = []
            gate_pats = []
            if "OBJECT_MODIFIED_BY_DDL:objectName::STRING)" in sql and "LIKE" in sql:
                escape = _escape_char_from_sql(sql)
                for bind, trimmed in zip(like_binds, like_trimmed):
                    pats = like_pats if trimmed or not has_keep_gate else gate_pats
                    pats.append(_like_to_regex(str(bind), escape))
            out = []
            for start, row in self._visible_history(sc):
                ddl = row.get("ddl", _MISSING)
                if ddl is _MISSING or ddl is None:
                    continue
                if start >= cutoff:
                    if want_domain and isinstance(ddl, dict):
                        dom = _server_upper(str(ddl.get("objectDomain") or ""), mode)
                        if dom != "TABLE":
                            if not (wants_containers and dom in ("SCHEMA", "DATABASE")):
                                continue
                            # Column-free ops the server filters, in
                            # both container reads. VARIANT-null
                            # semantics (docs, semi-structured data):
                            # a MISSING key is SQL NULL (IS NULL
                            # TRUE, passes); a JSON null is VARIANT
                            # null (IS NULL FALSE, ::STRING is SQL
                            # NULL, COALESCE -> '' NOT IN, passes);
                            # a listed op is dropped.
                            op = ddl.get("operationType")
                            if (
                                "operationType" in ddl
                                and op is not None
                                and _server_upper(str(op).strip(), mode)
                                in (
                                    "GRANT",
                                    "REVOKE",
                                    "DESCRIBE",
                                    "SHOW",
                                    "REFRESH",
                                    "SUSPEND",
                                    "RESUME",
                                )
                            ):
                                continue
                            if is_container_query:
                                # Unfiltered container read: only
                                # container rows.
                                out.append(
                                    (start, ddl if isinstance(ddl, str) else json.dumps(ddl))
                                )
                                continue
                            if is_filtered_container:
                                # Filtered container read: a row is
                                # kept when some name field contains
                                # a scanned database (the LIKE binds,
                                # untrimmed) or some field is
                                # unattributable the way the
                                # container index would file it for
                                # every table.
                                if not gate_pats:
                                    raise ProgrammingError(
                                        msg="emulator: filtered container read without name binds",
                                        errno=1003,
                                        sqlstate="42000",
                                    )
                                craw = [ddl.get("objectName", _MISSING)]
                                cprops = ddl.get("properties")
                                for ckey in ("objectName", "swapTargetName"):
                                    craw.append(
                                        cprops.get(ckey, _MISSING)
                                        if isinstance(cprops, dict)
                                        else _MISSING
                                    )
                                ctexts = [_as_str(v) for v in craw]
                                cuppers = [
                                    _server_upper(t, mode) if t is not _MISSING else None
                                    for t in ctexts
                                ]
                                cpresent = [u for u in cuppers if u is not None]
                                if any(pat.match(c) for pat in gate_pats for c in cpresent):
                                    out.append(
                                        (
                                            start,
                                            ddl if isinstance(ddl, str) else json.dumps(ddl),
                                        )
                                    )
                                    continue
                                if _container_unattributable(craw, ctexts, dom, mode):
                                    out.append(
                                        (
                                            start,
                                            ddl if isinstance(ddl, str) else json.dumps(ddl),
                                        )
                                    )
                                continue
                            # Container row: exact-match on the
                            # object name or a rename/swap target.
                            cnames = [str(ddl.get("objectName") or "")]
                            cprops = ddl.get("properties")
                            if isinstance(cprops, dict):
                                for ckey in ("objectName", "swapTargetName"):
                                    ctarget = cprops.get(ckey)
                                    if isinstance(ctarget, str):
                                        cnames.append(ctarget)
                                    elif isinstance(ctarget, dict) and isinstance(
                                        ctarget.get("value"), str
                                    ):
                                        cnames.append(ctarget["value"])
                            if has_exact_container and not any(
                                _server_upper(c, mode) in exact_names for c in cnames
                            ):
                                continue
                            out.append((start, ddl if isinstance(ddl, str) else json.dumps(ddl)))
                            continue
                    if is_container_query or is_filtered_container:
                        # TABLE rows never come back from the
                        # container read.
                        continue
                    if like_pats and isinstance(ddl, dict):
                        # Raw name fields, in field order: the top
                        # name plus the rename/swap targets. A
                        # missing key or JSON null is SQL NULL (no
                        # candidate); anything else casts with
                        # ::STRING, which renders objects as JSON
                        # text, never the unwrapped value.
                        raw = [ddl.get("objectName", _MISSING)]
                        props = ddl.get("properties")
                        for key in ("objectName", "swapTargetName"):
                            raw.append(
                                props.get(key, _MISSING) if isinstance(props, dict) else _MISSING
                            )
                        texts = [_as_str(v) for v in raw]
                        uppers = [
                            _server_upper(t, mode) if t is not _MISSING else None for t in texts
                        ]
                        present = [u for u in uppers if u is not None]
                        trimmed = [u.strip(_DDL_TRIM_WS) for u in present]
                        # The TABLE DDL read ORs an IN arm over the
                        # name spellings with the LIKE arms on each
                        # name field: a candidate matching any arm
                        # fetches the row (the IN arm catches
                        # spellings whose doubled quotes the LIKE
                        # patterns miss).
                        fields = trimmed if strip_ws else present
                        if any(pat.match(c) for pat in like_pats for c in fields) or any(
                            c in exact_names for c in fields
                        ):
                            pass
                        elif (
                            has_keep_gate
                            and gate_pats
                            and any(pat.match(c) for pat in gate_pats for c in present)
                        ):
                            # The keep-gate: some field contains the
                            # name while some field is
                            # unattributable (blank or NULL, holding
                            # a quote, holding 3+ dots, or a
                            # non-string), so the client verdict can
                            # be a poison or veto no narrow arm sees.
                            if not any(
                                _table_gate_u(i, v, t, mode)
                                for i, (v, t) in enumerate(zip(raw, texts))
                            ):
                                continue
                        else:
                            continue
                    out.append((start, ddl if isinstance(ddl, str) else json.dumps(ddl)))
            return out
        if "LATERAL FLATTEN" in sql:
            return self._flatten_query(sql, p, sc, now)
        raise ProgrammingError(msg=f"emulator: unexpected SQL: {sql}", errno=1003, sqlstate="42000")

    def _flatten_query(self, sql, p, sc, now):
        hist = self._visible_history(sc)
        mode = _upper_mode(sc)
        probe = "LIMIT 1" in sql and "OUTER => TRUE" in sql
        agg = "GROUP BY" in sql
        observed = "SELECT DISTINCT base.value:objectName" in sql
        sentinel = (
            "LIMIT 1" in sql and "OUTER => TRUE" not in sql and not agg and "TRUNCATED" in sql
        )
        if probe or agg:
            lo, *rest = p
            rest = list(rest)
            hi = None
        elif observed:
            lo, cutoff, *spellings = p
            rest = spellings
            hi = cutoff
        elif sentinel:
            return self._sentinel_query(sql, p, sc, now)
        else:
            raise ProgrammingError(
                msg=f"emulator: unexpected FLATTEN SQL: {sql}", errno=1003, sqlstate="42000"
            )
        like_binds, names = _bind_roles(sql, list(rest), mode, skip=2 if observed else 1)
        like_pats = []
        if "LIKE" in sql and "base.value:objectName" in sql:
            escape = _escape_char_from_sql(sql)
            like_pats = [_like_to_regex(str(bind), escape) for bind in like_binds]
        probe_hits, groups, distinct = [], {}, set()
        for start, row in hist:
            if start < lo or (hi is not None and start > hi):
                continue
            if row.get("event_source", "snowflake_sql") != "snowflake_sql":
                continue
            base = row.get("base", _MISSING)
            if isinstance(base, str):
                base = json.loads(base)  # VARIANT column: always valid JSON
            upper_dom = "UPPER(base.value:objectDomain" in sql
            upper_name = "UPPER(base.value:objectName" in sql
            for bv in _flatten(base):
                dom = _as_str(_path(bv, "objectDomain"))
                dom_ok = (
                    _eq(_server_upper(dom, mode) if dom is not _MISSING else dom, "TABLE")
                    if upper_dom
                    else _eq(dom, "TABLE")
                )
                oname = _as_str(_path(bv, "objectName"))
                if oname is _MISSING:
                    name_ok = None
                elif (
                    (upper_name and _server_upper(oname, mode) in names)
                    or (not upper_name and oname in names)
                    or (
                        like_pats
                        and any(pat.match(_server_upper(oname, mode)) for pat in like_pats)
                    )
                ):
                    name_ok = True
                else:
                    name_ok = False
                if _and(dom_ok, name_ok) is not True:
                    continue
                cols = _path(bv, "columns")
                for cv in _flatten(cols, outer=probe):
                    if probe:
                        cname = _as_str(_path(cv, "columnName"))
                        not_array = (
                            "NOT IS_ARRAY(base.value:columns)" in sql
                            and cols is not _MISSING
                            and not isinstance(cols, list)
                        )
                        if "col.value:columnId::INT" in sql:
                            # Old predicate: ::INT on a string id
                            # raises the cast error Snowflake gives.
                            id_hit = _eq(_as_int(_path(cv, "columnId")), -1)
                        else:
                            # columnId::STRING IN ('-1',
                            # 'TRUNCATED'): a VARIANT number casts to
                            # its decimal spelling, a string to itself.
                            cid = _as_str(_path(cv, "columnId"))
                            id_hit = _or(_eq(cid, "-1"), _eq(cid, "TRUNCATED"))
                        cond = _or(
                            cols is _MISSING,
                            not_array,
                            _eq(cname, "TRUNCATED"),
                            _eq(cname, ""),
                            id_hit,
                            _and(cv is not _MISSING, cname is _MISSING),
                        )
                        if cond is True:
                            probe_hits.append((row.get("query_id"),))
                    elif agg:
                        cname = _as_str(_path(cv, "columnName"))
                        key = (oname, None if cname is _MISSING else cname)
                        groups.setdefault(key, set()).add(row.get("query_id"))
                    else:
                        cname = _as_str(_path(cv, "columnName"))
                        distinct.add((oname, None if cname is _MISSING else cname))
        if probe:
            return probe_hits[:1]
        if agg:
            return [
                (k[0], k[1], len(v))
                for k, v in sorted(groups.items(), key=lambda kv: (kv[0][0], str(kv[0][1])))
            ]
        return sorted(distinct, key=lambda t: (t[0], str(t[1])))

    def _sentinel_query(self, sql, p, sc, now):
        # Window-wide object-sentinel probe: no name filter by design.
        (lo,) = p
        mode = _upper_mode(sc)
        want_name = "objectName::STRING = 'TRUNCATED'" in sql
        want_id = "base.value:objectId::STRING = '-1'" in sql
        want_id_str = "objectId::STRING = 'TRUNCATED'" in sql
        want_dom = "objectDomain" in sql and "TRUNCATED" in sql
        limit = 11
        limited = re.search(r"LIMIT\s+(\d+)", sql)
        if limited:
            limit = int(limited.group(1))
        seen: list[str] = []
        for start, row in self._visible_history(sc):
            if start < lo:
                continue
            if row.get("event_source", "snowflake_sql") != "snowflake_sql":
                continue
            base = row.get("base", _MISSING)
            if isinstance(base, str):
                base = json.loads(base)
            for bv in _flatten(base):
                hit = (
                    (want_name and _eq(_as_str(_path(bv, "objectName")), "TRUNCATED") is True)
                    or (want_id and _eq(_as_str(_path(bv, "objectId")), "-1") is True)
                    or (want_id_str and _eq(_as_str(_path(bv, "objectId")), "TRUNCATED") is True)
                    or (
                        want_dom
                        and _eq(
                            _server_upper(_as_str(_path(bv, "objectDomain")), mode)
                            if _as_str(_path(bv, "objectDomain")) is not _MISSING
                            else _MISSING,
                            "TRUNCATED",
                        )
                        is True
                    )
                )
                if hit:
                    qid = row.get("query_id")
                    if qid is not None and qid not in seen:
                        seen.append(qid)
                    if len(seen) >= limit:
                        return [(qid,) for qid in seen]
        return [(qid,) for qid in seen]

    def fetchall(self):
        return list(self._rows)

    def fetchone(self):
        return self._rows[0] if self._rows else None

    def close(self):
        with _LOCK:
            self._conn.closed_cursors += 1


class Connection:
    # Real connector shape: the default paramstyle is pyformat, so
    # params are interpolated client-side before sending.
    is_pyformat = True

    def __init__(self, scenario: dict, kwargs: dict) -> None:
        self.scenario = scenario
        self.kwargs = kwargs
        self.executed: list = []
        self.closed_cursors = 0
        self.closed = False
        self._epoch = _dt.datetime.now(_dt.UTC)

    def cursor(self):
        return Cursor(self)

    def close(self):
        self.closed = True
        with _LOCK:
            _STATS["closes"] += 1
        _log("CLOSE")


def connect(**kwargs):
    sc = _scenario()
    shown = {
        k: ("***" if k in ("password", "private_key", "token") else v) for k, v in kwargs.items()
    }
    _log(f"CONNECT {json.dumps(shown, sort_keys=True, default=str)}")
    with _LOCK:
        _STATS["connects"] += 1
    spec = sc.get("connect_error")
    if spec:
        msg = spec.get("msg", "").replace("{account}", str(kwargs.get("account")))
        msg = msg.replace("{user}", str(kwargs.get("user")))
        raise _make_error({**spec, "msg": msg})
    return Connection(sc, kwargs)
