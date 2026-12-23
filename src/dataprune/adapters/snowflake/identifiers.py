# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Identifier parsing, quoting, and stored-name normalization for the Snowflake adapter."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from dataprune.adapters._identifiers import split_identifier_parts
from dataprune.adapters.snowflake.errors import SnowflakeAdapterError

_IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_$]*$")


@dataclass(frozen=True, eq=False)
class _Identifier:
    """One Snowflake identifier part in stored form.

    Snowflake identity is the stored form: a quoted part keeps its case
    verbatim and an unquoted part upper-folds, so a quoted part and the
    unquoted spelling of the same stored name denote one object, while
    a quoted case-variant denotes a different one. Equality and hashing
    therefore use ``stored``. ``quoted`` records how the name was
    written (or, for a stored name read back, whether referencing it
    needs quotes); it drives normalization at parse time and SQL
    rendering, never a second identity.

    Args:
        stored: Stored (comparison-ready) name.
        quoted: Whether the name was written quoted.
    """

    stored: str
    quoted: bool = False

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, _Identifier):
            return NotImplemented
        return self.stored == other.stored

    def __hash__(self) -> int:
        return hash(self.stored)

    @classmethod
    def from_part(cls, text: str, quoted: bool) -> _Identifier:
        """Identifier for one written part (quoted verbatim, else upper-folded).

        Args:
            text: Part text with quotes removed and ``""`` unescaped.
            quoted: Whether the part was written in double quotes.

        Returns:
            The identifier in stored form.

        Raises:
            SnowflakeAdapterError: The part is empty.
        """
        if text == "":
            raise SnowflakeAdapterError("Invalid Snowflake identifier: empty part")
        return cls(stored=text if quoted else text.upper(), quoted=quoted)

    @classmethod
    def from_stored(cls, stored: str) -> _Identifier:
        """Identifier for a name already in stored form.

        Args:
            stored: Stored name as read from the warehouse.

        Returns:
            The identifier, marked quoted when referencing it needs quotes.

        Raises:
            SnowflakeAdapterError: The name is empty.
        """
        if not isinstance(stored, str) or stored == "":
            raise SnowflakeAdapterError(f"Invalid Snowflake identifier: {stored!r}")
        return cls(stored=stored, quoted=_needs_quoting(stored))

    def sql(self) -> str:
        """Quoted SQL rendering of the stored name."""
        return _quote_identifier(self.stored)

    def sql_pyformat(self) -> str:
        """Quoted SQL rendering safe beside pyformat bind placeholders.

        The connector interpolates pyformat params client-side over the
        whole statement, so a literal ``%`` in a spliced identifier
        reads as a format specifier. Doubling it renders one literal
        percent after interpolation.
        """
        return self.sql().replace("%", "%%")


def _validate_identifier(part: str, what: str = "identifier") -> str:
    if not isinstance(part, str) or not _IDENTIFIER_RE.match(part):
        raise SnowflakeAdapterError(
            f"Invalid Snowflake identifier for {what}: {part!r}",
        )
    return part


def _split_identifier_parts(ref: str) -> list[tuple[str, bool]]:
    """Split a dotted reference respecting double quotes.

    Returns ``(stored_name, was_quoted)`` per part: quoted parts keep
    their case with ``""`` unescaped; unquoted parts are returned raw
    for the caller to validate and upper-fold. Misplaced or
    unterminated quotes, and text after a closing quote, raise.
    """
    if not isinstance(ref, str):
        raise SnowflakeAdapterError(f"Invalid table name {ref!r}")
    return split_identifier_parts(
        ref.strip(),
        quote='"',
        misplaced="misplaced quote",
        unterminated="unterminated quote",
        error=SnowflakeAdapterError,
    )


def _stored_part(text: str, was_quoted: bool, ref: str) -> str:
    """Stored (comparison-ready) form of one parsed part."""
    if was_quoted:
        if text == "":
            raise SnowflakeAdapterError(f"Invalid table name {ref!r}: empty quoted part")
        return text
    if text == "":
        raise SnowflakeAdapterError(f"Invalid table name {ref!r}: empty part")
    return _validate_identifier(text, "table name").upper()


def _stored_segment(value: str, what: str) -> str:
    """Stored form of a single database/schema default (quotes honored)."""
    parsed = _split_identifier_parts(value)
    if len(parsed) != 1:
        raise SnowflakeAdapterError(f"Invalid Snowflake identifier for {what}: {value!r}")
    text, quoted = parsed[0]
    return _stored_part(text, quoted, value)


def _quote_identifier(name: str) -> str:
    # The name is already in stored form (validated at split time for
    # unquoted input; quoted input is verbatim). Quoting with "" escape
    # makes any non-empty stored name safe for string-built SQL.
    if not isinstance(name, str) or name == "":
        raise SnowflakeAdapterError(f"Invalid Snowflake identifier: {name!r}")
    return '"' + name.replace('"', '""') + '"'


def _quote_identifier_pyformat(name: str) -> str:
    """Quoted identifier for SQL that also carries pyformat placeholders."""
    return _Identifier.from_stored(name).sql_pyformat()


def _quote_part_minimal(part: str) -> str:
    """Render a stored part bare when it round-trips, quoted otherwise."""
    if re.fullmatch(r"[A-Z_][A-Z0-9_$]*", part):
        return part
    return '"' + part.replace('"', '""') + '"'


# A stored name that needs no quoting: plain uppercase identifier.
_PLAIN_IDENTIFIER_RE = re.compile(r"^[A-Z_][A-Z0-9_$]*$")


def _needs_quoting(stored: str) -> bool:
    """Whether a stored name needs quoting to be referenced.

    Evaluated on the stored part: a name that is not a plain
    identifier (uppercase letters, digits, underscore, dollar,
    starting with a letter or underscore) or that is a Snowflake
    reserved keyword needs quoting. A quoted-lowercase, mixed-case,
    dotted, or keyword name needs quoting; a plain uppercase name
    does not.
    """
    if _PLAIN_IDENTIFIER_RE.match(stored) is None:
        return True
    return stored.upper() in _SNOWFLAKE_RESERVED_KEYWORDS


# Snowflake's documented reserved keywords (SQL Reference, Reserved &
# limited keywords, reserved list): a stored name that is one of these
# needs quoting to be referenced, like any name that is not a plain
# identifier. LIMIT is kept conservatively: it only costs availability.
_SNOWFLAKE_RESERVED_KEYWORDS = frozenset(
    {
        "ACCOUNT",
        "ALL",
        "ALTER",
        "AND",
        "ANY",
        "AS",
        "BETWEEN",
        "BY",
        "CASE",
        "CAST",
        "CHECK",
        "COLUMN",
        "CONNECT",
        "CONNECTION",
        "CONSTRAINT",
        "CREATE",
        "CROSS",
        "CURRENT",
        "CURRENT_DATE",
        "CURRENT_TIME",
        "CURRENT_TIMESTAMP",
        "CURRENT_USER",
        "DATABASE",
        "DELETE",
        "DISTINCT",
        "DROP",
        "ELSE",
        "EXISTS",
        "FALSE",
        "FOLLOWING",
        "FOR",
        "FROM",
        "FULL",
        "GRANT",
        "GROUP",
        "GSCLUSTER",
        "HAVING",
        "ILIKE",
        "IN",
        "INCREMENT",
        "INNER",
        "INSERT",
        "INTERSECT",
        "INTO",
        "IS",
        "ISSUE",
        "JOIN",
        "LATERAL",
        "LEFT",
        "LIKE",
        "LIMIT",
        "LOCALTIME",
        "LOCALTIMESTAMP",
        "MINUS",
        "NATURAL",
        "NOT",
        "NULL",
        "OF",
        "ON",
        "OR",
        "ORDER",
        "ORGANIZATION",
        "QUALIFY",
        "REGEXP",
        "REVOKE",
        "RIGHT",
        "RLIKE",
        "ROW",
        "ROWS",
        "SAMPLE",
        "SCHEMA",
        "SELECT",
        "SET",
        "SOME",
        "START",
        "TABLE",
        "TABLESAMPLE",
        "THEN",
        "TO",
        "TRIGGER",
        "TRUE",
        "TRY_CAST",
        "UNION",
        "UNIQUE",
        "UPDATE",
        "USING",
        "VALUES",
        "VIEW",
        "WHEN",
        "WHENEVER",
        "WHERE",
        "WINDOW",
        "WITH",
    }
)


def _split_table(table: str, database: str | None, schema: str | None) -> tuple[str, str, str]:
    """Split a table reference into stored (database, schema, table).

    Quoted parts keep their case; unquoted parts upper-fold per
    Snowflake normalization. Partial names take database/schema
    defaults, which honor quotes the same way.
    """
    parts = _split_identifier_parts(table)
    if len(parts) > 3:
        raise SnowflakeAdapterError(f"Invalid table name {table!r}: expected [db.[schema.]]table")
    stored = [_stored_part(text, quoted, table) for text, quoted in parts]
    while len(stored) < 3:
        default = database if len(stored) == 2 else schema
        if default is None:
            raise SnowflakeAdapterError(
                f"Invalid table name {table!r}: database/schema default missing"
            )
        stored.insert(0, _stored_segment(default.strip(), "database/schema"))
    db, sch, name = stored
    return db, sch, name


def canonical_table_name(table: str, database: str | None, schema: str | None) -> str:
    """Stored-name FQN with minimal quoting: the canonical key for a table.

    Tracking, the store and keep-alive tags key on this
    so every spelling of the same table resolves to one identity.
    """
    db, sch, name = _split_table(table, database, schema)
    return ".".join(_quote_part_minimal(p) for p in (db, sch, name))


def _canonical_fqn(db: str, sch: str, name: str) -> str:
    """Canonical FQN for stored parts (the ``canonical_table_name`` join)."""
    return ".".join(_quote_part_minimal(p) for p in (db, sch, name))


def _match_object_name(object_name: object, db: str, sch: str, name: str) -> bool:
    """True when a 3-part objectName denotes exactly this stored table.

    Quoted parts compare case-exactly; unquoted parts upper-fold per
    Snowflake normalization. Anything unparseable or not fully
    qualified never matches: it cannot prove coverage of this table.
    """
    if not isinstance(object_name, str):
        return False
    try:
        parts = _split_identifier_parts(object_name)
    except SnowflakeAdapterError:
        return False
    if len(parts) != 3:
        return False
    try:
        written = tuple(_Identifier.from_part(text, quoted) for text, quoted in parts)
    except SnowflakeAdapterError:
        return False
    stored = tuple(_Identifier.from_stored(part) for part in (db, sch, name))
    return written == stored


def _stored_column_name(raw: object) -> str | None:
    """Stored form of an ACCESS_HISTORY columnName: exactly as rendered.

    History renders column names verbatim (exact case, no quotes
    added), so the name compares exactly against INFORMATION_SCHEMA
    names: no trimming, no unquoting, no folding. A name with
    leading or trailing whitespace, or one wrapped in quotes, is a
    different column from its trimmed or unquoted lookalike, and
    its reads must stay on it. Unparseable input returns None.
    """
    if not isinstance(raw, str) or raw == "":
        return None
    return raw


def _normalized_column_name(name: str) -> str:
    """A column name for normalized-only matching: trimmed, unquoted, casefolded."""
    stripped = name.strip()
    if len(stripped) >= 2 and stripped.startswith('"') and stripped.endswith('"'):
        try:
            parsed = _split_identifier_parts(stripped)
        except SnowflakeAdapterError:
            return stripped.casefold()
        if len(parsed) == 1 and parsed[0][1]:
            return parsed[0][0].casefold()
    return stripped.casefold()


def _parse_created(raw: Any) -> datetime | None:
    """CREATED as an aware datetime, or None when missing/unparseable."""
    if isinstance(raw, datetime):
        if raw.tzinfo is None:
            return raw.replace(tzinfo=UTC)
        return raw
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = datetime.fromisoformat(raw.strip().replace("Z", "+00:00"))
        except ValueError:
            return None
        if parsed.tzinfo is None:
            return parsed.replace(tzinfo=UTC)
        return parsed
    return None


def tag_table_for_match(
    stored_table: str,
    table: str,
    database: str | None = None,
    schema: str | None = None,
) -> str | None:
    """Canonical table a stored table spelling resolves to, or None when it cannot.

    Partial spellings resolve with the scan's resolved
    database/schema (options beat env), so a bare spelling
    holds only that namespace — not every database scanned.
    Without both defaults, the table's own parts fill in
    (backward compatible). Callers pass the decoded table
    spelling, so dotted tables and columns resolve exactly.
    """
    try:
        if database is not None and schema is not None:
            return canonical_table_name(stored_table, database, schema)
        scan_parts = _split_identifier_parts(table)
    except SnowflakeAdapterError:
        return None
    if len(scan_parts) != 3:
        return None
    # Preserve quoting on the scanned table's own parts: re-parsing
    # a quoted part unquoted would upper-fold a lowercase name or
    # fail on a name with a space, so bare keys would never hold
    # for tables in quoted containers.
    db_default = _quote_identifier(scan_parts[0][0]) if scan_parts[0][1] else scan_parts[0][0]
    sch_default = _quote_identifier(scan_parts[1][0]) if scan_parts[1][1] else scan_parts[1][0]
    try:
        return canonical_table_name(stored_table, db_default, sch_default)
    except SnowflakeAdapterError:
        return None


def tag_key_matches_table(
    stored_table: str,
    stored_column: str,
    table: str,
    column: str,
    database: str | None = None,
    schema: str | None = None,
) -> bool:
    """Whether a stored (table, column) pair names this Snowflake table and column.

    Read-time spelling tolerance: the table part follows Snowflake
    identifier rules (unquoted parts upper-fold, quoted parts keep case)
    and 1-/2-part spellings resolve against the resolved database/schema (or
    the scanned table's own parts without them); the column
    compares case-exactly. Anything unparseable, or a table that is not
    this one, never matches — dbt keys like ``model.jaffle_shop.orders``
    canonicalize to a different table and stay unmatched.
    """
    if stored_column != column:
        return False
    try:
        scan_parts = _split_identifier_parts(table)
    except SnowflakeAdapterError:
        return False
    if len(scan_parts) != 3:
        return False
    return tag_table_for_match(stored_table, table, database, schema) == table


def tag_key_removal_match(
    stored_table: str,
    stored_column: str,
    table: str,
    column: str,
    database: str | None = None,
    schema: str | None = None,
) -> bool:
    """Whether remove may lift a stored pair: exact or canonically owned.

    Reads tolerate bare spellings, but removal is destructive: a bare
    spelling in the store may belong to another adapter, so only
    an exact spelling — or a fully-qualified spelling resolving to this
    table — lifts.
    """
    if stored_table == table and stored_column == column:
        return True
    if not tag_key_matches_table(stored_table, stored_column, table, column, database, schema):
        return False
    try:
        parts = _split_identifier_parts(stored_table)
    except SnowflakeAdapterError:
        return False
    return len(parts) == 3
