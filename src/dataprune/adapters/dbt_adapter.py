# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""dbt adapter — manifest.json (+ optional catalog.json) for static lineage.

Scope: manifest-only to start, **sqlglot is out of scope**. Column
lineage comes from the artifact graph, not from SQL parsing:

* ``manifest.json`` — node graph (``depends_on`` / ``child_map``), the
  documented columns, and the compiled SQL text of every node.
* ``catalog.json`` — the real warehouse schema per node (``dbt docs
  generate``). The manifest only lists columns somebody documented, which is a
  subset; the catalog is the authority on what actually exists.

Lineage attribution fails closed: a child read that token matching
cannot attribute to specific parent columns — a star expansion, a
whole-row value, a model without compiled code to match against —
keeps every parent column instead of passing lineage as unread.

Usage handling: dbt artifacts are a point-in-time snapshot of a project, not a
query log. There is no usage telemetry, so ``query_count`` is ``Unknown``
(fail closed) — otherwise every column in a dbt project would look unused.

Age handling: dbt records no column creation date, so ``created_on`` stays
unreported and the recency guard fails closed. When the catalog reports a
table modification timestamp we use it as a *lower bound* only
(``proven_age``): a table untouched for N days cannot contain a column
younger than N days. Evidence then renders ">=N", not a fabricated date.
Inventing an age to clear the recency guard is a defect.

This module uses only stdlib + dataprune.*.
"""

from __future__ import annotations

import bisect
import functools
import json
import math
import os
import re
import warnings
from collections import defaultdict
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any, NamedTuple

from dataprune.adapters._contract import (
    AdapterContractError,
    LineageUnavailableError,
    LineageUndeterminableError,
)
from dataprune.adapters.options import OptionSpec
from dataprune.adapters.protocols import (
    ADAPTER_API_VERSION,
    NOT_REPORTED,
    AdapterError,
    AmbiguousTableError,
    ColumnReport,
    DdlTarget,
    Failed,
    Known,
    ManifestRequiredError,
    ProvenAge,
    ScanContext,
    SchemaColumn,
    SourceValue,
    Unknown,
    known_or_unknown,
)
from dataprune.core.models import (
    AGE_FLOOR,
    MAX_PROVEN_AGE_DAYS,
    JSONScalar,
    is_placeholder_timestamp,
    keep_alive_column_key,
)
from dataprune.core.text import escape_comment_text, has_lone_surrogate

MANIFEST_FILENAME = "manifest.json"
CATALOG_FILENAME = "catalog.json"

# Supported manifest schema versions.
# Source: https://docs.getdbt.com/reference/artifacts/manifest-json
# Mapping: dbt version -> manifest version.
# - v12 is dbt 1.8+ (through 1.9, 1.10, 1.11 and Fusion v2.0)
# - v11 is dbt 1.7
# - v10 is dbt 1.6
# - v9 is dbt 1.5 (not supported here, so floor is 1.6)
# Anything else fails with a clear message rather than a KeyError.
SUPPORTED_SCHEMA_VERSIONS = {"v10", "v11", "v12"}

# Top-level sections that hold uniquely-keyed nodes
MANIFEST_NODE_SECTIONS = ("nodes", "sources", "exposures", "metrics", "semantic_models")

# Resource types that own a column list and can be scanned
COLUMNAR_RESOURCE_TYPES = frozenset({"model", "seed", "snapshot", "source", "analysis"})

# Resource types that depend on a node without exposing a column list — a
# dashboard or metric consumes the model, but the artifact never says which
# columns. Treated as a consumer of every column (over-approximation keeps).
OPAQUE_CONSUMER_RESOURCE_TYPES = frozenset({"exposure", "metric", "semantic_model"})

_LAST_MODIFIED_STAT_KEYS = ("last_modified", "last_altered", "modified", "last_modified_time")

# dbt adapter_type (manifest metadata.adapter_type, lowercased) to the
# sqlglot dialect DDL renders in. A type missing here has no known
# dialect: DDL refuses and names `--dialect`.
_DDL_TYPE_TO_DIALECT = {
    "snowflake": "snowflake",
    "postgres": "postgres",
    "redshift": "redshift",
    "bigquery": "bigquery",
    "databricks": "databricks",
    "spark": "spark",
    "duckdb": "duckdb",
    "trino": "trino",
    "athena": "athena",
    "sqlserver": "tsql",
    "fabric": "tsql",
    "synapse": "tsql",
    "clickhouse": "clickhouse",
}

# Adapter types whose warehouses store the manifest's names exactly: no
# folding, or case-insensitive matching. Whether names are exact is
# decided by this warehouse, never by the dialect the DDL renders in.
_EXACT_NAME_WAREHOUSES = frozenset(
    {
        "bigquery",
        "databricks",
        "spark",
        "duckdb",
        "trino",
        "athena",
        "sqlserver",
        "fabric",
        "synapse",
    }
)

# Why a warehouse's names are not exact without a catalog-exact relation.
_NAME_RULES = {
    "snowflake": "Snowflake folds unquoted names to upper case",
    "postgres": "Postgres folds unquoted names to lower case",
    "redshift": "Redshift folds unquoted names to lower case",
    "clickhouse": "ClickHouse matches names case-sensitively",
}

# Warehouses whose table names match case-sensitively: a catalog entry
# that differs from the manifest only in letter case names another table.
_CASE_SENSITIVE_NAME_WAREHOUSES = frozenset({"clickhouse", "bigquery"})

# Why there is no catalog-exact relation, and the remedy, by ddl_names.
_NAMES_WHY_REMEDY = {
    "no_catalog": (
        "and the run was scanned without catalog.json",
        "Run `dbt docs generate` and scan with catalog.json, then emit again.",
    ),
    "catalog_mismatch": (
        "and the catalog.json the run was scanned with has no entry for the table that "
        "matches the manifest's database, schema and name "
        "(it may come from another build or target)",
        "Regenerate catalog.json with `dbt docs generate` for the target the scan used, "
        "re-scan, then emit again.",
    ),
}


@functools.lru_cache(maxsize=4096)
def _identifier_pattern(name: str) -> re.Pattern[str]:
    """Compiled whole-identifier pattern for ``name``, cache-bounded."""
    return re.compile(
        rf"(?<![A-Za-z0-9_]){re.escape(name)}(?![A-Za-z0-9_])",
        re.IGNORECASE,
    )


def _parseable_time(raw: str) -> bool:
    """True when ``raw`` is an ISO datetime, naive meaning UTC."""
    try:
        datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return False
    return True


def _manifest_age_line(generated_at: object, *, now: datetime | None = None) -> str:
    """One-line manifest age for scan output; never raises."""
    raw = str(generated_at).strip() if generated_at else ""
    if not raw:
        return "dbt manifest generated_at: unknown"

    shown = escape_comment_text(raw)
    try:
        ts = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=UTC)
        ref = now if now is not None else datetime.now(UTC)
        age_days = (ref - ts).days
    except ValueError:
        return f"dbt manifest generated_at: {shown}"
    if age_days < 0:
        return f"dbt manifest generated_at: {shown}"
    return f"dbt manifest generated_at: {shown} ({age_days} days old)"


def default_scan_source_lines(described: dict[str, Any]) -> list[tuple[str, str]]:
    """Source lines for a ``describe()`` dict carrying dbt manifest facts.

    dbt-specific: it reads the manifest keys and prints the manifest age.
    Adapters without a ``scan_source_lines`` hook get no lines; only dbt
    opts into this rendering by calling it from its hook.
    """
    lines: list[tuple[str, str]] = []
    age_now = described.get("scan_now")
    manifest = described.get("manifest_path")
    if manifest is not None:
        shown_manifest = escape_comment_text(str(manifest))
        lines.append(
            (
                f"adapter source: {shown_manifest} "
                f"({escape_comment_text(str(described.get('manifest_schema_version') or 'unknown schema version'))}, "
                f"{described.get('node_count')} nodes)",
                "dim",
            )
        )
        lines.append(
            (
                _manifest_age_line(
                    described.get("manifest_generated_at"),
                    now=age_now if isinstance(age_now, datetime) else None,
                ),
                "dim",
            )
        )
    return lines


class DbtArtifactError(AdapterError):
    """dbt artifacts are missing, unreadable, or not a dbt manifest."""


class DbtNodeNotFoundError(DbtArtifactError):
    """A table name could not be resolved to exactly one node."""


def _mentions_identifier(text: str, name: str) -> bool:
    """Return True if ``name`` appears in ``text`` as a whole SQL identifier.

    Token match, not SQL parsing: ``amount`` matches ``select amount as
    order_amount`` but not the ``order_amount`` alias itself. Over-matching
    only adds consumers, which keeps columns rather than pruning them.
    """
    if not text or not name:
        return False
    return _identifier_pattern(name).search(text) is not None


def _unit_test_mentions_column(node: dict[str, Any], column: str) -> bool:
    """Match a unit test's row keys and SQL text, not a JSON dump.

    dbt parses csv/fixture rows into dicts, so a key is a column name
    exactly; matching the dump would match every test for columns named
    after fixture keys like ``format`` or ``rows``. A string row is SQL
    text, matched the same way.
    """
    given = node.get("given")
    if given is not None and not isinstance(given, list):
        raise DbtArtifactError(
            f"dbt unit test {node.get('unique_id') or node.get('name') or '<unknown>'} "
            f"has a malformed 'given': expected a list of fixtures, "
            f"got {type(given).__name__}"
        )
    fixtures = list(given or []) + [node.get("expect")]
    lowered = column.strip().lower()
    for fixture in fixtures:
        if not isinstance(fixture, dict):
            continue
        rows = fixture.get("rows")
        if isinstance(rows, (dict, list)):
            for row in rows if isinstance(rows, list) else [rows]:
                if isinstance(row, dict) and lowered in (str(k).strip().lower() for k in row):
                    return True
        elif isinstance(rows, str) and _mentions_identifier(rows, column.strip()):
            return True
    sql = "\n".join(str(node.get(k) or "") for k in ("compiled_code", "raw_code"))
    return bool(sql.strip()) and _mentions_identifier(sql, column.strip())


def _generic_test_matches(node: dict[str, Any], column: str, lower_col: str) -> bool:
    """True when a generic test node explicitly references the column."""
    col_name = _as_optional_str(node.get("column_name"))
    test_metadata = _as_dict(node.get("test_metadata"))
    kwargs = test_metadata.get("kwargs")
    kwargs_text = (
        json.dumps(kwargs, sort_keys=True, default=str) if isinstance(kwargs, dict) else ""
    )
    sql_parts = [
        str(node.get(k) or "") for k in ("compiled_code", "raw_code", "compiled_sql", "raw_sql")
    ]
    sql = "\n".join(p for p in sql_parts if p.strip())
    stripped = column.strip()
    return bool(
        (col_name and col_name.lower() == lower_col)
        or (kwargs_text and _mentions_identifier(kwargs_text, stripped))
        or (sql and _mentions_identifier(sql, stripped))
    )


def _child_sql_texts(node: dict[str, Any]) -> tuple[str, str]:
    """(all SQL, compiled SQL) for a child node."""
    compiled_parts = [str(node.get(k) or "") for k in ("compiled_code", "compiled_sql")]
    compiled_sql = "\n".join(p for p in compiled_parts if p.strip())
    sql_parts = [
        str(node.get(k) or "") for k in ("compiled_code", "raw_code", "compiled_sql", "raw_sql")
    ]
    sql = "\n".join(p for p in sql_parts if p.strip())
    return sql, compiled_sql


_STAR_EXCEPT_RE = re.compile(r"\*\s*(?:except|exclude|replace)\s*\(", re.IGNORECASE)
# The simple star forms: a star after SELECT or a comma, and a
# qualified alias.*. Token-level detection only adds reads beyond
# these forms; it never takes one away, so a star inside a comment
# or string literal keeps counting the way the simple forms count
# it. Matching is textual, not a parse, and stays conservative.
_BARE_STAR_RE = re.compile(r"(?:\bselect\b(?:\s+distinct)?|,)\s*\*", re.IGNORECASE)
_DOLLAR_QUOTE_RE = re.compile(r"\$(?:[A-Za-z_][\w$]*)?\$")
_SQL_TOKEN_RE = re.compile(r"[A-Za-z_][\w$]*|\d+(?:\.\d+)?|\*\*|[^\w\s]")
# Words that never end an operand, so a star after one expands
# columns instead of multiplying. Clause words also never start an
# operand, so a star before one expands instead of multiplying.
_NON_OPERAND_WORDS = frozenset(
    {
        "select",
        "distinct",
        "all",
        "top",
        "from",
        "where",
        "case",
        "when",
        "then",
        "else",
        "end",
        "and",
        "or",
        "not",
        "in",
        "is",
        "like",
        "between",
        "union",
        "intersect",
        "except",
        "minus",
        "join",
        "inner",
        "left",
        "right",
        "full",
        "cross",
        "outer",
        "on",
        "using",
        "group",
        "order",
        "limit",
        "offset",
        "having",
        "qualify",
        "window",
        "as",
        "by",
        "asc",
        "desc",
        "null",
        "true",
        "false",
        "exists",
        "pivot",
        "lateral",
        "with",
        "recursive",
        "over",
        "partition",
        "percent",
        "ties",
        "fetch",
        "exclude",
        "replace",
        "rename",
        "ilike",
        "similar",
        "into",
    }
)
# Words that take a right operand but stay outside `_NON_OPERAND_WORDS`,
# which the star check and alias binding share, so a `#N` after one
# is a positional reference.
_RIGHT_OPERAND_KEYWORDS = frozenset(
    {
        "glob",
        "to",
        "escape",
        "returning",
        "for",
        "leading",
        "trailing",
        "both",
        "if",
    }
)
_FROM_REF_RE = re.compile(
    r"\b(?:from|join)\s+([A-Za-z_][\w$]*(?:\.[A-Za-z_][\w$]*)*)"
    r"(?:\s+(?:as\s+)?([A-Za-z_][\w$]*))?",
    re.IGNORECASE,
)
_FROM_ALIAS_KEYWORDS = frozenset(
    {
        "where",
        "on",
        "group",
        "order",
        "limit",
        "inner",
        "left",
        "right",
        "full",
        "cross",
        "join",
        "union",
        "select",
        "and",
        "or",
        "using",
        "having",
        "window",
        "qualify",
        "pivot",
        "lateral",
    }
)


def _normalize_ref(text: str) -> str:
    return text.replace('"', "").replace("`", "").replace("[", "").replace("]", "").strip().lower()


def _parent_refs(node: dict[str, Any]) -> tuple[set[str], set[str]]:
    """Return (dotted refs, bare names) identifying a node in SQL."""
    name = _normalize_ref(_as_optional_str(node.get("name")) or "")
    identifier = _normalize_ref(
        _as_optional_str(node.get("identifier") or node.get("alias")) or name
    )
    names = {name, identifier} - {""}
    refs = set(names)
    schema = _normalize_ref(_as_optional_str(node.get("schema")) or "")
    database = _normalize_ref(_as_optional_str(node.get("database")) or "")
    if schema:
        refs.update(f"{schema}.{base}" for base in names)
        if database:
            refs.update(f"{database}.{schema}.{base}" for base in names)
    relation = _normalize_ref(_as_optional_str(node.get("relation_name")) or "")
    if relation:
        parts = relation.split(".")
        refs.update(".".join(parts[index:]) for index in range(len(parts)))
    return refs, names


def _ref_is_parent(ref: str, refs: set[str], names: set[str]) -> bool:
    ref = _normalize_ref(ref)
    return ref in refs or ref.rsplit(".", 1)[-1] in names


def _consume_quoted(sql: str, start: int, quote: str) -> int | None:
    """Index just past a quoted span, or None when it never closes.

    A backslash-escaped quote inside the span also returns None:
    whether it ends the span depends on the dialect, so the span
    boundary cannot be read. Doubled backslashes are skipped as
    pairs before that check.
    """
    cursor = start + 1
    while cursor < len(sql):
        char = sql[cursor]
        if char == "\\":
            following = sql[cursor + 1] if cursor + 1 < len(sql) else ""
            if following == quote:
                return None
            cursor += 2 if following == "\\" else 1
            continue
        if char == quote:
            if cursor + 1 < len(sql) and sql[cursor + 1] == quote:
                cursor += 2
                continue
            return cursor + 1
        cursor += 1
    return None


def _consume_block_comment(sql: str, start: int) -> int | None:
    """Index just past a block comment, or None when it never closes.

    The comment ends at the first closing marker: block comments
    do not nest here, so a nested opener only exposes commented
    text, which over-keeps instead of hiding real SQL.
    """
    end = sql.find("*/", start + 2)
    return None if end == -1 else end + 2


def _consume_jinja_comment(sql: str, start: int) -> int | None:
    """Index just past a Jinja comment, or None when it never closes."""
    end = sql.find("#}", start + 2)
    return None if end == -1 else end + 2


def _strip_sql_noise(sql: str, *, extra_line_comments: bool = False) -> str | None:
    """SQL with comments and string literals blanked, or None if unreadable.

    Classification reads the blanked text, so a star inside a
    string or comment does not classify as multiplication or
    ``count(*)``. Quoting this reading cannot read returns None:
    dollar-quoted bodies, unterminated strings, comments, and
    quoted identifiers, and backslash-escaped quotes. The caller
    then falls back to the unstripped text for that part, so
    nothing is hidden. Line comments, block comments, Jinja
    comments, and string literals are blanked; with
    ``extra_line_comments``, ``//`` and ``#`` line comments blank
    as well (some dialects use them, others use the characters as
    operators, so classification unions both readings). Quoted
    identifiers stay in the text: they name columns and tables,
    so they are never blanked as strings.
    """
    out: list[str] = []
    cursor = 0
    while cursor < len(sql):
        char = sql[cursor]
        if char == "'":
            end = _consume_quoted(sql, cursor, char)
            if end is None:
                return None
            out.append(" ")
            cursor = end
        elif char in ('"', "`"):
            end = _consume_quoted(sql, cursor, char)
            if end is None:
                return None
            out.append(sql[cursor:end])
            cursor = end
        elif sql.startswith("/*", cursor):
            end = _consume_block_comment(sql, cursor)
            if end is None:
                return None
            out.append(" ")
            cursor = end
        elif sql.startswith("{#", cursor):
            end = _consume_jinja_comment(sql, cursor)
            if end is None:
                return None
            out.append(" ")
            cursor = end
        elif sql.startswith("--", cursor) or (
            extra_line_comments and (sql.startswith("//", cursor) or char == "#")
        ):
            newline = sql.find("\n", cursor)
            cursor = len(sql) if newline == -1 else newline
            out.append(" ")
        elif char == "$" and _DOLLAR_QUOTE_RE.match(sql, cursor):
            return None
        else:
            out.append(char)
            cursor += 1
    return "".join(out)


def _readable_parts(
    child_node: dict[str, Any], keys: tuple[str, ...], *, extra_line_comments: bool = False
) -> str:
    """Normalized readable text of the named code parts for one reading.

    Each non-blank part is stripped separately, so an unbalanced
    part cannot swallow the next one. A part this reading cannot
    strip falls back to its unstripped text: nothing is hidden,
    so stars inside strings and comments still count. The parts
    are joined and normalized.
    """
    stripped_parts: list[str] = []
    for key in keys:
        part = str(child_node.get(key) or "")
        if not part.strip():
            continue
        stripped = _strip_sql_noise(part, extra_line_comments=extra_line_comments)
        stripped_parts.append(part if stripped is None else stripped)
    return _normalize_ref("\n".join(stripped_parts))


def _readable_sql(child_node: dict[str, Any]) -> tuple[str, str]:
    """Both readings of a child's SQL: (plain, extra line comments).

    Classification unions the readings: a read either one finds
    counts. The extra-comment reading can hide text the plain
    reading sees (``//`` and ``#`` are operators in some
    dialects), and the plain reading can mis-pair quotes the
    other reads correctly, so neither reading alone is safe.
    """
    keys = ("compiled_code", "raw_code", "compiled_sql", "raw_sql")
    return (
        _readable_parts(child_node, keys),
        _readable_parts(child_node, keys, extra_line_comments=True),
    )


def _whole_row_readable_sql(child_node: dict[str, Any]) -> tuple[str, str]:
    """Both readings of the text whole-row detection reads.

    Compiled code only, when the child has any: in raw code a
    ``{{ ref('orders') }} o`` binding hides behind the blanked
    string, so the alias would read as a bare value and every
    ref-aliasing child would consume every column. Raw code is
    read only when there is no compiled code. A whole-row read
    inside a Jinja branch the compiled target did not take is
    missed, as name matching misses it.
    """
    compiled_keys = ("compiled_code", "compiled_sql")
    if any(str(child_node.get(key) or "").strip() for key in compiled_keys):
        keys = compiled_keys
    else:
        keys = ("raw_code", "raw_sql")
    return (
        _readable_parts(child_node, keys),
        _readable_parts(child_node, keys, extra_line_comments=True),
    )


def _sql_tokens(normalized: str) -> list[str]:
    """Word, number, and symbol tokens of normalized SQL."""
    return _SQL_TOKEN_RE.findall(normalized)


def _is_word_token(token: str) -> bool:
    return token[0].isalpha() or token[0] == "_"


def _is_number_token(token: str) -> bool:
    return token[0].isdigit()


def _operand_before(tokens: list[str], index: int, parens: _Parens) -> bool:
    if index == 0:
        return False
    prev = tokens[index - 1]
    # Local allowlist: these words end an operand even though they
    # sit in the keyword set that binding detection relies on.
    if prev in ("end", "null", "true", "false"):
        return True
    if _is_number_token(prev):
        # A row limit (``top 10 *``) ends no operand: the star expands.
        return not (index >= 2 and tokens[index - 2] == "top")
    if prev == "]":
        return True
    if prev == ")":
        open_index = parens.open_of[index - 1]
        if open_index is None or open_index == 0:
            return True
        before = tokens[open_index - 1]
        # ``top (10) *`` and ``distinct on (x) *`` end no operand.
        return not (
            before == "top"
            or (before == "on" and open_index >= 2 and tokens[open_index - 2] == "distinct")
        )
    return _is_word_token(prev) and prev not in _NON_OPERAND_WORDS


def _operand_after(tokens: list[str], index: int) -> bool:
    cursor = index + 1
    while cursor < len(tokens) and tokens[cursor] in ("+", "-"):
        cursor += 1
    if cursor >= len(tokens):
        return False
    token = tokens[cursor]
    if token == "(" or _is_number_token(token):
        return True
    # Local allowlist: these words start an operand even though
    # they sit in the keyword set that binding detection relies on.
    if token in ("case", "null", "true", "false"):
        return True
    return _is_word_token(token) and token not in _NON_OPERAND_WORDS


def _star_expansions(tokens: list[str]) -> list[str | None]:
    """Star expansions in token order: the alias for ``alias.*``, else None.

    A star expands columns unless it is ``count(*)``, multiplication
    (an operand on both sides), or part of ``**``. Every other star
    expands, wherever it sits: inside a function call, parentheses,
    an expression, or after ``TOP``, ``ALL``, and hints.
    """
    expansions: list[str | None] = []
    parens = _paren_structure(tokens)
    for index, token in enumerate(tokens):
        if token != "*":
            continue
        prev = tokens[index - 1] if index else None
        if prev == "(" and index >= 2 and tokens[index - 2] == "count":
            continue
        if prev == ".":
            alias = tokens[index - 2] if index >= 2 else None
            expansions.append(alias if alias is not None and _is_word_token(alias) else None)
            continue
        if _operand_before(tokens, index, parens) and _operand_after(tokens, index):
            continue
        expansions.append(None)
    return expansions


def _qualified_star_aliases(normalized: str) -> list[str]:
    """Aliases in ``alias.*`` forms, read from tokens in linear time."""
    tokens = _sql_tokens(normalized)
    return [
        tokens[index - 2]
        for index in range(2, len(tokens))
        if tokens[index] in ("*", "**")
        and tokens[index - 1] == "."
        and _is_word_token(tokens[index - 2])
    ]


def _source_aliases(normalized: str) -> tuple[dict[str, list[str]], list[str]]:
    """(alias to every source ref it binds, source refs) from FROM and JOIN clauses."""
    alias_map: dict[str, list[str]] = {}
    sources: list[str] = []
    for ref, alias in _FROM_REF_RE.findall(normalized):
        sources.append(ref)
        if alias and alias not in _FROM_ALIAS_KEYWORDS:
            alias_map.setdefault(alias, []).append(ref)
    return alias_map, sources


def _parent_bound_aliases(
    alias_map: dict[str, list[str]], refs: set[str], names: set[str]
) -> set[str]:
    """Aliases bound to at least one parent ref, decided once per alias."""
    return {
        alias
        for alias, bound in alias_map.items()
        if any(_ref_is_parent(ref, refs, names) for ref in bound)
    }


def _depends_on_parent(parent_node: dict[str, Any], child_node: dict[str, Any]) -> bool:
    """True when the child's ``depends_on`` names the parent node."""
    depends = _as_str_list(_as_dict(child_node.get("depends_on")).get("nodes"))
    return (_as_optional_str(parent_node.get("unique_id")) or "") in depends


def _simple_star_reads_parent(
    sql: str, parent_node: dict[str, Any], child_node: dict[str, Any]
) -> bool:
    """Return True if a simple star form in ``sql`` expands the parent node.

    The floor under token-level detection: a star after SELECT or
    a comma, or a qualified ``alias.*``, read on the raw SQL text
    with comments and strings intact. Token-level detection only
    adds reads beyond this rule.
    """
    normalized = _normalize_ref(sql)
    bare = _BARE_STAR_RE.search(normalized) is not None
    qualified = _qualified_star_aliases(normalized)
    if not bare and not qualified:
        return False
    refs, names = _parent_refs(parent_node)
    alias_map, sources = _source_aliases(normalized)
    depends_on_parent = _depends_on_parent(parent_node, child_node)
    if qualified:
        parent_aliases = _parent_bound_aliases(alias_map, refs, names)
        for alias in qualified:
            if alias in alias_map:
                if alias in parent_aliases:
                    return True
            elif alias in names or depends_on_parent:
                return True
        if not bare:
            return False
    if any(_ref_is_parent(source, refs, names) for source in sources):
        return True
    return depends_on_parent


def _token_star_reads_parent(
    readable: str,
    parent_node: dict[str, Any],
    child_node: dict[str, Any],
) -> bool:
    """True when one reading's star expansions read the parent."""
    expansions = _star_expansions(_sql_tokens(readable))
    if not expansions:
        return False
    refs, names = _parent_refs(parent_node)
    alias_map, sources = _source_aliases(readable)
    depends_on_parent = _depends_on_parent(parent_node, child_node)
    parent_aliases = _parent_bound_aliases(alias_map, refs, names)
    bare = False
    for alias in expansions:
        if alias is None:
            bare = True
            continue
        if alias in alias_map:
            if alias in parent_aliases:
                return True
            continue
        if alias in names or depends_on_parent:
            return True
    if not bare:
        return False
    if any(_ref_is_parent(source, refs, names) for source in sources):
        return True
    if not sources:
        return True
    return depends_on_parent


def _star_reads_parent(
    sql: str,
    readings: tuple[str, str],
    parent_node: dict[str, Any],
    child_node: dict[str, Any],
) -> bool:
    """Return True if a star in ``sql`` expands the parent node's columns.

    The simple star forms decide first, on the raw text. Token
    detection then adds the stars those forms miss: wrapped stars
    and stars after ``TOP``, ``ALL``, and hints, classified on
    readable text so multiplication and ``count(*)`` stay
    attributable. Both readings run and their reads union: a star
    either reading expands counts. A qualified star attributes
    only through an explicit FROM/JOIN alias; a qualifier that
    is no alias (a CTE name, a bare source name, an unbound
    alias) counts as the parent when the child depends on it,
    because attributing it to its named source needs scope
    analysis token matching does not do.
    """
    if _simple_star_reads_parent(sql, parent_node, child_node):
        return True
    return any(_token_star_reads_parent(reading, parent_node, child_node) for reading in readings)


_BINDING_KEYWORDS = _NON_OPERAND_WORDS | _FROM_ALIAS_KEYWORDS


def _dotted_runs(tokens: list[str]) -> list[tuple[int, int, str]]:
    """Dotted identifier runs as (start, end, ref) token spans."""
    runs: list[tuple[int, int, str]] = []
    index = 0
    while index < len(tokens):
        if not _is_word_token(tokens[index]):
            index += 1
            continue
        start = index
        parts = [tokens[index]]
        index += 1
        while (
            index + 1 < len(tokens) and tokens[index] == "." and _is_word_token(tokens[index + 1])
        ):
            parts.append(tokens[index + 1])
            index += 2
        runs.append((start, index, ".".join(parts)))
    return runs


def _alias_after_run(tokens: list[str], run_end: int) -> tuple[int, str] | None:
    """(index, alias) bound right after a reference run, or None."""
    cursor = run_end
    if cursor < len(tokens) and tokens[cursor] == "as":
        cursor += 1
    if (
        cursor < len(tokens)
        and _is_word_token(tokens[cursor])
        and tokens[cursor] not in _BINDING_KEYWORDS
    ):
        return cursor, tokens[cursor]
    return None


def _whole_row_reads_parent(
    readings: tuple[str, str], parent_node: dict[str, Any], child_node: dict[str, Any]
) -> bool:
    """Return True if either reading uses a parent alias as a value.

    An alias used as a value (``to_json(o)``, a bare ``o`` in the
    select list, a cast) reads every column of its row. A qualified
    read (``o.amount``) attributes to that column instead, and the
    binding itself is not a read. Parent aliases come from the
    identifier bound after a parent reference — in a FROM or JOIN
    clause or a comma join alike — plus the parent's own names.
    When the child depends on the parent but no parent reference
    appears, every FROM/JOIN alias counts, so an unattributable
    whole-row read still keeps the columns.
    """
    return any(
        _whole_row_reads_in_reading(reading, parent_node, child_node) for reading in readings
    )


def _whole_row_reads_in_reading(
    readable: str, parent_node: dict[str, Any], child_node: dict[str, Any]
) -> bool:
    """True when one reading uses a parent alias as a whole-row value."""
    tokens = _sql_tokens(readable)
    refs, names = _parent_refs(parent_node)
    runs = _dotted_runs(tokens)
    parent_aliases = set(names)
    binding_indices: set[int] = set()
    parent_ref_found = False
    for _start, end, ref in runs:
        if not _ref_is_parent(ref, refs, names):
            continue
        parent_ref_found = True
        alias = _alias_after_run(tokens, end)
        if alias is not None:
            binding_indices.add(alias[0])
            parent_aliases.add(alias[1])
    if not parent_ref_found and _depends_on_parent(parent_node, child_node):
        for start, end, _ref in runs:
            if start == 0 or tokens[start - 1] not in ("from", "join"):
                continue
            alias = _alias_after_run(tokens, end)
            if alias is not None:
                binding_indices.add(alias[0])
                parent_aliases.add(alias[1])
    if not parent_aliases:
        return False
    for index, token in enumerate(tokens):
        if token not in parent_aliases or index in binding_indices:
            continue
        prev = tokens[index - 1] if index else None
        nxt = tokens[index + 1] if index + 1 < len(tokens) else None
        if prev == "." or nxt == "." or prev == "as":
            continue
        if prev in ("from", "join"):
            continue
        # A CTE name defines its result (``orders as (select ...)``);
        # it is not a whole-row value.
        if nxt == "as" and index + 2 < len(tokens) and tokens[index + 2] == "(":
            continue
        return True
    return False


_SET_OPERATORS = ("union", "intersect", "except", "minus")
_WHOLE_RELATION_HEADS = ("table", "summarize", "describe", "show")


class _Parens(NamedTuple):
    """Parenthesis structure of one token list, from a single stack pass.

    ``open_of[close]`` is the ``(`` matching each ``)``, or None when
    the stack is empty there. ``close_of[open]`` is the ``)`` matching
    each matched ``(``. ``group[i]`` is the innermost enclosing ``(``
    of token ``i``, or -1 at top level; a paren token belongs to the
    group outside it. ``balanced`` is False when a close finds an
    empty stack or any open is left unmatched.
    """

    open_of: dict[int, int | None]
    close_of: dict[int, int]
    group: list[int]
    balanced: bool


def _paren_structure(tokens: list[str], quoted: list[bool] | None = None) -> _Parens:
    """Paren pairs, per-token groups, and balance in one forward pass.

    When ``quoted`` is given, quoted parens count as ordinary tokens.
    """
    open_of: dict[int, int | None] = {}
    close_of: dict[int, int] = {}
    group: list[int] = []
    stack: list[int] = []
    balanced = True
    for index, token in enumerate(tokens):
        is_paren = quoted is None or not quoted[index]
        if token == ")" and is_paren:
            if stack:
                opener = stack.pop()
                open_of[index] = opener
                close_of[opener] = index
            else:
                open_of[index] = None
                balanced = False
            group.append(stack[-1] if stack else -1)
        else:
            group.append(stack[-1] if stack else -1)
            if token == "(" and is_paren:
                stack.append(index)
    if stack:
        balanced = False
    return _Parens(open_of, close_of, group, balanced)


def _block_lookups(
    tokens: list[str], parens: _Parens, quoted: list[bool] | None
) -> tuple[dict[int, list[int]], dict[int, list[int]]]:
    """Per-group terminator and select indices, each in ascending order.

    A terminator is a ``;`` or set operator. When ``quoted`` is given,
    quoted tokens are skipped.
    """
    terminators: dict[int, list[int]] = {}
    selects: dict[int, list[int]] = {}
    for index, token in enumerate(tokens):
        if quoted is not None and quoted[index]:
            continue
        if token == ";" or token in _SET_OPERATORS:
            terminators.setdefault(parens.group[index], []).append(index)
        elif token == "select":
            selects.setdefault(parens.group[index], []).append(index)
    return terminators, selects


def _from_positions(
    tokens: list[str], parens: _Parens, quoted: list[bool] | None
) -> dict[int, list[int]]:
    """Per-group ``from`` indices, each in ascending order.

    When ``quoted`` is given, quoted tokens are skipped.
    """
    froms: dict[int, list[int]] = {}
    for index, token in enumerate(tokens):
        if token == "from" and (quoted is None or not quoted[index]):
            froms.setdefault(parens.group[index], []).append(index)
    return froms


def _grouped_starts(parens: _Parens, starts: list[int]) -> dict[int, list[int]]:
    """Run starts per group, each in ascending order."""
    grouped: dict[int, list[int]] = {}
    for start in sorted(starts):
        grouped.setdefault(parens.group[start], []).append(start)
    return grouped


def _block_end(
    parens: _Parens,
    terminators: dict[int, list[int]],
    base: int,
    opening: int,
    token_count: int,
) -> int:
    """End of the block an opening ``from`` owns.

    The next terminator in its group, else its group's close, else the
    end of the tokens.
    """
    ends = terminators.get(base, [])
    cursor = bisect.bisect_right(ends, opening)
    if cursor < len(ends):
        return ends[cursor]
    if base >= 0:
        return parens.close_of[base]
    return token_count


def _insert_prefix_opens(
    tokens: list[str],
    index: int,
    parens: _Parens,
    run_start_by_end: dict[int, int],
    quoted: list[bool] | None,
) -> bool:
    """True when the ``from`` at ``index`` follows an INSERT INTO prefix.

    Walks back over an optional column list, BY NAME or POSITION,
    and an AS alias, to a relation run, INTO, and INSERT [OR
    REPLACE|IGNORE]. Every step is O(1): the column list comes
    from ``open_of`` and the relation from the run-end map. When
    ``quoted`` is given, keywords and parens must be unquoted;
    relation and alias words may be quoted. Any failed check means
    the context doesn't apply.
    """

    def plain(cursor: int, value: str) -> bool:
        return tokens[cursor] == value and (quoted is None or not quoted[cursor])

    cursor = index - 1
    if plain(cursor, ")"):
        opener = parens.open_of.get(cursor)
        if opener is None:
            return False
        cursor = opener - 1
    if cursor < 0:
        return False
    if (
        cursor - 1 >= 0
        and (plain(cursor, "name") or plain(cursor, "position"))
        and plain(cursor - 1, "by")
    ):
        cursor -= 2
    if cursor < 0:
        return False
    if cursor - 1 >= 0 and _is_word_token(tokens[cursor]) and plain(cursor - 1, "as"):
        cursor -= 2
    if cursor < 0:
        return False
    start = run_start_by_end.get(cursor + 1)
    if start is None:
        return False
    cursor = start - 1
    if cursor < 0 or not plain(cursor, "into"):
        return False
    if cursor - 1 >= 0 and plain(cursor - 1, "insert"):
        return True
    return (
        cursor - 3 >= 0
        and (plain(cursor - 1, "replace") or plain(cursor - 1, "ignore"))
        and plain(cursor - 2, "or")
        and plain(cursor - 3, "insert")
    )


def _explain_prefix_opens(
    tokens: list[str], index: int, parens: _Parens, quoted: list[bool] | None
) -> bool:
    """True when the ``from`` at ``index`` follows an EXPLAIN prefix.

    EXPLAIN is always a statement head, so it must stand at index 0
    or after a ``;``; otherwise a column named ``explain`` would
    open. The prefix is ``explain`` alone, ``explain analyze`` (or
    ``analyse``), or ``explain (...)`` matched through ``open_of``.
    When ``quoted`` is given, keywords, parens and the ``;`` must
    be unquoted.
    """

    def plain(cursor: int, value: str) -> bool:
        return tokens[cursor] == value and (quoted is None or not quoted[cursor])

    def at_start(cursor: int) -> bool:
        return cursor == 0 or (cursor - 1 >= 0 and plain(cursor - 1, ";"))

    prev = index - 1
    if plain(prev, "explain") and at_start(prev):
        return True
    if (
        prev - 1 >= 0
        and (plain(prev, "analyze") or plain(prev, "analyse"))
        and plain(prev - 1, "explain")
        and at_start(prev - 1)
    ):
        return True
    if plain(prev, ")"):
        opener = parens.open_of.get(prev)
        return (
            opener is not None
            and opener - 1 >= 0
            and plain(opener - 1, "explain")
            and at_start(opener - 1)
        )
    return False


def _from_opens_query(
    tokens: list[str], index: int, parens: _Parens, run_start_by_end: dict[int, int] | None = None
) -> bool:
    """True when the ``from`` at ``index`` opens a FROM-first query block.

    ``run_start_by_end`` maps a dotted run's end index (exclusive) to its
    start; when None it is built from ``_dotted_runs``. The
    hot-path callers always pass it, so the check stays O(1) per
    ``from``.
    """
    if run_start_by_end is None:
        run_start_by_end = {end: start for start, end, _ref in _dotted_runs(tokens)}
    if index == 0:
        return True
    prev = tokens[index - 1]
    if prev in ("(", ";", "as", "summarize", "describe", "show"):
        return True
    cursor = index - 1
    if prev == "name" and cursor - 1 >= 0 and tokens[cursor - 1] == "by":
        cursor -= 2
        if cursor < 0:
            return False
    if tokens[cursor] in ("all", "distinct"):
        cursor -= 1
        if cursor < 0:
            return False
    if tokens[cursor] in _SET_OPERATORS:
        return True
    if _insert_prefix_opens(tokens, index, parens, run_start_by_end, None):
        return True
    if _explain_prefix_opens(tokens, index, parens, None):
        return True
    if index >= 2 and tokens[index - 1] == "table" and tokens[index - 2] == "as":
        return True
    if prev != ")":
        return False
    open_index = parens.open_of[index - 1]
    if open_index is None or open_index < 1:
        return False
    if tokens[open_index - 1] == "as":
        return True
    if (
        open_index >= 2
        and tokens[open_index - 1] == "materialized"
        and tokens[open_index - 2] == "as"
    ):
        return True
    return (
        open_index >= 3
        and tokens[open_index - 1] == "materialized"
        and tokens[open_index - 2] == "not"
        and tokens[open_index - 3] == "as"
    )


def _head_reads_parent(
    tokens: list[str],
    runs: list[tuple[int, int, str]],
    refs: set[str],
    names: set[str],
    parent_node: dict[str, Any],
    child_node: dict[str, Any],
) -> bool:
    """True when a whole-relation head reads the parent without naming columns."""
    run_by_start = {start: ref for start, _end, ref in runs}
    head_found = False
    for index, token in enumerate(tokens):
        if token not in _WHOLE_RELATION_HEADS:
            continue
        cursor = index + 1
        if cursor < len(tokens) and tokens[cursor] == "(":
            cursor += 1
        ref = run_by_start.get(cursor)
        if ref is None:
            continue
        head_found = True
        if _ref_is_parent(ref, refs, names):
            return True
    return (
        head_found
        and not any(_ref_is_parent(ref, refs, names) for _start, _end, ref in runs)
        and _depends_on_parent(parent_node, child_node)
    )


def _from_first_reads_parent(
    tokens: list[str],
    parent_runs: list[tuple[int, int, str]],
    parent_node: dict[str, Any],
    child_node: dict[str, Any],
) -> bool:
    """True when a select-less FROM-first block reads the parent whole.

    Each opening ``from`` owns the tokens after it, up to its block
    end at its own depth. A block with a ``select`` at its own depth
    names its columns, so only select-less blocks count, and only
    parent runs at the block's own depth. When the parentheses
    don't balance, block ends can't be trusted, so any opening
    ``from`` counts instead.
    """
    parens = _paren_structure(tokens)
    run_start_by_end = {end: start for start, end, _ref in _dotted_runs(tokens)}
    openings = [
        index
        for index, token in enumerate(tokens)
        if token == "from" and _from_opens_query(tokens, index, parens, run_start_by_end)
    ]
    if not openings:
        return False
    depends = _depends_on_parent(parent_node, child_node)
    if not parent_runs and not depends:
        return False
    if not parens.balanced:
        return True
    terminators, selects = _block_lookups(tokens, parens, None)
    run_starts = _grouped_starts(parens, [start for start, _end, _ref in parent_runs])
    block_found = False
    for opening in openings:
        base = parens.group[opening]
        end = _block_end(parens, terminators, base, opening, len(tokens))
        group_selects = selects.get(base, [])
        cursor = bisect.bisect_right(group_selects, opening)
        if cursor < len(group_selects) and group_selects[cursor] < end:
            continue
        block_found = True
        starts = run_starts.get(base, [])
        cursor = bisect.bisect_right(starts, opening)
        if cursor < len(starts) and starts[cursor] < end:
            return True
    return block_found and not parent_runs and depends


def _implicit_reads_in_reading(
    readable: str, parent_node: dict[str, Any], child_node: dict[str, Any]
) -> bool:
    """True when one reading reads the parent without naming columns."""
    tokens = _sql_tokens(readable)
    refs, names = _parent_refs(parent_node)
    runs = _dotted_runs(tokens)
    parent_runs = [run for run in runs if _ref_is_parent(run[2], refs, names)]
    form = False
    for index, token in enumerate(tokens):
        following = tokens[index + 1] if index + 1 < len(tokens) else None
        if token == "natural":
            cursor = index + 1
            while cursor < len(tokens) and tokens[cursor] in (
                "left",
                "right",
                "full",
                "inner",
                "outer",
                "semi",
                "anti",
            ):
                cursor += 1
            form = form or (cursor < len(tokens) and tokens[cursor] == "join")
        elif (
            token in ("pivot", "unpivot", "pivot_wider", "pivot_longer")
            or (token == "columns" and following == "(")
            or (token == "$" and following is not None and _is_number_token(following))
            or (token == "#" and following is not None and _is_number_token(following))
        ):
            form = True
    if form and (parent_runs or _depends_on_parent(parent_node, child_node)):
        return True
    if _head_reads_parent(tokens, runs, refs, names, parent_node, child_node):
        return True
    if _from_first_reads_parent(tokens, parent_runs, parent_node, child_node):
        return True

    def alias_list(run: tuple[int, int, str]) -> bool:
        alias = _alias_after_run(tokens, run[1])
        return alias is not None and alias[0] + 1 < len(tokens) and tokens[alias[0] + 1] == "("

    if any(alias_list(run) for run in parent_runs):
        return True
    return (
        not parent_runs
        and _depends_on_parent(parent_node, child_node)
        and any(
            start > 0 and tokens[start - 1] in ("from", "join") and alias_list((start, end, ref))
            for start, end, ref in runs
        )
    )


def _implicit_reads_parent(
    readings: tuple[str | _KeywordView, str | _KeywordView],
    parent_node: dict[str, Any],
    child_node: dict[str, Any],
) -> bool:
    """True if either reading has an implicit read of the parent.

    A natural join (including semi and anti), a pivot or unpivot
    (including DuckDB's pivot_wider and pivot_longer), a DuckDB
    ``COLUMNS(...)`` selection, a positional ``$N`` or ``#N``
    reference, a table-alias column list, a whole-relation head
    (``TABLE``, ``SUMMARIZE``, ``DESCRIBE`` or ``SHOW`` of the
    relation), and a FROM-first query without a select list
    (including after an ``INSERT INTO <table>`` prefix, an
    ``EXPLAIN`` prefix, and ``AS TABLE`` in a macro) can
    each read any parent column without naming it, so they keep
    every parent column. Both readings run and their reads union.
    When a reading's quoting reads, the quote-aware pass decides
    alone: a keyword written as a quoted identifier is a name and
    forms none of these. A whole-relation head reads its relation
    wherever it stands; a ``SUMMARIZE``, ``DESCRIBE`` or ``SHOW``
    word inside a select list is a column name and opens no
    FROM-first block. A ``SUMMARIZE``, ``DESCRIBE`` or ``SHOW``
    word in a select list, and ``#`` after a closing parenthesis,
    are judged only when the SQL's parentheses balance; otherwise
    they count as reads. When the quoting can't be read, the blind
    pass OR'd with the quoted-aware pass decides instead, so every
    form counts, quoted or not. A plain string becomes a view with
    no quoted flags.
    """
    for reading in readings:
        if isinstance(reading, _KeywordView):
            view = reading
            text = reading.reading
        else:
            tokens = _sql_tokens(reading)
            view = _KeywordView(tokens, [False] * len(tokens), True, reading)
            text = reading
        if view.readable:
            if _view_implicit_reads(view, parent_node, child_node):
                return True
        else:
            if _implicit_reads_in_reading(text, parent_node, child_node):
                return True
            if _quoted_pass_reads_view(view, parent_node, child_node):
                return True
    return False


class _KeywordView(NamedTuple):
    """One reading's tokens plus per-token quoted flags.

    ``tokens`` is exactly ``_sql_tokens`` of the reading, so runs
    and refs see what they see today. ``quoted[i]`` is True when
    token ``i`` came from inside a quoted identifier. ``readable``
    is False when the quoting can't be read; then the flags are
    all False. ``reading`` is the normalized text the blind pass
    reads.
    """

    tokens: list[str]
    quoted: list[bool]
    readable: bool
    reading: str


_SIMPLE_BRACKET_EXCLUDED = "[](),'\"`"


def _scan_quoted_spans(text: str) -> tuple[list[str], list[bool]] | None:
    """Kept chars and quoted flags reproducing quote removal, or None when unreadable.

    Every ``"``, `` ` ``, ``[`` and ``]`` is removed, as
    ``_normalize_ref`` removes them; kept characters inside a
    quoted span are flagged. A ``"…"`` span treats ``""`` as an
    escaped quote, and a ```…` `` span treats ``` `` ``` the same
    way. A simple ``[…]`` span holds no nested brackets, parens,
    commas, or quotes; anything else in brackets is ordinary
    text whose brackets must balance, and a ``;`` inside
    non-simple brackets can't be classified, so it reads as
    unreadable instead of ending a block. A dot directly
    between a closing and an opening identifier quote belongs to
    the quoted path. None means the quoting can't be read:
    an unterminated span, an ambiguous ``]]``, or unbalanced or
    stray brackets.
    """
    chars: list[str] = []
    flags: list[bool] = []
    bracket_depth = 0
    index, end = 0, len(text)
    while index < end:
        char = text[index]
        if char == '"' or char == "`":
            cursor = index + 1
            closed = False
            while cursor < end:
                if text[cursor] == char:
                    if cursor + 1 < end and text[cursor + 1] == char:
                        cursor += 2
                        continue
                    closed = True
                    break
                cursor += 1
            if not closed:
                return None
            inner = index + 1
            while inner < cursor:
                if text[inner] == char:
                    inner += 2 if inner + 1 < cursor and text[inner + 1] == char else 1
                    continue
                if text[inner] == ";" and bracket_depth > 0:
                    return None
                chars.append(text[inner])
                flags.append(True)
                inner += 1
            index = cursor + 1
        elif char == "[":
            cursor = index + 1
            simple = True
            while cursor < end and text[cursor] != "]":
                if text[cursor] in _SIMPLE_BRACKET_EXCLUDED:
                    simple = False
                    break
                cursor += 1
            if simple and cursor < end:
                for inner in range(index + 1, cursor):
                    if text[inner] == ";" and bracket_depth > 0:
                        return None
                    chars.append(text[inner])
                    flags.append(True)
                index = cursor + 1
                if index < end and text[index] == "]":
                    return None
            else:
                bracket_depth += 1
                index += 1
        elif char == "]":
            if bracket_depth == 0:
                return None
            bracket_depth -= 1
            index += 1
        elif (
            char == "."
            and index > 0
            and text[index - 1] in '"`]'
            and index + 1 < end
            and text[index + 1] in '"`['
        ):
            chars.append(char)
            flags.append(True)
            index += 1
        else:
            if char == ";" and bracket_depth > 0:
                return None
            chars.append(char)
            flags.append(False)
            index += 1
    if bracket_depth != 0:
        return None
    return chars, flags


def _quoted_token_flags(joined: str, reading: str) -> tuple[list[bool], bool]:
    """Per-token quoted flags for a reading, and whether the quoting reads."""
    scanned = _scan_quoted_spans(joined)
    if scanned is None:
        return [], False
    kept_chars, kept_flags = scanned
    no_quotes = "".join(kept_chars)
    stripped = no_quotes.strip()
    lead = len(no_quotes) - len(no_quotes.lstrip())
    mask = kept_flags[lead : lead + len(stripped)]
    lowered = stripped.lower()
    if len(lowered) != len(stripped) or lowered != reading:
        return [], False
    flags: list[bool] = []
    for match in _SQL_TOKEN_RE.finditer(reading):
        span = mask[match.start() : match.end()]
        if all(span):
            flags.append(True)
        elif not any(span):
            flags.append(False)
        else:
            return [], False
    return flags, True


def _keyword_view_for_parts(
    child_node: dict[str, Any], keys: tuple[str, ...], *, extra_line_comments: bool = False
) -> _KeywordView:
    """The keyword view built from the same parts as its reading."""
    stripped_parts: list[str] = []
    raw_fallback = False
    for key in keys:
        part = str(child_node.get(key) or "")
        if not part.strip():
            continue
        stripped = _strip_sql_noise(part, extra_line_comments=extra_line_comments)
        if stripped is None:
            raw_fallback = True
            stripped_parts.append(part)
        else:
            stripped_parts.append(stripped)
    joined = "\n".join(stripped_parts)
    reading = _normalize_ref(joined)
    tokens = _sql_tokens(reading)
    flags, readable = _quoted_token_flags(joined, reading)
    if raw_fallback:
        readable = False
    if not readable:
        flags = [False] * len(tokens)
    return _KeywordView(tokens, flags, readable, reading)


def _keyword_views(child_node: dict[str, Any]) -> tuple[_KeywordView, _KeywordView]:
    """Keyword views for both readings; the keys mirror ``_readable_sql``."""
    keys = ("compiled_code", "raw_code", "compiled_sql", "raw_sql")
    return (
        _keyword_view_for_parts(child_node, keys),
        _keyword_view_for_parts(child_node, keys, extra_line_comments=True),
    )


def _view_unquoted(view: _KeywordView, index: int, value: str) -> bool:
    """True when token ``index`` is an unquoted ``value``."""
    return view.tokens[index] == value and not view.quoted[index]


def _view_head_in_select_list(
    view: _KeywordView,
    index: int,
    parens: _Parens,
    lookups: tuple[dict[int, list[int]], dict[int, list[int]], dict[int, list[int]]],
) -> bool:
    """True when the head at ``index`` sits in a select list, quoted-aware.

    The nearest preceding unquoted ``select``, ``from``, terminator
    or group open at the head's own group decides: True exactly when
    it is a ``select``. Each lookup is a bisect over a per-group
    sorted position list, so this is logarithmic per head.
    """
    selects, froms, terminators = lookups
    base = parens.group[index]
    nearest = base
    for positions in (selects.get(base, []), froms.get(base, []), terminators.get(base, [])):
        cursor = bisect.bisect_left(positions, index) - 1
        if cursor >= 0 and positions[cursor] > nearest:
            nearest = positions[cursor]
    group_selects = selects.get(base, [])
    cursor = bisect.bisect_left(group_selects, index) - 1
    return cursor >= 0 and group_selects[cursor] == nearest


def _hash_is_positional(view: _KeywordView, index: int, parens: _Parens) -> bool:
    """True when the ``#`` at ``index`` starts a positional reference.

    A ``#`` after an operand is the Postgres XOR operator. The
    operand rule is the star check's, and it errs the same way the
    star check does: whatever precedes ``#`` decides by
    ``_operand_before``. A quoted token is a name, hence an operand.
    When the parentheses don't balance, a ``#`` after ``)`` counts
    as positional: the match can't be trusted. An operator keyword
    takes a right operand, so a ``#`` after one is positional too.
    A ``#`` inside quotes or brackets, as in a DuckDB list, always
    starts a positional reference: it has no value right before it.
    """
    if view.quoted[index]:
        return True
    if index > 0 and view.quoted[index - 1]:
        return False
    if not parens.balanced and index > 0 and _view_unquoted(view, index - 1, ")"):
        return True
    if (
        index > 0
        and _is_word_token(view.tokens[index - 1])
        and not view.quoted[index - 1]
        and view.tokens[index - 1] in _RIGHT_OPERAND_KEYWORDS
    ):
        return True
    if (
        index > 1
        and _view_unquoted(view, index - 1, "zone")
        and _view_unquoted(view, index - 2, "time")
    ):
        return True
    return not _operand_before(view.tokens, index, parens)


def _view_from_opens_query(
    view: _KeywordView,
    index: int,
    parens: _Parens,
    run_start_by_end: dict[int, int] | None = None,
    *,
    heads_in_select_list_are_names: bool = False,
    lookups: tuple[dict[int, list[int]], dict[int, list[int]], dict[int, list[int]]] | None = None,
) -> bool:
    """True when the ``from`` at ``index`` opens a FROM-first query block.

    ``run_start_by_end`` maps a dotted run's end index (exclusive) to its
    start; when None it is built from ``_dotted_runs``. The
    hot-path callers always pass it, so the check stays O(1) per
    ``from``. With ``heads_in_select_list_are_names``, a ``summarize``,
    ``describe`` or ``show`` word inside a select list is a column
    name and opens no block; otherwise heads open anywhere, as they
    always have.
    """
    if run_start_by_end is None:
        run_start_by_end = {end: start for start, end, _ref in _dotted_runs(view.tokens)}
    if index == 0:
        return True
    prev = view.tokens[index - 1]
    if prev in ("(", ";", "as") and not view.quoted[index - 1]:
        return True
    if (
        prev in ("summarize", "describe", "show")
        and not view.quoted[index - 1]
        and (
            not heads_in_select_list_are_names
            or lookups is None
            or not _view_head_in_select_list(view, index - 1, parens, lookups)
        )
    ):
        return True
    cursor = index - 1
    if (
        _view_unquoted(view, cursor, "name")
        and cursor - 1 >= 0
        and _view_unquoted(view, cursor - 1, "by")
    ):
        cursor -= 2
        if cursor < 0:
            return False
    if view.tokens[cursor] in ("all", "distinct") and not view.quoted[cursor]:
        cursor -= 1
        if cursor < 0:
            return False
    if view.tokens[cursor] in _SET_OPERATORS and not view.quoted[cursor]:
        return True
    if _insert_prefix_opens(view.tokens, index, parens, run_start_by_end, view.quoted):
        return True
    if _explain_prefix_opens(view.tokens, index, parens, view.quoted):
        return True
    if (
        index >= 2
        and _view_unquoted(view, index - 1, "table")
        and _view_unquoted(view, index - 2, "as")
    ):
        return True
    if not _view_unquoted(view, index - 1, ")"):
        return False
    open_index = parens.open_of[index - 1]
    if open_index is None or open_index < 1:
        return False
    if _view_unquoted(view, open_index - 1, "as"):
        return True
    if (
        open_index >= 2
        and _view_unquoted(view, open_index - 1, "materialized")
        and _view_unquoted(view, open_index - 2, "as")
    ):
        return True
    return (
        open_index >= 3
        and _view_unquoted(view, open_index - 1, "materialized")
        and _view_unquoted(view, open_index - 2, "not")
        and _view_unquoted(view, open_index - 3, "as")
    )


def _view_alias_after_run(view: _KeywordView, run_end: int) -> tuple[int, str] | None:
    """(index, alias) bound right after a reference run, quoted-aware.

    A quoted word is always a valid alias, even when it spells a
    keyword; an unquoted word is an alias only when it is not a
    binding keyword, as in the shared finder.
    """
    tokens = view.tokens
    cursor = run_end
    if cursor < len(tokens) and _view_unquoted(view, cursor, "as"):
        cursor += 1
    if (
        cursor < len(tokens)
        and _is_word_token(tokens[cursor])
        and (view.quoted[cursor] or tokens[cursor] not in _BINDING_KEYWORDS)
    ):
        return cursor, tokens[cursor]
    return None


def _view_coarse_form(view: _KeywordView, parens: _Parens) -> bool:
    """True when an unquoted coarse form reads without naming columns.

    Mirrors the blind coarse loop: word keywords count only unquoted,
    while the ``$N`` and ``#N`` symbol forms ignore quoting, and ``#``
    counts only with no operand before it.
    """
    tokens = view.tokens
    form = False
    for index, token in enumerate(tokens):
        following = tokens[index + 1] if index + 1 < len(tokens) else None
        if token == "natural" and not view.quoted[index]:
            cursor = index + 1
            while (
                cursor < len(tokens)
                and tokens[cursor]
                in (
                    "left",
                    "right",
                    "full",
                    "inner",
                    "outer",
                    "semi",
                    "anti",
                )
                and not view.quoted[cursor]
            ):
                cursor += 1
            form = form or (
                cursor < len(tokens) and tokens[cursor] == "join" and not view.quoted[cursor]
            )
        elif (
            token in ("pivot", "unpivot", "pivot_wider", "pivot_longer")
            and not view.quoted[index]
            or (
                token == "columns"
                and not view.quoted[index]
                and index + 1 < len(tokens)
                and _view_unquoted(view, index + 1, "(")
            )
            or (token == "$" and following is not None and _is_number_token(following))
            or (
                token == "#"
                and following is not None
                and _is_number_token(following)
                and _hash_is_positional(view, index, parens)
            )
        ):
            form = True
    return form


def _view_head_reads_parent(
    view: _KeywordView,
    runs: list[tuple[int, int, str]],
    refs: set[str],
    names: set[str],
    parent_node: dict[str, Any],
    child_node: dict[str, Any],
) -> bool:
    """True when an unquoted whole-relation head reads the parent whole.

    Mirrors the blind head check: the head and its optional ``(``
    count only unquoted, wherever they stand.
    """
    tokens = view.tokens
    run_by_start = {start: ref for start, _end, ref in runs}
    head_found = False
    for index, token in enumerate(tokens):
        if token not in _WHOLE_RELATION_HEADS or view.quoted[index]:
            continue
        cursor = index + 1
        if cursor < len(tokens) and _view_unquoted(view, cursor, "("):
            cursor += 1
        ref = run_by_start.get(cursor)
        if ref is None:
            continue
        head_found = True
        if _ref_is_parent(ref, refs, names):
            return True
    return (
        head_found
        and not any(_ref_is_parent(ref, refs, names) for _start, _end, ref in runs)
        and _depends_on_parent(parent_node, child_node)
    )


def _view_from_first_reads(
    view: _KeywordView,
    parent_runs: list[tuple[int, int, str]],
    parent_node: dict[str, Any],
    child_node: dict[str, Any],
    *,
    heads_in_select_list_are_names: bool = False,
) -> bool:
    """True when a select-less FROM-first block reads the parent whole, quoted-aware.

    Like the blind check, but keywords, block ends and the select
    skip only see unquoted tokens, and depth counts unquoted
    parens only. When the quoting can't be read, any opening
    ``from`` counts instead: block ends can't be trusted.
    """
    tokens = view.tokens
    parens = _paren_structure(tokens, view.quoted)
    run_start_by_end = {end: start for start, end, _ref in _dotted_runs(tokens)}
    terminators, selects = _block_lookups(tokens, parens, view.quoted)
    names_in_list = heads_in_select_list_are_names and parens.balanced
    lookups = None
    if names_in_list:
        lookups = (
            selects,
            _from_positions(tokens, parens, view.quoted),
            terminators,
        )
    openings = [
        index
        for index, token in enumerate(tokens)
        if token == "from"
        and _view_unquoted(view, index, "from")
        and _view_from_opens_query(
            view,
            index,
            parens,
            run_start_by_end,
            heads_in_select_list_are_names=names_in_list,
            lookups=lookups,
        )
    ]
    if not openings:
        return False
    depends = _depends_on_parent(parent_node, child_node)
    if not parent_runs and not depends:
        return False
    if not parens.balanced or not view.readable:
        return True
    run_starts = _grouped_starts(parens, [start for start, _end, _ref in parent_runs])
    block_found = False
    for opening in openings:
        base = parens.group[opening]
        end = _block_end(parens, terminators, base, opening, len(tokens))
        group_selects = selects.get(base, [])
        cursor = bisect.bisect_right(group_selects, opening)
        if cursor < len(group_selects) and group_selects[cursor] < end:
            continue
        block_found = True
        starts = run_starts.get(base, [])
        cursor = bisect.bisect_right(starts, opening)
        if cursor < len(starts) and starts[cursor] < end:
            return True
    return block_found and not parent_runs and depends


def _quoted_pass_reads_view(
    view: _KeywordView,
    parent_node: dict[str, Any],
    child_node: dict[str, Any],
    *,
    heads_in_select_list_are_names: bool = False,
) -> bool:
    """True when the quoted-aware pass reads the parent without naming columns."""
    tokens = view.tokens
    refs, names = _parent_refs(parent_node)
    runs = _dotted_runs(tokens)
    parent_runs = [run for run in runs if _ref_is_parent(run[2], refs, names)]
    if _view_from_first_reads(
        view,
        parent_runs,
        parent_node,
        child_node,
        heads_in_select_list_are_names=heads_in_select_list_are_names,
    ):
        return True

    def alias_list(run: tuple[int, int, str]) -> bool:
        alias = _view_alias_after_run(view, run[1])
        return (
            alias is not None
            and alias[0] + 1 < len(tokens)
            and _view_unquoted(view, alias[0] + 1, "(")
        )

    if any(alias_list(run) for run in parent_runs):
        return True
    return (
        not parent_runs
        and _depends_on_parent(parent_node, child_node)
        and any(
            start > 0
            and (_view_unquoted(view, start - 1, "from") or _view_unquoted(view, start - 1, "join"))
            and alias_list((start, end, ref))
            for start, end, ref in runs
        )
    )


def _view_implicit_reads(
    view: _KeywordView, parent_node: dict[str, Any], child_node: dict[str, Any]
) -> bool:
    """True when the quote-aware pass reads the parent without naming columns.

    Decides alone when the quoting reads: the coarse forms and heads
    with quoted keywords never read as keywords, plus the quote-aware
    FROM-first and alias-list checks.
    """
    tokens = view.tokens
    refs, names = _parent_refs(parent_node)
    runs = _dotted_runs(tokens)
    parent_runs = [run for run in runs if _ref_is_parent(run[2], refs, names)]
    parens = _paren_structure(tokens, view.quoted)
    if (parent_runs or _depends_on_parent(parent_node, child_node)) and _view_coarse_form(
        view, parens
    ):
        return True
    if _view_head_reads_parent(view, runs, refs, names, parent_node, child_node):
        return True
    return _quoted_pass_reads_view(
        view, parent_node, child_node, heads_in_select_list_are_names=True
    )


def _has_star_except(sql: str) -> bool:
    """Return True if a star expansion carries an exclusion list."""
    return _STAR_EXCEPT_RE.search(sql) is not None


def _as_dict(value: Any) -> dict[str, Any]:
    return dict(value) if isinstance(value, dict) else {}


def _as_str_list(value: Any) -> list[str]:
    if not isinstance(value, (list, tuple, set)):
        return []
    out: list[str] = []
    for item in value:
        text = str(item).strip()
        if text:
            out.append(text)
    return out


def _quote_relation_part(part: str) -> str:
    """Quote a relation part only when it contains a dot, so it stays one part."""
    if "." in part or '"' in part:
        return '"' + part.replace('"', '""') + '"'
    return part


def _quote_exact_part(part: str) -> str:
    """One relation part double-quoted, with embedded quotes doubled."""
    return '"' + part.replace('"', '""') + '"'


def _as_optional_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


_CATALOG_NO_TYPE = "catalog.json reports no type for this column"
_CATALOG_TYPE_NOT_TEXT = (
    "catalog.json gives this column a type that is not text; regenerate it with `dbt docs generate`"
)
_CATALOG_NO_OBJECT = (
    "catalog.json lists this column without a column object, "
    "so its type cannot be read; regenerate it with `dbt docs generate`"
)
_MANIFEST_NO_TYPE = "the manifest documents no data_type for this column"
_MANIFEST_TYPE_NOT_TEXT = (
    "the manifest documents this column's data_type as something other than text; "
    "fix it in the model's YAML and regenerate the manifest"
)
_MANIFEST_NO_OBJECT = (
    "the manifest documents this column without a column object, "
    "so its type cannot be read; regenerate the manifest"
)


def _column_type_from_entry(
    spec: Any, key: str, *, no_type: str, not_text: str, no_object: str
) -> SourceValue[str]:
    """A column's type from its own entry: Known, Unknown or Failed.

    Non-blank text reads Known, stripped. An absent, null or blank
    value is Unknown — the source never has the type. Anything else
    (a non-string value, or an entry that is not an object) is a
    failed lookup. The errors never name the column: core groups
    columns by identical error into one failure per cause.
    """
    if not isinstance(spec, dict):
        return Failed(no_object)
    raw = spec.get(key)
    if raw is None:
        return Unknown(no_type)
    if not isinstance(raw, str):
        return Failed(not_text)
    if not raw.strip():
        return Unknown(no_type)
    return Known(raw.strip())


def _raw_jinja_only_sql(node: dict[str, Any]) -> bool:
    """True when a node's only SQL is raw Jinja (no compiled code).

    Macros expand to column names that never appear in raw code, so
    such a node's reads cannot be determined by token matching.
    """
    compiled = "\n".join(str(node.get(k) or "") for k in ("compiled_code", "compiled_sql")).strip()
    raw = "\n".join(str(node.get(k) or "") for k in ("raw_code", "raw_sql")).strip()
    return not compiled and bool(raw) and ("{{" in raw or "{%" in raw)


def _is_never_in_catalog(node: dict[str, Any]) -> bool:
    """True when a node never gets a catalog entry: analyses and ephemeral models."""
    if str(node.get("resource_type") or "").lower() == "analysis":
        return True
    return str(_as_dict(node.get("config")).get("materialized") or "").lower() == "ephemeral"


def _relation_for_node(node: dict[str, Any]) -> str | None:
    """Warehouse relation a manifest node gives, or None.

    Never-built nodes have none. Otherwise the database, schema,
    and alias triple wins, with alias falling back to identifier,
    then name; an incomplete triple falls back to the node's
    relation_name verbatim.
    """
    if _is_never_in_catalog(node):
        return None
    database = _as_optional_str(node.get("database"))
    schema = _as_optional_str(node.get("schema"))
    identifier = (
        _as_optional_str(node.get("alias"))
        or _as_optional_str(node.get("identifier"))
        or _as_optional_str(node.get("name"))
    )
    if database is not None and schema is not None and identifier is not None:
        return ".".join(_quote_relation_part(part) for part in (database, schema, identifier))
    return _as_optional_str(node.get("relation_name"))


@dataclass(frozen=True, slots=True)
class _CatalogTime:
    """Latest instant a catalog stat allows, plus the as-of date it names."""

    latest: datetime
    day: date


_CATALOG_TZ_MARKER_RE = re.compile(r"\s*(?:UTC|Z)$", re.IGNORECASE)


def _catalog_not_a_timestamp(shown_source: str) -> Unknown:
    """Unknown for a catalog value that names no readable time."""
    shown = escape_comment_text(shown_source[:64])
    return Unknown(f"catalog last_modified '{shown}' is not a timestamp")


def _parse_catalog_time(value: Any) -> SourceValue[_CatalogTime]:
    """Parse a catalog stats timestamp into its latest UTC instant.

    Epoch values and aware datetimes convert through UTC, never local
    time, so the same artifacts give the same instant under any TZ. A
    stamp without a zone counts from its latest possible instant, as
    if written at UTC-12: a naive datetime counts from itself plus 12
    hours, and a date-only value from noon UTC after that day, or
    from the end of that UTC day when it carries a UTC/Z marker. The
    as-of day stays the date the stamp names. A stamp the UTC range
    cannot represent is not a timestamp.
    """
    if value is None:
        return NOT_REPORTED
    if isinstance(value, bool):
        return _catalog_not_a_timestamp(str(value))
    if isinstance(value, datetime):
        if value.tzinfo is None or value.tzinfo.utcoffset(value) is None:
            try:
                latest = value.replace(tzinfo=UTC) + timedelta(hours=12)
            except OverflowError:
                return _catalog_not_a_timestamp(str(value))
            return Known(_CatalogTime(latest=latest, day=value.date()))
        try:
            latest = value.astimezone(UTC)
        except OverflowError:
            return _catalog_not_a_timestamp(str(value))
        return Known(_CatalogTime(latest=latest, day=latest.date()))
    if isinstance(value, date):
        try:
            latest = datetime(value.year, value.month, value.day, tzinfo=UTC) + timedelta(
                days=1, hours=12
            )
        except OverflowError:
            return _catalog_not_a_timestamp(str(value))
        return Known(_CatalogTime(latest=latest, day=value))
    if isinstance(value, (int, float)):
        if isinstance(value, float) and not math.isfinite(value):
            return _catalog_not_a_timestamp(str(value))
        try:
            latest = datetime.fromtimestamp(float(value), tz=UTC)
        except (OverflowError, OSError, ValueError):
            return _catalog_not_a_timestamp(str(value))
        return Known(_CatalogTime(latest=latest, day=latest.date()))
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return NOT_REPORTED
        marker = _CATALOG_TZ_MARKER_RE.search(text)
        body = text[: marker.start()].strip() if marker else text
        try:
            day = date.fromisoformat(body)
        except ValueError:
            day = None
        if day is not None:
            shift = timedelta(days=1) if marker else timedelta(days=1, hours=12)
            try:
                latest = datetime(day.year, day.month, day.day, tzinfo=UTC) + shift
            except OverflowError:
                return _catalog_not_a_timestamp(text)
            return Known(_CatalogTime(latest=latest, day=day))
        candidate = f"{body}+00:00" if marker else body
        try:
            parsed = datetime.fromisoformat(candidate)
        except ValueError:
            return _catalog_not_a_timestamp(text)
        if parsed.tzinfo is None or parsed.tzinfo.utcoffset(parsed) is None:
            try:
                latest = parsed.replace(tzinfo=UTC) + timedelta(hours=12)
            except OverflowError:
                return _catalog_not_a_timestamp(text)
            return Known(_CatalogTime(latest=latest, day=parsed.date()))
        try:
            latest = parsed.astimezone(UTC)
        except OverflowError:
            return _catalog_not_a_timestamp(text)
        return Known(_CatalogTime(latest=latest, day=latest.date()))
    return _catalog_not_a_timestamp(str(value))


def _parse_schema_version(metadata: dict[str, Any]) -> tuple[str | None, str | None]:
    """Return (parsed_version, raw_string) from metadata.

    Parsed version is like ``v12`` extracted from the URL, or the raw string
    itself if it does not match the URL pattern. Returns (None, None) when
    absent.
    """
    raw = metadata.get("dbt_schema_version")
    if not isinstance(raw, str) or not raw.strip():
        return None, None
    stripped = raw.strip()
    match = re.search(r"/v(\d+)\.json$", stripped)
    if match:
        return f"v{match.group(1)}", stripped
    return stripped, stripped


def _load_json(path: Path, kind: str) -> dict[str, Any]:
    try:
        raw = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise DbtArtifactError(f"dbt {kind} at {path} is not valid UTF-8") from exc
    except FileNotFoundError as exc:
        raise DbtArtifactError(
            f"dbt {kind} not found: {path}. Run `dbt docs generate` in the project "
            f"(writes target/{MANIFEST_FILENAME} and target/{CATALOG_FILENAME}), "
            f"or pass --{kind} explicitly.",
        ) from exc
    except OSError as exc:
        raise DbtArtifactError(f"dbt {kind} at {path} could not be read: {exc}") from exc
    try:
        parsed = json.loads(raw)
    except RecursionError as exc:
        raise DbtArtifactError(
            f"dbt {kind} at {path} is too deeply nested to parse; "
            "regenerate it rather than scanning against it.",
        ) from exc
    except json.JSONDecodeError as exc:
        raise DbtArtifactError(
            f"dbt {kind} at {path} is not valid JSON: {exc}. A truncated artifact is "
            "unknown, not empty — regenerate it rather than scanning against it.",
        ) from exc
    if not isinstance(parsed, dict):
        raise DbtArtifactError(f"dbt {kind} at {path} is not a JSON object")
    return parsed


_DBT_UNIQUE_ID_PREFIXES = frozenset(
    {
        "analysis",
        "exposure",
        "function",
        "metric",
        "model",
        "operation",
        "saved_query",
        "seed",
        "semantic_model",
        "snapshot",
        "source",
        "test",
        "unit",
    }
)


def _is_node_id_shape(table: str) -> bool:
    """True when a spelling already looks like a dbt node ID.

    A node ID is ``<resource_type>.<package>.<name>`` (or one more
    dotted part for sources). Such a spelling is already canonical,
    so offline canonicalization passes it through without a
    manifest; anything else needs the manifest to resolve.
    """
    parts = table.split(".")
    return len(parts) >= 3 and parts[0] in _DBT_UNIQUE_ID_PREFIXES


_HOLDABLE_NODE_ID_TYPES = frozenset({"model", "seed", "snapshot", "analysis"})


def _is_holdable_node_id(table: str) -> bool:
    """True when a spelling is a node ID a dbt hold can name.

    Holds name columnar tables only: ``model``, ``seed``,
    ``snapshot`` and ``analysis`` IDs with exactly three parts, a
    versioned ``model`` ID with a ``v<version>`` fourth part, and
    ``source`` IDs with exactly four parts. Any other spelling —
    another adapter's three-part key, for example — is never a
    stale dbt node. The package part is never checked, so a
    renamed project is still caught.
    """
    parts = table.split(".")
    if not all(parts):
        return False
    if len(parts) == 3:
        return parts[0] in _HOLDABLE_NODE_ID_TYPES
    if len(parts) >= 4 and parts[0] == "model":
        # dbt writes .v<version> for any version string; a dotted
        # version (v1.5) adds parts.
        return len(parts[3]) > 1 and parts[3].startswith("v")
    return len(parts) == 4 and parts[0] == "source"


def _is_versioned_model_id(table: str) -> bool:
    """True when ``table`` is a holdable versioned model ID."""
    parts = table.split(".")
    return (
        len(parts) >= 4
        and all(parts)
        and parts[0] == "model"
        and len(parts[3]) > 1
        and parts[3].startswith("v")
    )


class _StaleIndex(NamedTuple):
    """Stale-lookup index over one manifest's nodes, built in one pass."""

    node_ids: frozenset[str]
    packages: frozenset[str]
    by_alias_or_name: dict[str, tuple[str, ...]]
    by_name: dict[str, tuple[str, ...]]


def _build_stale_index(nodes: Mapping[str, dict[str, Any]]) -> _StaleIndex:
    """Index ``nodes`` for constant-time stale answers."""
    packages: set[str] = set()
    node_ids: set[str] = set()
    by_alias_or_name: dict[str, list[str]] = {}
    by_name: dict[str, list[str]] = {}
    for uid, node in nodes.items():
        node_ids.add(uid)
        package_name = str(node.get("package_name") or "")
        if package_name.strip():
            packages.add(package_name.lower())
        uid_parts = uid.split(".")
        if len(uid_parts) >= 2:
            packages.add(uid_parts[1].lower())
        if str(node.get("resource_type") or "").lower() not in COLUMNAR_RESOURCE_TYPES:
            continue
        alias_key = str(node.get("alias") or node.get("name") or "").lower()
        by_alias_or_name.setdefault(alias_key, []).append(uid)
        by_name.setdefault(str(node.get("name") or "").lower(), []).append(uid)
    return _StaleIndex(
        node_ids=frozenset(node_ids),
        packages=frozenset(packages),
        by_alias_or_name={key: tuple(sorted(uids)) for key, uids in by_alias_or_name.items()},
        by_name={key: tuple(sorted(uids)) for key, uids in by_name.items()},
    )


@functools.lru_cache(maxsize=4)
def _cached_stale_index(
    path_text: str, resolved: str, ino: int, mtime_ns: int, size: int
) -> _StaleIndex:
    """Stale index of one manifest identity, built once per identity.

    Failures raise through the nodes loader and are never
    cached, so a repaired manifest is indexed on the next call.
    """
    return _build_stale_index(_cached_manifest_nodes(path_text, resolved, ino, mtime_ns, size))


def _stale_answer(index: _StaleIndex, table: str) -> tuple[bool, str | None, tuple[str, ...]]:
    """(is_stale, replacement, candidates) for a holdable ID against ``index``."""
    if not _is_holdable_node_id(table):
        return (False, None, ())
    if table in index.node_ids:
        return (False, None, ())
    replacement, candidates = _stale_candidates(index, table)
    # A package the manifest does not contain may be a renamed
    # project or another adapter's key; only the manifest's
    # packages can tell, so the key stays stale
    # (never silently dropped) but is never auto-moved: rekey
    # lists it for an explicit mapping instead.
    if table.split(".")[1].lower() not in index.packages:
        return (True, None, candidates)
    return (True, replacement, candidates)


def _stale_kind_eligible(key_kind: str, uid: str) -> bool:
    """Whether ``uid`` may replace a stale key of kind ``key_kind``.

    A stale source is replaced only by a source; any other stale
    key only by a model, seed or snapshot. Kinds come from the
    node ID's first part.
    """
    kind = uid.split(".")[0]
    if key_kind == "source":
        return kind == "source"
    return kind in ("model", "seed", "snapshot")


def _stale_candidates(index: _StaleIndex, table: str) -> tuple[str | None, tuple[str, ...]]:
    """(replacement, candidates) for a holdable ID absent from the index."""
    if _is_versioned_model_id(table):
        parts = table.split(".")
        candidates = index.by_name.get(parts[2].lower(), ())
        # Candidates list across packages, but the replacement is
        # chosen only in the key's own package: dbt scopes model
        # names per package, so another package's model is a guess.
        same_package = tuple(
            uid
            for uid in candidates
            if uid.split(".")[1].lower() == parts[1].lower() and _stale_kind_eligible(parts[0], uid)
        )
        version_tail = ".".join(parts[3:]).lower()
        same_version = tuple(
            uid for uid in same_package if uid.lower().endswith(f".{version_tail}")
        )
        if len(same_version) == 1:
            return (same_version[0], candidates)
        if len(same_package) == 1:
            return (same_package[0], candidates)
        return (None, candidates)
    tail = table.split(".")[-1].lower()
    key_pkg = table.split(".")[1].lower()
    key_kind = table.split(".")[0]
    name_cands = index.by_name.get(tail, ())
    alias_cands = index.by_alias_or_name.get(tail, ())
    candidates = tuple(sorted(set(name_cands) | set(alias_cands)))
    name_hits = tuple(
        uid
        for uid in name_cands
        if uid.split(".")[1].lower() == key_pkg and _stale_kind_eligible(key_kind, uid)
    )
    alias_pick = (
        alias_cands[0]
        if len(alias_cands) == 1 and _stale_kind_eligible(key_kind, alias_cands[0])
        else None
    )
    if len(name_hits) > 1:
        return (None, candidates)
    if name_hits and alias_pick and name_hits[0] != alias_pick:
        return (None, candidates)
    return (name_hits[0] if name_hits else alias_pick, candidates)


def _stale_replacement_for_nodes(
    table: str, nodes: Mapping[str, dict[str, Any]]
) -> tuple[bool, str | None, tuple[str, ...]]:
    """(is_stale, replacement, candidates) for a holdable ID against ``nodes``."""
    return _stale_answer(_build_stale_index(nodes), table)


def _nodes_from_manifest(manifest: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Nodes of a manifest, keyed by node ID.

    Args:
        manifest: Parsed manifest JSON.

    Returns:
        Node dicts keyed by node ID.
    """
    nodes: dict[str, dict[str, Any]] = {}
    for section in MANIFEST_NODE_SECTIONS:
        for uid, raw in _as_dict(manifest.get(section)).items():
            if isinstance(raw, dict):
                _refuse_surrogate_node_names(str(uid), raw)
                nodes[str(uid)] = raw
    return nodes


def _refuse_surrogate_node_names(uid: str, node: dict[str, Any]) -> None:
    """Refuse a manifest node whose names hold a lone surrogate.

    A surrogate in a node name can never be shown or recorded
    exactly; the manifest is refused cleanly instead of scanning
    against names no output can name.
    """
    for field in (
        "unique_id",
        "name",
        "alias",
        "identifier",
        "schema",
        "database",
        "relation_name",
    ):
        value = node.get(field)
        if isinstance(value, str) and has_lone_surrogate(value):
            raise DbtArtifactError(
                f"dbt manifest node {uid!r} has a lone surrogate in {field}: "
                f"{json.dumps(value, ensure_ascii=True)}"
            )
    if has_lone_surrogate(uid):
        raise DbtArtifactError(
            f"dbt manifest node id {json.dumps(uid, ensure_ascii=True)} holds a lone surrogate"
        )


def _index_aliases(nodes: dict[str, dict[str, Any]]) -> dict[str, list[str]]:
    """Alias index: lowercased spelling to node IDs it resolves to.

    Every node ID indexes to itself, so a node ID query resolves even
    for a non-columnar node (the adapter resolves those too, via its
    case-insensitive fallback). Alias spellings (bare, package- or
    source-qualified, schema-qualified, database-qualified) come from
    columnar nodes only.

    Args:
        nodes: Node dicts keyed by node ID.

    Returns:
        Lowercased spelling to sorted node IDs.
    """
    index: dict[str, list[str]] = defaultdict(list)
    for uid in nodes:
        index[uid.lower()].append(uid)
    for uid, node in nodes.items():
        rtype = str(node.get("resource_type") or "").lower()
        if rtype not in COLUMNAR_RESOURCE_TYPES:
            continue
        name = str(node.get("name") or "")
        keys: list[str] = [name]
        pkg = _as_optional_str(node.get("package_name"))
        if pkg:
            keys.append(f"{pkg}.{name}")
        src = _as_optional_str(node.get("source_name"))
        if src:
            keys.append(f"{src}.{name}")
        identifier = _as_optional_str(node.get("identifier") or node.get("alias")) or name
        keys.append(identifier)
        schema = _as_optional_str(node.get("schema"))
        if schema:
            keys.append(f"{schema}.{identifier}")
            db = _as_optional_str(node.get("database"))
            if db:
                keys.append(f"{db}.{schema}.{identifier}")
        seen: set[str] = set()
        for k in keys:
            if not k:
                continue
            low = k.lower()
            if low not in seen:
                seen.add(low)
                index[low].append(uid)
    return {k: sorted(v) for k, v in index.items()}


def _file_identity(path: Path) -> tuple[str, int, int, int]:
    """Cache identity of a file: resolved path plus inode, mtime, and size."""
    stat = path.stat()
    return (str(path.resolve()), stat.st_ino, stat.st_mtime_ns, stat.st_size)


@functools.lru_cache(maxsize=4)
def _cached_alias_index(
    path_text: str, resolved: str, ino: int, mtime_ns: int, size: int
) -> dict[str, list[str]]:
    """Alias index of one manifest identity, built once per identity.

    Failures raise through the nodes loader and are never cached, so
    a repaired manifest is indexed on the next call.
    """
    return _index_aliases(_cached_manifest_nodes(path_text, resolved, ino, mtime_ns, size))


def _known_names_sample(alias_index: Mapping[str, list[str]]) -> str:
    """First ten known names for the not-found message."""
    return ", ".join(sorted(alias_index.keys())[:10]) or "(none)"


@functools.lru_cache(maxsize=4)
def _cached_known_names(path_text: str, resolved: str, ino: int, mtime_ns: int, size: int) -> str:
    """Known-names sample of one manifest identity, built once per identity."""
    return _known_names_sample(_cached_alias_index(path_text, resolved, ino, mtime_ns, size))


@functools.lru_cache(maxsize=4)
def _cached_manifest_nodes(
    path_text: str, _resolved: str, _ino: int, _mtime_ns: int, _size: int
) -> dict[str, dict[str, Any]]:
    """Nodes of one manifest identity, loaded once per identity.

    Failures raise and are never cached, so a repaired manifest
    is read on the next call.
    """
    path = Path(path_text)
    manifest_dict = _load_json(path, "manifest")
    if not isinstance(manifest_dict.get("nodes"), dict):
        raise DbtArtifactError(
            f"{path} does not look like a dbt manifest: "
            "no top-level 'nodes' object. Point --adapter-option manifest=PATH at the file "
            "written by `dbt docs generate` (usually target/manifest.json).",
        )
    parsed_version, raw_version = _parse_schema_version(_as_dict(manifest_dict.get("metadata")))
    if parsed_version is not None and parsed_version not in SUPPORTED_SCHEMA_VERSIONS:
        supported = ", ".join(sorted(SUPPORTED_SCHEMA_VERSIONS))
        raise DbtArtifactError(
            f"Unsupported dbt manifest schema version: {parsed_version} "
            f"(raw: {raw_version}). Supported versions: {supported}. "
            f"This adapter supports manifest {supported} (dbt 1.6+). "
            "Please upgrade dbt or use a compatible manifest.",
        )
    return _nodes_from_manifest(manifest_dict)


@functools.lru_cache(maxsize=4)
def _cached_manifest_metadata(
    path_text: str, _resolved: str, _ino: int, _mtime_ns: int, _size: int
) -> dict[str, Any]:
    """Metadata of one manifest identity, or {} when it cannot be read."""
    try:
        manifest = _load_json(Path(path_text), "manifest")
    except DbtArtifactError:
        return {}
    return _as_dict(manifest.get("metadata"))


def _cached_manifest_generated_at(
    path_text: str, resolved: str, ino: int, mtime_ns: int, size: int
) -> str | None:
    """Parseable ``metadata.generated_at`` of one manifest identity, or None."""
    metadata = _cached_manifest_metadata(path_text, resolved, ino, mtime_ns, size)
    raw = _as_optional_str(metadata.get("generated_at"))
    return raw if raw is not None and _parseable_time(raw) else None


def _manifest_is_same_project(path: Path, nodes: Mapping[str, Any], package: str) -> bool:
    """True when a manifest belongs to ``package``'s dbt project.

    Its ``metadata.project_name`` names the package, or it holds
    the node itself or any node of that package, across every
    section the nodes loader reads. Another project's manifest
    neither confirms nor refuses a model.
    """
    try:
        metadata = _cached_manifest_metadata(str(path), *_file_identity(path))
    except OSError:
        metadata = {}
    project_name = metadata.get("project_name")
    if isinstance(project_name, str) and project_name.strip().lower() == package.lower():
        return True
    return any(
        len(uid_parts := uid.split(".")) >= 2 and uid_parts[1].lower() == package.lower()
        for uid in nodes
    )


def _resolve_in_manifest(
    table: str,
    nodes: Mapping[str, dict[str, Any]],
    alias_index: Mapping[str, list[str]],
    manifest_label: str,
    default_table: str = "",
    *,
    known_names: Callable[[], str],
) -> tuple[str, dict[str, Any]]:
    """Node ID and node for a table spelling, resolved against manifest data.

    The shared resolver behind ``DbtAdapter._resolve`` and the offline
    hooks: the columnar type check, the alias-index lookup, and the
    ambiguity and not-found errors with their exact messages. The
    known-names sample runs only when a miss raises, so callers pass
    a memoized builder and repeated misses stay constant-time.
    """
    key = (table or default_table or "").strip()
    if not key:
        raise DbtNodeNotFoundError("no table name given to resolve against the dbt manifest")
    if key in nodes:
        node = nodes[key]
        if str(node.get("resource_type") or "").lower() in COLUMNAR_RESOURCE_TYPES:
            return key, node
    low = key.lower()
    matches = alias_index.get(low, [])
    if len(matches) == 1:
        uid = matches[0]
        return uid, nodes[uid]
    if len(matches) > 1:
        raise AmbiguousTableError(
            f"'{table}' is ambiguous in the dbt manifest — it matches "
            f"{', '.join(matches)}. Use the full unique_id.",
            candidates=tuple(matches),
        )
    # The alias index holds every lowercased node ID, so an
    # index miss is final: no scan of the nodes can match.
    sample = known_names()
    raise DbtNodeNotFoundError(
        f"'{table}' is not a model, seed, snapshot, or source in the dbt manifest "
        f"({manifest_label}). Known names include: "
        f"{sample}",
    )


class _CatalogColumns(NamedTuple):
    """Memoized catalog column list for one uid, with its identity guards."""

    columns: list[str]
    entries: dict[str, dict[str, Any]]
    entry: dict[str, Any] | None


class _ColumnNames(NamedTuple):
    """Memoized column list for one (uid, downstream) pair, with its guards."""

    names: list[str]
    folded: frozenset[str]
    info: dict[str, Any]
    warning: str | None
    node: dict[str, Any]
    entries: dict[str, dict[str, Any]]
    entry: dict[str, Any] | None
    has_catalog: bool
    catalog_has_errors: bool


def _catalog_columns_from_entry(entry: dict[str, Any] | None) -> list[str]:
    """Column names of one catalog entry, ordered by index, else by name."""
    if not entry:
        return []
    cols = _as_dict(entry.get("columns"))
    if not cols:
        return []
    # order by index if present, else by name
    ordered: list[tuple[int, str]] = []
    for pos, (name, spec) in enumerate(cols.items()):
        key = str(name)
        if not key.strip():
            continue
        spec_dict = _as_dict(spec)
        idx_raw = spec_dict.get("index")
        idx = pos
        if isinstance(idx_raw, (int, float, str)) and not isinstance(idx_raw, bool):
            try:
                idx = int(idx_raw)
            except (ValueError, OverflowError):
                # OverflowError: a JSON Infinity index falls
                # back to position, like an unparsable one.
                idx = pos
        ordered.append((idx, key))
    ordered.sort(key=lambda x: (x[0], x[1]))
    return [name for _, name in ordered]


class DbtAdapter:
    """Read a dbt project's artifacts as a DataPrune adapter.

    Args:
        table_name: Default table, used when caller omits one.
        manifest_path: Path to ``manifest.json``. Defaults to
            ``target/manifest.json``.
        catalog_path: Path to ``catalog.json``. Defaults to a ``catalog.json``
            sitting next to the manifest, when one exists.
        project_dir: dbt project root, used to locate ``target/``.
        strict_lineage: When True (default) a downstream node whose reads
            cannot be determined (raw Jinja only, no SQL, a Python model
            without compiled code, or a model a present catalog does not
            cover) makes lineage ``Unknown``, so the column is kept. When
            False, such a node counts as a consumer (fail closed) with a
            warning, instead of raising.
    """

    # Explicit capability declarations consumed by guards: dbt artifacts carry
    # no native/derived kind, owner source, or cleanup config, so those are
    # NOT APPLICABLE here. Lineage is implemented below, so it stays applicable.
    declared_capabilities: dict[str, bool] = {
        "column_kind": False,
        "cleanup_list": False,
        "owner": False,
    }

    adapter_api_version = ADAPTER_API_VERSION

    # Usage is static lineage: window_days is ignored, so any window
    # the config accepts (1..30) behaves identically.
    supported_usage_windows = frozenset(range(1, 31))

    # Adapter-declared hooks (see docs/adapter-protocol.md).
    display_name = "dbt"
    # Static-lineage wording: consumers are dbt models and exposures.
    lineage_consumer_label = "dbt model or exposure"
    # dbt evidence is static manifest lineage: default the lineage guard on
    # so scans route through REVIEW instead of keeping everything
    # unevaluated. An explicit setting is always respected.
    lineage_guard_default: tuple[bool, str | None] = (
        True,
        "manifest lineage is the evidence source",
    )

    # Adapter-declared hook: sqlglot dialect for emitted DDL (dbt records
    # emit against the warehouse relation with the default dialect).
    emit_dialect = "duckdb"

    # Every option the adapter reads (see docs/adapter-protocol.md): the
    # flag/config key, and where the option may be set. All four mask
    # in `config show`: paths can embed a home directory, and names
    # carry internal naming. No env or profile sources: dbt reads
    # these only from flag/config, so declaring none keeps resolution
    # identical to the merge path. project_dir and table_name are
    # included so flag/config values for them keep resolving instead
    # of being refused as unknown.
    option_specs = (
        # offline_key threads the manifest through offline hook options:
        # offline canonicalization resolves aliases against it, so a
        # hold or decision recorded offline lands on the node ID.
        # Neither is a matcher input: the dbt matcher is exact on
        # the node ID and ignores its options, so the matcher
        # context has nothing to reproduce for dbt.
        OptionSpec(key="manifest", offline_key="manifest", show_value=False),
        OptionSpec(key="catalog", show_value=False),
        OptionSpec(key="project_dir", offline_key="project_dir", show_value=False),
        OptionSpec(key="table_name", show_value=False),
    )

    @classmethod
    def scan_warning_key(cls, warning: str) -> str | None:
        """Result-warnings key for a schema warning, or None to not record it."""
        if "never appears in catalog.json" in warning:
            return "dbt_never_in_catalog"
        return None

    @classmethod
    def offline_source_note(cls, options: Mapping[str, str | None] | None = None) -> str | None:
        """Note naming the default manifest, when one was used offline.

        When the options name neither a manifest nor a project
        directory and ``target/manifest.json`` in the working
        directory is a file, offline hooks read it — the same
        default the scan uses. The note says so, so a refusal
        caused by another project's manifest names the manifest
        instead of blaming the stored record or the model. An
        explicit manifest or project directory needs no note.
        """
        opts = options or {}
        if opts.get("manifest") or opts.get("project_dir"):
            return None
        if cls._default_manifest_path() is None:
            return None
        return (
            "The manifest used is target/manifest.json in the working directory, "
            "because no adapter.manifest is configured: if it belongs to another "
            "project, run from this project's directory or set adapter.manifest "
            "in the config."
        )

    @classmethod
    def source_generated_at(cls, options: Mapping[str, str | None] | None = None) -> str | None:
        """Generation time of the manifest the options resolve to, or None.

        The same resolution as the offline stale hooks: the
        configured manifest, else ``project_dir/target``, else
        ``target/manifest.json`` in the working directory.
        ``metadata.generated_at`` wins when present and
        parseable; otherwise the file's mtime as UTC ISO-8601.
        No manifest, or an unreadable mtime, is None: callers
        read an unknown time as an older checkout, never as
        permission to print a mapping.
        """
        opts = options or {}
        manifest = opts.get("manifest") or None
        project_dir = opts.get("project_dir") or None
        if manifest is None and project_dir is None:
            path = cls._default_manifest_path()
            if path is None:
                return None
        else:
            try:
                path = cls._resolve_manifest_path(manifest, project_dir)
            except DbtArtifactError:
                return None
        try:
            identity = _file_identity(path)
        except OSError:
            return None
        generated = _cached_manifest_generated_at(str(path), *identity)
        if generated is not None:
            return generated
        return datetime.fromtimestamp(identity[2] / 1_000_000_000, UTC).isoformat()

    @classmethod
    def relation_absent(cls, record: Any) -> bool:
        """True when the run's table has no warehouse relation by design.

        A scan of an ephemeral model or analysis records the
        ``dbt_no_relation`` warning: the relation lookup answered
        (there is none), so a later run may open a new generation
        instead of treating the missing relation as an unanswered
        lookup.
        """
        warnings = getattr(record, "warnings", None)
        if isinstance(warnings, Mapping):
            return "dbt_no_relation" in warnings
        if isinstance(warnings, (list, tuple, set, frozenset)):
            return "dbt_no_relation" in warnings
        return False

    @classmethod
    def emit_refusal(cls, record: Any, fmt: str, context: Any = None) -> str | None:
        """Refusal when DDL would name the node id, not the warehouse relation.

        Plain table names are not node ids and emit unchanged.
        Ephemeral models and analyses refuse first, whatever
        relation the record holds: dbt never builds them in the
        warehouse, so any recorded relation can only name a
        leftover table.
        """
        if fmt != "ddl":
            return None
        parts = record.table.split(".")
        warnings = getattr(record, "warnings", None)
        warning_keys: Any = ()
        if isinstance(warnings, Mapping):
            warning_keys = warnings.keys()
        elif isinstance(warnings, (list, tuple, set, frozenset)):
            warning_keys = warnings
        never_built = (
            f"Cannot emit DDL for dbt table {escape_comment_text(record.table)}: "
            "ephemeral models and analyses have no warehouse relation — dbt never "
            "builds them in the warehouse, so there is no table to alter. "
            "Refusing to emit DDL for a relation dbt never built."
        )
        if (
            "dbt_no_relation" in warning_keys
            or "dbt_never_in_catalog" in warning_keys
            or (parts and parts[0].strip().lower() == "analysis")
        ):
            return never_built
        node_id = len(parts) >= 3 and parts[0].strip().lower() in {
            "model",
            "seed",
            "snapshot",
            "source",
            "analysis",
        }
        if node_id and (record.relation_name or "").strip():
            # A record written before ephemeral models recorded no
            # relation carries one and no marker, and a model may
            # have switched since its scan. Every available
            # manifest must confirm a built node: the one the emit
            # context names and the one the scan recorded always
            # count, whatever project they now name, and the
            # working directory's target/manifest.json counts only
            # when it is from the node's own dbt project. Another
            # project's working-directory manifest is skipped: it
            # neither confirms nor refuses. A missing
            # recorded manifest is simply unavailable (a fresh
            # checkout's target can confirm instead); a configured
            # one was named explicitly, and a present but
            # unreadable one must never pass.
            if isinstance(context, Mapping):
                manifest_option = context.get("manifest")
                project_option = context.get("project_dir")
            else:
                manifest_option = getattr(context, "manifest", None)
                project_option = getattr(context, "project_dir", None)
            candidates: list[tuple[str, Path]] = []
            if manifest_option:
                candidates.append(("config", Path(str(manifest_option))))
            elif project_option:
                candidates.append(
                    ("config", Path(str(project_option)) / "target" / MANIFEST_FILENAME)
                )
            recorded = getattr(record, "adapter_data", None)
            recorded_manifest = recorded.get("manifest") if isinstance(recorded, Mapping) else None
            if isinstance(recorded_manifest, str) and recorded_manifest.strip():
                candidates.append(("recorded", Path(recorded_manifest)))
            candidates.append(("working directory", Path("target") / MANIFEST_FILENAME))
            shown_table = escape_comment_text(record.table)
            available: list[tuple[str, Path, dict[str, dict[str, Any]]]] = []
            other_projects: list[Path] = []
            recorded_gone: Path | None = None
            seen: set[str] = set()
            for kind, path in candidates:
                real = os.path.realpath(path)
                if real in seen:
                    continue
                seen.add(real)
                nodes: dict[str, dict[str, Any]] = {}
                read_error: str | None = None
                if not path.exists():
                    if kind == "recorded":
                        recorded_gone = path
                        continue
                    if kind != "config":
                        continue
                    read_error = "file not found"
                elif not path.is_file():
                    read_error = "not a file"
                else:
                    try:
                        nodes = cls._manifest_nodes(str(path), None)
                    except AdapterContractError as exc:
                        # The loader wraps the read failure for its other
                        # callers; name the failure itself here.
                        read_error = str(exc.__cause__ or exc)
                if read_error is not None:
                    detail = escape_comment_text(read_error).strip()
                    if not detail.endswith("."):
                        detail += "."
                    return (
                        f"Cannot emit DDL for dbt table {shown_table}: cannot read the dbt "
                        f"manifest at {escape_comment_text(str(path))} to confirm dbt "
                        f"builds it: {detail} "
                        "Regenerate it with `dbt docs generate`, or set adapter.manifest "
                        "in the config."
                    )
                if kind != "working directory" or _manifest_is_same_project(
                    path, nodes, parts[1].strip()
                ):
                    available.append((kind, path, nodes))
                else:
                    other_projects.append(path)
            if not available:
                if other_projects:
                    shown_paths = ", ".join(
                        escape_comment_text(str(path.absolute())) for path in other_projects
                    )
                    return (
                        f"Cannot emit DDL for dbt table {shown_table}: no manifest from "
                        f"its dbt project (package {escape_comment_text(parts[1].strip())}) "
                        f"is available: the manifests at {shown_paths} belong to another "
                        "project. Emit from this project's directory, or set "
                        "adapter.manifest in the config to its manifest."
                    )
                if recorded_gone is not None:
                    return (
                        f"Cannot emit DDL for dbt table {shown_table}: the manifest the "
                        f"scan used, {escape_comment_text(str(recorded_gone))}, is gone, "
                        "and no other manifest is available to confirm dbt builds it. "
                        "Set adapter.manifest in the config to the current manifest, or "
                        "emit from the dbt project directory."
                    )
                return (
                    f"Cannot emit DDL for dbt table {shown_table}: no manifest is available "
                    "to confirm dbt builds it, and the run does not record the manifest it "
                    "was scanned with. Re-scan the table with this version from the project "
                    "directory, or set adapter.manifest in the config."
                )
            source_words = {
                "config": "configured",
                "recorded": "recorded",
                "working directory": "working directory's",
            }
            for kind, path, nodes in available:
                node = nodes.get(record.table)
                if node is None:
                    return (
                        f"Cannot emit DDL for dbt table {shown_table}: the model is not in "
                        f"the {source_words[kind]} manifest at "
                        f"{escape_comment_text(str(path.absolute()))} and may have been "
                        "renamed or removed, "
                        "so whether dbt builds it cannot be confirmed. Re-scan the table "
                        "under its current name, or point emit at the right manifest with "
                        "adapter.manifest in the config."
                    )
                if _is_never_in_catalog(node):
                    return never_built
            recorded_relation = (record.relation_name or "").strip()
            for kind, path, nodes in available:
                current = _relation_for_node(nodes[record.table])
                shown_path = escape_comment_text(str(path.absolute()))
                shown_recorded = escape_comment_text(recorded_relation)
                if current is None:
                    return (
                        f"Cannot emit DDL for dbt table {shown_table}: the scan recorded "
                        f"relation {shown_recorded}, but the {source_words[kind]} manifest "
                        f"at {shown_path} gives no relation for the model, so whether "
                        f"{shown_recorded} is still its table cannot be confirmed. "
                        "Regenerate the manifest with relation info, then emit again."
                    )
                if current.strip() != recorded_relation:
                    # A configured or working-directory manifest may be a
                    # build of another dbt target (a dev build, say), which
                    # a re-scan cannot reconcile; name the way out for it.
                    other_target = {
                        "config": (
                            " If that manifest is a build of another dbt target, set "
                            "adapter.manifest to a build of the target the scan used, "
                            "and emit from a directory with no other target's "
                            "target/manifest.json: that one is checked too."
                        ),
                        "working directory": (
                            " If that manifest is a build of another dbt target, emit "
                            "from a directory without it."
                        ),
                    }.get(kind, "")
                    return (
                        f"Cannot emit DDL for dbt table {shown_table}: the scan recorded "
                        f"relation {shown_recorded}, but the {source_words[kind]} manifest "
                        f"at {shown_path} gives {escape_comment_text(current)} for the "
                        f"model, so {shown_recorded} may now be another model's table. "
                        "Re-scan the table so its decisions follow the model's current "
                        "relation, then approve its columns again: the re-scan resets "
                        f"approvals made for the old relation.{other_target}"
                    )
            return None
        if (record.relation_name or "").strip() or not node_id:
            return None
        return (
            f"Cannot emit DDL for dbt table {escape_comment_text(record.table)}: the warehouse relation is "
            "unknown. The manifest gives no relation_name and no database/schema/alias "
            "for this model, so the node id is not a warehouse table name. "
            "Regenerate the manifest with relation info; refusing to emit the node id."
        )

    @classmethod
    def ddl_target(cls, record: Any, dialect: str | None) -> DdlTarget | str | None:
        """DDL dialect and relation for a dbt run record (experimental).

        A non-node-id table, or a record with no relation, keeps
        core's default. Whether the manifest's names are exact is
        decided by the recorded warehouse, never by the dialect the
        DDL renders in: an explicit dialect only chooses quoting.
        The relation is the catalog's exact spelling when recorded,
        else the manifest's relation when the warehouse stores names
        exactly, else a refusal stating why there is no exact
        relation. The dialect is the explicit one, else the recorded
        warehouse's, else a refusal.
        """
        parts = (getattr(record, "table", "") or "").split(".")
        node_id = len(parts) >= 3 and parts[0].strip().lower() in {
            "model",
            "seed",
            "snapshot",
            "source",
            "analysis",
        }
        relation_name = (getattr(record, "relation_name", "") or "").strip()
        if not node_id or not relation_name:
            return None
        adapter_data = getattr(record, "adapter_data", None)
        recorded = dict(adapter_data) if isinstance(adapter_data, Mapping) else {}
        adapter_type = recorded.get("adapter_type")
        if isinstance(adapter_type, str) and adapter_type.strip():
            warehouse: str | None = adapter_type.strip().lower()
            shown_warehouse = escape_comment_text(adapter_type.strip())
        else:
            warehouse = None
            shown_warehouse = None
        ddl_relation = recorded.get("ddl_relation")
        exact = ddl_relation if isinstance(ddl_relation, str) and ddl_relation.strip() else None
        ddl_names = recorded.get("ddl_names")
        names_state = (
            ddl_names if ddl_names in ("catalog", "no_catalog", "catalog_mismatch") else None
        )
        if warehouse is None and names_state is None and exact is None:
            return (
                f"Cannot emit DDL for dbt table {escape_comment_text(record.table)}: the run "
                "was recorded by an earlier version, which did not record the dbt project's "
                "warehouse or its exact names, so the DDL cannot name the table as the "
                "warehouse stores it. Re-scan the table with this version, then emit again."
            )
        if exact is not None:
            names = exact
        elif warehouse is not None and warehouse in _EXACT_NAME_WAREHOUSES:
            names = relation_name
        else:
            return cls._names_refusal(record, warehouse, shown_warehouse, names_state, dialect)
        if isinstance(dialect, str) and dialect.strip():
            resolved = dialect.strip().lower()
        elif warehouse is not None:
            mapped = _DDL_TYPE_TO_DIALECT.get(warehouse)
            if mapped is None:
                return (
                    f"Cannot emit DDL for dbt table {escape_comment_text(record.table)}: "
                    f"the dbt project targets {shown_warehouse}, "
                    "which has no known DDL dialect. Pass --dialect to choose the SQL "
                    "dialect for the emitted DDL."
                )
            resolved = mapped
        else:
            return (
                f"Cannot emit DDL for dbt table {escape_comment_text(record.table)}: the run "
                "does not record which warehouse the dbt project targets (the manifest's "
                "metadata.adapter_type), so the DDL dialect is unknown. Re-scan with this "
                "version from a manifest that records it, or pass --dialect."
            )
        return DdlTarget(dialect=resolved, relation=names)

    @classmethod
    def _names_refusal(
        cls,
        record: Any,
        warehouse: str | None,
        shown_warehouse: str | None,
        names_state: str | None,
        dialect: str | None,
    ) -> str:
        """Refusal when no exact relation names the table, stating the reason."""
        if warehouse is None:
            rule = (
                "the run does not record which warehouse the dbt project targets "
                "(the manifest's metadata.adapter_type)"
            )
        elif warehouse in _NAME_RULES:
            rule = _NAME_RULES[warehouse]
        else:
            rule = (
                f"the dbt project targets '{shown_warehouse}', "
                "which has no known DDL dialect or naming rule"
            )
        if names_state in _NAMES_WHY_REMEDY:
            why, remedy = _NAMES_WHY_REMEDY[names_state]
        else:
            why = "and the run does not record whether it was scanned with a matching catalog.json"
            remedy = "Re-scan the table with this version and catalog.json, then emit again."
        extra = ""
        if not (isinstance(dialect, str) and dialect.strip()):
            if warehouse is None:
                extra = " Pass --dialect too, or scan from a manifest that records its warehouse."
            elif warehouse not in _DDL_TYPE_TO_DIALECT:
                extra = " Pass --dialect too."
        return (
            f"Cannot emit DDL for dbt table {escape_comment_text(record.table)}: {rule}, {why}, "
            "so the table and column names as the warehouse stores them are unknown. "
            f"{remedy}{extra}"
        )

    @classmethod
    def scan_source_lines(cls, described: dict[str, Any]) -> list[tuple[str, str]]:
        """Scan-source summary lines from ``describe()``: ``(text, style)``.

        The generic manifest lines, plus the dbt-specific catalog warning.
        """
        lines = default_scan_source_lines(described)
        if described.get("has_catalog") is False:
            lines.append(
                (
                    "No catalog.json alongside the manifest — only documented "
                    "columns are scanned; undocumented columns are not scanned. Run "
                    "`dbt docs generate` for a grounded scan.",
                    "yellow",
                )
            )
        return lines

    @classmethod
    def from_options(
        cls,
        options: Mapping[str, str],
        table_name: str = "",
    ) -> DbtAdapter:
        """Build from generic options; ``manifest``/``catalog`` keys."""
        return cls(
            table_name=table_name or options.get("table_name", ""),
            manifest_path=options.get("manifest"),
            catalog_path=options.get("catalog"),
            project_dir=options.get("project_dir"),
        )

    def __init__(
        self,
        table_name: str = "",
        manifest_path: str | Path | None = None,
        catalog_path: str | Path | None = None,
        project_dir: str | Path | None = None,
        strict_lineage: bool = True,
    ) -> None:
        self.table_name = table_name
        self.strict_lineage = strict_lineage

        self.manifest_path: Path | None = None
        self.catalog_path: Path | None = None
        self._manifest: dict[str, Any] | None = None
        self._catalog: dict[str, Any] | None = None
        self._nodes: dict[str, dict[str, Any]] = {}
        self._unit_tests: dict[str, dict[str, Any]] = {}
        self._catalog_entries: dict[str, dict[str, Any]] = {}
        self._children: dict[str, list[str]] = {}
        self._alias_index: dict[str, list[str]] = {}
        self._schema_version: str | None = None
        self._schema_version_raw: str | None = None
        self.manifest_generated_at: str | None = None
        self.manifest_invocation_id: str | None = None
        self.catalog_invocation_id: str | None = None
        self.has_catalog: bool = False
        self.catalog_has_errors: bool = False
        self._last_schema_warnings: dict[str, str] = {}
        # Placeholder-age warnings live apart from _last_schema_warnings:
        # names re-resolution pops entries there, and a placeholder
        # recorded in get_column_usage must survive it. Readers merge.
        self._placeholder_warnings: dict[str, str] = {}
        self._last_schema_info: dict[str, dict[str, Any]] = {}
        # Lineage classification repeats per column, but its inputs
        # never change after load: readable texts cache per child,
        # star and whole-row decisions per (parent, child) pair.
        self._readable_by_child: dict[str, tuple[str, str]] = {}
        self._keyword_views_by_child: dict[str, tuple[_KeywordView, _KeywordView]] = {}
        self._whole_row_text_by_child: dict[str, tuple[str, str]] = {}
        self._star_reads_by_pair: dict[tuple[str, str], bool] = {}
        self._whole_row_by_pair: dict[tuple[str, str], bool] = {}
        self._implicit_by_pair: dict[tuple[str, str], bool] = {}
        self._known_names_sample: str | None = None
        self._stale_index: _StaleIndex | None = None
        # The scan's instant once a context is handed; proven ages
        # and the manifest age line judge against it. None in
        # direct use, where the live clock applies.
        self._scan_now: datetime | None = None
        self._stale_answers: dict[str, tuple[bool, str | None, tuple[str, ...]]] = {}
        # Column lists memoize per table like the lineage caches: the
        # artifacts they read are read-only after load.
        self._catalog_columns_memo: dict[str, _CatalogColumns] = {}
        self._column_names_memo: dict[tuple[str, bool], _ColumnNames] = {}

        # Resolve paths eagerly so missing artifact fails at boundary
        self.manifest_path = self._resolve_manifest_path(manifest_path, project_dir)
        self.catalog_path = self._resolve_catalog_path(catalog_path, self.manifest_path)
        self._load_and_validate()

    def run_record_data(self, table: str) -> dict[str, JSONScalar]:
        """Record the manifest this scan loaded, as an absolute path.

        Symlinks are not followed, so a rotated ``target`` link
        points offline readers at the current build. The same
        manifest serves every table, so ``table`` only selects the
        catalog entry for the DDL relation. Also recorded: the
        manifest's ``metadata.adapter_type`` (lowercased), and the
        catalog's exact relation for the table, but only when the
        catalog's parts match the manifest triple
        case-insensitively, or exactly for warehouses whose names
        are case-sensitive (ClickHouse, BigQuery) — a catalog from
        another build is not
        recorded, and emit then refuses with the reason the scan
        records in ``ddl_names`` (``catalog``, ``no_catalog`` or
        ``catalog_mismatch``).
        """
        assert self.manifest_path is not None
        data: dict[str, JSONScalar] = {"manifest": str(Path(self.manifest_path).absolute())}
        adapter_type = _as_dict((self._manifest or {}).get("metadata")).get("adapter_type")
        if isinstance(adapter_type, str) and adapter_type.strip():
            data["adapter_type"] = adapter_type.strip().lower()
        ddl_relation = self._ddl_relation_for_table(table)
        if ddl_relation is not None:
            data["ddl_relation"] = ddl_relation
            data["ddl_names"] = "catalog"
        elif not self.has_catalog:
            data["ddl_names"] = "no_catalog"
        else:
            data["ddl_names"] = "catalog_mismatch"
        return data

    def _ddl_relation_for_table(self, table: str) -> str | None:
        """Catalog-exact relation for a table, or None when unknown.

        The catalog entry's ``metadata`` database, schema and name,
        each double-quoted, recorded only when the parts the adapter
        actually has match the manifest case-insensitively, or exactly
        for warehouses whose names are case-sensitive (ClickHouse,
        BigQuery): schema
        and name are required on both sides, while the database
        matches when both sides have none or both have an equal one.
        Adapters without databases (ClickHouse) record a two-part
        ``"schema"."name"`` relation.
        """
        try:
            uid, node = self._resolve(table)
        except DbtArtifactError:
            return None
        entry = self._catalog_entries.get(uid)
        if not entry:
            return None
        catalog_metadata = _as_dict(entry.get("metadata"))
        catalog_db = _as_optional_str(catalog_metadata.get("database"))
        catalog_schema = _as_optional_str(catalog_metadata.get("schema"))
        catalog_name = _as_optional_str(catalog_metadata.get("name"))
        if catalog_schema is None or catalog_name is None:
            return None
        manifest_db = _as_optional_str(node.get("database"))
        manifest_schema = _as_optional_str(node.get("schema"))
        manifest_name = (
            _as_optional_str(node.get("alias"))
            or _as_optional_str(node.get("identifier"))
            or _as_optional_str(node.get("name"))
        )
        if manifest_schema is None or manifest_name is None:
            return None
        adapter_type = _as_dict((self._manifest or {}).get("metadata")).get("adapter_type")
        exact_names = (
            isinstance(adapter_type, str)
            and adapter_type.strip().lower() in _CASE_SENSITIVE_NAME_WAREHOUSES
        )

        def same(left: str, right: str) -> bool:
            if exact_names:
                return left == right
            return left.lower() == right.lower()

        database_matched = (manifest_db is None and catalog_db is None) or (
            manifest_db is not None and catalog_db is not None and same(catalog_db, manifest_db)
        )
        matched = (
            database_matched
            and same(catalog_schema, manifest_schema)
            and same(catalog_name, manifest_name)
        )
        if not matched:
            return None
        if catalog_db is None:
            return ".".join(_quote_exact_part(part) for part in (catalog_schema, catalog_name))
        return ".".join(
            _quote_exact_part(part) for part in (catalog_db, catalog_schema, catalog_name)
        )

    # ------------------------------------------------------------------
    # Path resolution
    # ------------------------------------------------------------------
    @staticmethod
    def _resolve_manifest_path(
        manifest_path: str | Path | None,
        project_dir: str | Path | None,
    ) -> Path:
        if manifest_path is not None:
            candidate = Path(manifest_path)
        elif project_dir is not None:
            candidate = Path(project_dir) / "target" / MANIFEST_FILENAME
        else:
            candidate = Path("target") / MANIFEST_FILENAME
        if not candidate.is_file():
            raise DbtArtifactError(
                f"dbt manifest not found at {candidate}. Set --adapter-option manifest=PATH "
                f"(or adapter.project_dir / --adapter-option project_dir=DIR) and run `dbt docs generate` to produce "
                f"target/{MANIFEST_FILENAME} and target/{CATALOG_FILENAME}.",
            )
        return candidate

    @staticmethod
    def _resolve_catalog_path(
        catalog_path: str | Path | None,
        manifest_path: Path,
    ) -> Path | None:
        if catalog_path is not None:
            candidate = Path(catalog_path)
            if not candidate.is_file():
                # Explicitly configured catalog that is missing is a config error
                raise DbtArtifactError(
                    f"dbt catalog not found at {candidate}. Run `dbt docs generate`, "
                    f"or omit --adapter-option catalog=PATH to scan without it (without one, "
                    f"only documented columns are scanned, and child models' column lists "
                    f"come from their documentation).",
                )
            return candidate
        sibling = manifest_path.parent / CATALOG_FILENAME
        return sibling if sibling.is_file() else None

    # ------------------------------------------------------------------
    # Loading + validation
    # ------------------------------------------------------------------
    def _load_and_validate(self) -> None:
        assert self.manifest_path is not None
        manifest = _load_json(self.manifest_path, "manifest")

        if not isinstance(manifest.get("nodes"), dict):
            raise DbtArtifactError(
                f"{self.manifest_path} does not look like a dbt manifest: "
                "no top-level 'nodes' object. Point --adapter-option manifest=PATH at the file "
                "written by `dbt docs generate` (usually target/manifest.json).",
            )

        metadata = _as_dict(manifest.get("metadata"))
        parsed_version, raw_version = _parse_schema_version(metadata)
        self._schema_version = parsed_version
        self._schema_version_raw = raw_version
        self.manifest_generated_at = _as_optional_str(metadata.get("generated_at"))
        self.manifest_invocation_id = _as_optional_str(metadata.get("invocation_id"))

        # Fail with a clear message when schema version is unsupported, not KeyError
        if parsed_version is not None and parsed_version not in SUPPORTED_SCHEMA_VERSIONS:
            supported = ", ".join(sorted(SUPPORTED_SCHEMA_VERSIONS))
            raise DbtArtifactError(
                f"Unsupported dbt manifest schema version: {parsed_version} "
                f"(raw: {raw_version}). Supported versions: {supported}. "
                f"This adapter supports manifest {supported} (dbt 1.6+). "
                f"Please upgrade dbt or use a compatible manifest.",
            )

        self._manifest = manifest

        catalog: dict[str, Any] | None = None
        if self.catalog_path is not None:
            catalog = _load_json(self.catalog_path, "catalog")
            if not isinstance(catalog.get("nodes"), dict):
                raise DbtArtifactError(
                    f"{self.catalog_path} does not look like a dbt catalog: "
                    "no top-level 'nodes' object. Point --adapter-option catalog=PATH at the file "
                    "written by `dbt docs generate` (usually target/catalog.json).",
                )
            _, catalog_version_raw = _parse_schema_version(_as_dict(catalog.get("metadata")))
            if "/catalog/" not in (catalog_version_raw or ""):
                raise DbtArtifactError(
                    f"{self.catalog_path} does not look like a dbt catalog: "
                    "metadata dbt_schema_version does not contain '/catalog/'. "
                    "Point --adapter-option catalog=PATH at the file written by `dbt docs generate` "
                    "(usually target/catalog.json).",
                )
            self.has_catalog = True
            self.catalog_has_errors = bool(catalog.get("errors"))
        else:
            self.has_catalog = False
        self._catalog = catalog
        self.catalog_invocation_id = _as_optional_str(
            _as_dict(catalog.get("metadata")).get("invocation_id") if catalog else None,
        )

        self._nodes = self._build_nodes(manifest)
        # Unit tests live in their own section (dbt 1.8+); older manifests
        # have no such key. Kept apart from _nodes so they can never be
        # resolved as tables.
        self._unit_tests = {
            str(uid): raw
            for uid, raw in _as_dict(manifest.get("unit_tests")).items()
            if isinstance(raw, dict)
        }
        self._catalog_entries = self._build_catalog_entries(catalog)
        self._children = self._build_children(manifest)
        self._alias_index = self._build_alias_index()
        # Fresh artifacts invalidate the column memos, whose guards
        # only cover reassignment after load.
        self._catalog_columns_memo.clear()
        self._column_names_memo.clear()

    def _build_nodes(self, manifest: dict[str, Any]) -> dict[str, dict[str, Any]]:
        return _nodes_from_manifest(manifest)

    def _build_catalog_entries(self, catalog: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
        entries: dict[str, dict[str, Any]] = {}
        if catalog is None:
            return entries
        for section in ("nodes", "sources"):
            for uid, entry in _as_dict(catalog.get(section)).items():
                if isinstance(entry, dict):
                    entries[str(uid)] = entry
        return entries

    def _build_children(self, manifest: dict[str, Any]) -> dict[str, list[str]]:
        children: dict[str, set[str]] = defaultdict(set)
        # Union, not a merge: an id in both sections keeps both edges.
        nodes = list(self._nodes.items()) + list(self._unit_tests.items())
        for uid, node in nodes:
            depends_on = _as_dict(node.get("depends_on")).get("nodes")
            for parent in _as_str_list(depends_on):
                children[parent].add(uid)
            attached = _as_optional_str(node.get("attached_node"))
            if attached and attached not in _as_str_list(depends_on):
                children[attached].add(uid)
        for parent, kids in _as_dict(manifest.get("child_map")).items():
            for child in _as_str_list(kids):
                children[str(parent)].add(child)
        return {parent: sorted(kids) for parent, kids in children.items()}

    def _build_alias_index(self) -> dict[str, list[str]]:
        return _index_aliases(self._nodes)

    # ------------------------------------------------------------------
    # Resolution helpers
    # ------------------------------------------------------------------
    def canonical_table(self, table: str) -> str:
        """Canonical node ID for a table spelling; aliases resolve to their node."""
        uid, _node = self._resolve(table)
        return uid

    @classmethod
    def _default_manifest_path(cls) -> Path | None:
        """``target/manifest.json`` under the working directory, when it is a file.

        The same default the scan uses, so offline hooks find the
        manifest in the documented flow even when no option names
        one.
        """
        candidate = Path("target") / MANIFEST_FILENAME
        return candidate if candidate.is_file() else None

    @classmethod
    def canonical_table_offline(
        cls, table: str, options: Mapping[str, str | None] | None = None
    ) -> str:
        """Canonical node ID for a table spelling, via the manifest in options.

        A UID-shaped spelling is already canonical and needs no
        manifest. Any other spelling resolves against the manifest
        named by the options, or the default
        ``target/manifest.json`` when no option names one; with no
        manifest anywhere there is nothing to resolve against, so
        the spelling is refused instead of stored or matched under
        a guessed key.
        """
        if _is_node_id_shape(table):
            return table
        opts = options or {}
        manifest = opts.get("manifest")
        project_dir = opts.get("project_dir")
        if manifest is None and project_dir is None:
            default_path = cls._default_manifest_path()
            if default_path is None:
                raise ManifestRequiredError(
                    f"cannot canonicalize {table!r} for dbt without a manifest: "
                    "set adapter.manifest in the config, or use the full unique_id.",
                )
            path = default_path
        else:
            path = cls._resolve_manifest_path(manifest, project_dir)
        identity = _file_identity(path)
        path_text = str(path)
        nodes = _cached_manifest_nodes(path_text, *identity)
        index = _cached_alias_index(path_text, *identity)
        uid, _node = _resolve_in_manifest(
            table,
            nodes,
            index,
            path_text,
            known_names=functools.partial(_cached_known_names, path_text, *identity),
        )
        return uid

    def table_aliases(self, table: str) -> list[str]:
        """Alternate spellings of a canonical table, without itself.

        Inverts the alias index: every spelling that resolves to
        this node ID. Case-insensitive like ``_resolve``. The
        old-spelling detection uses these to find keys recorded
        under another spelling; they never match a hold.
        """
        low = table.lower()
        return sorted(
            alias
            for alias, targets in self._alias_index.items()
            if alias != low and any(target.lower() == low for target in targets)
        )

    @classmethod
    def _manifest_nodes(
        cls, manifest: str | None, project_dir: str | None
    ) -> dict[str, dict[str, Any]]:
        """Nodes of the manifest in options, keyed by node ID.

        The manifest is required: without it nothing can be
        compared against, and the caller refuses instead of
        assuming there is no staleness. When no option names one,
        the default ``target/manifest.json`` is used, the same
        default the scan uses. An unreadable manifest raises
        AdapterContractError.
        """
        path: Path | None = None
        if manifest is None and project_dir is None:
            path = cls._default_manifest_path()
            if path is None:
                raise ManifestRequiredError(
                    "cannot read the dbt manifest without one: "
                    "set adapter.manifest in the config, or use the full unique_id.",
                )
        try:
            if path is None:
                path = cls._resolve_manifest_path(manifest, project_dir)
            return _cached_manifest_nodes(str(path), *_file_identity(path))
        except (DbtArtifactError, OSError, ValueError) as exc:
            detail = str(exc).rstrip()
            if not detail.endswith("."):
                detail += "."
            if manifest is None and project_dir is None:
                guidance = (
                    "The manifest used is target/manifest.json in the working "
                    "directory, because no adapter.manifest is configured. "
                    "Regenerate it with `dbt docs generate`, run from the "
                    "project directory, or pass --config naming a readable "
                    "manifest."
                )
            else:
                guidance = "Pass --config <file> naming a readable manifest."
            raise AdapterContractError(
                f"cannot read the dbt manifest for old-spelling detection: {detail} {guidance}"
            ) from exc

    @classmethod
    def table_aliases_offline(
        cls, table: str, options: Mapping[str, str | None] | None = None
    ) -> list[str]:
        """Alternate spellings of a canonical table, from the manifest in options.

        The manifest is required: without it the alias set cannot
        be built, and the caller refuses instead of assuming
        there are no old spellings. An unreadable manifest
        raises AdapterContractError.
        """
        opts = options or {}
        nodes = cls._manifest_nodes(opts.get("manifest") or None, opts.get("project_dir") or None)
        index = _index_aliases(nodes)
        low = table.lower()
        return sorted(
            alias
            for alias, targets in index.items()
            if alias != low and any(target.lower() == low for target in targets)
        )

    @classmethod
    def stale_table_replacement(
        cls, table: str, options: Mapping[str, str | None] | None = None
    ) -> tuple[bool, str | None, tuple[str, ...]]:
        """(is_stale, replacement, candidates) for a node ID absent from the manifest.

        A node ID is stale when a dbt hold can name it but the
        manifest has no node with that ID (renamed or deleted,
        whatever its project, so a project rename is caught
        too): a hold keyed by it matches nothing, so it must
        refuse instead of silently stopping protection. The
        replacement is the node with the same alias as the
        stale name, when exactly one exists; None when there
        is none or several, with the candidates listed. A
        spelling no dbt hold can name is never stale. Without
        a manifest, there is nothing to compare against.
        """
        if not _is_holdable_node_id(table):
            return (False, None, ())
        opts = options or {}
        manifest = opts.get("manifest") or None
        project_dir = opts.get("project_dir") or None
        # _manifest_nodes keeps the error types and messages; the
        # index then answers from the same manifest identity.
        cls._manifest_nodes(manifest, project_dir)
        if manifest is None and project_dir is None:
            default_path = cls._default_manifest_path()
            path = (
                default_path
                if default_path is not None
                else cls._resolve_manifest_path(manifest, project_dir)
            )
        else:
            path = cls._resolve_manifest_path(manifest, project_dir)
        return _stale_answer(_cached_stale_index(str(path), *_file_identity(path)), table)

    @classmethod
    def stale_match_name(cls, table: str) -> str:
        """Name stale relevance compares by for a table spelling.

        A versioned model ID compares by its model name, never by
        the version suffix: a hold under a removed version belongs
        to that model, not to every model sharing the suffix. Any
        other spelling compares by its last dotted part.
        """
        if _is_versioned_model_id(table):
            return table.split(".")[2]
        return table.rsplit(".", 1)[-1]

    def scan_stale_table_replacement(self, table: str) -> tuple[bool, str | None, tuple[str, ...]]:
        """(is_stale, replacement, candidates) from the loaded manifest.

        The scan-time twin of ``stale_table_replacement``: it
        answers from the nodes this adapter already loaded, so a
        scan whose manifest defaulted to ``target/manifest.json``
        still detects holds under stale node IDs. A spelling no
        dbt hold can name is never stale. The index builds once
        (nodes never change after load) and answers memoize per
        spelling, so repeated checks stay constant-time.
        """
        if table not in self._stale_answers:
            if self._stale_index is None:
                self._stale_index = _build_stale_index(self._nodes)
            self._stale_answers[table] = _stale_answer(self._stale_index, table)
        return self._stale_answers[table]

    @classmethod
    def keep_alive_tag_matcher(
        cls, options: Mapping[str, str | None] | None = None, for_removal: bool = False
    ):
        """Matcher for dbt tag keys: exact on the node ID, nothing else.

        Each table has exactly one key, the node ID. A stored
        pair matches when its table is exactly the queried
        table (case-sensitive: a case variant is an old
        spelling, not a match) and its column matches. For
        holds the columns compare by spelling key — stripped
        and lowercased, so a hold recorded from documentation
        matches the warehouse column — while removal compares
        as before, so a removal never takes more holds than
        today. Alias, schema-qualified, database-qualified, and
        case-variant spellings never match: they are old
        spellings, and the old-spelling detection refuses the
        command instead of treating them as holds. The
        matcher takes the decoded pair: callers split the
        stored key, so dotted tables and columns match
        exactly. Removal matches only the exact table.
        """
        del options

        def _match(stored_table: str, stored_column: str, table: str, column: str) -> bool:
            if for_removal:
                if stored_column.lower() != column.lower():
                    return False
            elif keep_alive_column_key(stored_column) != keep_alive_column_key(column):
                return False
            return stored_table == table

        return _match

    def _memoized_known_names(self) -> str:
        """Known-names sample for the not-found message, built once per instance."""
        if self._known_names_sample is None:
            self._known_names_sample = _known_names_sample(self._alias_index)
        return self._known_names_sample

    def _resolve(self, table: str) -> tuple[str, dict[str, Any]]:
        return _resolve_in_manifest(
            table,
            self._nodes,
            self._alias_index,
            str(self.manifest_path) if self.manifest_path is not None else "<in-memory>",
            self.table_name,
            known_names=self._memoized_known_names,
        )

    def get_relation_name(self, table: str) -> SourceValue[str]:
        """Warehouse relation for a model, or why the manifest gives none.

        Prefers the database/schema/alias triple (alias falling back to
        identifier, then name), so quoted parts containing dots are never
        split. Falls back to the node's relation_name verbatim when the
        triple is incomplete. A missing qualifier leaves it ``Unknown``,
        as do ephemeral models and analyses: dbt never builds them in
        the warehouse, so they have no relation to name. An unknown
        table keeps raising.
        """
        _uid, node = self._resolve(table or self.table_name)
        if _is_never_in_catalog(node):
            return Unknown("ephemeral models and analyses have no warehouse relation")
        return known_or_unknown(
            _relation_for_node(node),
            "the manifest gives no database, schema and alias for this node",
        )

    def _build_first_hint(self, node: dict[str, Any]) -> str:
        rtype = str(node.get("resource_type") or "").lower()
        if rtype == "source":
            return "Run `dbt docs generate` so the real schema is available"
        if rtype == "seed":
            build = "`dbt seed`"
        elif rtype == "snapshot":
            build = "`dbt snapshot`"
        else:
            build = "`dbt build` (or `dbt run`)"
        return (
            f"Build the model first with {build}, then run `dbt docs generate` "
            f"so the real schema is available"
        )

    def _missing_catalog_message(
        self, uid: str, node: dict[str, Any], *, downstream: bool = False
    ) -> str | None:
        if not self.has_catalog or self._get_catalog_columns(uid):
            return None
        if _is_never_in_catalog(node):
            return None
        if self.catalog_has_errors and not self._catalog_entries:
            return (
                f"{uid} has no entry in catalog.json, and catalog.json reports "
                f"errors from `dbt docs generate` — fix those errors and "
                f"regenerate it."
            )
        # An empty catalog carries no grounded info; handled separately.
        if not self._catalog_entries:
            return None
        if uid in self._catalog_entries:
            detail = "has a catalog.json entry but it lists no columns"
            cause = "the catalog is stale or partial"
            action = "Run `dbt docs generate` for a grounded scan"
        else:
            detail = "has no entry in catalog.json"
            cause = "it may not have been built yet, or the catalog is stale or partial"
            action = self._build_first_hint(node)
        if downstream:
            return f"{uid} {detail} — lineage through {uid} is unknown ({cause}). {action}."
        return f"{uid} {detail} — only documented columns would be scanned ({cause}). {action}."

    def _get_catalog_columns(self, uid: str) -> list[str]:
        entries = self._catalog_entries
        entry = entries.get(uid)
        memo = self._catalog_columns_memo.get(uid)
        if memo is not None and memo.entries is entries and memo.entry is entry:
            return memo.columns
        columns = _catalog_columns_from_entry(entry)
        self._catalog_columns_memo[uid] = _CatalogColumns(columns, entries, entry)
        return columns

    def _get_manifest_columns(self, node: dict[str, Any]) -> dict[str, dict[str, Any]]:
        cols = _as_dict(node.get("columns"))
        out: dict[str, dict[str, Any]] = {}
        for name, spec in cols.items():
            k = str(name)
            if k.strip():
                out[k] = _as_dict(spec) if isinstance(spec, dict) else {}
        return out

    def _compute_column_names(
        self, uid: str, node: dict[str, Any], *, downstream: bool = False
    ) -> _ColumnNames:
        catalog_cols = self._get_catalog_columns(uid)
        manifest_cols_dict = self._get_manifest_columns(node)
        manifest_cols = list(manifest_cols_dict.keys())

        if catalog_cols:
            # Catalog authoritative when present — reflects warehouse, not just docs
            # Manifest may document columns absent from catalog (drift or incomplete docs generate)
            # Returning the catalog silently would narrow schema without warning.
            manifest_lower = {c.strip().lower(): c for c in manifest_cols}
            catalog_lower_set = {c.strip().lower() for c in catalog_cols}

            missing_in_catalog = [
                orig for low, orig in manifest_lower.items() if low not in catalog_lower_set
            ]
            catalog_exact = {c.strip().lower(): c for c in catalog_cols}
            respelled_docs = [
                (doc, catalog_exact[key])
                for key, doc in manifest_lower.items()
                if key in catalog_exact and doc.lower() != catalog_exact[key].lower()
            ]

            info: dict[str, Any] = {
                "manifest_count": len(manifest_cols),
                "catalog_count": len(catalog_cols),
                "manifest_columns": manifest_cols,
                "catalog_columns": catalog_cols,
                "missing_in_catalog": missing_in_catalog,
                "source": "catalog",
            }

            if missing_in_catalog:
                # Record only; the CLI prints each recorded warning once.
                # Emitting here would repeat it on every column resolution.
                warning: str | None = (
                    f"Table {uid}: catalog has {len(catalog_cols)} cols but manifest "
                    f"documents {len(manifest_cols)}; {len(missing_in_catalog)} manifest col(s) "
                    f"absent from catalog: {missing_in_catalog[:5]} — "
                    f"catalog authoritative (warehouse), gap may be drift or incomplete "
                    f"`dbt docs generate`"
                )
            elif respelled_docs:
                pairs = ", ".join(f"'{doc}' → '{col}'" for doc, col in respelled_docs)
                warning = (
                    f"Table {uid}: catalog column name(s) differ from the manifest's "
                    f"documentation only in edge whitespace; the catalog's exact "
                    f"names are used: {pairs}"
                )
            else:
                warning = None

            names = catalog_cols
        else:
            # No catalog columns — manifest is only source. When a catalog exists
            # but covers no columns for this node, record the gap instead of
            # scanning documented columns silently. An empty catalog is recorded
            # separately: it carries no grounded info for any node.
            missing_msg = self._missing_catalog_message(uid, node, downstream=downstream)
            empty_msg = (
                "catalog.json is empty — only documented columns are scanned; "
                "run `dbt docs generate` for a grounded scan."
                if self.has_catalog and not self._catalog_entries and not self.catalog_has_errors
                else None
            )
            never_msg = None
            if self.has_catalog and _is_never_in_catalog(node) and not downstream:
                kind = (
                    "an analysis"
                    if str(node.get("resource_type") or "").lower() == "analysis"
                    else "an ephemeral model"
                )
                suffix = ""
                if self.has_catalog and not self._catalog_entries and self.catalog_has_errors:
                    suffix = " catalog.json is empty and reports errors from `dbt docs generate`."
                never_msg = (
                    f"Table {uid} is {kind} and never appears in catalog.json — "
                    f"only documented columns are scanned.{suffix}"
                )
            warning = missing_msg or empty_msg or never_msg
            info = {
                "manifest_count": len(manifest_cols),
                "catalog_count": 0,
                "manifest_columns": manifest_cols,
                "catalog_columns": [],
                "missing_in_catalog": [],
                "missing_from_catalog": missing_msg is not None,
                "catalog_empty": empty_msg is not None,
                "source": "manifest",
            }
            names = manifest_cols
        entries = self._catalog_entries
        return _ColumnNames(
            names,
            frozenset(c.strip().lower() for c in names),
            info,
            warning,
            node,
            entries,
            entries.get(uid),
            self.has_catalog,
            self.catalog_has_errors,
        )

    def _column_names_replayed(
        self, uid: str, node: dict[str, Any], *, downstream: bool = False
    ) -> _ColumnNames:
        """Column-names entry for one (uid, downstream) pair, replaying its records.

        The entry memoizes the list, the folded set, and the info and
        warning the original records; the records replay on every
        call, so the final state matches the unmemoized order.
        """
        key = (uid, downstream)
        entries = self._catalog_entries
        memo = self._column_names_memo.get(key)
        if (
            memo is not None
            and memo.node is node
            and memo.entries is entries
            and memo.entry is entries.get(uid)
            and memo.has_catalog == self.has_catalog
            and memo.catalog_has_errors == self.catalog_has_errors
        ):
            entry = memo
        else:
            entry = self._compute_column_names(uid, node, downstream=downstream)
            self._column_names_memo[key] = entry
        self._last_schema_info[uid] = entry.info
        if entry.warning is not None:
            self._last_schema_warnings[uid] = entry.warning
        else:
            self._last_schema_warnings.pop(uid, None)
        return entry

    def _get_column_names_for_node(
        self, uid: str, node: dict[str, Any], *, downstream: bool = False
    ) -> list[str]:
        return self._column_names_replayed(uid, node, downstream=downstream).names

    def _merged_schema_warnings(self) -> dict[str, str]:
        """Schema warnings plus placeholder-age warnings, combined per table."""
        out = dict(self._last_schema_warnings)
        for uid, msg in self._placeholder_warnings.items():
            if uid in out:
                if msg not in out[uid]:
                    out[uid] = f"{out[uid]}; {msg}"
            else:
                out[uid] = msg
        return out

    def _get_last_modified(self, uid: str) -> SourceValue[_CatalogTime]:
        entry = self._catalog_entries.get(uid)
        if not entry:
            return NOT_REPORTED
        stats = _as_dict(entry.get("stats"))
        best: Known[_CatalogTime] | None = None
        for key in _LAST_MODIFIED_STAT_KEYS:
            stat = stats.get(key)
            if stat is None:
                continue
            if isinstance(stat, dict):
                if stat.get("include") is False:
                    continue
                parsed = _parse_catalog_time(stat.get("value"))
            else:
                parsed = _parse_catalog_time(stat)
            if parsed is NOT_REPORTED:
                continue
            if isinstance(parsed, Unknown):
                return parsed
            if isinstance(parsed, Known) and (
                best is None or parsed.value.latest > best.value.latest
            ):
                best = parsed
        if best is None:
            return NOT_REPORTED
        return best

    def _get_column_types_for_node(
        self, uid: str, node: dict[str, Any]
    ) -> dict[str, SourceValue[str]]:
        """A data type per listed column, from the same source as the list.

        Each column reads its own entry under its verbatim key, with
        no case-insensitive matching and no manifest fallback for a
        blank catalog type: a documentation edit must never change
        the fingerprint while the warehouse didn't change.
        """
        catalog_cols = self._get_catalog_columns(uid)
        if catalog_cols:
            entries = _as_dict((self._catalog_entries.get(uid) or {}).get("columns"))
            return {
                name: _column_type_from_entry(
                    entries.get(name),
                    "type",
                    no_type=_CATALOG_NO_TYPE,
                    not_text=_CATALOG_TYPE_NOT_TEXT,
                    no_object=_CATALOG_NO_OBJECT,
                )
                for name in catalog_cols
            }
        raw = _as_dict(node.get("columns"))
        out: dict[str, SourceValue[str]] = {}
        for name, spec in raw.items():
            if str(name).strip():
                out[str(name)] = _column_type_from_entry(
                    spec,
                    "data_type",
                    no_type=_MANIFEST_NO_TYPE,
                    not_text=_MANIFEST_TYPE_NOT_TEXT,
                    no_object=_MANIFEST_NO_OBJECT,
                )
        return out

    # ------------------------------------------------------------------
    # Providers
    # ------------------------------------------------------------------
    def get_all_columns(self, table: str) -> list[SchemaColumn]:
        """Schema columns; see ``SchemaProvider``."""
        uid, node = self._resolve(table or self.table_name)
        missing_msg = self._missing_catalog_message(uid, node)
        if missing_msg is not None:
            raise DbtArtifactError(missing_msg)
        cols = self._get_column_names_for_node(uid, node)
        if not cols:
            raise DbtArtifactError(
                f"{uid} has no columns in either catalog.json or the manifest's "
                f"documentation. {self._build_first_hint(node)}; scanning "
                f"documented columns only would undercount the table.",
            )
        # dbt declares no kind distinction, so kind stays at the default.
        types = self._get_column_types_for_node(uid, node)
        return [SchemaColumn(name=name, data_type=types[name]) for name in cols]

    def get_column_usage(self, table: str, window_days: int) -> list[ColumnReport]:
        """Static lineage — no query log, so usage is ``Unknown``.

        ``window_days`` is accepted for protocol compatibility and ignored:
        dbt artifacts are a snapshot, not a time series.

        Returning zero queries would make every column look unused.
        ``created_on`` stays unreported — dbt records no creation date,
        and inventing an age would clear the recency guard. When the
        catalog has last_modified, ``proven_age`` is a lower bound
        rendered as ">=N".
        """
        uid, node = self._resolve(table or self.table_name)
        missing_msg = self._missing_catalog_message(uid, node)
        if missing_msg is not None:
            raise DbtArtifactError(missing_msg)
        col_names = self._get_column_names_for_node(uid, node)
        if not col_names:
            raise DbtArtifactError(
                f"{uid} has no columns in either catalog.json or the "
                f"manifest's documentation. {self._build_first_hint(node)}.",
            )

        stamp = self._get_last_modified(uid)
        proven_age: SourceValue[ProvenAge] = NOT_REPORTED
        if isinstance(stamp, Unknown):
            proven_age = stamp
        elif isinstance(stamp, Known):
            day = stamp.value.day
            now = self._scan_now if self._scan_now is not None else datetime.now(UTC)
            ge_days = (now - stamp.value.latest) // timedelta(days=1)
            if is_placeholder_timestamp(day):
                # A date this old is almost certainly a placeholder
                # (epoch 0, 1900-01-01 is a common default): read it
                # as unknown age, fail-closed for recency so the
                # column is kept, with a scan warning.
                self._placeholder_warnings[uid] = (
                    f"Table {uid}: catalog last_modified {day.isoformat()} "
                    f"predates the {AGE_FLOOR.isoformat()} floor; treating age as unknown"
                )
            elif ge_days > MAX_PROVEN_AGE_DAYS:
                # A date this old is almost certainly a placeholder
                # (1900-01-01 is a common default): read it as unknown
                # age, fail-closed for recency so the column is kept,
                # with a scan warning, rather than failing the table
                # on a proven age above the cap.
                self._placeholder_warnings[uid] = (
                    f"Table {uid}: catalog last_modified {day.isoformat()} "
                    f"implies proven age {ge_days} days, above the {MAX_PROVEN_AGE_DAYS}-day cap; "
                    "treating age as unknown"
                )
            elif ge_days > 0:
                proven_age = Known(ProvenAge(ge_days=ge_days, as_of=day))

        return [
            ColumnReport(
                name=name,
                table=table or self.table_name,
                query_count=Unknown("dbt artifacts record no query usage"),
                proven_age=proven_age,
            )
            for name in col_names
        ]

    def _lookup_child(self, child_uid: str) -> tuple[dict[str, Any] | None, bool, bool]:
        """Child node plus whether it lives in nodes / unit_tests."""
        in_nodes = child_uid in self._nodes
        in_unit_tests = child_uid in self._unit_tests
        if in_nodes:
            child_node = self._nodes[child_uid]
        elif in_unit_tests:
            child_node = self._unit_tests[child_uid]
        else:
            return None, False, False
        return child_node, in_nodes, in_unit_tests

    def _unresolved_reason_for_child(
        self,
        child_uid: str,
        child_node: dict[str, Any],
        rtype: str,
        sql: str,
        compiled_sql: str,
    ) -> str | None:
        """Undeterminable reason for a child, or None when it is traceable."""
        # catalog presence check — if we have a catalog but the child has
        # no catalog columns, lineage through it is unknown, unless it
        # never appears in a catalog (analyses, ephemeral models).
        if (
            self.has_catalog
            and not self._get_catalog_columns(child_uid)
            and rtype in COLUMNAR_RESOURCE_TYPES
            and not _is_never_in_catalog(child_node)
        ):
            if child_uid in self._catalog_entries:
                return "has a catalog entry with no columns, so lineage through it is unknown"
            return "not in catalog.json, so lineage through it is unknown"
        # Raw-Jinja-only children are unresolved: with no compiled SQL,
        # the only text to token-match is raw Jinja, and macros expand
        # to column names that never appear in it (a star macro reads
        # every column; an exclusion list names only the columns it
        # drops). Token-matching that text can report "no consumers"
        # for a column the child actually reads, so the child is
        # unresolved instead — strict mode raises, non-strict mode
        # counts it as a consumer. Plain raw SQL without Jinja keeps
        # its existing token matching. Manifests from a parse-only
        # run carry raw code only; lineage needs compiled manifests.
        if _raw_jinja_only_sql(child_node) and rtype in COLUMNAR_RESOURCE_TYPES:
            return "needs compiled SQL — run `dbt compile`"
        if (
            _is_never_in_catalog(child_node)
            and not compiled_sql
            and rtype in COLUMNAR_RESOURCE_TYPES
        ):
            return "needs compiled SQL — run `dbt compile`"
        # No SQL to trace renames.
        if not sql and rtype in COLUMNAR_RESOURCE_TYPES:
            return (
                "manifest carries no compiled or raw SQL, so a renamed column "
                "cannot be traced back to this one"
            )
        # The reasons above come first, unchanged, so every child
        # they already covered keeps its reason text. The reason
        # below is appended after them. Quoting never makes a
        # child undeterminable: classification falls back to the
        # unstripped text, so nothing is hidden.
        # A Python model without compiled code carries only Python
        # source, whose reads token matching cannot attribute to
        # columns; it is unresolved like a raw-Jinja child.
        if (
            str(child_node.get("language") or "").lower() == "python"
            and not compiled_sql
            and rtype in COLUMNAR_RESOURCE_TYPES
        ):
            return "needs compiled SQL — run `dbt compile`"
        return None

    def _unresolved_consumers(self, uid: str, unresolved: dict[str, str]) -> list[str]:
        """Consumers for undeterminable children: raise in strict mode, warn otherwise."""
        sample = "; ".join(f"{u}: {why}" for u, why in sorted(unresolved.items())[:3])
        more = f" (+{len(unresolved) - 3} more)" if len(unresolved) > 3 else ""
        if self.strict_lineage:
            needs_compile = any("needs compiled SQL" in why for why in unresolved.values())
            catalog_gap = any("catalog" in why for why in unresolved.values())
            guidance = []
            if catalog_gap:
                guidance.append(
                    "Build them with `dbt build` (or `dbt seed` / `dbt run`), "
                    "then run `dbt docs generate` so catalog.json covers them."
                )
            if needs_compile:
                guidance.append("Nodes without compiled SQL need `dbt compile`.")
            if not guidance:
                guidance.append(
                    "Build them with `dbt build` (or `dbt seed` / `dbt run`), "
                    "then run `dbt docs generate` so catalog.json covers them."
                )
            raise LineageUndeterminableError(
                f"{len(unresolved)} downstream node(s) of {uid} have an undeterminable "
                f"column list — {sample}{more}. " + " ".join(guidance),
            )
        # Non-strict: fail closed — an undeterminable child might read
        # the column, so it counts as a consumer (the column is kept).
        # stacklevel=3: the helper adds a frame, so the warning still
        # points at the caller of the classifier.
        warnings.warn(
            f"dbt lineage (strict_lineage=False): {len(unresolved)} downstream "
            f"node(s) of {uid} have an undeterminable column list and are "
            f"treated as consumers (fail-closed) — {sample}{more}",
            UserWarning,
            stacklevel=3,
        )
        return list(unresolved)

    def _cached_readable(self, child_uid: str, child_node: dict[str, Any]) -> tuple[str, str]:
        """Both readings of a child, computed once per instance."""
        if child_uid not in self._readable_by_child:
            self._readable_by_child[child_uid] = _readable_sql(child_node)
        return self._readable_by_child[child_uid]

    def _cached_keyword_views(
        self, child_uid: str, child_node: dict[str, Any]
    ) -> tuple[_KeywordView, _KeywordView]:
        """Keyword views of a child, computed once per instance."""
        if child_uid not in self._keyword_views_by_child:
            self._keyword_views_by_child[child_uid] = _keyword_views(child_node)
        return self._keyword_views_by_child[child_uid]

    def _cached_whole_row_text(self, child_uid: str, child_node: dict[str, Any]) -> tuple[str, str]:
        """Both whole-row readings of a child, computed once per instance."""
        if child_uid not in self._whole_row_text_by_child:
            self._whole_row_text_by_child[child_uid] = _whole_row_readable_sql(child_node)
        return self._whole_row_text_by_child[child_uid]

    def _cached_star_reads(
        self,
        parent_uid: str,
        child_uid: str,
        sql: str,
        readings: tuple[str, str],
        parent_node: dict[str, Any],
        child_node: dict[str, Any],
    ) -> bool:
        """Star decision for a (parent, child) pair, computed once."""
        key = (parent_uid, child_uid)
        if key not in self._star_reads_by_pair:
            self._star_reads_by_pair[key] = _star_reads_parent(
                sql, readings, parent_node, child_node
            )
        return self._star_reads_by_pair[key]

    def _cached_whole_row_reads(
        self,
        parent_uid: str,
        child_uid: str,
        whole_row_texts: tuple[str, str],
        parent_node: dict[str, Any],
        child_node: dict[str, Any],
    ) -> bool:
        """Whole-row decision for a (parent, child) pair, computed once."""
        key = (parent_uid, child_uid)
        if key not in self._whole_row_by_pair:
            self._whole_row_by_pair[key] = _whole_row_reads_parent(
                whole_row_texts, parent_node, child_node
            )
        return self._whole_row_by_pair[key]

    def _cached_implicit_reads(
        self,
        parent_uid: str,
        child_uid: str,
        readings: tuple[str, str],
        parent_node: dict[str, Any],
        child_node: dict[str, Any],
    ) -> bool:
        """Implicit-read decision for a (parent, child) pair, computed once."""
        key = (parent_uid, child_uid)
        if key not in self._implicit_by_pair:
            views = self._cached_keyword_views(child_uid, child_node)
            self._implicit_by_pair[key] = _implicit_reads_parent(views, parent_node, child_node)
        return self._implicit_by_pair[key]

    def _classify_consumers(
        self,
        uid: str,
        node: dict[str, Any],
        column: str,
    ) -> tuple[list[str], list[str]]:
        """Split downstream nodes into (blocking consumers, test references).

        Test nodes never block: a test that explicitly references the column
        is informational only. In strict mode, anything the graph leaves
        undeterminable raises LineageUndeterminableError (a by-design
        gap: the artifacts cannot answer, no call failed) so the guard
        fails closed without a data-source failure. In non-strict mode,
        undeterminable children count as consumers (fail closed) with a
        warning.
        """
        lower_col = column.strip().lower()
        children = self._children.get(uid, [])
        consumers: list[str] = []
        tests: list[str] = []
        unresolved: dict[str, str] = {}

        for child_uid in children:
            if child_uid == uid:
                continue
            child_node, in_nodes, in_unit_tests = self._lookup_child(child_uid)
            if child_node is None:
                unresolved[child_uid] = "referenced by child_map but absent from the manifest"
                continue

            rtype = str(child_node.get("resource_type") or "").lower()

            if rtype == "unit_test" and in_unit_tests and not in_nodes:
                # Unit tests never block; record explicit column references
                # only, the way generic tests are recorded.
                match = _unit_test_mentions_column(child_node, column)
                if match:
                    tests.append(child_uid)
                continue

            if rtype == "unit_test":
                # A unit_test label on a nodes entry is not a unit test:
                # fail closed like any other unresolved child.
                unresolved[child_uid] = (
                    "has resource_type unit_test in the nodes section; "
                    "unit tests must come from the unit_tests section"
                )
                continue

            if rtype == "test":
                # Tests never block REVIEW; record explicit references only.
                if _generic_test_matches(child_node, column, lower_col):
                    tests.append(child_uid)
                continue

            if rtype in OPAQUE_CONSUMER_RESOURCE_TYPES:
                consumers.append(child_uid)
                continue

            # SQL for token matching: match against compiled + raw, so a
            # column read only in a gated raw branch still counts. Nodes
            # that never appear in a catalog still need compiled SQL for
            # lineage to be known at all.
            sql, compiled_sql = _child_sql_texts(child_node)
            is_python = str(child_node.get("language") or "").lower() == "python"
            reason = self._unresolved_reason_for_child(
                child_uid, child_node, rtype, sql, compiled_sql
            )
            if reason is not None:
                unresolved[child_uid] = reason

            # A Python child's reads are not SQL: it consumes every
            # column, and no SQL check runs on its text. Without
            # compiled code it is also unresolved above, so strict
            # mode raises and non-strict mode warns.
            if is_python:
                consumers.append(child_uid)
                continue

            # A star expanding this node, or a whole-row read of it,
            # reads every column; an exclusion list makes the star
            # read set undeterminable, so fail closed.
            readings = self._cached_readable(child_uid, child_node)
            if sql and self._cached_star_reads(uid, child_uid, sql, readings, node, child_node):
                if _has_star_except(sql):
                    raise LineageUndeterminableError(
                        f"{child_uid} selects * with an exclusion list, so "
                        f"whether it reads {uid}.{column} cannot be determined"
                    )
                consumers.append(child_uid)
                continue
            if sql and self._cached_implicit_reads(uid, child_uid, readings, node, child_node):
                consumers.append(child_uid)
                continue
            if sql and self._cached_whole_row_reads(
                uid,
                child_uid,
                self._cached_whole_row_text(child_uid, child_node),
                node,
                child_node,
            ):
                consumers.append(child_uid)
                continue

            # Best-effort: check if child has column with same name or references it in SQL
            if child_node:
                names_entry = self._column_names_replayed(child_uid, child_node, downstream=True)
                has_same_name = lower_col in names_entry.folded
            else:
                has_same_name = False
            references = _mentions_identifier(sql, column.strip()) if sql else False

            if has_same_name or references:
                consumers.append(child_uid)
            # else: not a consumer, but still need to consider unresolved for strict

        if unresolved:
            consumers.extend(self._unresolved_consumers(uid, unresolved))

        # dedup sorted for determinism
        return sorted(set(consumers)), sorted(set(tests))

    def _resolve_column(self, table: str, column: str) -> tuple[str, dict[str, Any]]:
        try:
            uid, node = self._resolve(table or self.table_name)
        except DbtArtifactError as exc:
            raise LineageUnavailableError(
                f"cannot determine lineage for {table}.{column}: {exc}",
            ) from exc
        missing_msg = self._missing_catalog_message(uid, node)
        if missing_msg is not None:
            raise LineageUndeterminableError(missing_msg)
        names_entry = self._column_names_replayed(uid, node, downstream=False)
        if column.strip().lower() not in names_entry.folded:
            raise LineageUndeterminableError(
                f"'{column}' is not a column of {uid} ({len(names_entry.names)} known columns)",
            )
        return uid, node

    def get_downstream_consumers(self, table: str, column: str) -> SourceValue[list[str]]:
        """Blocking consumers of one column, or why the graph cannot say.

        ``Known([])`` means "checked, nothing depends on this column".
        A by-design gap in the artifacts is ``Unknown``; a table that
        cannot be resolved is ``Failed``. Dbt test nodes are excluded
        here — see get_non_blocking_consumers.
        """
        try:
            uid, node = self._resolve_column(table, column)
            consumers, _ = self._classify_consumers(uid, node, column)
            return Known(consumers)
        except LineageUndeterminableError as exc:
            return Unknown(str(exc))
        except LineageUnavailableError as exc:
            return Failed(str(exc))

    def get_non_blocking_consumers(self, table: str, column: str) -> SourceValue[list[str]]:
        """Dbt test nodes referencing the column: listed, never blocking."""
        try:
            uid, node = self._resolve_column(table, column)
            _, tests = self._classify_consumers(uid, node, column)
            return Known(tests)
        except LineageUndeterminableError as exc:
            return Unknown(str(exc))
        except LineageUnavailableError as exc:
            return Failed(str(exc))

    # ------------------------------------------------------------------
    # Optional providers
    # ------------------------------------------------------------------
    def set_scan_context(self, context: ScanContext) -> None:
        """Remember the scan's instant for proven ages and the manifest age line."""
        self._scan_now = context.now

    def usage_is_static_lineage_only(self) -> bool:
        """Capability flag: usage telemetry is unknown by construction.

        dbt artifacts are a snapshot, not a query log, so every column
        reports an unknown query count. The pipeline uses this to defer
        usage-unknown columns to lineage/recency for REVIEW routing
        instead of auto-keeping them. Never PRUNE on this path.
        """
        return True

    def describe(self) -> dict[str, Any]:
        """Source summary; see ``DescribedAdapter``."""
        return {
            "manifest_path": str(self.manifest_path) if self.manifest_path else None,
            "catalog_path": str(self.catalog_path) if self.catalog_path else None,
            "has_catalog": self.has_catalog,
            "manifest_schema_version": self._schema_version,
            "manifest_schema_version_raw": self._schema_version_raw,
            "manifest_generated_at": self.manifest_generated_at,
            "scan_now": self._scan_now,
            "manifest_invocation_id": self.manifest_invocation_id,
            "catalog_invocation_id": self.catalog_invocation_id,
            "node_count": len(self._nodes),
            "strict_lineage": self.strict_lineage,
            "schema_warnings": self._merged_schema_warnings(),
            "schema_info": dict(self._last_schema_info),
        }

    def get_artifact_warnings(self, table: str | None = None) -> dict[str, str]:
        """Artifact-derived warnings, for report/track warnings.

        Covers a missing catalog (only documented columns are scanned), an
        empty catalog (same, with no grounded entries at all), an
        invocation-id mismatch between manifest and catalog (artifacts
        from different `dbt docs generate` runs, lineage may be stale),
        and children whose only SQL is raw Jinja (lineage unresolved,
        columns kept — the scan would otherwise silently turn REVIEW
        into KEEP).

        The raw-Jinja count is scoped to the scanned table: only the
        children of that table's node are counted, so an unrelated
        raw-Jinja child elsewhere in the manifest never warns on this
        table, and a multi-table scan counts each table's own children.
        With no table given, the count is manifest-wide; a table that
        cannot be resolved falls back to manifest-wide as well.
        """
        out: dict[str, str] = {}
        scanned_node: dict[str, Any] | None = None
        scanned_uid: str | None = None
        if table is not None:
            try:
                uid, scanned_node = self._resolve(table)
                scanned_uid = uid
                candidate_children = self._children.get(uid, [])
            except DbtNodeNotFoundError:
                candidate_children = [
                    child_uid for children in self._children.values() for child_uid in children
                ]
        else:
            candidate_children = [
                child_uid for children in self._children.values() for child_uid in children
            ]
        raw_jinja_children = {
            child_uid
            for child_uid in candidate_children
            if (node := self._nodes.get(child_uid)) is not None
            and str(node.get("resource_type") or "").lower() in COLUMNAR_RESOURCE_TYPES
            and _raw_jinja_only_sql(node)
        }
        if raw_jinja_children:
            count = len(raw_jinja_children)
            out["dbt_no_compiled_sql"] = (
                f"dbt manifest has no compiled SQL for {count} child model(s); "
                "lineage unresolved, columns kept; run `dbt compile`"
            )
        if scanned_node is not None and _is_never_in_catalog(scanned_node):
            kind = (
                "an analysis"
                if str(scanned_node.get("resource_type") or "").lower() == "analysis"
                else "an ephemeral model"
            )
            out["dbt_no_relation"] = (
                f"Table {scanned_uid} is {kind}: dbt never builds it in the "
                "warehouse, so it has no warehouse relation and DDL emit refuses for it."
            )
        if not self.has_catalog:
            out["dbt_no_catalog"] = (
                "No catalog.json alongside the manifest — only documented columns "
                "are scanned; undocumented columns are not scanned. Run "
                "`dbt docs generate` for a grounded scan."
            )
        elif not self._catalog_entries:
            out["dbt_empty_catalog"] = (
                "catalog.json is empty — only documented columns are scanned; "
                "undocumented columns are not scanned. Run `dbt docs generate` "
                "for a grounded scan."
            )
        mid = self.manifest_invocation_id
        cid = self.catalog_invocation_id
        if mid and cid and mid != cid:
            out["dbt_artifacts"] = (
                f"manifest and catalog invocation ids differ (manifest={mid}, "
                f"catalog={cid}) — artifacts are from different runs, lineage "
                f"evidence may be stale; regenerate both with one "
                f"`dbt docs generate`"
            )
        return out

    def get_schema_warnings(self) -> dict[str, str]:
        """Return per-table warnings about partial catalog narrowing schema."""
        return self._merged_schema_warnings()
