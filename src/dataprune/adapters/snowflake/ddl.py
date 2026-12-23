# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""DDL history consult machinery for the Snowflake adapter."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from datetime import datetime, timedelta
from typing import Any

from dataprune.adapters.prefetch import SingleFlight
from dataprune.adapters.snowflake.errors import SnowflakeAdapterError
from dataprune.adapters.snowflake.identifiers import (
    _canonical_fqn,
    _Identifier,
    _normalized_column_name,
    _parse_created,
    _split_identifier_parts,
    _stored_part,
)
from dataprune.adapters.snowflake.lineage import LineageMixin
from dataprune.adapters.snowflake.schema import _TableMeta
from dataprune.adapters.snowflake.statements import (
    _container_rows_query,
    _ddl_container_sentinel_query,
    _ddl_sentinel_query,
    _ddl_table_rows_query,
    _observed_query,
)
from dataprune.core.models import is_placeholder_timestamp


@dataclass(frozen=True)
class _Snapshot:
    """Column presence in one CREATE/REPLACE list, for proof purposes.

    ``exact`` holds stored names the list denotes exactly: each key
    verbatim, with no trimming, unquoting, or case folding. History
    lowercases dict-shape keys,
    so a lowercased dict key denotes its column only through a
    rendering that a case-variant twin (present now, dropped, or
    renamed in the window) shares: it proves neither and refuses.

    Args:
        exact: Stored names denoted exactly.
    """

    exact: frozenset[str] = frozenset()


def _snapshot_lists(snapshot: _Snapshot, stored: str) -> bool:
    """Whether a snapshot lists ``stored`` as presence evidence.

    Presence is exact: a snapshot listing a trimmed, unquoted, or
    case-variant twin is not evidence this column was in it.
    """
    return stored in snapshot.exact


@dataclass
class _DdlConsult:
    """One post-cutoff DDL history read, interpreted conservatively.

    ``touched`` maps stored columns to veto reasons (ADD/RENAME-class
    touches). ``reintroduced`` maps stored columns that exist now but
    are absent from a post-cutoff CREATE/REPLACE snapshot. ``recreated``
    marks any post-cutoff CREATE/REPLACE (a snapshot establishes
    continuity for path-1 vetoes, never age). ``matched_post_cutoff``
    marks a dated post-cutoff DDL entry for this table (column-free
    ops excluded): a newer LAST_DDL with no match is an unexplained
    schema change. ``poison`` is a whole-table reason; ``error``
    means the history was unreadable.
    The ``pre_*`` fields cover pre-cutoff entries (the read reaches
    back the full 365-day retention): ``pre_drops`` maps casefolded
    columns to DROP times, ``pre_snapshots`` lists (time, snapshot) of
    pre-cutoff CREATE/REPLACE lists from proof-attributed entries,
    ``pre_veto_snapshots`` lists the same from fold-only entries
    (omission evidence only, never sightings), ``pre_adds`` maps exact
    (verbatim) column names to pre-cutoff ADD times, ``pre_break`` is
    the newest pre-cutoff table-identity break (DROP/SWAP), and
    ``pre_poison`` means the pre-cutoff evidence is unusable.
    The ``window_*`` fields cover pre-cutoff entries dated inside
    the usage window, for the window-checked shortcut only:
    ``window_matched`` marks a dated, matched, non-column-free
    entry in the window that can explain a LAST_DDL in the window;
    ``window_blocked`` is a reason when such an entry is unknown
    or unparseable; ``window_dict_alter`` marks a dict-shape ALTER
    entry with no previous name, which may hide a rename;
    ``window_rename_no_previous`` marks a RENAME sub-operation
    with no previous name, which may hide a rename too.
    """

    touched: dict[str, str] = dataclass_field(default_factory=dict)
    reintroduced: dict[str, str] = dataclass_field(default_factory=dict)
    recreated: bool = False
    matched_post_cutoff: bool = False
    poison: str | None = None
    error: str | None = None
    pre_drops: dict[str, list[datetime]] = dataclass_field(default_factory=dict)
    pre_snapshots: list[tuple[datetime, _Snapshot]] = dataclass_field(default_factory=list)
    pre_veto_snapshots: list[tuple[datetime, _Snapshot]] = dataclass_field(default_factory=list)
    pre_adds: dict[str, list[datetime]] = dataclass_field(default_factory=dict)
    pre_break: datetime | None = None
    pre_poison: str | None = None
    window_matched: bool = False
    window_blocked: str | None = None
    window_dict_alter: bool = False
    window_rename_no_previous: bool = False


def _match_ddl_object(object_name: object, meta: _TableMeta) -> str:
    """How an OBJECT_MODIFIED_BY_DDL entry name relates to this table.

    Returns ``"match"``, ``"veto"``, ``"ignore"`` or ``"poison"``.
    ``"match"`` is proof attribution: a 3-part name whose parts equal
    the stored parts exactly (quoted parts verbatim, unquoted parts
    upper-folded). Only a match feeds snapshots, matched flags, and
    window evidence. ``"veto"`` is a fold-only relation (a quoted
    case-variant twin, or a 2-part name with no database): the entry
    may veto or poison, since over-vetoing is safe, but it never
    proves presence or explains ``LAST_DDL``. A bare 1-part name
    cannot be attributed to this database/schema, so it poisons
    instead of matching or ignoring.
    """
    if not isinstance(object_name, str) or not object_name.strip():
        return "poison"
    try:
        parts = _split_identifier_parts(object_name)
    except SnowflakeAdapterError:
        return "poison"
    if not parts or len(parts) > 3:
        return "poison"
    if parts[-1][0].upper() != meta.name.upper():
        return "ignore"
    if len(parts) == 1:
        return "poison"
    higher = [text.upper() for text, _quoted in parts[:-1]]
    want = [meta.db.upper(), meta.sch.upper()][-(len(parts) - 1) :]
    if higher != want:
        return "ignore"
    if len(parts) != 3:
        return "veto"
    try:
        written = tuple(_Identifier.from_part(text, quoted) for text, quoted in parts)
    except SnowflakeAdapterError:
        return "veto"
    stored = tuple(_Identifier.from_stored(part) for part in (meta.db, meta.sch, meta.name))
    return "match" if written == stored else "veto"


def _match_container(name: object, meta: _TableMeta, kind: str, entry_db: str | None = None) -> str:
    """How a SCHEMA/DATABASE DDL entry name relates to this table's container.

    Returns ``"match"``, ``"veto"``, ``"ignore"`` or ``"poison"``.
    ``"match"`` is stored-exact (quoted parts verbatim, unquoted
    parts upper-folded): only a match can clear a container CREATE
    as a verified no-op. ``"veto"`` is a fold-only relation (a quoted
    case-variant twin): the row may break identity, since
    over-vetoing is safe, but it never clears a CREATE. A SCHEMA
    name is DB.SCHEMA (2-part); a DATABASE name is just DB (1-part).
    A 1-part SCHEMA name matching our schema is ambiguous (the
    database is unknown), so it poisons instead of matching or
    ignoring; for a rename/swap target, ``entry_db`` (the database
    from the row's top-level name) resolves that ambiguity. A 2-part
    DATABASE name is a child object (e.g. a database role like
    ``DB.ROLE``), not the database: it is ignored. Anything
    malformed or unparseable poisons: a container row that cannot be
    attributed must not silently prove the table unchanged.
    """
    if not isinstance(name, str) or not name.strip():
        return "poison"
    try:
        parts = _split_identifier_parts(name)
    except SnowflakeAdapterError:
        return "poison"
    if not parts:
        return "poison"
    try:
        written = tuple(_Identifier.from_part(text, quoted) for text, quoted in parts)
    except SnowflakeAdapterError:
        written = ()
    if kind == "SCHEMA":
        if len(parts) == 2:
            if (parts[0][0].upper(), parts[1][0].upper()) != (meta.db.upper(), meta.sch.upper()):
                return "ignore"
            stored = (_Identifier.from_stored(meta.db), _Identifier.from_stored(meta.sch))
            return "match" if written == stored else "veto"
        if len(parts) == 1:
            if parts[0][0].upper() != meta.sch.upper():
                return "ignore"
            if entry_db is None:
                return "poison"
            if entry_db != meta.db.upper():
                return "ignore"
            return "match" if written == (_Identifier.from_stored(meta.sch),) else "veto"
        return "poison"
    # DATABASE: a database identifier is single-part. A 2-part
    # name is a child object (e.g. a database role), not the
    # database: ignored, never a match. 3+ parts or unparseable
    # still poison.
    if len(parts) == 1:
        if parts[0][0].upper() != meta.db.upper():
            return "ignore"
        return "match" if written == (_Identifier.from_stored(meta.db),) else "veto"
    if len(parts) == 2:
        return "ignore"
    return "poison"


def _resolve_ddl_target(target: object, entry_name: object, meta: _TableMeta) -> str:
    """How a rename/swap target relates to this table, resolved against the entry.

    Returns ``"veto"``, ``"ignore"`` or ``"poison"``. A target match
    is veto evidence only: a rename or swap target can break
    continuity but never proves presence, so fold matching suffices
    and over-matching only vetoes. A 3-part target compares fully. A
    2-part target takes its database from the entry's top-level
    objectName; a 1-part target takes database and schema from it.
    When the entry's name cannot supply a missing part but the
    remaining parts match, the target cannot be attributed, so it
    poisons (fail closed).
    """
    if not isinstance(target, str) or not target.strip():
        return "poison"
    try:
        tparts = _split_identifier_parts(target)
    except SnowflakeAdapterError:
        return "poison"
    if not tparts or len(tparts) > 3:
        return "poison"
    want = (meta.db.upper(), meta.sch.upper(), meta.name.upper())
    if len(tparts) == 3:
        got = (tparts[0][0].upper(), tparts[1][0].upper(), tparts[2][0].upper())
        return "veto" if got == want else "ignore"
    # The entry's top-level name supplies the missing context.
    entry_db = entry_sch = None
    if isinstance(entry_name, str) and entry_name.strip():
        try:
            eparts = _split_identifier_parts(entry_name)
        except SnowflakeAdapterError:
            eparts = []
        if len(eparts) == 3:
            entry_db, entry_sch = eparts[0][0].upper(), eparts[1][0].upper()
        elif len(eparts) == 2:
            entry_sch = eparts[0][0].upper()
    if len(tparts) == 2:
        if (tparts[0][0].upper(), tparts[1][0].upper()) != (meta.sch.upper(), meta.name.upper()):
            return "ignore"
        if entry_db is None:
            return "poison"
        return "veto" if entry_db == meta.db.upper() else "ignore"
    # 1-part target: the column name must match, then entry context decides.
    if tparts[0][0].upper() != meta.name.upper():
        return "ignore"
    if entry_db is None or entry_sch is None:
        return "poison"
    return "veto" if (entry_db, entry_sch) == (meta.db.upper(), meta.sch.upper()) else "ignore"


def _is_create_family(operation: object) -> bool:
    """True when the operation is CREATE-family (CREATE/REPLACE).

    CREATE-family rows are identified by the top-level objectName
    only: a CLONE record names its creation source under
    properties.objectName, and that source is not the created
    object. Property targets count only for rename/swap
    operations. A non-string operation is not CREATE-family
    (fail closed: property targets still match).
    """
    return isinstance(operation, str) and (
        "CREATE" in operation.upper() or "REPLACE" in operation.upper()
    )


def _is_table_rename(properties: object) -> bool:
    """True when properties describe a table rename (RENAME TO), not a column change.

    A rename carries properties.objectName (plain string live, {"value":
    ...} in the docs shape) and no properties.columns. Renames are
    invisible to history: they neither prove nor veto column age
    (a rename into a dropped name records under the old name, and
    history need not explain a newer LAST_DDL via a rename).
    """
    if not isinstance(properties, dict) or "columns" in properties:
        return False
    new_name = properties.get("objectName")
    if isinstance(new_name, dict):
        new_name = new_name.get("value")
    return isinstance(new_name, str) and bool(new_name.strip())


def _is_table_rename_class(payload: dict[str, Any]) -> bool:
    """True when a TABLE DDL entry is rename-class: RENAME TO, SWAP, or RENAME COLUMN.

    RENAME TO carries properties.objectName with no properties.columns;
    SWAP carries a swap-target property; RENAME COLUMN carries a
    columns entry with a previousObjectName (live and dict shapes).
    """
    properties = payload.get("properties")
    if not isinstance(properties, dict):
        return False
    if _is_create_family(payload.get("operationType")):
        # A CREATE-family row is not a rename: its subject is the
        # top-level objectName, and a clone source recorded under
        # properties.objectName is not a rename target.
        return False
    if _is_table_rename(properties):
        return True
    if any(key in properties for key in ("swapTargetName", "swapTargetId", "swapTargetDomain")):
        return True
    columns = _canonicalize_ddl_columns(properties.get("columns"))
    if columns is None:
        return False
    return any(
        isinstance(sub, dict) and isinstance(sub.get("previousObjectName"), str)
        for _key, sub in columns
    )


def _canonicalize_ddl_columns(columns: object) -> list[tuple[str, dict[str, Any]]] | None:
    """Canonicalize properties.columns to (name, entry) pairs, or None.

    Docs shape ({name: {objectId: {value: n}, subOperationType}}) is
    returned as a list of its pairs (callers validate each entry, as
    before). Live shape (a list of {objectId, objectName,
    subOperationType[, previousObjectName]}) is converted to the same
    form, with previousObjectName carried through for the touched
    markings. objectId is a plain int in the live shape (never column
    identity: identity is objectName); it is optional (callers
    validate its type only when present). The result is a LIST, not
    a name-keyed dict, so duplicate names are never collapsed: a
    TRUNCATED/-1 duplicate must still poison. Returns None when the
    shape itself is unparseable. TRUNCATED names and -1 ids are
    preserved: callers check them.
    """
    if isinstance(columns, dict):
        return list(columns.items())
    if not isinstance(columns, list):
        return None
    out: list[tuple[str, dict[str, Any]]] = []
    for element in columns:
        if not isinstance(element, dict):
            return None
        name = element.get("objectName")
        if not isinstance(name, str):
            return None
        entry: dict[str, Any] = {}
        if "objectId" in element:
            entry["objectId"] = {"value": element["objectId"]}
        if "subOperationType" in element:
            entry["subOperationType"] = element["subOperationType"]
        previous = element.get("previousObjectName")
        if previous is not None:
            if not isinstance(previous, str):
                return None
            entry["previousObjectName"] = previous
        out.append((name, entry))
    return out


def _is_truncated_table_alter(payload: dict[str, Any]) -> bool:
    """True when a TABLE ALTER entry is unparseable or truncated.

    Unparseable columns (canonicalization fails, a non-dict entry,
    an unparseable column key, or a malformed objectId) or a
    TRUNCATED column name / -1 objectId. A present-but-non-dict
    properties field (e.g. the string "TRUNCATED") is truncated
    the same way; a missing (or null) properties field is not.
    Such a record may hide a RENAME COLUMN, so in the usage window
    it takes the post-cutoff path and poisons instead of only
    setting pre_poison.
    """
    if str(payload.get("objectDomain") or "").strip().upper() != "TABLE":
        return False
    if str(payload.get("operationType") or "").strip().upper() != "ALTER":
        return False
    if "properties" not in payload or payload.get("properties") is None:
        # A missing (or null) properties field cannot hide a RENAME
        # COLUMN: it carries no columns at all.
        return False
    properties = payload.get("properties")
    if not isinstance(properties, dict):
        # Present but not a dict (e.g. the string "TRUNCATED"):
        # the record is truncated and may hide a RENAME COLUMN.
        return True
    if "columns" not in properties:
        # No columns key: truncation replaces values
        # (TRUNCATED/-1); it does not drop keys, so a record
        # with no columns cannot hide a RENAME COLUMN.
        return False
    columns = _canonicalize_ddl_columns(properties.get("columns"))
    if columns is None:
        return True
    for column_key, sub in columns:
        if not isinstance(sub, dict):
            return True
        normalized = _normalize_ddl_key(column_key)
        if normalized is None or normalized == "TRUNCATED":
            return True
        if "objectId" in sub:
            leaf = sub.get("objectId")
            if (
                not isinstance(leaf, dict)
                or isinstance(leaf.get("value"), bool)
                or not isinstance(leaf.get("value"), (int, float))
            ):
                return True
            if leaf.get("value") == -1:
                return True
    return False


def _plain_string(value: object) -> str | None:
    """A plain string, or the value of a {"value": ...} wrapper, else None."""
    if isinstance(value, str):
        return value
    if isinstance(value, dict) and isinstance(value.get("value"), str):
        return value.get("value")
    return None


def _normalize_ddl_key(key: object) -> str | None:
    """A DDL ``properties.columns`` key as written, unquoted, or None.

    History serializes its own example column EMAIL as key ``"email"``,
    so callers compare the result case-insensitively; quoted keys keep
    their case here and only match case-insensitively downstream.
    """
    if not isinstance(key, str):
        return None
    name = key.strip()
    if len(name) >= 2 and name.startswith('"') and name.endswith('"'):
        try:
            parsed = _split_identifier_parts(name)
        except SnowflakeAdapterError:
            return None
        if len(parsed) != 1 or not parsed[0][1]:
            return None
        return parsed[0][0]
    if '"' in name or not name:
        return None
    return name


def _ddl_key_fold_keys(key: object, normalized: str | None) -> set[str]:
    """Casefold keys a DDL column key matches stored names under.

    A DDL key is matched against both its exact form as written
    (casefolded) and its normalized form (trimmed, unquoted,
    casefolded). Observations keep exact names, so a DDL entry
    naming ``' PAD'`` must veto ``' PAD'`` (exact) and a DDL entry
    naming ``PAD`` must veto ``PAD`` (normalized) — matching only
    one form would let the other slip through. Over-veto is safe:
    a key that matches two stored names vetoes both.
    """
    keys: set[str] = set()
    if isinstance(key, str):
        keys.add(key.casefold())
    if normalized is not None:
        keys.add(normalized.casefold())
    return keys


def _snapshot_key(column_key: object) -> str | None:
    """Stored name one snapshot column key denotes exactly, or None.

    A key denotes exactly its own text, with no trimming,
    unquoting, or case folding: ``' PAD'`` denotes only ``' PAD'``,
    a lowercased dict key denotes only the lowercase stored name,
    and a quoted key such as ``'"PAD"'`` denotes only a stored
    name carrying those quotes (a column whose name itself starts
    and ends with a quote renders exactly that way, so unquoting
    would let it vouch for ``PAD``). A non-string, empty, or
    stray-quoted key and a TRUNCATED sentinel (quoted or not)
    return None: the snapshot is unparseable.
    """
    if not isinstance(column_key, str):
        return None
    normalized = _normalize_ddl_key(column_key)
    if normalized is None or normalized == "TRUNCATED":
        return None
    return column_key


def _replace_snapshot(entry: dict[str, Any]) -> _Snapshot | None:
    """Column presence of a CREATE/REPLACE snapshot, or None.

    None means the snapshot cannot establish continuity: not a dict,
    a TRUNCATED/-1 sentinel, or an unparseable member.
    """
    properties = entry.get("properties")
    if not isinstance(properties, dict):
        return None
    columns = _canonicalize_ddl_columns(properties.get("columns"))
    if columns is None:
        return None
    exact: set[str] = set()
    for column_key, sub in columns:
        parsed_key = _snapshot_key(column_key)
        if parsed_key is None:
            return None
        if not isinstance(sub, dict):
            return None
        if "objectId" in sub:
            leaf = sub.get("objectId")
            if (
                not isinstance(leaf, dict)
                or isinstance(leaf.get("value"), bool)
                or not isinstance(leaf.get("value"), (int, float))
                or leaf.get("value") == -1
            ):
                return None
        exact.add(parsed_key)
    return _Snapshot(exact=frozenset(exact))


def _track_window_entry(
    consult: _DdlConsult, payload: dict[str, Any], operation: str, *, proof: bool
) -> None:
    """Fold one in-window pre-cutoff entry into the window evidence.

    Only the window-checked shortcut reads these fields. A column-free
    entry (DESCRIBE, GRANT, and the like) cannot explain a LAST_DDL
    move, so it neither matches nor blocks. A missing-properties or
    column-less ALTER cannot hide a rename, so it matches without
    blocking. Anything unknown, unparseable, or truncated blocks;
    a dict-shape ALTER with no previous name may hide a rename, so
    it is flagged separately. A veto-only entry (``proof`` false:
    a fold-only name match) still blocks, but never sets
    ``window_matched``: it cannot explain this table's LAST_DDL.
    """
    if operation in _DDL_COLUMN_FREE_OPS:
        return
    if not operation:
        consult.window_blocked = "DDL entry with unknown operation in the usage window"
        return
    if "CREATE" in operation or "REPLACE" in operation:
        if _replace_snapshot(payload) is None:
            consult.window_blocked = "unparseable CREATE/REPLACE column list in the usage window"
            return
        if proof:
            consult.window_matched = True
        return
    if operation in ("DROP", "UNDROP"):
        if proof:
            consult.window_matched = True
        return
    if operation != "ALTER":
        consult.window_blocked = f"unknown DDL operation {operation} in the usage window"
        return
    if proof:
        consult.window_matched = True
    properties = payload.get("properties")
    if properties is None:
        return
    if not isinstance(properties, dict):
        consult.window_blocked = "unparseable DDL in the usage window"
        return
    if "columns" not in properties:
        return
    columns_raw = properties.get("columns")
    if isinstance(columns_raw, dict):
        for sub in columns_raw.values():
            if (
                isinstance(sub, dict)
                and str(sub.get("subOperationType", "")).strip().upper() == "ALTER"
                and not isinstance(sub.get("previousObjectName"), str)
            ):
                consult.window_dict_alter = True
    columns = _canonicalize_ddl_columns(columns_raw)
    if columns is None:
        consult.window_blocked = "unparseable DDL column entry in the usage window"
        return
    for column_key, sub in columns:
        normalized = _normalize_ddl_key(column_key)
        if normalized is None or normalized == "TRUNCATED":
            consult.window_blocked = "unparseable or truncated DDL column entry in the usage window"
            return
        if not isinstance(sub, dict):
            consult.window_blocked = "unparseable DDL column entry in the usage window"
            return
        if "objectId" in sub:
            leaf = sub.get("objectId")
            if (
                not isinstance(leaf, dict)
                or isinstance(leaf.get("value"), bool)
                or not isinstance(leaf.get("value"), (int, float))
            ):
                consult.window_blocked = "unparseable DDL column entry in the usage window"
                return
            if leaf.get("value") == -1:
                consult.window_blocked = "truncated DDL column entry in the usage window"
                return
        sub_op = str(sub.get("subOperationType", "")).strip().upper()
        if sub_op == "RENAME" and not isinstance(sub.get("previousObjectName"), str):
            consult.window_rename_no_previous = True
        if not _is_column_touch_subop(sub_op, sub):
            consult.window_blocked = (
                f"unknown DDL sub-operation {sub_op or '?'} in the usage window"
            )
            return


def _apply_pre_cutoff_entry(
    consult: _DdlConsult, payload: dict[str, Any], started: datetime, *, proof: bool
) -> None:
    """Fold one pre-cutoff entry into the at-cutoff evidence.

    Records column DROPs, CREATE/REPLACE snapshots, ADD sightings
    and table-identity breaks (DROP/SWAP/RENAME TO). Anything
    unparseable sets ``pre_poison``: the pre-cutoff evidence is then
    unusable and proves nothing. An ADD records an exact sighting
    (it clears an earlier omission only when later, and proves
    nothing on its own); a RENAME COLUMN records its previous name
    as dropped and is never a sighting of the new name. A veto-only
    entry (``proof`` false: a fold-only name match) records drops,
    breaks, poison, and its snapshot as omission evidence
    (``pre_veto_snapshots``), but no ADD sighting: absence evidence
    may come from a fold-only list, presence evidence may not.
    """
    operation = str(payload.get("operationType") or "").strip().upper()
    if not operation:
        consult.pre_poison = "pre-cutoff DDL entry with unknown operation"
        return
    if operation in _DDL_COLUMN_FREE_OPS:
        return
    properties = payload.get("properties")
    if isinstance(properties, dict) and any(
        key in properties for key in ("swapTargetName", "swapTargetId", "swapTargetDomain")
    ):
        if consult.pre_break is None or started > consult.pre_break:
            consult.pre_break = started
        return
    if _is_table_rename(properties) and not _is_create_family(operation):
        # A table rename is an identity break: the name now refers to
        # a different incarnation of the table. CREATE-family rows
        # are not renames (a clone source is not a rename target).
        if consult.pre_break is None or started > consult.pre_break:
            consult.pre_break = started
        return
    if "CREATE" in operation or "REPLACE" in operation:
        snapshot = _replace_snapshot(payload)
        if snapshot is None:
            consult.pre_poison = "unparseable pre-cutoff CREATE/REPLACE column list"
            return
        if proof:
            consult.pre_snapshots.append((started, snapshot))
        else:
            consult.pre_veto_snapshots.append((started, snapshot))
        return
    if operation == "DROP":
        if consult.pre_break is None or started > consult.pre_break:
            consult.pre_break = started
        return
    if operation == "UNDROP":
        return
    if operation != "ALTER":
        consult.pre_poison = f"unknown pre-cutoff DDL operation {operation}"
        return
    columns = (
        _canonicalize_ddl_columns(properties.get("columns"))
        if isinstance(properties, dict)
        else None
    )
    if columns is None:
        consult.pre_poison = f"unparseable pre-cutoff DDL ({operation})"
        return
    for column_key, sub in columns:
        normalized = _normalize_ddl_key(column_key)
        if normalized is None:
            consult.pre_poison = "unparseable pre-cutoff DDL column entry"
            return
        if not isinstance(sub, dict):
            consult.pre_poison = "unparseable pre-cutoff DDL column entry"
            return
        if normalized == "TRUNCATED":
            consult.pre_poison = "TRUNCATED pre-cutoff DDL column entry"
            return
        if "objectId" in sub:
            leaf = sub.get("objectId")
            if (
                not isinstance(leaf, dict)
                or isinstance(leaf.get("value"), bool)
                or not isinstance(leaf.get("value"), (int, float))
            ):
                consult.pre_poison = "unparseable pre-cutoff DDL column entry"
                return
            if leaf.get("value") == -1:
                consult.pre_poison = "TRUNCATED pre-cutoff DDL column entry"
                return
        sub_op = str(sub.get("subOperationType", "")).strip().upper()
        if not _is_column_touch_subop(sub_op, sub):
            consult.pre_poison = f"unknown pre-cutoff DDL sub-operation {sub_op or '?'}"
            return
        if sub_op == "DROP":
            for fold_key in _ddl_key_fold_keys(column_key, normalized):
                consult.pre_drops.setdefault(fold_key, []).append(started)
        # A RENAME COLUMN also drops the previous name: a column
        # present now under the old name must be new.
        previous = sub.get("previousObjectName")
        if isinstance(previous, str):
            prev_normalized = _normalize_ddl_key(previous)
            if prev_normalized is not None and prev_normalized.casefold() != normalized.casefold():
                for fold_key in _ddl_key_fold_keys(previous, prev_normalized):
                    consult.pre_drops.setdefault(fold_key, []).append(started)
        if proof and sub_op == "ADD" and not isinstance(previous, str):
            # An exact sighting, keyed verbatim: a lookalike ADD
            # (case-variant, trimmed, or quoted form) never clears
            # this column's omission. An ADD carrying a previous
            # name is rename-class, not a sighting.
            consult.pre_adds.setdefault(column_key, []).append(started)


@dataclass
class _ContainerIndex:
    """Parsed container DDL rows, indexed by container key.

    ``by_key`` maps (``"SCHEMA"``, db, sch) / (``"DATABASE"``, db) to
    the rows whose top-level or target names resolve to that
    container. ``unattributable`` holds rows that cannot be keyed
    (unparseable names, 1-part schema names with unknown database,
    malformed names): every table sees those, and the per-table
    matcher still decides (fail closed).
    """

    by_key: dict[
        tuple[str, ...],
        list[tuple[datetime | None, dict[str, Any] | None]],
    ] = dataclass_field(default_factory=dict)
    unattributable: list[tuple[datetime | None, dict[str, Any] | None]] = dataclass_field(
        default_factory=list
    )

    def rows_for(self, meta: _TableMeta) -> list[tuple[datetime | None, dict[str, Any] | None]]:
        """Rows for this table's containers, plus the unattributable ones."""
        out = list(self.unattributable)
        out.extend(self.by_key.get(("SCHEMA", meta.db.upper(), meta.sch.upper()), ()))
        out.extend(self.by_key.get(("DATABASE", meta.db.upper()), ()))
        return out


def _container_rename_break(kind: str, new_name: str, top: object) -> str | None:
    """Reason when a container ALTER rename changes the name, else None.

    A rename carries properties.objectName with the NEW name; a
    property change carries the row's own name (or none). Names
    compare in stored form (quoted parts verbatim, unquoted parts
    upper-cased), the same normalization ``_container_created``
    uses: a case-only rename (quoted "demo" -> unquoted DEMO)
    counts as a rename. Malformed names break, fail closed.
    """
    try:
        new_key = tuple(
            _stored_part(text, quoted, new_name)
            for text, quoted in _split_identifier_parts(new_name)
        )
        top_key: tuple[str, ...] = ()
        if isinstance(top, str):
            top_key = tuple(
                _stored_part(text, quoted, top) for text, quoted in _split_identifier_parts(top)
            )
    except SnowflakeAdapterError:
        return f"{kind.lower()} renamed since the cutoff; column continuity unknown"
    if new_key != top_key:
        return f"{kind.lower()} renamed since the cutoff; column continuity unknown"
    return None


# DDL operations that provably never change columns: DESCRIBE/SHOW read,
# GRANT/REVOKE only change privileges, REFRESH recomputes data. Any other
# operation about our table must enumerate columns or poison the proof.
_DDL_COLUMN_FREE_OPS = frozenset(
    {"DESCRIBE", "GRANT", "REFRESH", "REVOKE", "RESUME", "SHOW", "SUSPEND"}
)


# Column sub-operations that (re)start a column's age. The docs list only
# ADD/DROP/ALTER; ALTER covers RENAME COLUMN (recorded under the new
# name) plus retypes (over-veto, safe), and RENAME is accepted
# defensively. Live history also records ALTER_COLUMN_ALTER_COMMENT
# (column COMMENT) and ALTER_COLUMN_ALTER_TYPE (SET DATA TYPE): each
# touches only its own column. Any other ALTER_COLUMN_* sub-operation
# is a touch too (see _is_column_touch_subop). Anything else poisons
# the table.
_DDL_TOUCH_SUBOPS = frozenset(
    {"ADD", "ALTER", "DROP", "RENAME", "ALTER_COLUMN_ALTER_COMMENT", "ALTER_COLUMN_ALTER_TYPE"}
)


def _is_column_touch_subop(sub_op: str, sub: dict[str, Any]) -> bool:
    """True when a DDL column sub-operation touches only its column.

    The named sub-operations, plus any ``ALTER_COLUMN_*`` sub-operation:
    every ALTER COLUMN action leaves the column's existence and name
    unchanged. Belt: an ``ALTER_COLUMN_*`` sub-operation naming a rename
    but carrying no ``previousObjectName`` poisons instead — a rename
    with no old name cannot veto the old name.
    """
    if sub_op in _DDL_TOUCH_SUBOPS:
        return True
    if not sub_op.startswith("ALTER_COLUMN_"):
        return False
    # Belt: a rename-naming entry without a previous name poisons.
    return "RENAME" not in sub_op or isinstance(sub.get("previousObjectName"), str)


def _container_break_reason(
    payload: dict[str, Any],
    meta: _TableMeta,
    *,
    started: datetime | None = None,
    table_created: datetime | None = None,
    created_lookup: Callable[[str, str], datetime | None] | None = None,
) -> str | None:
    """Reason a SCHEMA/DATABASE DDL row breaks this table's identity, or None.

    A row about our schema/database whose operation is in
    ``_CONTAINER_BREAK_OPS``, or an ALTER that renames the container
    (``properties.objectName`` differs from the row's own name), is an
    identity break: every table in the container is a different object
    afterwards (the blue/green schema-swap pattern). GRANT/REVOKE and
    other column-free operations, and ALTER property changes, do not
    change identity. A row that cannot be attributed to (or ruled out
    from) our container breaks, fail closed.

    CREATE rows follow the container CREATE rule: rule 5 (undatable
    breaks), rule 2 (a non-plain marker breaks, checked before the
    verified no-op so a marker is never waved through), rule 1
    (verified no-op: the container's current CREATED predates the
    row, so it already existed), rule 3 (shortcut path only: the
    scanned table was born inside the container, ``table_created``
    given), rule 4 (consult path: a fresh CREATE stays a break).
    """
    kind = str(payload.get("objectDomain") or "").strip().upper()
    if kind not in ("SCHEMA", "DATABASE"):
        return None
    names, verdicts, operation = _break_target_verdicts(payload, meta, kind)
    if all(v == "ignore" for v in verdicts):
        return None
    if operation == "CREATE":
        return _break_create_rule(
            payload, kind, started, table_created, created_lookup, names, verdicts
        )
    if operation in _CONTAINER_BREAK_OPS:
        return f"{kind.lower()} {operation.lower()} since the cutoff; column continuity unknown"
    if operation == "ALTER":
        return _break_alter(payload, kind, payload.get("objectName"))
    if operation in _DDL_COLUMN_FREE_OPS:
        return None
    if not operation:
        return (
            f"{kind.lower()} DDL entry with unknown operation since the cutoff; "
            "column continuity unknown"
        )
    return (
        f"unknown {kind.lower()} DDL operation {operation} since the cutoff; "
        "column continuity unknown"
    )


def _break_target_verdicts(
    payload: dict[str, Any], meta: _TableMeta, kind: str
) -> tuple[list[Any], list[str], str]:
    """Attribution: (names, match verdicts, operation) for a container row."""
    properties = payload.get("properties")
    # The entry's database resolves 1-part SCHEMA targets.
    entry_db = None
    top = payload.get("objectName")
    if isinstance(top, str) and top.strip():
        try:
            tparts = _split_identifier_parts(top)
        except SnowflakeAdapterError:
            tparts = []
        if len(tparts) == 2:
            entry_db = tparts[0][0].upper()
    operation = str(payload.get("operationType") or "").strip().upper()
    names: list[Any] = [top]
    verdicts = [_match_container(top, meta, kind)]
    # CREATE-family rows are identified by the top-level
    # objectName only: a CREATE record may name its creation
    # source under properties.objectName, and that source is not
    # the created container. The property targets below count
    # only for rename/swap operations. Container CREATEs carry
    # no properties, so this is a no-op in practice.
    if isinstance(properties, dict) and not _is_create_family(operation):
        for key in ("objectName", "swapTargetName"):
            if key in properties:
                names.append(_plain_string(properties.get(key)))
                verdicts.append(_match_container(names[-1], meta, kind, entry_db))
    return names, verdicts, operation


def _break_create_rule(
    payload: dict[str, Any],
    kind: str,
    started: datetime | None,
    table_created: datetime | None,
    created_lookup: Callable[[str, str], datetime | None] | None,
    names: list[Any],
    verdicts: list[str],
) -> str | None:
    """Container CREATE rules 5, 2, 1, 3, 4 (None = no break)."""
    properties = payload.get("properties")
    # Rule 5: undatable breaks (cannot verify or compare times).
    if started is None:
        return (
            f"{kind.lower()} create with unknown time since the cutoff; column continuity unknown"
        )
    marker = _break_create_markers(payload, properties, kind)
    if marker is not None:
        return marker
    # Rule 1: verified no-op (the container already existed, with
    # margin: a fresh CREATE has CREATED ~= the row time). This
    # relies on RENAME/SWAP/UNDROP records being logged: a later
    # move could place an older container into this name, making
    # a real CREATE read as a no-op; those moves fall inside the
    # same lookback window and are breaks themselves. It also
    # relies on clones/replicas/restores getting a NEW CREATED
    # or carrying a rule-2 marker (verified live: every clone
    # gets a new CREATED): see
    # _REQUIRE_RULE3_FOR_VERIFIED_NOOP.
    if created_lookup is not None:
        matched_name = next(
            (name for name, verdict in zip(names, verdicts) if verdict == "match"),
            None,
        )
        if isinstance(matched_name, str):
            container_created = created_lookup(kind, matched_name)
            verified_noop = container_created is not None and container_created < (
                started - timedelta(seconds=_CREATE_NOOP_MARGIN_SECONDS)
            )
            if _REQUIRE_RULE3_FOR_VERIFIED_NOOP:
                verified_noop = (
                    verified_noop and table_created is not None and table_created >= started
                )
            if verified_noop:
                return None
    # Rule 3 (shortcut path only): the table was born inside the
    # container, so nothing was carried in.
    if table_created is not None:
        if table_created >= started:
            return None
        return (
            f"{kind.lower()} create before the table was created "
            "since the cutoff; column continuity unknown"
        )
    # Rule 4 (consult path): a fresh CREATE stays a break.
    return f"{kind.lower()} create since the cutoff; column continuity unknown"


def _break_create_markers(payload: dict[str, Any], properties: Any, kind: str) -> str | None:
    """CREATE rule 2: non-plain creation markers (None = none found)."""
    # A non-plain marker breaks (a missing creationMode
    # does not by itself: the timestamp rules decide). A
    # present-but-unreadable creationMode is non-plain, not
    # missing: it must not reach rule 1. creationMode
    # and the source markers are read from BOTH the record's
    # top level and properties: the mode/marker may sit at
    # either level. A non-plain value at either level breaks.
    for mapping in (payload, properties):
        if isinstance(mapping, dict) and "creationMode" in mapping:
            creation_mode = _plain_string(mapping.get("creationMode"))
            if creation_mode is None:
                return (
                    f"{kind.lower()} create with an unreadable creationMode "
                    "since the cutoff; column continuity unknown"
                )
            if creation_mode.strip().upper() not in _CREATE_NOOP_CREATION_MODES:
                return (
                    f"{kind.lower()} create with non-plain creationMode {creation_mode!r} "
                    "since the cutoff; column continuity unknown"
                )
    for mapping in (payload, properties):
        if isinstance(mapping, dict) and any(
            "clone" in key.lower()
            or "replica" in key.lower()
            or "share" in key.lower()
            or "listing" in key.lower()
            or "backup" in key.lower()
            for key in mapping
        ):
            return f"{kind.lower()} create with a source marker since the cutoff; column continuity unknown"
    return None


def _break_alter(payload: dict[str, Any], kind: str, top: Any) -> str | None:
    """ALTER branch: swap / rename / property change (None = no break)."""
    properties = payload.get("properties")
    # A swap records as ALTER plus swap-target properties (the
    # blue/green schema swap); a rename carries
    # properties.objectName with the NEW name; a property change
    # carries the row's own name (or none).
    if isinstance(properties, dict) and any(
        key in properties for key in ("swapTargetName", "swapTargetId", "swapTargetDomain")
    ):
        return f"{kind.lower()} swapped since the cutoff; column continuity unknown"
    if isinstance(properties, dict) and "objectName" in properties:
        # A present-but-unreadable rename target breaks (fail
        # closed): it must not read as a property change.
        new_name = _plain_string(properties.get("objectName"))
        if new_name is None:
            return f"{kind.lower()} renamed since the cutoff; column continuity unknown"
        return _container_rename_break(kind, new_name, top)
    return None


# Container (SCHEMA/DATABASE) operations that break every table's
# identity inside the container: the container's objects are different
# objects afterwards. CREATE is included: a successful CREATE of an
# existing container implies it did not exist (drop + recreate).
_CONTAINER_BREAK_OPS = frozenset({"RENAME", "SWAP", "REPLACE", "CLONE", "DROP", "UNDROP", "CREATE"})


# creationMode values that reach rule 1 (still subject to its CREATED
# check). If the smoke shows no-op CREATEs carry a distinct
# creationMode (e.g. CREATE_IF_NOT_EXISTS), add it here.
_CREATE_NOOP_CREATION_MODES = frozenset({"CREATE"})


# A verified container no-op needs CREATED strictly earlier than the
# CREATE row minus this margin: a fresh CREATE has CREATED ~= the row
# time, and clock/precision skew could otherwise misread it as a no-op.
_CREATE_NOOP_MARGIN_SECONDS = 60


# Rule 1's verified-no-op check assumes a cloned, replicated or
# restored container gets a NEW CREATED or carries a rule-2 marker
# (live data shows every clone gets a new CREATED). If a clone kept
# the source's CREATED with no marker, flip this to True: rule 1 then
# also requires rule 3 (the table was born inside the container),
# which catches a carried-in table. One-line change; the condition
# lives in ``_container_break_reason``. Cost of True: the consult
# passes no table_created, so it never verifies a no-op, and every
# CREATE in the window breaks on path 1 — dbt incremental models
# with logged daily no-ops would stay unprovable whenever LAST_DDL
# is recent.
_REQUIRE_RULE3_FOR_VERIFIED_NOOP = False


# The usage guard caps window_days at 30 (see src/dataprune/core/guards/usage.py);
# the recency shortcut check uses the cap, since the checkpoint does
# not see the configured window. Wider is fail-closed.
_USAGE_WINDOW_CAP_DAYS = 30


class DdlMixin(LineageMixin):
    """DDL history consult for the Snowflake adapter.

    Host attributes: caches _container_rows_cache,
    _ddl_container_sentinel_cache, _ddl_sentinel_cache,
    _ddl_window_sentinel_cache (plus the lineage and connection
    caches from the base mixins), _scan_tables_canonical.
    Host methods: _now (frozen scan-start time), _table_meta,
    _access_rows, _prefetch_reads (via the LineageMixin chain),
    _container_created.
    """

    _container_rows_cache: dict[frozenset[str], _ContainerIndex]
    _ddl_container_sentinel_cache: dict[int, bool]
    _ddl_sentinel_cache: bool | None
    _ddl_window_sentinel_cache: dict[int, bool]
    _single_flight: SingleFlight[tuple[str, datetime, tuple[str, ...]], _ContainerIndex]
    _scan_tables_canonical: tuple[str, ...]

    def _now(self) -> datetime:
        """Host-provided now."""
        raise NotImplementedError

    def _container_created(self, kind: str, container_name: str) -> datetime | None:
        """Host-provided current CREATED for a container."""
        raise NotImplementedError

    def _ddl_consult(
        self,
        table: str,
        cutoff: datetime,
        names: set[str],
        *,
        sentinel_window: tuple[datetime, int] | None = None,
    ) -> _DdlConsult:
        """Interpret DDL history for ``table`` (full retention).

        ``sentinel_window`` is (lookback, lookback_days) for the
        shortcut's window-check, which uses the window-scoped
        sentinel ([usage_lookback, now], all domains) instead of
        the consult's 365-day, all-domain probe. None (the
        default, path 1) uses the full probe.

        The server pre-filters TABLE rows by an IN arm over the name
        spellings OR a contains LIKE on each name field; SCHEMA/DATABASE rows
        come from the cached unfiltered container read; every row is re-matched client-side.
        Container RENAME/SWAP/REPLACE/CLONE/DROP/UNDROP breaks dated
        after the usage-window lookback (now - max(min_age_days,
        30)) poison path 1 too, even before the cutoff: name-keyed
        observations from before such a break may be of the old
        object. CREATE breaks are excluded (the CREATE rule
        decides) and set pre_break instead. TABLE RENAME TO, table
        SWAP and RENAME COLUMN rows dated in [usage_lookback,
        cutoff) take the post-cutoff path: the shortcut
        never reads table history, so a table/column rename inside
        the window but before the cutoff must veto here.
        Post-cutoff rows:
        ADD/RENAME-class touches veto by name continuity;
        CREATE/REPLACE snapshots only establish continuity (absence now
        means reintroduced); anything unparseable, truncated,
        unattributable, or unknown poisons the whole table instead of
        proving it left alone. Pre-cutoff rows only feed the at-cutoff
        evidence (drops, snapshots, identity breaks); an undatable row
        is handled as post-cutoff, never silently filed as old.
        """
        consult = _DdlConsult()
        meta = self._table_meta(table)
        retention_start = self._now() - timedelta(days=365)
        # The usage-window lookback. The caller passes
        # cutoff = now - min_age_days, so this is now -
        # max(min_age_days, 30).
        usage_lookback = min(cutoff, self._now() - timedelta(days=_USAGE_WINDOW_CAP_DAYS))
        if self._consult_sentinel_probe(consult, sentinel_window, retention_start):
            return consult
        try:
            rows = self._access_rows(*_ddl_table_rows_query(meta, retention_start))
            # Container rows come from the once-per-scan cached,
            # pre-indexed read, narrowed to the scanned databases
            # (rows no scanned table could see stay server-side).
            container_index = self._container_rows(meta)
        except SnowflakeAdapterError as exc:
            consult.error = str(exc)
            return consult
        rows = [*rows, *container_index.rows_for(meta)]
        fold = self._consult_fold(names)
        replace_lists: list[_Snapshot] = []
        for row in rows:
            if len(row) < 2:
                continue
            started = _parse_created(row[0])
            # A pre-floor date is a placeholder, not a real time:
            # it reads as undatable, never silently filed as old.
            if is_placeholder_timestamp(started):
                started = None
            is_pre = started is not None and started < cutoff
            in_window = started is not None and started >= usage_lookback
            relabeled = False
            payload = row[1]
            if isinstance(payload, str):
                try:
                    payload = json.loads(payload)
                except json.JSONDecodeError:
                    # In-window truncation rule: an unparseable row in the window takes
                    # the post-cutoff path and poisons. The domain
                    # is unknown when unparseable, so this covers
                    # table and container rows alike (fail closed).
                    if is_pre and not in_window:
                        consult.pre_poison = "unparseable pre-cutoff DDL history entry"
                        continue
                    consult.poison = "unparseable DDL history entry for the table"
                    return consult
            if not isinstance(payload, dict):
                # Variants decode to dicts; anything else cannot prove
                # the table was left alone. As above, an
                # in-window non-dict row poisons.
                if is_pre and not in_window:
                    consult.pre_poison = "unparseable pre-cutoff DDL history entry"
                    continue
                consult.poison = "unparseable DDL history entry for the table"
                return consult
            domain = str(payload.get("objectDomain") or "").strip().upper()
            if domain == "TABLE" and is_pre and in_window and _is_table_rename_class(payload):
                # A rename-class TABLE row in
                # [usage_lookback, cutoff) takes the post-cutoff
                # path: a table RENAME TO or SWAP poisons, and a
                # RENAME COLUMN vetoes both names. For min_age_days
                # >= 30 the window is empty, so this never fires.
                # A relabeled row must not set
                # matched_post_cutoff below.
                is_pre = False
                relabeled = True
            if domain == "TABLE" and is_pre and in_window and _is_truncated_table_alter(payload):
                # In-window truncation rule: an unparseable or truncated TABLE ALTER in
                # the window takes the post-cutoff path and
                # poisons, so a RENAME COLUMN hidden in a
                # truncated record still vetoes. For min_age_days
                # >= 30 the window is empty, so this never fires.
                is_pre = False
                relabeled = True
            if domain in ("SCHEMA", "DATABASE"):
                if self._consult_container_row(
                    consult, payload, meta, started, is_pre, usage_lookback
                ):
                    return consult
                continue
            if domain != "TABLE":
                continue
            verdict, stop, operation = self._consult_table_verdict(
                consult, payload, meta, started, is_pre, usage_lookback, cutoff
            )
            if stop:
                return consult
            if verdict in ("ignore", "poison"):
                continue
            if self._consult_table_postcutoff(
                consult,
                payload,
                started,
                is_pre,
                relabeled,
                usage_lookback,
                cutoff,
                operation,
                fold,
                replace_lists,
                proof=verdict == "match",
            ):
                return consult
        self._consult_reintroduced(consult, names, replace_lists)
        return consult

    def _consult_sentinel_probe(
        self,
        consult: _DdlConsult,
        sentinel_window: tuple[datetime, int] | None,
        retention_start: datetime,
    ) -> bool:
        """Probe the truncation sentinel; True when the caller returns now."""
        try:
            if sentinel_window is not None:
                window_lookback, window_days = sentinel_window
                sentinel_hit = self._ddl_window_sentinel_hit(window_lookback, window_days)
            else:
                sentinel_hit = self._ddl_sentinel_hit(retention_start)
        except SnowflakeAdapterError as exc:
            # A failed probe must not read as "no truncation": the
            # history is unreadable, so nothing is proven.
            consult.error = f"DDL truncation-sentinel probe failed ({exc}); DDL history unreadable"
            return True
        if sentinel_hit:
            # A truncated DDL row anywhere in the window may be about
            # this table with its name unreadable: nothing is proven.
            consult.poison = (
                "DDL history truncated (top-level TRUNCATED/-1/TRUNCATED domain); "
                "column age unknown"
            )
            return True
        return False

    def _consult_fold(self, names: set[str]) -> dict[str, list[str]]:
        """Stored-name fold map: casefolded plus normalized keys to stored names."""
        fold: dict[str, list[str]] = {}
        for stored in names:
            # A stored name is looked up in exact (casefolded) form
            # and in normalized (trimmed, unquoted, casefolded)
            # form: if history ever renders `' PAD'` trimmed as
            # `PAD`, the DDL entry must still veto `' PAD'`. This
            # only adds vetoes.
            fold.setdefault(stored.casefold(), []).append(stored)
            normalized_stored = _normalized_column_name(stored)
            if normalized_stored != stored.casefold() and stored not in fold.get(
                normalized_stored, []
            ):
                fold.setdefault(normalized_stored, []).append(stored)
        return fold

    def _consult_container_row(
        self,
        consult: _DdlConsult,
        payload: dict[str, Any],
        meta: _TableMeta,
        started: datetime | None,
        is_pre: bool,
        usage_lookback: datetime,
    ) -> bool:
        """SCHEMA/DATABASE row: True when the caller returns now."""
        # A schema/database identity break (swap, rename,
        # replace, clone, drop) makes every table inside a
        # different object afterwards.
        reason = _container_break_reason(
            payload, meta, started=started, created_lookup=self._container_created
        )
        if reason is None:
            return False
        if is_pre and started is not None:
            # A RENAME/SWAP/REPLACE/CLONE/DROP/UNDROP
            # break after the usage-window lookback poisons
            # path 1 too, even before the cutoff. CREATE
            # breaks are excluded: the CREATE rule decides,
            # and an unverified pre-cutoff CREATE sets
            # pre_break (it may still prove via at-cutoff
            # evidence after a denied shortcut).
            operation = str(payload.get("operationType") or "").strip().upper()
            if started >= usage_lookback and operation != "CREATE":
                consult.poison = reason
                return True
            if consult.pre_break is None or started > consult.pre_break:
                consult.pre_break = started
            return False
        consult.poison = reason
        return True

    def _consult_table_verdict(
        self,
        consult: _DdlConsult,
        payload: dict[str, Any],
        meta: _TableMeta,
        started: datetime | None,
        is_pre: bool,
        usage_lookback: datetime,
        cutoff: datetime,
    ) -> tuple[str, bool, str]:
        """TABLE verdict: (verdict, stop, operation)."""
        operation = str(payload.get("operationType") or "").strip().upper()
        verdict = _match_ddl_object(payload.get("objectName"), meta)
        if verdict == "ignore" and not _is_create_family(operation):
            # A rename into us or a swap with us is about this
            # table too, even though the top-level name is
            # another table's (the SQL fetches these rows via
            # properties.objectName / swapTargetName). Bare or
            # 2-part targets resolve against the entry's own
            # database/schema; an unresolvable target poisons.
            # CREATE-family rows skip this: their subject is
            # the top-level objectName only (a CLONE record
            # names its creation source under
            # properties.objectName, and that source is not
            # the created table).
            properties = payload.get("properties")
            if isinstance(properties, dict):
                for target_key in ("objectName", "swapTargetName"):
                    target = _plain_string(properties.get(target_key))
                    if target is None:
                        continue
                    tverdict = _resolve_ddl_target(target, payload.get("objectName"), meta)
                    if tverdict in ("veto", "poison"):
                        verdict = tverdict
                        break
        if verdict == "ignore":
            return verdict, False, operation
        if verdict == "poison":
            if started is not None and usage_lookback <= started < cutoff:
                consult.window_blocked = (
                    "unqualified DDL entry name in the usage window; "
                    "a drop of this table cannot be ruled out"
                )
            if is_pre:
                consult.pre_poison = (
                    "unqualified pre-cutoff DDL entry name; "
                    "a drop of this table cannot be ruled out"
                )
                return verdict, False, operation
            consult.poison = (
                "unqualified or unattributable DDL entry name since the cutoff; column age unknown"
            )
            return verdict, True, operation
        return verdict, False, operation

    def _consult_table_postcutoff(
        self,
        consult: _DdlConsult,
        payload: dict[str, Any],
        started: datetime | None,
        is_pre: bool,
        relabeled: bool,
        usage_lookback: datetime,
        cutoff: datetime,
        operation: str,
        fold: dict[str, list[str]],
        replace_lists: list[_Snapshot],
        *,
        proof: bool,
    ) -> bool:
        """TABLE post-cutoff handling: True when the caller returns now.

        A veto-only entry (``proof`` false: a fold-only name match)
        applies vetoes and poisons and sets no matched flag: it
        cannot prove presence or explain ``LAST_DDL`` for this
        table. Its CREATE/REPLACE list still feeds the
        reintroduced veto (``replace_lists`` only ever vetoes):
        absence evidence may come from a fold-only list, presence
        evidence may not.
        """
        if started is not None and usage_lookback <= started < cutoff:
            _track_window_entry(consult, payload, operation, proof=proof)
        if is_pre and started is not None:
            _apply_pre_cutoff_entry(consult, payload, started, proof=proof)
            return False
        if not operation:
            consult.poison = "DDL entry with unknown operation since the cutoff"
            return True
        if operation in _DDL_COLUMN_FREE_OPS:
            return False
        if proof and started is not None and not relabeled:
            # A dated DDL entry under this name explains a newer
            # LAST_DDL; an undatable one cannot (it may predate
            # the cutoff), and poison paths below veto regardless.
            # A relabeled row does not explain it:
            # it is older than the cutoff, so it cannot be what
            # moved a post-cutoff LAST_DDL. A veto-only (fold-only)
            # entry explains nothing: its LAST_DDL is another
            # object's.
            consult.matched_post_cutoff = True
        properties = payload.get("properties")
        if _is_table_rename(properties) and not _is_create_family(operation):
            # A matched table rename is an identity break: the
            # name now refers to a different incarnation.
            # CREATE-family rows are not renames (a clone
            # source is not a rename target).
            consult.poison = "table renamed since the cutoff; column continuity unknown"
            return True
        if isinstance(properties, dict) and any(
            key in properties for key in ("swapTargetName", "swapTargetId", "swapTargetDomain")
        ):
            # SWAP records as ALTER plus swap-target properties (two
            # records, one per target): either way the table's
            # identity changed since the cutoff.
            consult.poison = "table swapped with another table since the cutoff"
            return True
        if "CREATE" in operation or "REPLACE" in operation:
            snapshot = _replace_snapshot(payload)
            if snapshot is None:
                consult.poison = (
                    "unparseable or truncated CREATE/REPLACE column list "
                    "since the cutoff; continuity unknown"
                )
                return True
            consult.recreated = True
            replace_lists.append(snapshot)
            return False
        if operation in ("DROP", "UNDROP"):
            consult.poison = (
                f"table {operation.lower()}ped since the cutoff; column continuity unknown"
            )
            return True
        if operation != "ALTER":
            consult.poison = f"unknown DDL operation {operation} for the table since the cutoff"
            return True
        return self._consult_alter_columns(consult, properties, operation, fold)

    def _consult_alter_columns(
        self,
        consult: _DdlConsult,
        properties: Any,
        operation: str,
        fold: dict[str, list[str]],
    ) -> bool:
        """ALTER column entries: True when the caller returns now."""
        columns = (
            _canonicalize_ddl_columns(properties.get("columns"))
            if isinstance(properties, dict)
            else None
        )
        if columns is None:
            consult.poison = f"unparseable DDL ({operation}) for the table since the cutoff"
            return True
        for column_key, sub in columns:
            normalized = _normalize_ddl_key(column_key)
            if normalized is None:
                consult.poison = "unparseable DDL column entry for the table"
                return True
            if not isinstance(sub, dict):
                consult.poison = "unparseable DDL column entry for the table"
                return True
            if normalized == "TRUNCATED":
                consult.poison = (
                    "TRUNCATED DDL column entry for the table since the cutoff; "
                    "touched columns unknown"
                )
                return True
            if "objectId" in sub:
                leaf = sub.get("objectId")
                if (
                    not isinstance(leaf, dict)
                    or isinstance(leaf.get("value"), bool)
                    or not isinstance(leaf.get("value"), (int, float))
                ):
                    consult.poison = "unparseable DDL column entry for the table"
                    return True
                if leaf.get("value") == -1:
                    consult.poison = (
                        "TRUNCATED DDL column entry for the table since the cutoff; "
                        "touched columns unknown"
                    )
                    return True
            sub_op = str(sub.get("subOperationType", "")).strip().upper()
            if not _is_column_touch_subop(sub_op, sub):
                consult.poison = (
                    f"unknown DDL sub-operation {sub_op or '?'} for the table since the cutoff"
                )
                return True
            for fold_key in _ddl_key_fold_keys(column_key, normalized):
                for stored in fold.get(fold_key, []):
                    consult.touched[stored] = f"column touched by DDL {sub_op} since the cutoff"
            # A RENAME COLUMN also touches the previous name: a
            # column present now under the old name must be new.
            previous = sub.get("previousObjectName")
            if isinstance(previous, str):
                prev_normalized = _normalize_ddl_key(previous)
                if prev_normalized is not None:
                    for fold_key in _ddl_key_fold_keys(previous, prev_normalized):
                        for stored in fold.get(fold_key, []):
                            consult.touched[stored] = (
                                f"column renamed from {prev_normalized} since the cutoff"
                            )
        return False

    def _consult_reintroduced(
        self,
        consult: _DdlConsult,
        names: set[str],
        replace_lists: list[_Snapshot],
    ) -> None:
        """Mark columns absent from a post-cutoff CREATE/REPLACE snapshot."""
        for stored in sorted(names):
            for snapshot in replace_lists:
                # Presence is exact (see _snapshot_lists): a
                # snapshot listing a trimmed, unquoted, or
                # case-variant twin is not evidence this column
                # was in it. Folded forms may only add vetoes,
                # never count as presence.
                if not _snapshot_lists(snapshot, stored):
                    consult.reintroduced[stored] = (
                        "column absent from a post-cutoff CREATE/REPLACE column "
                        "list but present now (reintroduced); age unknown"
                    )
                    break

    def _scan_databases(self) -> tuple[str, ...]:
        """Stored databases of the scan's canonical tables, sorted distinct.

        Empty when no scan context set one: a direct call without a
        scan context reads container rows unfiltered. Canonical
        entries are well-formed by construction, so a parse failure
        raises (fail closed) instead of silently narrowing to the
        other databases.
        """
        dbs = set()
        for table in self._scan_tables_canonical:
            text, quoted = _split_identifier_parts(table)[0]
            dbs.add(text if quoted else text.upper())
        return tuple(sorted(dbs))

    def _container_filter_dbs(self, meta: _TableMeta) -> tuple[str, ...]:
        """Databases the container read narrows to for one table.

        The scan's set when it covers the consulted table's
        database, else no filter: a consulted table outside the
        scan's set (a direct call during a scan, or a
        canonicalization mismatch) reads unfiltered rather than
        filtering out its own containers' rows.
        """
        dbs = self._scan_databases()
        if meta.db.upper() in {name.upper() for name in dbs}:
            return dbs
        return ()

    def _container_rows(self, meta: _TableMeta) -> _ContainerIndex:
        """SCHEMA/DATABASE DDL rows in the window, cached once per scan.

        The read is narrowed to the scanned databases server-side:
        rows naming another database are dropped unless some name
        field is unattributable, which the index would show every
        table. Column-free operations are excluded server-side
        (NULL-safe: a missing operation, or a JSON null one via
        COALESCE, still reaches the client, which poisons it).
        Each row's JSON is parsed once here and the rows are
        pre-indexed by container key (plus the unattributable ones
        every table sees), so each table only touches its own
        containers' rows. A query failure propagates (the caller
        fails closed); successes are cached, keyed by the database
        set (a direct call without a scan context, or a consulted
        table outside the scan's set, reads unfiltered). Concurrent
        callers share one in-flight fetch per retention bound and
        database set instead of each issuing the query on a cache
        miss together.
        """
        dbs = self._container_filter_dbs(meta)
        key = frozenset(dbs)
        cached = self._container_rows_cache.get(key)
        if cached is not None:
            return cached
        retention_start = self._now() - timedelta(days=365)
        return self._single_flight.run(
            ("container_rows", retention_start, dbs),
            lambda: self._fetch_container_rows(retention_start, dbs),
        )

    def _fetch_container_rows(
        self, retention_start: datetime, dbs: tuple[str, ...] = ()
    ) -> _ContainerIndex:
        """Fetch and index the container rows for one retention bound."""
        rows = self._access_rows(*_container_rows_query(retention_start, dbs))
        index = _ContainerIndex()
        for row in rows:
            if len(row) < 2:
                continue
            started = _parse_created(row[0])
            # A pre-floor date is a placeholder, not a real time:
            # it reads as undatable, never silently filed as old.
            if is_placeholder_timestamp(started):
                started = None
            payload = row[1]
            if isinstance(payload, str):
                try:
                    payload = json.loads(payload)
                except json.JSONDecodeError:
                    payload = None
            if not isinstance(payload, dict):
                # Unparseable: every table sees it (fail closed).
                index.unattributable.append((started, None))
                continue
            domain = str(payload.get("objectDomain") or "").strip().upper()
            if domain not in ("SCHEMA", "DATABASE"):
                continue
            keys: set[tuple[str, ...]] = set()
            bad = False
            # A present-but-unreadable name, or a missing
            # top-level name, makes the row unattributable (every
            # table sees it, fail closed): _match_container(None)
            # poisons, so keying only by the readable names would
            # hide the row from tables elsewhere.
            names: list[Any] = [payload.get("objectName")]
            if names[0] is None:
                bad = True
            properties = payload.get("properties")
            # CREATE-family rows are keyed by the top-level name
            # only: a clone source recorded under
            # properties.objectName is not the created container,
            # and a malformed source must not make the row
            # unattributable (account-wide poison).
            if isinstance(properties, dict) and not _is_create_family(payload.get("operationType")):
                for key in ("objectName", "swapTargetName"):
                    if key in properties:
                        plain = _plain_string(properties.get(key))
                        if plain is None:
                            bad = True
                            break
                        names.append(plain)
            for name in names:
                if name is None:
                    continue
                if not isinstance(name, str) or not name.strip():
                    bad = True
                    break
                try:
                    parts = _split_identifier_parts(name)
                except SnowflakeAdapterError:
                    bad = True
                    break
                if domain == "SCHEMA":
                    if len(parts) == 2:
                        keys.add(("SCHEMA", parts[0][0].upper(), parts[1][0].upper()))
                    else:
                        # 1-part (database unknown) or malformed.
                        bad = True
                        break
                else:  # DATABASE
                    if len(parts) in (1, 2):
                        keys.add(("DATABASE", parts[0][0].upper()))
                    else:
                        bad = True
                        break
            if bad or not keys:
                index.unattributable.append((started, payload))
            else:
                for container_key in keys:
                    index.by_key.setdefault(container_key, []).append((started, payload))
        self._container_rows_cache[frozenset(dbs)] = index
        return index

    def _ddl_sentinel_hit(self, retention_start: datetime) -> bool:
        """Whether any window DDL row carries a top-level truncation marker.

        The consult's full probe: window-wide (no name filter, all
        domains), mirroring the usage sentinel: a truncated name
        cannot prove it belongs to another table. The shortcut uses
        the scoped probe above instead. A probe failure raises (the
        caller fails closed with ``consult.error``); only successful
        probes are cached, once per scan (one adapter instance
        serves a whole scan), not once per table.
        """
        if self._ddl_sentinel_cache is not None:
            return self._ddl_sentinel_cache
        rows = self._access_rows(*_ddl_sentinel_query(retention_start))
        self._ddl_sentinel_cache = bool(rows)
        return self._ddl_sentinel_cache

    def _ddl_window_sentinel_hit(self, lookback: datetime, lookback_days: int) -> bool:
        """Whether any DDL row in the window-check lookback is truncated.

        The window-check's scoped sentinel: [usage_lookback,
        now] across ALL domains (TABLE included: the window-check
        reads table history), so one truncated DDL row anywhere in
        the past year does not send every window-checked table to
        path 1. Path 1's consult keeps the full 365-day,
        all-domain probe. A probe failure raises (the caller fails
        closed); only successful probes are cached, once per scan
        per lookback days.
        """
        if lookback_days in self._ddl_window_sentinel_cache:
            return self._ddl_window_sentinel_cache[lookback_days]
        rows = self._access_rows(*_ddl_sentinel_query(lookback))
        hit = bool(rows)
        self._ddl_window_sentinel_cache[lookback_days] = hit
        return hit

    def _ddl_container_sentinel_hit(self, lookback: datetime, lookback_days: int) -> bool:
        """Whether any container-domain DDL row in the lookback is truncated.

        The shortcut's scoped sentinel: only
        SCHEMA/DATABASE/TRUNCATED-domain rows inside the shortcut's
        lookback can hide a container identity break, so a
        truncated TABLE-domain row for another table must not block
        the shortcut (availability). A truncated DATABASE-domain
        objectName ("TRUNCATED") parses as a 1-part name keyed under
        database "TRUNCATED", so only this sentinel can catch it:
        the objectName marker is kept. The consult keeps the full
        365-day, all-domain probe below. A probe failure raises
        (the caller fails closed); only successful probes are
        cached, once per scan per lookback days.
        """
        if lookback_days in self._ddl_container_sentinel_cache:
            return self._ddl_container_sentinel_cache[lookback_days]
        rows = self._access_rows(*_ddl_container_sentinel_query(lookback))
        hit = bool(rows)
        self._ddl_container_sentinel_cache[lookback_days] = hit
        return hit

    def _prefetch_consult(self, meta: _TableMeta, cutoff: datetime) -> None:
        """Path-1 consult reads: full sentinel, table DDL rows, observed."""
        retention_start = self._now() - timedelta(days=365)
        queries = [
            _ddl_table_rows_query(meta, retention_start),
            _observed_query(meta, retention_start, cutoff),
        ]
        if self._ddl_sentinel_cache is None:
            queries.append(_ddl_sentinel_query(retention_start))
        self._prefetch_reads(queries, table=_canonical_fqn(meta.db, meta.sch, meta.name))

    def _prefetch_window_consult(
        self, meta: _TableMeta, lookback: datetime, lookback_days: int
    ) -> None:
        """Window-check consult reads: scoped sentinel plus table DDL rows."""
        retention_start = self._now() - timedelta(days=365)
        queries = [_ddl_table_rows_query(meta, retention_start)]
        if lookback_days not in self._ddl_window_sentinel_cache:
            queries.append(_ddl_sentinel_query(lookback))
        self._prefetch_reads(queries, table=_canonical_fqn(meta.db, meta.sch, meta.name))
