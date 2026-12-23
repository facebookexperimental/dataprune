# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Generated-corpus differential for the bounded DDL-history reads.

For each generated row this computes the base client verdict and
asserts the narrowed SQL (as evaluated by the emulator) returns
every row the base client uses, restricted to the rows a
fold-consistent pre-narrowing filter returns in that mode: TABLE
rows with a non-ignore top verdict, or a non-ignore rename/swap
target verdict outside CREATE-family rows; container rows the
index files under a scanned database or lists as unattributable.
``run_differential`` returns the counts; the tests assert misses
and extras are zero in both UPPER modes.
"""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime, timedelta

import pytest
import snowflake_pre_server_fold_builders
import snowflake_semantic_fake

from dataprune.adapters.snowflake import SnowflakeAdapter
from dataprune.adapters.snowflake import ddl as _snowflake_ddl
from dataprune.adapters.snowflake.ddl import (
    _is_create_family,
    _match_ddl_object,
    _plain_string,
    _resolve_ddl_target,
)
from dataprune.adapters.snowflake.schema import _TableMeta
from dataprune.adapters.snowflake.statements import (
    ACCESS_HISTORY_TABLE,
    _container_rows_query,
    _ddl_table_rows_query,
    _object_name_spellings,
)

TABLES = [
    ("DATAPRUNE_DEMO", "DEMO", "WIDE_EVENTS"),
    ("ID", "S", "ID"),
    ("DATAPRUNE_DEMO", "DEMO", "A"),
    ("DATAPRUNE_DEMO", "DEMO", 'a"b'),
    ("DATAPRUNE_DEMO", "s.ch", "TBL"),
    ("DATAPRUNE_DEMO", "DEMO", "TS "),
    ("DATAPRUNE_DEMO", "DEMO", "café"),
]

# Extra simple-mode tables: names whose full fold is multi-character
# (simple UPPER keeps them): sharp s, fi ligature, n-apostrophe, as
# the table, schema and database. Dotless i and the Kelvin sign fold
# to one character under both mappings, so they pin agreement.
TABLES_SIMPLE_EXTRA = [
    ("DATAPRUNE_DEMO", "DEMO", "stra\u00dfe"),
    ("DATAPRUNE_DEMO", "DEMO", "\ufb01nance"),
    ("DATAPRUNE_DEMO", "DEMO", "a\u0149b"),
    ("DATAPRUNE_DEMO", "DEMO", "k\u0131sa"),
    ("DATAPRUNE_DEMO", "DEMO", "temp\u212a"),
    ("DATAPRUNE_DEMO", "scha\u00df", "TBL"),
    ("DA\u00dfe", "DEMO", "TBL"),
]

# Unicode whitespace beyond the ASCII six (the client strips all of it).
UNI_WS = [
    "\x1c",
    "\x1d",
    "\x1e",
    "\x1f",
    "\x85",
    "\xa0",
    "\u1680",
    "\u2000",
    "\u2003",
    "\u200a",
    "\u2028",
    "\u2029",
    "\u202f",
    "\u205f",
    "\u3000",
]


def _q(part, quote):
    if not quote:
        return part
    return '"' + part.replace('"', '""') + '"'


def _has_multichar_fold(*parts):
    """True when some character's full fold is multi-character."""
    return any(len(char.upper()) > 1 for part in parts for char in part)


def _folded_tops(db, sch, name):
    """Python-folded spellings of a multi-character-fold name.

    Only Python's full fold conflates these with the stored name
    (a sharp s spelled ``SS``), so a server-fold-only filter drops
    them while the client still vetoes or poisons: the twin binds
    exist for exactly these rows. Empty for all other names, so the
    full-mode corpus keeps the bounded-read rows exactly.
    """
    if not _has_multichar_fold(db, sch, name):
        return []
    fdb, fsch, fname = db.upper(), sch.upper(), name.upper()
    full = f"{fdb}.{fsch}.{fname}"
    return [
        full,
        ".".join(_q(p, True) for p in (fdb, fsch, fname)),
        full.lower(),
        ".".join(_q(p, True) for p in (fdb, fsch, fname)).lower(),
        f"{full} ",
        fname,
        f'"{fname}"',
        fname.lower(),
        f"{fsch}.{fname}",
        f'"{fsch}"."{fname}"',
        f"A.{fsch}.{fname}.X",
    ]


def _table_tops(db, sch, name):
    """Top-level TABLE names: brief shapes plus keep-gate shapes."""
    full = f"{db}.{sch}.{name}"
    outs = [
        full,
        ".".join(_q(p, True) for p in (db, sch, name)),
        full.lower(),
        ".".join(_q(p, True) for p in (db, sch, name)).lower(),
        f"{full} ",
        f"  {full}",
        f"{full}\t",
        f"\t{full}",
        f"{full}\n",
        f"{sch}.{name}",
        f'"{sch}"."{name}"',
        f"{sch}.{name}".lower(),
        name,
        f'"{name}"',
        name.lower(),
        "TRUNCATED",
        '"TRUNCATED"',
        "",
        "   ",
        "\t",
        " \t ",
        f'"{name}',
        f'{name}"',
        f'"{name}"x',
        f'X"{name}Y.{sch}',
        f"A.B.{sch}.{name}",
        f"{name}.A.B.C",
        f"A.{name}.B.C",
        f"A.B.C.{name}",
        f"{full}.",
        f".{full}",
        f"{db}..{sch}.{name}",
        "..",
        "OTHER.ELSE.W",
        f"{db}.{sch}.{name}2",
        f"X{name}",
    ]
    for ws in UNI_WS:
        outs.extend([ws, ws * 2, f"{full}{ws}", f"{ws}{full}", f"{name}{ws}"])
    for ch in ("é", "ß", "ﬁ"):
        outs.extend([ch, f"{db}.{sch}.{ch}", f"{full}{ch}", f"{ch}{full}"])
    outs.extend([f"{name} X", f"{name}\tX", f"{name}\nX", f"{name}-X", f"{name}_X"])
    outs.extend(_folded_tops(db, sch, name))
    return outs


def _table_props(db, sch, name):
    """Properties dicts cycled against the tops, plus explicit crosses."""
    full = f"{db}.{sch}.{name}"
    cycle = [
        None,
        {},
        {"objectName": full},
        {"objectName": f"{sch}.{name}"},
        {"objectName": name},
        {"objectName": "OTHER.ELSE.W"},
        {"objectName": "  "},
        {"objectName": "\t"},
        {"objectName": "\xa0"},
        {"objectName": None},
        {"objectName": 123},
        {"objectName": True},
        {"objectName": {"value": full}},
        {"objectName": {"value": "  "}},
        {"objectName": {"value": 123}},
        {"objectName": {"value": None}},
        {"objectName": {"other": full}},
        {"objectName": f'"{full}'},
        {"objectName": f"{full}.X.Y"},
        {"swapTargetName": full},
        {"swapTargetName": "OTHER.ELSE.W"},
        {"swapTargetName": ""},
        {"swapTargetName": None},
        {"swapTargetName": 7},
        {"objectName": "OTHER.ELSE.W", "swapTargetName": full},
        "TRUNCATED",
        7,
    ]
    # Explicit crosses: unattributable tops with naming properties,
    # and naming tops with unattributable targets.
    crosses = []
    for top in ("", "   ", "\xa0", "\u3000", f'"{name}', "A.B.C.D", 123, None):
        crosses.append((top, {"objectName": full}, "ALTER"))
        crosses.append((top, {"objectName": full}, "CREATE"))
    for target in (
        "  ",
        "\xa0",
        "\u3000",
        None,
        123,
        {"value": "  "},
        {"value": f'"{full}'},
        "DEMO",
    ):
        crosses.append(("OTHER.ELSE.W", {"objectName": target}, "ALTER"))
        crosses.append((full, {"objectName": target}, "ALTER"))
    return cycle, crosses


OPS = ["ALTER", "CREATE", "REPLACE", "DROP", None]


def build_table_corpus(tables):
    """TABLE-domain rows: per-table shapes plus a shared pool."""
    rows = []
    qid = 0

    def add(ddl):
        nonlocal qid
        qid += 1
        rows.append({"days_ago": 10.0 + (qid % 280), "query_id": f"t{qid:05d}", "ddl": ddl})

    for db, sch, name in tables:
        tops = _table_tops(db, sch, name)
        cycle, crosses = _table_props(db, sch, name)
        for i, top in enumerate(tops):
            pv = cycle[i % len(cycle)]
            op = OPS[i % len(OPS)]
            ddl = {"objectDomain": "TABLE", "objectName": top}
            if op is not None:
                ddl["operationType"] = op
            if pv == "TRUNCATED":
                ddl["properties"] = "TRUNCATED"
            elif pv == 7:
                ddl["properties"] = 7
            elif pv is not None:
                ddl["properties"] = pv
            add(ddl)
        for top, pv, op in crosses:
            ddl = {"objectDomain": "TABLE", "operationType": op, "properties": pv}
            if top is not None:
                ddl["objectName"] = top
            add(ddl)
        # Folded crosses: Python-folded spellings against inert
        # properties, so only the top can match either read. Empty
        # for all other names.
        for top in _folded_tops(db, sch, name):
            for pv in ({"objectName": "OTHER.ELSE.W"}, {"objectName": "  "}, None):
                ddl = {"objectDomain": "TABLE", "objectName": top, "operationType": "ALTER"}
                if pv is not None:
                    ddl["properties"] = pv
                add(ddl)
        for payload in ("garbage", "42", '{"a": 1}', 42, None):
            add(payload)
    return rows


def _unfolded_like(name: str) -> str:
    """A stored name for a LIKE pattern: wildcards escaped, unfolded."""
    return name.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _base_table_query(meta, retention_start):
    """The fold-consistent pre-narrowing TABLE read.

    The old shape (IN spellings plus a contains LIKE per field)
    with unfolded binds folded server-side, evaluated by the
    emulator in the scenario's UPPER mode. Name filters guarantee
    the rows whose name contains the table name under the server's
    folding; unparseable rows that don't contain it were never
    fetched by any version of the filter (its original contract),
    so excluding them is not a regression.
    """
    spellings = _object_name_spellings(meta)
    placeholders = ", ".join(["UPPER(%s)"] * len(spellings))
    pat = f"%{_unfolded_like(meta.name)}%"
    arms = []
    binds: list[str] = []
    for field in ("objectName", "properties:objectName", "properties:swapTargetName"):
        path = f"OBJECT_MODIFIED_BY_DDL:{field}::STRING"
        arms.append(
            f"(UPPER({path}) IN ({placeholders}) OR UPPER({path}) LIKE UPPER(%s) ESCAPE '\\\\')"
        )
        binds.extend(spellings)
        binds.append(pat)
    return (
        "SELECT QUERY_START_TIME, OBJECT_MODIFIED_BY_DDL "
        f"FROM {ACCESS_HISTORY_TABLE} "
        "WHERE QUERY_START_TIME >= %s AND OBJECT_MODIFIED_BY_DDL IS NOT NULL"
        " AND UPPER(OBJECT_MODIFIED_BY_DDL:objectDomain::STRING) = 'TABLE'"
        f" AND ({' OR '.join(arms)})",
        (retention_start, *binds),
    )


def _table_verdict(meta, payload):
    """This row's TABLE verdict, mirroring the consult exactly."""
    if not isinstance(payload, dict):
        return "unparseable"
    operation = str(payload.get("operationType") or "").strip().upper()
    verdict = _match_ddl_object(payload.get("objectName"), meta)
    if verdict == "ignore" and not _is_create_family(operation):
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
    return verdict


def _fetch(conn, query):
    cur = conn.cursor()
    cur.execute(*query)
    return cur.fetchall()


def _key(payload):
    return json.dumps(payload, sort_keys=True, default=str)


def _rowkey(raw):
    """A fetched payload's key and parsed value (non-dict payloads kept raw)."""
    if isinstance(raw, str):
        try:
            payload = json.loads(raw)
        except ValueError:
            return f"\x00{raw}", raw
        return json.dumps(payload, sort_keys=True, default=str), payload
    return json.dumps(raw, sort_keys=True, default=str), raw


def _connect(rows, upper_mode):
    """A connection over this corpus with the scenario's UPPER mode."""
    scenario = {
        "tables": {},
        "upper_mode": upper_mode,
        "access_history": [
            {"days_ago": r["days_ago"], "query_id": r["query_id"], "ddl": r["ddl"]} for r in rows
        ],
    }
    path = os.environ["FAKE_SF_SCENARIO"]
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(scenario, fh)
    return snowflake_semantic_fake.connect()


def run_table_differential(rows, tables, upper_mode):
    """Base-vs-head TABLE differential; returns the counts and misses.

    Both the reference (the fold-consistent pre-narrowing read
    plus client verdicts) and the head read run in ``upper_mode``.
    ``missing`` is the head-superset check: rows the frozen
    pre-server-fold read returns that head does not.
    """
    counts = {
        "rows": len(rows),
        "base": 0,
        "head": 0,
        "matters": 0,
        "misses": [],
        "extras": [],
        "pre_server_fold": 0,
        "missing": [],
    }
    retention = datetime.now(UTC) - timedelta(days=365)
    conn = _connect(rows, upper_mode)
    for db, sch, name in tables:
        meta = _TableMeta(db=db, sch=sch, name=name, table_type="BASE TABLE")
        base = dict(_rowkey(p) for _, p in _fetch(conn, _base_table_query(meta, retention)))
        verdicts = {key: _table_verdict(meta, payload) for key, payload in base.items()}
        head = {_rowkey(p)[0] for _, p in _fetch(conn, _ddl_table_rows_query(meta, retention))}
        pre = dict(
            _rowkey(p)
            for _, p in _fetch(
                conn,
                snowflake_pre_server_fold_builders._pre_server_fold_ddl_table_rows_query(
                    meta, retention
                ),
            )
        )
        counts["base"] += len(base)
        counts["head"] += len(head)
        counts["pre_server_fold"] += len(pre)
        for key, verdict in verdicts.items():
            if verdict in ("match", "veto", "poison", "unparseable"):
                counts["matters"] += 1
                if key not in head:
                    counts["misses"].append((f"{db}.{sch}.{name}", verdict, key))
        for key in head:
            if key not in base:
                counts["extras"].append((f"{db}.{sch}.{name}", key))
        for key, payload in pre.items():
            if key not in head:
                counts["missing"].append((f"{db}.{sch}.{name}", _table_verdict(meta, payload), key))
    return counts


CONTAINER_DBS = ["DATAPRUNE_DEMO", "OTHERDB", 'Q"B', "my_db", "DÉMO", "STRA\u00dfe"]


def _container_tops(db):
    full_sch = f"{db}.DEMO"
    outs = [
        full_sch,
        f'"{db}"."DEMO"',
        full_sch.lower(),
        f"{full_sch} ",
        f"{full_sch}\t",
        "DEMO",
        '"DEMO"',
        f"{full_sch}.X",
        f"A.{full_sch}",
        "A.B.C.D",
        f'"{full_sch}',
        f'{full_sch}"',
        '"',
        "TRUNCATED",
        "",
        "   ",
        "\t",
        f"{full_sch}.",
        f".{full_sch}",
        f"{db}..DEMO",
        db,
        f'"{db}"',
        db.lower(),
        f"{db} ",
        "OTHERDBX",
        f"{db}.ROLE",
        f"{db}.A.B",
        f'"{db}',
        "OTHER.ELSE.W",
    ]
    for ws in UNI_WS:
        outs.extend([ws, f"{full_sch}{ws}", f"{ws}{full_sch}"])
    for ch in ("é", "ß", "ﬁ"):
        outs.extend([ch, f"{db}.{ch}", f"{ch}.DEMO"])
    outs.extend(_container_folded_tops(db))
    outs.extend([123, True, {"value": full_sch}, ["x"], None])
    return outs


def _container_folded_tops(db):
    """Python-folded spellings of a multi-character-fold database.

    Only the full fold files them under it, so the twin renders
    exist for exactly these rows. Empty for all other databases.
    """
    if not _has_multichar_fold(db):
        return []
    fdb = db.upper()
    full = f"{fdb}.DEMO"
    return [
        full,
        f'"{fdb}"."DEMO"',
        full.lower(),
        fdb,
        f'"{fdb}"',
        f"{fdb}.ROLE",
    ]


def _container_props(db):
    full_sch = f"{db}.DEMO"
    return [
        None,
        {},
        {"objectName": full_sch},
        {"objectName": db},
        {"objectName": "ZZZ.QQ"},
        {"objectName": "  "},
        {"objectName": "\xa0"},
        {"objectName": None},
        {"objectName": 123},
        {"objectName": {"value": full_sch}},
        {"objectName": {"value": "  "}},
        {"objectName": {"value": f'"{full_sch}'}},
        {"objectName": {"value": 7}},
        {"objectName": {"other": full_sch}},
        {"objectName": "DEMO"},
        {"swapTargetName": full_sch},
        {"swapTargetName": "ZZZ.QQ"},
        {"swapTargetName": ""},
        {"swapTargetName": None},
        {"objectName": "ZZZ.QQ", "swapTargetName": full_sch},
    ]


def build_container_corpus():
    """Container-domain rows across databases plus cross-cutting rows."""
    rows = []
    qid = 0

    def add(ddl):
        nonlocal qid
        qid += 1
        rows.append({"days_ago": 10.0 + (qid % 280), "query_id": f"c{qid:05d}", "ddl": ddl})

    for db in CONTAINER_DBS:
        tops = _container_tops(db)
        props = _container_props(db)
        for i, top in enumerate(tops):
            dom = "DATABASE" if isinstance(top, str) and "." not in top else "SCHEMA"
            pv = props[i % len(props)]
            op = OPS[i % len(OPS)]
            if top is None and i % 2:
                ddl = {"objectDomain": dom}
            else:
                ddl = {"objectDomain": dom, "objectName": top}
            if op is not None:
                ddl["operationType"] = op
            if pv is not None:
                ddl["properties"] = pv
            add(ddl)
        for top in (f"{db}.DEMO", "OTHERDB.OSCH", db, "OTHERDB"):
            dom = "SCHEMA" if "." in top else "DATABASE"
            for pv in (
                {"objectName": "  "},
                {"objectName": "\u3000"},
                {"objectName": None},
                {"objectName": 123},
                {"objectName": {"value": "  "}},
                {"swapTargetName": ""},
            ):
                add(
                    {
                        "objectDomain": dom,
                        "objectName": top,
                        "operationType": "ALTER",
                        "properties": dict(pv),
                    }
                )
        # Folded crosses: Python-folded spellings against inert
        # properties, so only the top can match either read. Empty
        # for all other databases.
        for top in _container_folded_tops(db):
            dom = "SCHEMA" if "." in top else "DATABASE"
            for pv in ({"objectName": "OTHERDB.OSCH"}, {"objectName": "  "}, None):
                ddl = {"objectDomain": dom, "objectName": top, "operationType": "ALTER"}
                if pv is not None:
                    ddl["properties"] = pv
                add(ddl)
    for payload in ("garbage", "42", 42, None):
        add(payload)
    add(
        {
            "objectDomain": "TABLE",
            "objectName": "DATAPRUNE_DEMO.DEMO.WIDE_EVENTS",
            "operationType": "ALTER",
            "properties": {},
        }
    )
    add({"objectDomain": "OTHER", "objectName": "X.Y", "operationType": "ALTER", "properties": {}})
    return rows


def run_container_differential(rows, db_sets, upper_mode):
    """Base-vs-head container differential per database set; returns counts.

    The unfiltered reference read carries no name binds, so it is
    the same rows in both modes; the filtered read runs in
    ``upper_mode``. ``missing`` is the head-superset check: rows the
    frozen pre-server-fold filtered read files that head does not.
    """
    counts = {
        "rows": len(rows),
        "base": 0,
        "head": 0,
        "misses": [],
        "extras": [],
        "pre_server_fold": 0,
        "missing": [],
    }
    retention = datetime.now(UTC) - timedelta(days=365)
    conn = _connect(rows, upper_mode)
    adapter = SnowflakeAdapter(table_name="DATAPRUNE_DEMO.DEMO.WIDE_EVENTS", connection=conn)
    tables = [(db, "DEMO") for db in CONTAINER_DBS] + [(CONTAINER_DBS[0], "OSCH")]
    real_builder = _snowflake_ddl._container_rows_query
    for dbs in db_sets:
        base_index = adapter._fetch_container_rows(retention, ())
        head_index = adapter._fetch_container_rows(retention, dbs)
        _snowflake_ddl._container_rows_query = (
            snowflake_pre_server_fold_builders._pre_server_fold_container_rows_query
        )
        try:
            pre_index = adapter._fetch_container_rows(retention, dbs)
        finally:
            _snowflake_ddl._container_rows_query = real_builder
        counts.setdefault("fetched_base", 0)
        counts.setdefault("fetched_head", 0)
        counts["fetched_base"] += len(_fetch(conn, _container_rows_query(retention, ())))
        counts["fetched_head"] += len(_fetch(conn, _container_rows_query(retention, dbs)))
        for db, sch in tables:
            if dbs and db not in dbs:
                continue
            meta = _TableMeta(db=db, sch=sch, name="T", table_type="BASE TABLE")
            base = {_key(p) for _, p in base_index.rows_for(meta)}
            head = {_key(p) for _, p in head_index.rows_for(meta)}
            pre = {_key(p) for _, p in pre_index.rows_for(meta)}
            counts["base"] += len(base)
            counts["head"] += len(head)
            counts["pre_server_fold"] += len(pre)
            for key in base:
                if key not in head:
                    counts["misses"].append((dbs, f"{db}.{sch}", key))
            for key in head:
                if key not in base:
                    counts["extras"].append((dbs, f"{db}.{sch}", key))
            for key in pre:
                if key not in head:
                    counts["missing"].append((dbs, f"{db}.{sch}", key))
    return counts


def test_generated_corpus_table_read_has_no_misses(tmp_path, monkeypatch):
    """Every TABLE row the base client uses is still returned.

    The fold-consistent reference is value-identical to the
    pre-fix reference in full mode, so the counts match the
    bounded-read numbers exactly.
    """
    scenario_path = tmp_path / "corpus.json"
    monkeypatch.setenv("FAKE_SF_SCENARIO", str(scenario_path))
    rows = build_table_corpus(TABLES)
    counts = run_table_differential(rows, TABLES, "full")
    assert (counts["rows"], counts["base"], counts["head"], counts["matters"]) == (
        1155,
        1612,
        1604,
        1228,
    )
    assert counts["misses"] == [], (
        f"corpus={counts['rows']} base={counts['base']} head={counts['head']} "
        f"matters={counts['matters']} misses={len(counts['misses'])}: "
        f"{counts['misses'][:3]}"
    )
    assert counts["extras"] == [], f"extras={counts['extras'][:3]}"
    assert counts["missing"] == [], (
        f"pre_server_fold={counts['pre_server_fold']} missing={len(counts['missing'])}: {counts['missing'][:3]}"
    )


def test_generated_corpus_table_read_has_no_misses_simple_upper(tmp_path, monkeypatch):
    """Under simple UPPER the server-folded read misses nothing it owes.

    The multi-character-fold tables join the corpus; the reference
    is the fold-consistent pre-narrowing read in simple mode.
    """
    scenario_path = tmp_path / "corpus.json"
    monkeypatch.setenv("FAKE_SF_SCENARIO", str(scenario_path))
    tables = [*TABLES, *TABLES_SIMPLE_EXTRA]
    rows = build_table_corpus(tables)
    counts = run_table_differential(rows, tables, "simple")
    assert counts["misses"] == [], (
        f"corpus={counts['rows']} base={counts['base']} head={counts['head']} "
        f"matters={counts['matters']} misses={len(counts['misses'])}: "
        f"{counts['misses'][:3]}"
    )
    # Extras against the fold-consistent reference are the twin
    # binds working: ASCII-folded rows the server fold alone would
    # miss. Reported, not asserted; the superset assertion below is
    # the teeth.
    assert counts["missing"] == [], (
        f"pre_server_fold={counts['pre_server_fold']} extras={len(counts['extras'])} "
        f"missing={len(counts['missing'])}: {counts['missing'][:3]}"
    )


@pytest.mark.parametrize("upper_mode", ["full", "simple"])
def test_generated_corpus_container_read_has_no_misses(tmp_path, monkeypatch, upper_mode):
    """Every container row a scanned table sees is still returned."""
    scenario_path = tmp_path / "corpus.json"
    monkeypatch.setenv("FAKE_SF_SCENARIO", str(scenario_path))
    rows = build_container_corpus()
    db_sets = [
        ("DATAPRUNE_DEMO",),
        ("DATAPRUNE_DEMO", "OTHERDB"),
        ('Q"B',),
        ("my_db",),
        ("DÉMO",),
        ("STRA\u00dfe",),
        (),
    ]
    counts = run_container_differential(rows, db_sets, upper_mode)
    assert counts["misses"] == [], (
        f"mode={upper_mode} corpus={counts['rows']} base={counts['base']} "
        f"head={counts['head']} misses={len(counts['misses'])}: {counts['misses'][:3]}"
    )
    assert counts["extras"] == [], f"extras={counts['extras'][:3]}"
    assert counts["missing"] == [], (
        f"mode={upper_mode} pre_server_fold={counts['pre_server_fold']} "
        f"missing={len(counts['missing'])}: {counts['missing'][:3]}"
    )
