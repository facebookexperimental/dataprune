# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""The column index agrees with its reference on random call sequences.

The ``_old_*`` oracles below are verbatim copies of the previous
implementation; only their names carry the ``_old_`` prefix. An
oracle adapter runs them via instance patching while sharing every
unchanged helper, and each sequence compares the new adapter against
it call by call.

The growth tests measure CPU time with the cyclic collector paused:
16 times the input must cost under 64 times the CPU (32 times
under 128 for the manifest-only and wide-child tests), best of
five small runs, up to three large tries.
"""

from __future__ import annotations

import gc
import json
import random
import re
import time
import types
import warnings
from datetime import UTC, datetime
from typing import Any

import pytest

from dataprune.adapters._contract import (
    LineageUnavailableError,
    LineageUndeterminableError,
    ScanContext,
)
from dataprune.adapters.dbt_adapter import (
    OPAQUE_CONSUMER_RESOURCE_TYPES,
    DbtAdapter,
    DbtArtifactError,
    _as_dict,
    _child_sql_texts,
    _generic_test_matches,
    _has_star_except,
    _identifier_pattern,
    _is_never_in_catalog,
    _mentions_identifier,
    _unit_test_mentions_column,
)

PARENT = "model.t.orders"
CHILD = "model.t.child"
OTHER = "model.t.other"
EPHEM = "model.t.ephem"
ANALYSIS = "model.t.analysis"
TEST = "model.t.amount_test"
UNIT = "unit.test.orders"

NOW = datetime(2026, 6, 15, 12, 0, 0, tzinfo=UTC)


def _old_get_catalog_columns(self: DbtAdapter, uid: str) -> list[str]:
    entry = self._catalog_entries.get(uid)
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


def _old_get_column_names_for_node(
    self: DbtAdapter, uid: str, node: dict[str, Any], *, downstream: bool = False
) -> list[str]:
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
        self._last_schema_info[uid] = info

        if missing_in_catalog:
            # Record only; the CLI prints each recorded warning once.
            # Emitting here would repeat it on every column resolution.
            self._last_schema_warnings[uid] = (
                f"Table {uid}: catalog has {len(catalog_cols)} cols but manifest "
                f"documents {len(manifest_cols)}; {len(missing_in_catalog)} manifest col(s) "
                f"absent from catalog: {missing_in_catalog[:5]} — "
                f"catalog authoritative (warehouse), gap may be drift or incomplete "
                f"`dbt docs generate`"
            )
        elif respelled_docs:
            pairs = ", ".join(f"'{doc}' → '{col}'" for doc, col in respelled_docs)
            self._last_schema_warnings[uid] = (
                f"Table {uid}: catalog column name(s) differ from the manifest's "
                f"documentation only in edge whitespace; the catalog's exact "
                f"names are used: {pairs}"
            )
        else:
            self._last_schema_warnings.pop(uid, None)

        return catalog_cols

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
    warning_msg = missing_msg or empty_msg or never_msg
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
    self._last_schema_info[uid] = info
    if warning_msg is not None:
        self._last_schema_warnings[uid] = warning_msg
    else:
        self._last_schema_warnings.pop(uid, None)
    return manifest_cols


def _old_resolve_column(self: DbtAdapter, table: str, column: str) -> tuple[str, dict[str, Any]]:
    try:
        uid, node = self._resolve(table or self.table_name)
    except DbtArtifactError as exc:
        raise LineageUnavailableError(
            f"cannot determine lineage for {table}.{column}: {exc}",
        ) from exc
    missing_msg = self._missing_catalog_message(uid, node)
    if missing_msg is not None:
        raise LineageUndeterminableError(missing_msg)
    col_names = self._get_column_names_for_node(uid, node)
    if not any(c.strip().lower() == column.strip().lower() for c in col_names):
        raise LineageUndeterminableError(
            f"'{column}' is not a column of {uid} ({len(col_names)} known columns)",
        )
    return uid, node


def _old_classify_consumers(
    self: DbtAdapter,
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
        reason = self._unresolved_reason_for_child(child_uid, child_node, rtype, sql, compiled_sql)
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
        child_cols = (
            self._get_column_names_for_node(child_uid, child_node, downstream=True)
            if child_node
            else []
        )
        has_same_name = any(c.strip().lower() == lower_col for c in child_cols)
        references = _mentions_identifier(sql, column.strip()) if sql else False

        if has_same_name or references:
            consumers.append(child_uid)
        # else: not a consumer, but still need to consider unresolved for strict

    if unresolved:
        consumers.extend(self._unresolved_consumers(uid, unresolved))

    # dedup sorted for determinism
    return sorted(set(consumers)), sorted(set(tests))


def _oracle_adapter(**kwargs: Any) -> DbtAdapter:
    """An adapter running the verbatim-old column methods."""
    adapter = DbtAdapter(**kwargs)
    adapter._get_catalog_columns = types.MethodType(_old_get_catalog_columns, adapter)  # type: ignore[method-assign]
    adapter._get_column_names_for_node = types.MethodType(  # type: ignore[method-assign]
        _old_get_column_names_for_node, adapter
    )
    adapter._resolve_column = types.MethodType(_old_resolve_column, adapter)  # type: ignore[method-assign]
    adapter._classify_consumers = types.MethodType(_old_classify_consumers, adapter)  # type: ignore[method-assign]
    return adapter


def _node(uid: str, name: str, **over: Any) -> dict[str, Any]:
    node: dict[str, Any] = {
        "unique_id": uid,
        "name": name,
        "alias": name,
        "resource_type": "model",
        "schema": "analytics",
        "database": "prod",
        "columns": {},
        "depends_on": {"nodes": []},
        "compiled_code": "select 1",
        "raw_code": "select 1",
    }
    node.update(over)
    return node


def _write_project(path: Any, catalog: dict[str, Any] | None) -> tuple[Any, Any | None]:
    path.mkdir(parents=True, exist_ok=True)
    manifest = {
        "metadata": {
            "dbt_schema_version": "https://schemas.getdbt.com/dbt/manifest/v12.json",
            "adapter_type": "duckdb",
        },
        "nodes": {
            PARENT: _node(
                PARENT,
                "orders",
                columns={c: {"name": c} for c in ("amount", "status", "cold ", "UPPER")},
            ),
            CHILD: _node(
                CHILD,
                "child",
                columns={c: {"name": c} for c in ("amount", "k")},
                depends_on={"nodes": [PARENT]},
                compiled_code="select amount, status from prod.analytics.orders",
                raw_code="select amount, status from prod.analytics.orders",
            ),
            OTHER: _node(
                OTHER,
                "other",
                columns={c: {"name": c} for c in ("a", "ghost")},
                compiled_code="select a from raw_other",
                raw_code="select a from raw_other",
            ),
            EPHEM: _node(
                EPHEM,
                "ephem",
                columns={"e": {"name": "e"}},
                config={"materialized": "ephemeral"},
            ),
            ANALYSIS: _node(
                ANALYSIS,
                "analysis",
                resource_type="analysis",
                columns={"n": {"name": "n"}},
            ),
            TEST: _node(
                TEST,
                "amount_test",
                resource_type="test",
                column_name="amount",
                compiled_code="select amount from prod.analytics.orders",
                raw_code="",
            ),
        },
        "unit_tests": {
            UNIT: {
                "unique_id": UNIT,
                "name": "orders_unit",
                "given": [{"rows": [{"amount": 1}]}],
                "expect": {"rows": [{"amount": 1}]},
            },
        },
        "child_map": {PARENT: [CHILD, TEST, UNIT], CHILD: [], OTHER: []},
    }
    manifest_path = path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    if catalog is None:
        return manifest_path, None
    catalog_path = path / "catalog.json"
    catalog_path.write_text(json.dumps(catalog))
    return manifest_path, catalog_path


def _catalog_entry(columns: list[str], **over: Any) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "unique_id": "",
        "columns": {
            name: {"name": name, "type": "text", "index": i} for i, name in enumerate(columns)
        },
    }
    entry.update(over)
    return entry


def _catalog(nodes: dict[str, Any], **over: Any) -> dict[str, Any]:
    doc: dict[str, Any] = {
        "metadata": {"dbt_schema_version": "https://schemas.getdbt.com/dbt/catalog/v1.json"},
        "nodes": nodes,
        "sources": {},
    }
    doc.update(over)
    return doc


_PROJECTS = ("nocat", "full", "partial", "errors", "errors_empty", "empty")


def _project_catalog(kind: str) -> dict[str, Any] | None:
    if kind == "nocat":
        return None
    if kind == "full":
        return _catalog(
            {
                PARENT: _catalog_entry(
                    ["amount", "status", "cold ", "UPPER"],
                    stats={"last_modified": {"value": "1970-06-01T00:00:00+00:00"}},
                ),
                CHILD: _catalog_entry(
                    ["amount", "k"],
                    stats={"last_modified": {"value": "2026-06-01T00:00:00+00:00"}},
                ),
                OTHER: _catalog_entry(["a", "ghost"]),
            }
        )
    if kind == "partial":
        return _catalog(
            {
                PARENT: _catalog_entry(["amount", "status", "cold", "upper"]),
                CHILD: {"unique_id": CHILD, "columns": {}},
                OTHER: _catalog_entry(["a", "extra_c"]),
            }
        )
    if kind == "errors":
        return _catalog(
            {PARENT: _catalog_entry(["amount", "status", "cold ", "UPPER"])},
            errors=["catalog generation failed for some nodes"],
        )
    if kind == "errors_empty":
        return _catalog({}, errors=["catalog generation failed entirely"])
    assert kind == "empty"
    return _catalog({})


_TABLES = (PARENT, CHILD, OTHER, EPHEM, ANALYSIS, "orders", "missing.table", "")
_COLUMNS = (
    "amount",
    "status",
    "cold",
    "cold ",
    "UPPER",
    "upper",
    "ghost",
    "extra_c",
    "a",
    "k",
    "e",
    "n",
    "nope",
    "",
    "  AMOUNT ",
)

_SEQUENCES_PER_PROJECT = 55
_CALLS_PER_SEQUENCE = 30


def _outcome(fn: Any, *args: Any, **kwargs: Any) -> tuple[Any, ...]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            result = ("ok", fn(*args, **kwargs))
        except Exception as exc:  # noqa: BLE001
            result = ("raise", type(exc).__name__, str(exc))
    warned = [(w.category, str(w.message), w.filename, w.lineno) for w in caught]
    return (*result, warned)


def _scan_context() -> ScanContext:
    return ScanContext(
        tables=(),
        usage_window_days=30,
        min_age_days=30,
        lineage_enabled=True,
        now=NOW,
        today=NOW.date(),
    )


def test_column_index_matches_its_reference_on_call_sequences(tmp_path):
    """Random call sequences return and record exactly as the reference did."""
    rng = random.Random(31)
    kinds = [kind for kind in _PROJECTS for _ in range(_SEQUENCES_PER_PROJECT)]
    rng.shuffle(kinds)
    placeholder_seen = 0
    warning_seen = 0
    raise_seen = 0
    for seq, kind in enumerate(kinds):
        strict = rng.random() < 0.5
        manifest_path, catalog_path = _write_project(
            tmp_path / f"{kind}{seq}", _project_catalog(kind)
        )
        kwargs: dict[str, Any] = {"manifest_path": manifest_path, "strict_lineage": strict}
        if catalog_path is not None:
            kwargs["catalog_path"] = catalog_path
        new = DbtAdapter(**kwargs)
        old = _oracle_adapter(**kwargs)
        new.set_scan_context(_scan_context())
        old.set_scan_context(_scan_context())
        probe_table = rng.choice(_TABLES)
        for call in range(_CALLS_PER_SEQUENCE):
            table = rng.choice(_TABLES)
            column = rng.choice(_COLUMNS)
            roll = rng.random()
            if roll < 0.40:
                new_out = _outcome(new.get_downstream_consumers, table, column)
                old_out = _outcome(old.get_downstream_consumers, table, column)
            elif roll < 0.55:
                new_out = _outcome(new.get_non_blocking_consumers, table, column)
                old_out = _outcome(old.get_non_blocking_consumers, table, column)
            elif roll < 0.70:
                new_out = _outcome(new.get_all_columns, table)
                old_out = _outcome(old.get_all_columns, table)
            elif roll < 0.85:
                window = rng.randrange(1, 90)
                new_out = _outcome(new.get_column_usage, table, window)
                old_out = _outcome(old.get_column_usage, table, window)
            else:
                new_out = _outcome(new.run_record_data, table)
                old_out = _outcome(old.run_record_data, table)
            assert new_out == old_out, (kind, strict, call, table, column, new_out, old_out)
            raise_seen += new_out[0] == "raise"
            assert new._last_schema_info == old._last_schema_info, (kind, call, table, column)
            assert new._last_schema_warnings == old._last_schema_warnings, (kind, call)
            assert new._placeholder_warnings == old._placeholder_warnings, (kind, call)
            placeholder_seen += bool(new._placeholder_warnings)
            warning_seen += bool(new._last_schema_warnings)
            assert _outcome(new.run_record_data, probe_table) == _outcome(
                old.run_record_data, probe_table
            ), (kind, call)
            new_described = new.describe()
            old_described = old.describe()
            assert new_described["schema_info"] == old_described["schema_info"], (kind, call)
            assert new_described["schema_warnings"] == old_described["schema_warnings"], (
                kind,
                call,
            )
    assert placeholder_seen > 0
    assert warning_seen > 0
    assert raise_seen > 0


def test_unresolved_child_warns_on_every_call(tmp_path):
    """An unresolved child warns on every call: a memo must never drop one."""
    manifest_path, catalog_path = _write_project(tmp_path / "partial", _project_catalog("partial"))
    kwargs: dict[str, Any] = {"manifest_path": manifest_path, "strict_lineage": False}
    if catalog_path is not None:
        kwargs["catalog_path"] = catalog_path
    new = DbtAdapter(**kwargs)
    old = _oracle_adapter(**kwargs)
    reason = (
        r"undeterminable column list and are treated as consumers.*"
        r"model\.t\.child: has a catalog entry with no columns"
    )
    for column in ("amount", "amount", "amount", "status"):
        with pytest.warns(UserWarning, match=reason) as new_caught:
            new_out = new.get_downstream_consumers(PARENT, column)
        with warnings.catch_warnings(record=True) as old_caught:
            warnings.simplefilter("always")
            old_out = old.get_downstream_consumers(PARENT, column)
        assert new_out == old_out
        assert len(new_caught) == 1
        assert len(old_caught) == 1
        assert str(new_caught[0].message) == str(old_caught[0].message)
        assert (new_caught[0].filename, new_caught[0].lineno) == (
            old_caught[0].filename,
            old_caught[0].lineno,
        )


def _battery(adapter: DbtAdapter, tables: list[str], columns: list[str]) -> tuple[Any, ...]:
    """Every result and record a scan reads, in one fixed order."""
    results: list[Any] = []
    for table in tables:
        results.append(_outcome(adapter.get_all_columns, table))
        results.append(_outcome(adapter.get_column_usage, table, 30))
        results.append(_outcome(adapter.run_record_data, table))
        for column in columns:
            results.append(_outcome(adapter.get_downstream_consumers, table, column))
            results.append(_outcome(adapter.get_non_blocking_consumers, table, column))
    described = adapter.describe()
    return (
        results,
        dict(adapter._last_schema_info),
        dict(adapter._last_schema_warnings),
        dict(adapter._placeholder_warnings),
        described["schema_info"],
        described["schema_warnings"],
    )


def _reload_manifest(columns: list[str]) -> dict[str, Any]:
    return {
        "metadata": {
            "dbt_schema_version": "https://schemas.getdbt.com/dbt/manifest/v12.json",
            "adapter_type": "duckdb",
        },
        "nodes": {
            PARENT: _node(PARENT, "orders", columns={c: {"name": c} for c in columns}),
            CHILD: _node(
                CHILD,
                "child",
                columns={"k": {"name": "k"}},
                depends_on={"nodes": [PARENT]},
                compiled_code="select k from prod.analytics.orders",
                raw_code="select k from prod.analytics.orders",
            ),
        },
        "child_map": {PARENT: [CHILD]},
    }


def test_column_memos_reload_with_the_artifacts(tmp_path):
    """Reloaded artifacts replace memoized columns, warnings and records."""
    manifest_path = tmp_path / "manifest.json"
    catalog_path = tmp_path / "catalog.json"
    manifest_path.write_text(json.dumps(_reload_manifest(["a1", "a2"])))
    catalog_path.write_text(
        json.dumps(
            _catalog(
                {
                    PARENT: _catalog_entry(["a1", "a2"]),
                    CHILD: _catalog_entry(["k"]),
                }
            )
        )
    )
    tables = [PARENT, CHILD, "missing.table"]
    adapter = DbtAdapter(manifest_path=manifest_path, catalog_path=catalog_path)
    _battery(adapter, tables, ["a1", "a2", "k", "nope"])

    manifest_path.write_text(json.dumps(_reload_manifest(["b1", "b2", "b3"])))
    catalog_path.write_text(
        json.dumps(
            _catalog(
                {
                    PARENT: _catalog_entry(
                        ["b1", "b2"],
                        stats={"last_modified": {"value": "1970-06-01T00:00:00+00:00"}},
                    ),
                }
            )
        )
    )
    adapter._load_and_validate()
    # The clear drops entries the guards would only recompute past:
    # every load hands back fresh top-level dicts, so the guards miss
    # regardless. Without the clear, stale entries linger here.
    assert adapter._catalog_columns_memo == {}
    assert adapter._column_names_memo == {}
    fresh = DbtAdapter(manifest_path=manifest_path, catalog_path=catalog_path)
    columns = ["b1", "b2", "b3", "nope"]
    assert _battery(adapter, tables, columns) == _battery(fresh, tables, columns)
    assert fresh._last_schema_warnings, "the reloaded coverage gap must warn"

    manifest_path.write_text(json.dumps(_reload_manifest(["a1", "a2"])))
    catalog_path.write_text(
        json.dumps(
            _catalog(
                {
                    PARENT: _catalog_entry(["a1", "a2"]),
                    CHILD: _catalog_entry(["k"]),
                }
            )
        )
    )
    swapped = DbtAdapter(manifest_path=manifest_path, catalog_path=catalog_path)
    _battery(swapped, tables, ["a1", "a2", "k", "nope"])
    replacement = _catalog(
        {
            PARENT: _catalog_entry(["a1"]),
            CHILD: _catalog_entry(["k", "extra"]),
        }
    )
    swapped._catalog_entries = swapped._build_catalog_entries(replacement)
    fresh_path = tmp_path / "fresh.json"
    fresh_path.write_text(json.dumps(replacement))
    fresh_swapped = DbtAdapter(manifest_path=manifest_path, catalog_path=fresh_path)
    assert _battery(swapped, tables, ["a1", "a2", "extra", "nope"]) == _battery(
        fresh_swapped, tables, ["a1", "a2", "extra", "nope"]
    )


def test_column_memos_reload_correctly_when_the_loader_reuses_objects(tmp_path, monkeypatch):
    """Reload stays correct when the loader reuses objects with new values.

    The builders still hand back fresh top-level dicts, so the guards
    miss and recompute; this pins that path.
    """
    import dataprune.adapters.dbt_adapter as dbt_adapter

    manifest_obj = _reload_manifest(["a1", "a2"])
    catalog_obj = _catalog(
        {
            PARENT: _catalog_entry(["a1", "a2"]),
            CHILD: _catalog_entry(["k"]),
        }
    )

    def fake_load_json(path: Any, kind: str) -> dict[str, Any]:
        assert kind in ("manifest", "catalog")
        return manifest_obj if kind == "manifest" else catalog_obj

    monkeypatch.setattr(dbt_adapter, "_load_json", fake_load_json)
    manifest_path = tmp_path / "manifest.json"
    catalog_path = tmp_path / "catalog.json"
    manifest_path.write_text(json.dumps(manifest_obj))
    catalog_path.write_text(json.dumps(catalog_obj))
    tables = [PARENT, CHILD]
    adapter = DbtAdapter(manifest_path=manifest_path, catalog_path=catalog_path)
    _battery(adapter, tables, ["a1", "a2", "k", "nope"])

    manifest_obj["nodes"][PARENT]["columns"] = {c: {"name": c} for c in ("b1", "b2", "b3")}
    catalog_obj["nodes"][PARENT]["columns"] = {
        c: {"name": c, "type": "text", "index": i} for i, c in enumerate(("b1", "b2"))
    }
    del catalog_obj["nodes"][CHILD]
    adapter._load_and_validate()
    fresh = DbtAdapter(manifest_path=manifest_path, catalog_path=catalog_path)
    columns = ["b1", "b2", "b3", "nope"]
    assert _battery(adapter, tables, columns) == _battery(fresh, tables, columns)


def _wide_project(
    path: Any,
    columns: list[str],
    child_columns: list[str],
    catalog_columns: list[str] | None,
) -> DbtAdapter:
    path.mkdir(parents=True, exist_ok=True)
    manifest = {
        "metadata": {
            "dbt_schema_version": "https://schemas.getdbt.com/dbt/manifest/v12.json",
            "adapter_type": "duckdb",
        },
        "nodes": {
            PARENT: _node(PARENT, "orders", columns={c: {"name": c} for c in columns}),
            CHILD: _node(
                CHILD,
                "child",
                columns={c: {"name": c} for c in child_columns},
                depends_on={"nodes": [PARENT]},
                compiled_code="select x0 from prod.analytics.orders",
                raw_code="select x0 from prod.analytics.orders",
            ),
        },
        "child_map": {PARENT: [CHILD]},
    }
    manifest_path = path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    if catalog_columns is None:
        return DbtAdapter(manifest_path=manifest_path)
    catalog = _catalog(
        {
            PARENT: _catalog_entry(catalog_columns),
            CHILD: _catalog_entry(child_columns),
        }
    )
    catalog_path = path / "catalog.json"
    catalog_path.write_text(json.dumps(catalog))
    return DbtAdapter(manifest_path=manifest_path, catalog_path=catalog_path)


def _cpu_seconds(run) -> float:
    """CPU seconds one call of ``run`` takes, with the cyclic collector paused.

    CPU time leaves out time spent waiting for a core, which shared
    runners hand out unevenly. Pausing the collector keeps its full
    passes, which grow with the live heap, out of the measurement.
    """
    gc.collect()
    gc.disable()
    try:
        started = time.process_time()
        run()
        return time.process_time() - started
    finally:
        gc.enable()


def _assert_linear(make_run, small: int, *, factor: int = 16, limit: int = 64) -> None:
    """Fail unless ``factor`` times the input costs under ``limit`` times the CPU.

    ``make_run(size)`` builds a fresh adapter for that size, untimed,
    and returns a callable that classifies and checks the result.
    Linear work grows about ``factor``-fold and quadratic work about
    ``factor ** 2``-fold; ``limit`` sits at least three times from
    both. The small size takes the best of five runs. The large size
    passes on its first run under the threshold, fails at once on a
    run three times over it, and otherwise gets three tries.
    """
    small_time = min(_cpu_seconds(make_run(small)) for _ in range(5))
    threshold = limit * small_time
    large_times: list[float] = []
    for _ in range(3):
        elapsed = _cpu_seconds(make_run(factor * small))
        if elapsed < threshold:
            return
        large_times.append(elapsed)
        if elapsed > 3 * threshold:
            break
    pytest.fail(
        f"{factor}x the input took {min(large_times) / small_time:.1f}x the CPU "
        f"(limit {limit}): small {small_time:.4f}s, large {large_times}"
    )


def _column_run(
    tmp_path: Any, name: str, size: int, expected: list[str], *, wide_child: bool, catalog: bool
):
    """A fresh adapter classifying every column of a wide table."""
    cols = [f"c{i}" for i in range(size)]
    adapter = _wide_project(
        tmp_path / f"{name}-{size}",
        cols,
        cols if wide_child else ["k"],
        cols if catalog else None,
    )
    _identifier_pattern.cache_clear()
    # Clear the regex module's own cache too, so every run compiles each
    # column's pattern cold, whatever its size.
    re.purge()

    def run() -> None:
        for column in cols:
            assert adapter.get_downstream_consumers(PARENT, column).value == expected

    return run


def test_wide_manifest_table_classifies_every_column_in_linear_time(tmp_path):
    """Every column of a wide manifest-only table classifies in linear time."""
    _assert_linear(
        lambda size: _column_run(tmp_path, "manifest", size, [], wide_child=False, catalog=False),
        500,
        factor=32,
        limit=128,
    )


def test_wide_catalog_table_classifies_every_column_in_linear_time(tmp_path):
    """Every column of a wide catalog table classifies in linear time."""
    _assert_linear(
        lambda size: _column_run(tmp_path, "catalog", size, [], wide_child=False, catalog=True),
        600,
    )


def test_wide_child_classifies_every_column_in_linear_time(tmp_path):
    """Every column classifies in linear time against a wide child."""
    _assert_linear(
        lambda size: _column_run(tmp_path, "child", size, [CHILD], wide_child=True, catalog=False),
        500,
        factor=32,
        limit=128,
    )
