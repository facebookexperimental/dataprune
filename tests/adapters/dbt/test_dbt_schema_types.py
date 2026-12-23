# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""dbt reports each column's data type with the schema.

The type comes from the same source as the column list — the
catalog's ``type`` when the scan has one, otherwise the manifest's
documented ``data_type`` — read from the column's own entry under
its verbatim key. Blank reads Unknown, never borrowed from the
manifest; a non-text type or a non-object entry is a failed
lookup, which keeps approvals through a ``schema_types`` failure.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from dataprune.adapters.dbt_adapter import DbtAdapter
from dataprune.adapters.protocols import NOT_REPORTED, Failed, Known, Unknown

TABLE = "model.demo.orders"
VERSION = "https://schemas.getdbt.com/dbt/manifest/v12.json"
CATALOG_VERSION = "https://schemas.getdbt.com/dbt/catalog/v1.json"

CATALOG_NO_TYPE = "catalog.json reports no type for this column"
CATALOG_NOT_TEXT = (
    "catalog.json gives this column a type that is not text; regenerate it with `dbt docs generate`"
)
CATALOG_NO_OBJECT = (
    "catalog.json lists this column without a column object, "
    "so its type cannot be read; regenerate it with `dbt docs generate`"
)
MANIFEST_NO_TYPE = "the manifest documents no data_type for this column"
MANIFEST_NOT_TEXT = (
    "the manifest documents this column's data_type as something other than text; "
    "fix it in the model's YAML and regenerate the manifest"
)
MANIFEST_NO_OBJECT = (
    "the manifest documents this column without a column object, "
    "so its type cannot be read; regenerate the manifest"
)


def _node(uid: str, columns: dict[str, Any], **extra: Any) -> dict[str, Any]:
    node = {
        "unique_id": uid,
        "name": uid.rsplit(".", 1)[-1],
        "resource_type": "model",
        "package_name": uid.split(".")[1],
        "database": "prod",
        "schema": "analytics",
        "alias": uid.rsplit(".", 1)[-1],
        "columns": columns,
        "depends_on": {"nodes": []},
        "compiled_code": "select 1",
        "config": {"materialized": "table"},
    }
    node.update(extra)
    return node


def _write(
    tmp_path: Path,
    manifest_columns: dict[str, Any],
    catalog_columns: dict[str, Any] | None,
    **node_extra: Any,
) -> DbtAdapter:
    manifest = {
        "metadata": {"dbt_schema_version": VERSION, "adapter_type": "duckdb"},
        "nodes": {TABLE: _node(TABLE, manifest_columns, **node_extra)},
        "child_map": {},
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    if catalog_columns is None:
        return DbtAdapter(manifest_path=manifest_path)
    catalog = {
        "metadata": {"dbt_schema_version": CATALOG_VERSION},
        "nodes": {
            TABLE: {
                "columns": {
                    name: (
                        spec
                        if not isinstance(spec, dict) or "index" in spec
                        else {**spec, "index": index}
                    )
                    for index, (name, spec) in enumerate(catalog_columns.items(), 1)
                },
                "stats": {},
            },
        },
    }
    catalog_path = tmp_path / "catalog.json"
    catalog_path.write_text(json.dumps(catalog))
    return DbtAdapter(manifest_path=manifest_path, catalog_path=catalog_path)


def _types(adapter: DbtAdapter) -> list[tuple[str, Any]]:
    return [(c.name, c.data_type) for c in adapter.get_all_columns(TABLE)]


def test_catalog_types_known_unknown_and_failed(tmp_path: Path) -> None:
    adapter = _write(
        tmp_path,
        {},
        {
            "amount": {"type": "DECIMAL"},
            "padded": {"type": " varchar "},
            "null_type": {"type": None},
            "empty_type": {"type": ""},
            "blank_type": {"type": "  "},
            "absent_type": {},
            "num_type": {"type": 5},
            "bool_type": {"type": True},
            "list_type": {"type": ["x"]},
            "obj_type": {"type": {"t": 1}},
            "str_entry": "INTEGER",
        },
    )
    assert _types(adapter) == [
        ("amount", Known("DECIMAL")),
        ("padded", Known("varchar")),
        ("null_type", Unknown(CATALOG_NO_TYPE)),
        ("empty_type", Unknown(CATALOG_NO_TYPE)),
        ("blank_type", Unknown(CATALOG_NO_TYPE)),
        ("absent_type", Unknown(CATALOG_NO_TYPE)),
        ("num_type", Failed(CATALOG_NOT_TEXT)),
        ("bool_type", Failed(CATALOG_NOT_TEXT)),
        ("list_type", Failed(CATALOG_NOT_TEXT)),
        ("obj_type", Failed(CATALOG_NOT_TEXT)),
        ("str_entry", Failed(CATALOG_NO_OBJECT)),
    ]


def _manifest_cases() -> dict[str, Any]:
    return {
        "amount": {"name": "amount", "data_type": " DECIMAL "},
        "null_type": {"name": "null_type", "data_type": None},
        "empty_type": {"name": "empty_type", "data_type": ""},
        "blank_type": {"name": "blank_type", "data_type": "  "},
        "absent_type": {"name": "absent_type"},
        "num_type": {"name": "num_type", "data_type": 5},
        "str_entry": "text",
    }


def _expected_manifest() -> list[tuple[str, Any]]:
    return [
        ("amount", Known("DECIMAL")),
        ("null_type", Unknown(MANIFEST_NO_TYPE)),
        ("empty_type", Unknown(MANIFEST_NO_TYPE)),
        ("blank_type", Unknown(MANIFEST_NO_TYPE)),
        ("absent_type", Unknown(MANIFEST_NO_TYPE)),
        ("num_type", Failed(MANIFEST_NOT_TEXT)),
        ("str_entry", Failed(MANIFEST_NO_OBJECT)),
    ]


def test_manifest_types_without_catalog(tmp_path: Path) -> None:
    adapter = _write(tmp_path, _manifest_cases(), None)
    assert _types(adapter) == _expected_manifest()


def test_manifest_types_with_empty_catalog(tmp_path: Path) -> None:
    manifest = {
        "metadata": {"dbt_schema_version": VERSION, "adapter_type": "duckdb"},
        "nodes": {TABLE: _node(TABLE, _manifest_cases())},
        "child_map": {},
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    catalog_path = tmp_path / "catalog.json"
    catalog_path.write_text(
        json.dumps({"metadata": {"dbt_schema_version": CATALOG_VERSION}, "nodes": {}})
    )
    adapter = DbtAdapter(manifest_path=manifest_path, catalog_path=catalog_path)
    assert _types(adapter) == _expected_manifest()


def test_manifest_types_for_ephemeral_model(tmp_path: Path) -> None:
    manifest = {
        "metadata": {"dbt_schema_version": VERSION, "adapter_type": "duckdb"},
        "nodes": {
            TABLE: _node(
                TABLE,
                _manifest_cases(),
                config={"materialized": "ephemeral"},
            ),
            "model.demo.summary": _node(
                "model.demo.summary", {"a": {"name": "a", "data_type": "INT"}}
            ),
        },
        "child_map": {},
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    catalog_path = tmp_path / "catalog.json"
    catalog_path.write_text(
        json.dumps(
            {
                "metadata": {"dbt_schema_version": CATALOG_VERSION},
                "nodes": {
                    "model.demo.summary": {
                        "columns": {"a": {"type": "INT", "index": 1}},
                        "stats": {},
                    },
                },
            }
        )
    )
    adapter = DbtAdapter(manifest_path=manifest_path, catalog_path=catalog_path)
    assert _types(adapter) == _expected_manifest()


def test_blank_catalog_type_is_never_borrowed(tmp_path: Path) -> None:
    adapter = _write(
        tmp_path,
        {"note": {"name": "note", "data_type": "text"}, "NOTE": {"name": "NOTE"}},
        {"note": {"type": ""}, "NOTE": {"type": "  "}},
    )
    assert _types(adapter) == [
        ("note", Unknown(CATALOG_NO_TYPE)),
        ("NOTE", Unknown(CATALOG_NO_TYPE)),
    ]


def test_usage_rows_carry_no_data_type(tmp_path: Path) -> None:
    adapter = _write(
        tmp_path,
        {"amount": {"name": "amount", "data_type": "text"}},
        {"amount": {"type": "DECIMAL"}},
    )
    reports = adapter.get_column_usage(TABLE, 30)
    assert [row.name for row in reports] == ["amount"]
    assert all(row.data_type is NOT_REPORTED for row in reports)


def test_blank_type_reads_unknown_on_evidence_cards(tmp_path: Path) -> None:
    from dataprune.core.config import DataPruneConfig
    from dataprune.core.pipeline import DataPrunePipeline
    from dataprune.core.recommendations import schema_fingerprint_for_table

    adapter = _write(
        tmp_path,
        {"amount": {"name": "amount"}, "note": {"name": "note"}},
        {"amount": {"type": "DECIMAL"}, "note": {"type": ""}},
    )
    config = DataPruneConfig(table=TABLE, adapter={"type": "dbt"})
    config.lineage_guard.enabled = True
    config.circuit_breaker.enabled = False
    result = DataPrunePipeline(
        usage_provider=adapter,
        schema_provider=adapter,
        lineage_provider=adapter,
        config=config,
    ).run(TABLE)
    by_name = {card.column.name: card.column for card in result.evidence_cards}
    assert by_name["amount"].data_type == "DECIMAL"
    assert by_name["note"].data_type is None
    typed = schema_fingerprint_for_table({"amount": "DECIMAL", "note": None})
    assert typed != schema_fingerprint_for_table({"amount": "DECIMAL", "note": "TEXT"})
