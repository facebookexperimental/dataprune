# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""dbt offline canonicalization reads the manifest only.

`canonical_table_offline` resolves table spellings without loading
`catalog.json`, so a bad catalog never refuses the protective
commands. Manifest errors keep their exact type and text.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from dataprune.adapters.dbt_adapter import (
    AmbiguousTableError,
    DbtAdapter,
    DbtArtifactError,
    DbtNodeNotFoundError,
    ManifestRequiredError,
)

VERSION = "https://schemas.getdbt.com/dbt/manifest/v12.json"
ORDERS = "model.demo.orders"


def _node(uid: str, name: str) -> dict[str, Any]:
    package = uid.split(".")[1]
    return {
        "unique_id": uid,
        "name": name,
        "resource_type": "model",
        "package_name": package,
        "database": "prod",
        "schema": "analytics",
        "alias": name,
        "columns": {"cold": {"name": "cold"}},
        "depends_on": {"nodes": []},
        "compiled_code": "select 1 as cold",
    }


def _write_manifest(path: Path, uids: tuple[str, ...] = (ORDERS,)) -> Path:
    path.write_text(
        json.dumps(
            {
                "metadata": {"dbt_schema_version": VERSION},
                "nodes": {uid: _node(uid, uid.rsplit(".", 1)[-1]) for uid in uids},
                "child_map": {},
            }
        )
    )
    return path


def test_alias_resolves_despite_malformed_catalog(tmp_path: Path) -> None:
    manifest = _write_manifest(tmp_path / "manifest.json")
    (tmp_path / "catalog.json").write_text("{bad json")
    assert DbtAdapter.canonical_table_offline("orders", {"manifest": str(manifest)}) == ORDERS


def test_malformed_manifest_refuses_with_same_message(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.json"
    manifest.write_text("{bad json")
    with pytest.raises(DbtArtifactError) as excinfo:
        DbtAdapter.canonical_table_offline("orders", {"manifest": str(manifest)})
    assert str(excinfo.value) == (
        f"dbt manifest at {manifest} is not valid JSON: Expecting property name "
        "enclosed in double quotes: line 1 column 2 (char 1). "
        "A truncated artifact is unknown, not empty — regenerate it "
        "rather than scanning against it."
    )


def test_ambiguous_spelling_refuses_with_candidates(tmp_path: Path) -> None:
    manifest = _write_manifest(tmp_path / "manifest.json", (ORDERS, "model.other.orders"))
    with pytest.raises(AmbiguousTableError) as excinfo:
        DbtAdapter.canonical_table_offline("orders", {"manifest": str(manifest)})
    assert excinfo.value.candidates == (ORDERS, "model.other.orders")
    assert ORDERS in str(excinfo.value) and "model.other.orders" in str(excinfo.value)


def test_unknown_spelling_gives_not_found_message(tmp_path: Path) -> None:
    manifest = _write_manifest(tmp_path / "manifest.json")
    with pytest.raises(DbtNodeNotFoundError) as excinfo:
        DbtAdapter.canonical_table_offline("nope", {"manifest": str(manifest)})
    assert str(excinfo.value) == (
        f"'nope' is not a model, seed, snapshot, or source in the dbt manifest ({manifest}). "
        "Known names include: analytics.orders, demo.orders, model.demo.orders, "
        "orders, prod.analytics.orders"
    )


def test_uid_spelling_needs_no_manifest(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    assert DbtAdapter.canonical_table_offline(ORDERS, {}) == ORDERS
    assert DbtAdapter.canonical_table_offline(ORDERS, None) == ORDERS


def test_no_manifest_anywhere_refuses(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ManifestRequiredError) as excinfo:
        DbtAdapter.canonical_table_offline("orders", {})
    assert str(excinfo.value) == (
        "cannot canonicalize 'orders' for dbt without a manifest: "
        "set adapter.manifest in the config, or use the full unique_id."
    )


def test_resolves_against_rewritten_manifest(tmp_path: Path) -> None:
    manifest = _write_manifest(tmp_path / "manifest.json")
    assert DbtAdapter.canonical_table_offline("orders", {"manifest": str(manifest)}) == ORDERS
    _write_manifest(manifest, (ORDERS, "model.demo.customers"))
    assert (
        DbtAdapter.canonical_table_offline("customers", {"manifest": str(manifest)})
        == "model.demo.customers"
    )


def test_repeated_misses_compute_known_names_once(tmp_path: Path, monkeypatch) -> None:
    """Two misses on one manifest build the known-names sample once, offline and instance."""
    import dataprune.adapters.dbt_adapter as dbt_adapter

    manifest = _write_manifest(tmp_path / "manifest.json")
    builds = []
    real_sample = dbt_adapter._known_names_sample

    def counting_sample(index):
        builds.append(1)
        return real_sample(index)

    monkeypatch.setattr(dbt_adapter, "_known_names_sample", counting_sample)
    options = {"manifest": str(manifest)}
    for spelling in ("missing-one", "missing-two"):
        with pytest.raises(DbtNodeNotFoundError):
            DbtAdapter.canonical_table_offline(spelling, options)
    assert len(builds) == 1

    adapter = DbtAdapter(manifest_path=manifest)
    for spelling in ("missing-one", "missing-two"):
        with pytest.raises(DbtNodeNotFoundError):
            adapter.canonical_table(spelling)
    assert len(builds) == 2
