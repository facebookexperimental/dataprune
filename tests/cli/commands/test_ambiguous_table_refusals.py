# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""An ambiguous table spelling refuses with exit 2, never a guess.

Checklist, approve, emit and evidence all canonicalize the typed
table through the resolved adapter before work: a spelling matching
more than one table refuses as a usage error. A dbt manifest naming
two `orders` models makes `orders` ambiguous with no warehouse.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from store_harness import SqliteStore

from dataprune.cli.app import cli

VERSION = "https://schemas.getdbt.com/dbt/manifest/v12.json"


def _node(uid: str) -> dict[str, Any]:
    package = uid.split(".")[1]
    return {
        "unique_id": uid,
        "name": "orders",
        "resource_type": "model",
        "package_name": package,
        "database": "prod",
        "schema": "analytics",
        "alias": "orders",
        "columns": {"cold": {"name": "cold"}},
        "depends_on": {"nodes": []},
        "compiled_code": "select 1 as cold",
    }


def _manifest(tmp_path: Path) -> str:
    path = tmp_path / "manifest.json"
    path.write_text(
        json.dumps(
            {
                "metadata": {"dbt_schema_version": VERSION},
                "nodes": {
                    "model.test.orders": _node("model.test.orders"),
                    "model.other.orders": _node("model.other.orders"),
                },
                "child_map": {},
            }
        )
    )
    return str(path)


def _empty_store(tmp_path: Path) -> str:
    path = tmp_path / "s.db"
    SqliteStore(path).close()
    return str(path)


def _config(tmp_path: Path, manifest: str) -> str:
    path = tmp_path / "cfg.yml"
    path.write_text(
        f"adapter:\n  type: dbt\n  manifest: {manifest}\n"
        "circuit_breaker:\n  max_prune_fraction: 1.0\n",
        encoding="utf-8",
    )
    return str(path)


def test_checklist_refuses_ambiguous_table(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """Checklist on an ambiguous spelling exits 2 naming both tables."""
    monkeypatch.chdir(tmp_path)
    manifest = _manifest(tmp_path)
    out = cli_runner.invoke(
        cli,
        [
            "checklist",
            "--table",
            "orders",
            "--store",
            _empty_store(tmp_path),
            "--config",
            _config(tmp_path, manifest),
        ],
    )
    assert out.exit_code == 2, out.stdout + out.stderr
    assert "model.test.orders" in out.stderr
    assert "model.other.orders" in out.stderr


def test_approve_refuses_ambiguous_table(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """Approve on an ambiguous spelling exits 2 naming both tables."""
    monkeypatch.chdir(tmp_path)
    manifest = _manifest(tmp_path)
    out = cli_runner.invoke(
        cli,
        [
            "approve",
            "--table",
            "orders",
            "--column",
            "cold",
            "--reason",
            "ok",
            "--store",
            _empty_store(tmp_path),
            "--adapter",
            "dbt",
            "--adapter-option",
            f"manifest={manifest}",
        ],
    )
    assert out.exit_code == 2, out.stdout + out.stderr
    assert "model.test.orders" in out.stderr
    assert "model.other.orders" in out.stderr


def test_emit_refuses_ambiguous_table(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """Emit on an ambiguous spelling exits 2 naming both tables."""
    monkeypatch.chdir(tmp_path)
    manifest = _manifest(tmp_path)
    out = cli_runner.invoke(
        cli,
        [
            "emit",
            "--format",
            "ddl",
            "--table",
            "orders",
            "--store",
            _empty_store(tmp_path),
            "--config",
            _config(tmp_path, manifest),
        ],
    )
    assert out.exit_code == 2, out.stdout + out.stderr
    assert "model.test.orders" in out.stderr
    assert "model.other.orders" in out.stderr


def test_evidence_refuses_ambiguous_table(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """Evidence reuse on an ambiguous spelling exits 2 naming both tables."""
    monkeypatch.chdir(tmp_path)
    manifest = _manifest(tmp_path)
    out = cli_runner.invoke(
        cli,
        [
            "evidence",
            "--table",
            "orders",
            "--store",
            _empty_store(tmp_path),
            "--adapter",
            "dbt",
            "--adapter-option",
            f"manifest={manifest}",
        ],
    )
    assert out.exit_code == 2, out.stdout + out.stderr
    assert "model.test.orders" in out.stderr
    assert "model.other.orders" in out.stderr
