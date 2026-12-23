# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""A store read failure in the decision-row check refuses cleanly, never a traceback.

The old-spelling readers list every stored table's rows; a
store failure there (busy, unreadable, corrupt) must map to
the clean store-read refusal, not escape as a traceback.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from strict_cli_runner import StrictCliRunner

from dataprune.cli.app import cli
from dataprune.services.recommendations import RecommendationService
from dataprune.storage.contracts import StoreUnavailableError

UID = "model.demo.orders"
COLUMN = "cold"


def _setup(tmp_path: Path) -> tuple[Path, Path, Path]:
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "metadata": {
                    "dbt_schema_version": "https://schemas.getdbt.com/dbt/manifest/v12.json"
                },
                "nodes": {
                    UID: {
                        "unique_id": UID,
                        "name": "orders",
                        "resource_type": "model",
                        "package_name": "demo",
                        "schema": "analytics",
                        "database": "prod",
                        "alias": "orders",
                        "columns": {COLUMN: {"name": COLUMN}},
                        "depends_on": {"nodes": []},
                        "compiled_code": "select 1 as cold",
                    }
                },
                "child_map": {},
            }
        )
    )
    cfg = tmp_path / "cfg.yml"
    cfg.write_text(f"adapter:\n  type: dbt\n  manifest: {manifest}\n")
    return cfg, tmp_path / "store.db"


def _scan(cfg: Path, store: Path):
    return StrictCliRunner().invoke(
        cli,
        [
            "scan",
            "--adapter",
            "dbt",
            "--table",
            "orders",
            "--config",
            str(cfg),
            "--store",
            str(store),
            "--no-notify",
        ],
    )


def _failing_list(monkeypatch):
    def _boom(self, *, adapter=None, table=None, state=None):
        raise StoreUnavailableError("boom")

    monkeypatch.setattr(RecommendationService, "list", _boom)


def _assert_clean(result) -> None:
    assert result.exit_code != 0, result.output
    assert "Traceback" not in result.output
    assert "could not be read" in result.output.lower()


@pytest.mark.parametrize(
    ("args", "use_file"),
    [
        (
            [
                "approve",
                "--adapter",
                "dbt",
                "--table",
                "orders",
                "--column",
                COLUMN,
                "--reason",
                "ok",
            ],
            True,
        ),
        (
            [
                "reject",
                "--adapter",
                "dbt",
                "--table",
                "orders",
                "--column",
                COLUMN,
                "--reason",
                "no",
            ],
            False,
        ),
        (["emit", "--format", "ddl"], True),
        (["checklist"], True),
        (["hold", "add", "--table", "orders", "--column", COLUMN, "--reason", "hold"], True),
    ],
)
def test_store_list_failure_refuses_cleanly(
    tmp_path: Path, monkeypatch, args, use_file: bool
) -> None:
    """Each reader maps a store list failure to the clean refusal."""
    monkeypatch.chdir(tmp_path)
    cfg, store = _setup(tmp_path)
    assert _scan(cfg, store).exit_code == 0
    _failing_list(monkeypatch)
    full_args = [*args, "--config", str(cfg), "--store", str(store)]
    result = StrictCliRunner().invoke(cli, full_args)
    _assert_clean(result)


def test_scan_store_list_failure_refuses_cleanly(tmp_path: Path, monkeypatch) -> None:
    """The scan guard maps a store list failure to a clean failed table."""
    monkeypatch.chdir(tmp_path)
    cfg, store = _setup(tmp_path)
    assert _scan(cfg, store).exit_code == 0
    _failing_list(monkeypatch)
    result = _scan(cfg, store)
    _assert_clean(result)
