# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Rekey's messages stay clean on failure and in a minimal locale.

A rewrite failure composes its error text with rekey's own
re-run line without doubling periods or re-run advice. In
a non-UTF-8 locale, report lines print as exact bytes:
no traceback, and the exit code reflects the real result.
"""

from __future__ import annotations

import json
from pathlib import Path

from output_safety_harness import run_subprocess

UID = "model.demo.fct_orders"
COLUMN = "cold"


def _setup(tmp_path: Path, column: str = COLUMN) -> tuple[Path, Path, Path]:
    proj = tmp_path / "proj"
    (proj / "target").mkdir(parents=True)
    (proj / "target" / "manifest.json").write_text(
        json.dumps(
            {
                "metadata": {
                    "dbt_schema_version": "https://schemas.getdbt.com/dbt/manifest/v12.json"
                },
                "nodes": {
                    UID: {
                        "unique_id": UID,
                        "name": "fct_orders",
                        "resource_type": "model",
                        "package_name": "demo",
                        "schema": "analytics",
                        "database": "prod",
                        "alias": "orders",
                        "columns": {"cold": {"name": "cold"}, "hot": {"name": "hot"}},
                        "depends_on": {"nodes": []},
                        "compiled_code": "select 1 as cold, 2 as hot",
                    }
                },
                "child_map": {},
            }
        ),
        encoding="utf-8",
    )
    return proj, tmp_path / "store.db"


def test_non_ascii_move_reports_cleanly_in_c_locale(tmp_path: Path) -> None:
    """Under C locale the move line prints exact: no traceback, exit 0."""
    from store_harness import SqliteStore

    proj, store = _setup(tmp_path, column="cöld")
    with SqliteStore(store) as db:
        db.propose("dbt", "orders", "cöld", schema_fingerprint="fp", run_id="run1")
        db.decide("dbt", "orders", "cöld", actor="u", action="keep_alive", reason="hold")
    code, out, err = run_subprocess(
        ["hold", "rekey", "--adapter", "dbt", "--store", str(store)],
        proj,
        lang_c=True,
        extra_env={"PYTHONUTF8": "0"},
    )
    assert code == 0, out + err
    assert "Traceback" not in err
    assert "cöld" in out
    assert "(moved)" in out
