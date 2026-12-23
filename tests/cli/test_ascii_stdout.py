# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Console lines stay readable when stdout cannot encode them.

With ``PYTHONIOENCODING=ascii``, Rich console lines carrying
non-ASCII text fall back to exact UTF-8 bytes instead of raising
after the command already recorded its change. Each command runs in
a subprocess: only a real interpreter honours ``PYTHONIOENCODING``.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import subprocess
import sys
from pathlib import Path

TABLE = "orders"
UID = "model.test.orders"
COLUMN = "amount"
STATUS_COLUMN = "status"
WIDE_COLUMN = "prénom"
REJECT_REASON = "naïve café"
APPROVE_REASON = "café ok"
KEEP_REASON = "plus longue café"
ADD_REASON = "naïve"
STORE_NAME = "store.db"
CONFIG_NAME = "cfg.yml"
MANIFEST_NAME = "manifest.json"


def _run_cli(
    args: list[str], cwd: Path, *, ascii_stdout: bool, extra_env: dict[str, str] | None = None
) -> tuple[int, bytes, bytes]:
    """Run ``python -m dataprune``; return (exit code, stdout, stderr).

    The ASCII run forces ``PYTHONIOENCODING=ascii`` under the C
    locale, leaving UTF-8 mode on so argv still decodes as UTF-8;
    the UTF-8 run forces ``PYTHONIOENCODING=utf-8``. Neither
    inherits locale variables. ``COLUMNS=200`` keeps console lines
    unwrapped so assertions read whole lines.
    """
    env = dict(os.environ)
    for key in (
        "PYTHONIOENCODING",
        "LANG",
        "LC_ALL",
        "COLUMNS",
        "PYTHONUTF8",
        "SNOWFLAKE_ACCOUNT",
        "SNOWFLAKE_USER",
        "SNOWFLAKE_PASSWORD",
        "SNOWFLAKE_DATABASE",
        "SNOWFLAKE_SCHEMA",
        "SNOWFLAKE_AUTHENTICATOR",
        "DATABRICKS_CATALOG",
        "DATABRICKS_SCHEMA",
    ):
        env.pop(key, None)
    root = Path(__file__).resolve().parents[2]
    env["PYTHONPATH"] = os.pathsep.join([str(root / "src"), str(root)])
    if ascii_stdout:
        env["LC_ALL"] = "C"
        env["PYTHONCOERCECLOCALE"] = "0"
        env["PYTHONIOENCODING"] = "ascii"
    else:
        env["LC_ALL"] = "C.UTF-8"
        env["PYTHONIOENCODING"] = "utf-8"
    env["COLUMNS"] = "200"
    env.update(extra_env or {})
    completed = subprocess.run(
        [sys.executable, "-m", "dataprune", *args],
        cwd=cwd,
        env=env,
        capture_output=True,
        timeout=60,
    )
    return completed.returncode, completed.stdout, completed.stderr


def _write_project(tmp_path: Path, columns: dict[str, str]) -> tuple[Path, Path, Path]:
    """A dbt manifest plus config; returns (manifest, config, store)."""
    manifest = {
        "metadata": {
            "dbt_schema_version": "https://schemas.getdbt.com/dbt/manifest/v12.json",
            "adapter_type": "duckdb",
        },
        "nodes": {
            UID: {
                "unique_id": UID,
                "name": TABLE,
                "resource_type": "model",
                "package_name": "test",
                "schema": "analytics",
                "database": "prod",
                "alias": TABLE,
                "columns": {
                    name: {"name": name, "data_type": dtype} for name, dtype in columns.items()
                },
                "depends_on": {"nodes": []},
                "compiled_code": "select 1",
            },
        },
        "child_map": {},
    }
    manifest_path = tmp_path / MANIFEST_NAME
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    config_path = tmp_path / CONFIG_NAME
    config_path.write_text(
        f"adapter:\n  type: dbt\n  manifest: {MANIFEST_NAME}\n", encoding="utf-8"
    )
    return manifest_path, config_path, tmp_path / STORE_NAME


def _scan(tmp_path: Path, manifest: Path, config: Path, store: Path) -> None:
    """Seed the store with one UTF-8 scan proposing every column."""
    code, out, err = _run_cli(
        [
            "scan",
            "--adapter",
            "dbt",
            "--table",
            TABLE,
            "--adapter-option",
            f"manifest={manifest.name}",
            "--no-notify",
            "--store",
            store.name,
            "--config",
            config.name,
        ],
        tmp_path,
        ascii_stdout=False,
    )
    assert code == 0, out.decode("utf-8", "replace") + err.decode("utf-8", "replace")


def _decision_reasons(store: Path, action: str) -> list[str]:
    conn = sqlite3.connect(store)
    try:
        return [
            row[0]
            for row in conn.execute(
                "SELECT reason FROM decision_events WHERE action = ? ORDER BY seq", (action,)
            )
        ]
    finally:
        conn.close()


def _scan_run_count(store: Path) -> int:
    conn = sqlite3.connect(store)
    try:
        row = conn.execute("SELECT COUNT(*) FROM scan_runs").fetchone()
    finally:
        conn.close()
    assert row is not None
    return row[0]


def _assert_clean(code: int, out: bytes, err: bytes) -> None:
    assert code == 0, err.decode("utf-8", "replace")
    assert b"Traceback" not in out
    assert b"Traceback" not in err


def test_reject_reports_non_ascii_reason_under_ascii_stdout(tmp_path: Path) -> None:
    """Rejecting with a naïve café reason records once and reports it."""
    manifest, config, store = _write_project(
        tmp_path, {COLUMN: "DECIMAL", STATUS_COLUMN: "VARCHAR"}
    )
    _scan(tmp_path, manifest, config, store)
    code, out, err = _run_cli(
        [
            "reject",
            "--table",
            UID,
            "--column",
            COLUMN,
            "--reason",
            REJECT_REASON,
            "--store",
            store.name,
            "--config",
            config.name,
        ],
        tmp_path,
        ascii_stdout=True,
    )
    _assert_clean(code, out, err)
    assert _decision_reasons(store, "reject") == [REJECT_REASON]
    assert REJECT_REASON.encode("utf-8") in out


def test_approve_reports_non_ascii_reason_under_ascii_stdout(tmp_path: Path) -> None:
    """Approving with a café reason records once and reports it."""
    manifest, config, store = _write_project(
        tmp_path, {COLUMN: "DECIMAL", STATUS_COLUMN: "VARCHAR"}
    )
    _scan(tmp_path, manifest, config, store)
    code, out, err = _run_cli(
        [
            "approve",
            "--table",
            UID,
            "--column",
            STATUS_COLUMN,
            "--reason",
            APPROVE_REASON,
            "--store",
            store.name,
            "--config",
            config.name,
        ],
        tmp_path,
        ascii_stdout=True,
    )
    _assert_clean(code, out, err)
    assert _decision_reasons(store, "approve") == [APPROVE_REASON]
    assert APPROVE_REASON.encode("utf-8") in out


def test_hold_add_reports_non_ascii_reason_under_ascii_stdout(tmp_path: Path) -> None:
    """Keeping with a longer café reason records the hold once and reports it."""
    manifest, config, store = _write_project(
        tmp_path, {COLUMN: "DECIMAL", STATUS_COLUMN: "VARCHAR"}
    )
    _scan(tmp_path, manifest, config, store)
    code, out, err = _run_cli(
        [
            "hold",
            "add",
            "--table",
            UID,
            "--column",
            COLUMN,
            "--reason",
            KEEP_REASON,
            "--store",
            store.name,
            "--config",
            config.name,
        ],
        tmp_path,
        ascii_stdout=True,
    )
    _assert_clean(code, out, err)
    assert _decision_reasons(store, "keep_alive") == [KEEP_REASON]
    assert KEEP_REASON.encode("utf-8") in out


def test_config_show_prints_non_ascii_string_value_under_ascii_stdout(tmp_path: Path) -> None:
    """Config show prints a raw café value as UTF-8 bytes."""
    config = tmp_path / CONFIG_NAME
    config.write_text(
        "adapter:\n  type: duckdb\ntables:\n  - name: t1\nstore:\n  path: café.db\n",
        encoding="utf-8",
    )
    code, out, err = _run_cli(
        ["config", "show", "--config", config.name], tmp_path, ascii_stdout=True
    )
    _assert_clean(code, out, err)
    assert "store.path = café.db".encode() in out


def test_evidence_reuse_prints_dash_line_under_ascii_stdout(tmp_path: Path) -> None:
    """Reusing stored evidence prints its em-dash header as UTF-8 bytes."""
    manifest, config, store = _write_project(
        tmp_path, {COLUMN: "DECIMAL", STATUS_COLUMN: "VARCHAR"}
    )
    _scan(tmp_path, manifest, config, store)
    code, out, err = _run_cli(
        ["evidence", "--table", UID, "--store", store.name, "--config", config.name],
        tmp_path,
        ascii_stdout=True,
    )
    _assert_clean(code, out, err)
    assert "— stored evidence, not a fresh scan.".encode() in out
    assert _scan_run_count(store) == 1


def test_history_prints_non_ascii_reason_under_ascii_stdout(tmp_path: Path) -> None:
    """History prints the naïve café rejection as UTF-8 bytes."""
    manifest, config, store = _write_project(
        tmp_path, {COLUMN: "DECIMAL", STATUS_COLUMN: "VARCHAR"}
    )
    _scan(tmp_path, manifest, config, store)
    seed_code, seed_out, seed_err = _run_cli(
        [
            "reject",
            "--table",
            UID,
            "--column",
            COLUMN,
            "--reason",
            REJECT_REASON,
            "--store",
            store.name,
            "--config",
            config.name,
        ],
        tmp_path,
        ascii_stdout=False,
    )
    _assert_clean(seed_code, seed_out, seed_err)
    assert _decision_reasons(store, "reject") == [REJECT_REASON]
    code, out, err = _run_cli(
        ["history", "--table", UID, "--column", COLUMN, "--store", store.name],
        tmp_path,
        ascii_stdout=True,
    )
    _assert_clean(code, out, err)
    assert REJECT_REASON.encode("utf-8") in out


def test_removal_report_prints_non_ascii_column_under_ascii_stdout(tmp_path: Path) -> None:
    """The removal report prints an emitted prénom column as UTF-8 bytes."""
    manifest, config, store = _write_project(tmp_path, {COLUMN: "DECIMAL", WIDE_COLUMN: "VARCHAR"})
    _scan(tmp_path, manifest, config, store)
    approve_code, approve_out, approve_err = _run_cli(
        [
            "approve",
            "--table",
            UID,
            "--column",
            WIDE_COLUMN,
            "--reason",
            "ok",
            "--store",
            store.name,
            "--config",
            config.name,
        ],
        tmp_path,
        ascii_stdout=False,
    )
    _assert_clean(approve_code, approve_out, approve_err)
    emit_code, emit_out, emit_err = _run_cli(
        ["emit", "--format", "ddl", "--store", store.name, "--config", config.name],
        tmp_path,
        ascii_stdout=False,
    )
    _assert_clean(emit_code, emit_out, emit_err)
    code, out, err = _run_cli(
        ["removal-report", "--store", store.name], tmp_path, ascii_stdout=True
    )
    _assert_clean(code, out, err)
    assert WIDE_COLUMN.encode("utf-8") in out


def test_utf8_reject_output_pins_recorded_line(tmp_path: Path) -> None:
    """Guard: the UTF-8 reject line is unchanged apart from its expiry date."""
    manifest, config, store = _write_project(
        tmp_path, {COLUMN: "DECIMAL", STATUS_COLUMN: "VARCHAR"}
    )
    _scan(tmp_path, manifest, config, store)
    code, out, err = _run_cli(
        [
            "reject",
            "--table",
            UID,
            "--column",
            COLUMN,
            "--reason",
            REJECT_REASON,
            "--store",
            store.name,
            "--config",
            config.name,
        ],
        tmp_path,
        ascii_stdout=False,
    )
    _assert_clean(code, out, err)
    assert re.search(
        rb"reject recorded for dbt\.model\.test\.orders\.amount state=rejected "
        rb"actor=\S+ reason='na\xc3\xafve caf\xc3\xa9' "
        rb"expires_at=\d{4}-\d{2}-\d{2} store=store\.db \(flag\)",
        out,
    )


def test_utf8_evidence_reuse_pins_header(tmp_path: Path) -> None:
    """Guard: the UTF-8 reuse header keeps its shape."""
    manifest, config, store = _write_project(
        tmp_path, {COLUMN: "DECIMAL", STATUS_COLUMN: "VARCHAR"}
    )
    _scan(tmp_path, manifest, config, store)
    code, out, err = _run_cli(
        ["evidence", "--table", UID, "--store", store.name, "--config", config.name],
        tmp_path,
        ascii_stdout=False,
    )
    _assert_clean(code, out, err)
    text = out.decode("utf-8")
    assert re.search(r"\((.+ ago|just now)\) — stored evidence, not a fresh scan\.", text)


def test_utf8_config_show_pins_value_line(tmp_path: Path) -> None:
    """Guard: the UTF-8 config value line keeps its shape."""
    config = tmp_path / CONFIG_NAME
    config.write_text(
        "adapter:\n  type: duckdb\ntables:\n  - name: t1\nstore:\n  path: café.db\n",
        encoding="utf-8",
    )
    code, out, err = _run_cli(
        ["config", "show", "--config", config.name], tmp_path, ascii_stdout=False
    )
    _assert_clean(code, out, err)
    text = out.decode("utf-8")
    assert f"store.path = café.db (config {CONFIG_NAME}:store.path)" in text
