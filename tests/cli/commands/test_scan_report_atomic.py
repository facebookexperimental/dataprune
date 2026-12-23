# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""The scan report writes atomically, in UTF-8, with its notes appended.

The report lands through the single atomic writer: a failed write
keeps the old bytes and leaves no temp file, and the text is
always UTF-8 no matter the locale. State-change notes rewrite a
regular-file report with the exact appended bytes; FIFOs keep the
streaming append.
"""

from __future__ import annotations

import errno
import json
import os
import re
import sqlite3
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path

import pytest
from helpers import TESTS_DIR

from dataprune.cli.app import cli

_TABLE = "orders"
_UID = "model.test.orders"


def _write_manifest(tmp_path: Path, columns: dict[str, str]) -> Path:
    manifest = {
        "metadata": {"dbt_schema_version": "https://schemas.getdbt.com/dbt/manifest/v12.json"},
        "nodes": {
            _UID: {
                "unique_id": _UID,
                "name": _TABLE,
                "resource_type": "model",
                "package_name": "test",
                "schema": "analytics",
                "database": "prod",
                "alias": _TABLE,
                "columns": {n: {"name": n} for n in columns},
                "depends_on": {"nodes": []},
                "compiled_code": "select 1",
            }
        },
        "child_map": {},
    }
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return path


def _scan_args(tmp_path: Path, store: Path, output: str | None = None) -> list[str]:
    args = [
        "scan",
        "--adapter",
        "dbt",
        "--table",
        _TABLE,
        "--adapter-option",
        f"manifest={tmp_path / 'manifest.json'}",
        "--no-notify",
        "--store",
        str(store),
    ]
    if output is not None:
        args += ["--output", output]
    return args


def _subprocess_env() -> dict[str, str]:
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join([str(TESTS_DIR.parent / "src"), str(TESTS_DIR.parent)]),
    )
    env.pop("COLUMNS", None)
    return env


def _streams(result) -> tuple[int, str, str]:
    """(exit_code, stdout, stderr): stream reads stay in the helpers."""
    return result.exit_code, result.stdout, result.stderr


def test_scan_report_writes_utf8_under_c_locale(tmp_path: Path) -> None:
    """Under a C locale the report still lands as UTF-8, exit 0."""
    _write_manifest(tmp_path, {"ok": "INT"})
    store = tmp_path / "store.db"
    report = tmp_path / "lat.md"
    env = dict(
        _subprocess_env(),
        LANG="C",
        LC_ALL="C",
        PYTHONUTF8="0",
        PYTHONCOERCECLOCALE="0",
        PYTHONIOENCODING="utf-8",
    )
    proc = subprocess.run(
        [sys.executable, "-m", "dataprune", *_scan_args(tmp_path, store, str(report))],
        capture_output=True,
        cwd=tmp_path,
        env=env,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    body = report.read_bytes()
    assert "—" in body.decode("utf-8")
    assert b"DataPrune Report" in body


def test_failed_report_write_keeps_old_bytes_and_no_temp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    """A failed report write keeps the old bytes and leaves no temp file."""
    _write_manifest(tmp_path, {"ok": "INT"})
    store = tmp_path / "store.db"
    report = tmp_path / "r.md"
    report.write_bytes(b"old report\n")
    real_replace = os.replace

    def _failing_replace(src, dst):
        if os.fspath(dst) == str(report):
            raise OSError(errno.ENOSPC, "No space left on device")
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", _failing_replace)
    result = cli_runner.invoke(cli, _scan_args(tmp_path, store, str(report)))
    exit_code, _stdout, _stderr = _streams(result)
    assert exit_code == 1, result.output
    assert report.read_bytes() == b"old report\n"
    assert not list(tmp_path.glob(".*.tmp"))
    conn = sqlite3.connect(store)
    try:
        (runs,) = conn.execute("SELECT COUNT(*) FROM scan_runs").fetchone()
    finally:
        conn.close()
    assert runs == 1


_GOLDEN_NOTES_REPORT = textwrap.dedent(
    """\
    # DataPrune Report — model.test.orders

    ## Guard Warnings

    - **cleanup_list**: cleanup list check has no source and adapter declares no cleanup_list capability — NOT APPLICABLE: nothing to check against
    - **column_kind**: dbt adapter does not expose column kind — NOT APPLICABLE: no native/derived distinction available; kind-aware warehouses will have it applied
    - **usage**: usage unknown for 1 columns (static-lineage source) — deferred to lineage/recency for REVIEW routing; sample: ok
    - **recency**: recency unknown for 1 column(s) (static-lineage source) — warned, continuing to lineage for REVIEW; sample: ok
    - **dbt_no_catalog**: No catalog.json alongside the manifest — only documented columns are scanned; undocumented columns are not scanned. Run &#96;dbt docs generate&#96; for a grounded scan.

    ## Funnel

    | Stage | Count | Sample |
    |---|---|---|
    | discovered | 1 | ok |
    | keep_alive_passed | 1 | ok |
    | cleanup_list_not_applicable | 1 | ok |
    | column_kind_not_applicable | 1 | ok |
    | usage_passed | 1 | ok |
    | recency_passed | 1 | ok |
    | lineage_passed | 1 | ok |
    | critical_passed | 1 | ok |
    | pii_passed | 1 | ok |
    | final_needs_review | 1 | ok |
    | final_prunable | 0 |  |

    ## Prunable Columns

    | Column | Queries | Age (days) | Type | Owner team | Downstream |
    |---|---|---|---|---|---|

    ## Needs Review (1)

    | Column | Queries | Age (days) | Type | Owner team | Reason |
    |---|---|---|---|---|---|
    | ok | unknown | unknown | unknown | unknown (not in config) | lineage: not read by any dbt model or exposure, check warehouse usage before removing |

    ## Evidence Cards (all review + first 50 others)

    ### ok — review
    - Table: model.test.orders
    - Queries: unknown, Age: unknown, Type: unknown
    - Owner team: unknown (not in config)
    - Downstream: none
    - Lineage status: PASS — not read by any dbt model or exposure, check warehouse usage before removing (continues toward pruning)
    - Keep-alive state: PASS — no keep-alive tag (continues toward pruning)
    - Decision: REVIEW — lineage guard sent this column for review: not read by any dbt model or exposure, check warehouse usage before removing
    - Guard checks (PASS means the column continues toward pruning):
      - [PASS] keep_alive: no keep-alive tag
      - [NOT APPLICABLE] cleanup_list: cleanup list check not applicable (no source)
      - [NOT APPLICABLE] column_kind: column kind unknown for all columns (adapter without native/derived) — allowed
      - [PASS] usage: usage unknown (static-lineage source) — deferred to lineage/recency, never prunable on usage alone
      - [PASS] recency: recency unknown (created_date missing) — warned, continuing to lineage for REVIEW
      - [PASS] lineage: not read by any dbt model or exposure, check warehouse usage before removing
      - [PASS] critical: not in protected list
      - [PASS] pii: no PII pattern matched


    ## Columns not in latest scan

    - gone not in latest scan (absent since run <RUN>) — approval and emit withheld until it reappears
    """
)


def test_rescan_report_with_notes_matches_golden(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    """Guard: the final report file is byte-identical, notes included.

    The expectation was generated on the pre-atomic tree; only the
    run id varies, so the test normalizes it away.
    """
    monkeypatch.chdir(tmp_path)
    _write_manifest(tmp_path, {"ok": "INT", "gone": "INT"})
    store = tmp_path / "store.db"
    report = tmp_path / "report.md"
    first = cli_runner.invoke(cli, _scan_args(tmp_path, store))
    assert first.exit_code == 0, first.output
    _write_manifest(tmp_path, {"ok": "INT"})
    second = cli_runner.invoke(cli, _scan_args(tmp_path, store, str(report)))
    assert second.exit_code == 0, second.output
    body = report.read_bytes()
    normalized = re.sub(rb"absent since run [0-9a-f]{32}", b"absent since run <RUN>", body)
    assert normalized == _GOLDEN_NOTES_REPORT.encode("utf-8")


class _FifoReader(threading.Thread):
    """Read a FIFO, holding the fd open across EOF until stopped."""

    def __init__(self, fifo: Path):
        super().__init__(daemon=True)
        self._fifo = fifo
        self.chunks: list[bytes] = []
        self.stop = threading.Event()

    def run(self) -> None:
        fd = os.open(self._fifo, os.O_RDONLY)
        try:
            while True:
                chunk = os.read(fd, 65536)
                if chunk:
                    self.chunks.append(chunk)
                    continue
                if self.stop.is_set():
                    return
                time.sleep(0.02)
        finally:
            os.close(fd)

    def data(self) -> bytes:
        return b"".join(self.chunks)


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs FIFO support")
def test_fifo_target_streams_report_then_notes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    """Guard: a FIFO target still gets the report, then the notes."""
    monkeypatch.chdir(tmp_path)
    _write_manifest(tmp_path, {"ok": "INT", "gone": "INT"})
    store = tmp_path / "store.db"
    first = cli_runner.invoke(cli, _scan_args(tmp_path, store))
    assert first.exit_code == 0, first.output
    _write_manifest(tmp_path, {"ok": "INT"})
    fifo = tmp_path / "report.md"
    os.mkfifo(fifo)
    reader = _FifoReader(fifo)
    reader.start()
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "dataprune", *_scan_args(tmp_path, store, str(fifo))],
            capture_output=True,
            cwd=tmp_path,
            env=_subprocess_env(),
            timeout=120,
        )
    finally:
        reader.stop.set()
        reader.join(timeout=10)
    assert proc.returncode == 0, proc.stderr
    data = reader.data()
    assert b"DataPrune Report" in data
    notes_at = data.index(b"## Columns not in latest scan")
    assert data.index(b"DataPrune Report") < notes_at
    assert b"gone not in latest scan" in data[notes_at:]
