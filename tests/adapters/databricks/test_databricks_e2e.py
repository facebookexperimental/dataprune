# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""End-to-end CLI subprocess against a fake ``databricks.sql`` module.

The real dataprune CLI runs as a subprocess (scan, approve, emit) with
a generated ``databricks`` package shim on the child's PYTHONPATH: the
shim's ``sql`` module answers every adapter query from the recorded
demo fixtures, while ``sdk`` still resolves to the real package so the
SDK Config construction works. The fake host has no TLS endpoint, so
the child sets an HTTPS proxy to take the documented proxy-skip path
(the fake connector never touches the network).
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
from helpers import TESTS_DIR

TABLE = "dataprune_demo.demo.wide_events"
APPROVED_COLUMN = "unused_notes"

# The 12 demo columns with recorded reads (reads-per-column fixture);
# the other 28 read zero.
READ_COLUMNS = {
    "channel",
    "customer_name",
    "discount_rate",
    "order_date",
    "order_status",
    "order_total",
    "payment_method",
    "product_name",
    "quantity",
    "region",
    "shipping_city",
    "unit_price",
}

_SHIM_INIT = """# Generated shim: databricks.sql -> the fake connector; sdk -> the real package.
__path__.append({real_dir!r})
"""

_SHIM_SQL = """# Generated fake connector: answers the adapter's SQL from recorded fixtures.
# Routing is by exact template: an unknown statement raises, so the test
# cannot pass on a silently wrong query.
import datetime as _dt
import os as _os

from databricks_canned import fixture_rows
from dataprune.adapters.databricks.statements import (
    COLUMNS_SQL,
    COVERAGE_SQL,
    IDENTITY_SQL,
    LINEAGE_CATALOG_VIEWS_SQL,
    LINEAGE_CONSUMERS_SQL,
    LINEAGE_VIEW_EVENTS_SQL,
    RECENCY_SQL,
    SHARE_MEMBERSHIP_SQL,
    TABLE_META_SQL,
    USAGE_READ_EVENTS_SQL,
    USAGE_READS_SQL,
    USE_SHARE_PROOF_SQL,
    WAREHOUSE_CLOCK_SQL,
)
from dataprune.core import clock as _product_clock

_LOG = _os.environ.get("FAKE_DBX_LOG", "")

IDENTITY_ROW = ("scan-principal", "dataprune_demo", "demo")


def _norm(sql):
    return " ".join(sql.strip().split())


_ROUTES = {
    _norm(IDENTITY_SQL): lambda: [IDENTITY_ROW],
    _norm(TABLE_META_SQL): lambda: fixture_rows("table-meta-demo.json"),
    _norm(COLUMNS_SQL): lambda: fixture_rows("columns-demo.json"),
    _norm(RECENCY_SQL): lambda: fixture_rows("recency-demo.json"),
    _norm(COVERAGE_SQL): lambda: fixture_rows("coverage-covered.json"),
    _norm(USE_SHARE_PROOF_SQL): lambda: fixture_rows("share-proof.json"),
    _norm(SHARE_MEMBERSHIP_SQL): lambda: fixture_rows("share-membership-none.json"),
    _norm(USAGE_READS_SQL): lambda: fixture_rows("reads-per-column.json"),
    _norm(USAGE_READ_EVENTS_SQL): lambda: fixture_rows("read-events.json"),
    _norm(LINEAGE_CONSUMERS_SQL): lambda: fixture_rows("lineage-targets-empty.json"),
    _norm(LINEAGE_CATALOG_VIEWS_SQL): lambda: fixture_rows("lineage-views.json"),
    _norm(LINEAGE_VIEW_EVENTS_SQL): lambda: fixture_rows("lineage-view-events.json"),
    _norm(WAREHOUSE_CLOCK_SQL): lambda: [
        (int(_product_clock.datetime.now(_dt.UTC).timestamp() * 1_000_000),)
    ],
}


def _dispatch(sql):
    timeout_marker = _os.environ.get("FAKE_DBX_TIMEOUT_SQL", "")
    if timeout_marker and timeout_marker in sql:
        raise RuntimeError("Statement has timed out after 1 seconds.")
    if sql.upper().startswith("SET STATEMENT_TIMEOUT"):
        return []
    route = _ROUTES.get(_norm(sql))
    if route is None:
        raise AssertionError(f"fake connector: unexpected SQL: {sql[:200]}")
    return route()


class FakeCursor:
    def __init__(self, connection):
        self._connection = connection
        self.description = []
        self._rows = []

    def execute(self, sql, params=None):
        self._connection.executed.append(sql)
        if _LOG:
            with open(_LOG, "a", encoding="utf-8") as handle:
                handle.write(sql + "\\n")
        self._rows = _dispatch(sql)
        self.description = [("col",)] * (len(self._rows[0]) if self._rows else 1)
        return self

    def fetchall(self):
        return list(self._rows)

    def close(self):
        pass


class FakeConnection:
    def __init__(self):
        self.executed = []
        self.closed = False

    def cursor(self):
        return FakeCursor(self)

    def close(self):
        self.closed = True


class _FakeRequestError(Exception):
    # Connect-time error carrying the recorded request context.

    def __init__(self, message, context):
        super().__init__(message)
        self.context = context


def connect(**kwargs):
    if _os.environ.get("FAKE_DBX_CONNECT_ERROR"):
        raise _FakeRequestError(
            "Error during request to server. invalid_client: Client authentication failed",
            {"method": "OpenSession", "http-code": None, "error-message": ""},
        )
    return FakeConnection()
"""


def _child_env(shim_dir: Path, root: Path, tmp_path: Path) -> dict[str, str]:
    """Child env: shim first, no real Databricks credentials, proxy-skip TLS."""
    env = dict(os.environ)
    for key in list(env):
        if key.startswith("DATABRICKS_"):
            del env[key]
    env["PYTHONPATH"] = os.pathsep.join(
        [str(shim_dir), str(root / "tests"), str(root / "src"), str(root)]
    )
    env["DATABRICKS_SERVER_HOSTNAME"] = "fake.cloud.databricks.com"
    env["DATABRICKS_HTTP_PATH"] = "/sql/1.0/warehouses/fake-warehouse-1"
    env["DATABRICKS_TOKEN"] = "fake-token"
    env["FAKE_DBX_LOG"] = str(tmp_path / "sql.log")
    # The fake host has no TLS endpoint: take the documented proxy-skip
    # path. The fake connector never touches the network.
    env["https_proxy"] = "http://127.0.0.1:9"
    env["HTTPS_PROXY"] = "http://127.0.0.1:9"
    env["no_proxy"] = ""
    env["NO_PROXY"] = ""
    return env


def run_cli_subprocess(
    tmp_path: Path, env: dict[str, str], *args: str
) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "dataprune", *args],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )


def _setup_e2e(tmp_path: Path, *, extra_env: dict[str, str] | None = None):
    """Shim + config + env for one CLI-subprocess E2E run."""
    pytest.importorskip("databricks.sql")
    pytest.importorskip("databricks.sdk")
    import databricks
    import yaml

    root = TESTS_DIR.parent
    real_dir = str(Path(databricks.__file__).parent)
    shim_dir = tmp_path / "shim"
    package_dir = shim_dir / "databricks"
    package_dir.mkdir(parents=True)
    (package_dir / "__init__.py").write_text(_SHIM_INIT.format(real_dir=real_dir), encoding="utf-8")
    (package_dir / "sql.py").write_text(_SHIM_SQL, encoding="utf-8")
    cfg = tmp_path / "dataprune.yml"
    cfg.write_text(
        yaml.safe_dump(
            {
                "adapter": {"type": "databricks"},
                "tables": [{"name": TABLE}],
                "usage_guard": {"window_days": 7},
                "recency_guard": {"min_age_days": 3},
            }
        ),
        encoding="utf-8",
    )
    env = _child_env(shim_dir, root, tmp_path)
    if extra_env:
        env.update(extra_env)
    return env, cfg, tmp_path / "rec.db"


def test_e2e_scan_review_approve_emit(tmp_path: Path):
    from store_harness import SqliteStore

    env, cfg, store_path = _setup_e2e(tmp_path)

    scan = run_cli_subprocess(
        tmp_path, env, "scan", "--config", str(cfg), "--store", str(store_path), "--no-notify"
    )
    assert scan.returncode == 0, scan.stdout + scan.stderr
    assert "filter-only and join-key" in scan.stdout + scan.stderr
    # The fake connector, not the real one, served the CLI queries.
    assert (tmp_path / "sql.log").exists()
    assert "SELECT" in (tmp_path / "sql.log").read_text(encoding="utf-8")

    from databricks_canned import fixture_rows

    from dataprune.core.models import Verdict

    store = SqliteStore(store_path, read_only=True)
    try:
        stored = store.latest_run("databricks", TABLE)
        evidence = store.evidence_for_run(stored) if stored is not None else None
    finally:
        store.close()
    assert stored is not None and evidence is not None
    record = stored.record
    payload = evidence.payload
    # Per-column verdicts, not just totals: the exact REVIEW set pins
    # that no column was kept (or pruned) for the wrong reason. Kept
    # lives in the payload, not the run record.
    assert record.prunable == []
    assert sorted(payload.kept) == sorted(READ_COLUMNS)
    cards = {card.column.name: card.verdict for card in payload.evidence_cards}
    all_columns = [row[0] for row in fixture_rows("columns-demo.json")]
    assert sorted(cards) == sorted(all_columns)
    for name, verdict in cards.items():
        assert verdict == (Verdict.KEEP if name in READ_COLUMNS else Verdict.REVIEW)
    assert sorted(record.needs_review) == sorted(set(all_columns) - READ_COLUMNS)
    assert APPROVED_COLUMN in record.needs_review

    # Every expected statement template actually executed.
    from dataprune.adapters.databricks.statements import (
        COLUMNS_SQL,
        COVERAGE_SQL,
        IDENTITY_SQL,
        LINEAGE_CATALOG_VIEWS_SQL,
        LINEAGE_CONSUMERS_SQL,
        LINEAGE_VIEW_EVENTS_SQL,
        RECENCY_SQL,
        SHARE_MEMBERSHIP_SQL,
        TABLE_META_SQL,
        USAGE_READ_EVENTS_SQL,
        USAGE_READS_SQL,
        USE_SHARE_PROOF_SQL,
        WAREHOUSE_CLOCK_SQL,
    )

    executed = {
        " ".join(line.strip().split())
        for line in (tmp_path / "sql.log").read_text(encoding="utf-8").splitlines()
    }
    for template in (
        IDENTITY_SQL,
        WAREHOUSE_CLOCK_SQL,
        TABLE_META_SQL,
        COLUMNS_SQL,
        RECENCY_SQL,
        COVERAGE_SQL,
        USE_SHARE_PROOF_SQL,
        SHARE_MEMBERSHIP_SQL,
        USAGE_READS_SQL,
        USAGE_READ_EVENTS_SQL,
        LINEAGE_CONSUMERS_SQL,
        LINEAGE_CATALOG_VIEWS_SQL,
    ):
        assert " ".join(template.strip().split()) in executed
    # The view-events query runs only for definition-less views; the
    # demo catalog's one view has a readable definition, so it stays
    # unexecuted.
    assert " ".join(LINEAGE_VIEW_EVENTS_SQL.strip().split()) not in executed
    assert any(
        line.startswith("SET STATEMENT_TIMEOUT")
        for line in (tmp_path / "sql.log").read_text(encoding="utf-8").splitlines()
    )

    approve = run_cli_subprocess(
        tmp_path,
        env,
        "approve",
        "--table",
        TABLE,
        "--column",
        APPROVED_COLUMN,
        "--adapter",
        "databricks",
        "--reason",
        "test approval",
        "--store",
        str(store_path),
    )
    assert approve.returncode == 0, approve.stdout + approve.stderr

    emit = run_cli_subprocess(tmp_path, env, "emit", "--format", "ddl", "--store", str(store_path))
    assert emit.returncode == 0, emit.stdout + emit.stderr
    assert emit.stdout.count("ALTER TABLE") == 1
    assert (
        "ALTER TABLE `dataprune_demo`.`demo`.`wide_events` "
        "DROP COLUMN `unused_notes`" in emit.stdout
    )
    assert "delta.columnMapping.mode = 'name'" in emit.stdout
    assert "REORG TABLE" in emit.stdout
    assert "projection reads only" in emit.stdout


def test_e2e_keep_alive_hold(tmp_path: Path):
    """A store keep-alive hold keeps its REVIEW column: 27 REVIEW, 13 KEEP."""
    from store_harness import SqliteStore

    env, cfg, store_path = _setup_e2e(tmp_path)
    first = run_cli_subprocess(
        tmp_path,
        env,
        "scan",
        "--config",
        str(cfg),
        "--store",
        str(store_path),
        "--no-notify",
    )
    assert first.returncode == 0, first.stdout + first.stderr
    keep = run_cli_subprocess(
        tmp_path,
        env,
        "hold",
        "add",
        "--table",
        TABLE,
        "--column",
        "unused_score",
        "--reason",
        "test hold",
        "--store",
        str(store_path),
    )
    assert keep.returncode == 0, keep.stdout + keep.stderr
    scan = run_cli_subprocess(
        tmp_path,
        env,
        "scan",
        "--config",
        str(cfg),
        "--store",
        str(store_path),
        "--no-notify",
    )
    assert scan.returncode == 0, scan.stdout + scan.stderr
    store = SqliteStore(store_path, read_only=True)
    try:
        stored = store.latest_run("databricks", TABLE)
        evidence = store.evidence_for_run(stored) if stored is not None else None
    finally:
        store.close()
    assert stored is not None and evidence is not None
    record = stored.record
    assert record.prunable == []
    assert sorted(evidence.payload.kept) == sorted([*READ_COLUMNS, "unused_score"])
    assert len(record.needs_review) == 27
    assert "unused_score" not in record.needs_review
    assert any(
        kept_on_request.name == "unused_score" and kept_on_request.source == "keep-alive"
        for kept_on_request in record.kept_on_request
    )


def test_e2e_bad_credential(tmp_path: Path):
    """A bad credential exits 1 with the auth remedy, no traceback, no secret."""
    env, cfg, store_path = _setup_e2e(tmp_path, extra_env={"FAKE_DBX_CONNECT_ERROR": "1"})
    scan = run_cli_subprocess(
        tmp_path, env, "scan", "--config", str(cfg), "--store", str(store_path), "--no-notify"
    )
    combined = scan.stdout + scan.stderr
    assert scan.returncode == 1, combined
    assert "Traceback" not in combined
    assert "fake-token" not in combined
    assert "fake.cloud.databricks.com" not in combined
    assert "authentication failed" in combined


def test_e2e_statement_timeout(tmp_path: Path):
    """A statement timeout exits 1 with the remedy; columns stay kept."""
    from databricks_canned import fixture_rows

    env, cfg, store_path = _setup_e2e(tmp_path, extra_env={"FAKE_DBX_TIMEOUT_SQL": "count_if"})
    scan = run_cli_subprocess(
        tmp_path, env, "scan", "--config", str(cfg), "--store", str(store_path), "--no-notify"
    )
    combined = scan.stdout + scan.stderr
    assert scan.returncode == 1, combined
    assert "Traceback" not in combined
    assert "timed out" in combined
    from store_harness import SqliteStore

    store = SqliteStore(store_path, read_only=True)
    try:
        stored = store.latest_run("databricks", TABLE)
        evidence = store.evidence_for_run(stored) if stored is not None else None
    finally:
        store.close()
    assert stored is not None and evidence is not None
    all_columns = [row[0] for row in fixture_rows("columns-demo.json")]
    assert sorted(evidence.payload.kept) == sorted(all_columns)
    assert stored.record.prunable == []
    assert stored.record.needs_review == []
