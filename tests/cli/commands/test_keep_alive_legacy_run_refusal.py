# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Run records under an old spelling refuse; reopen retries the canonical spelling.

A run recorded under another spelling of a table — an alias, a
case variant — is refused at selection in emit, checklist, and
evidence reuse, with a re-scan under the canonical key. The
refusal never names the canonical key as something to retire:
running the printed commands leaves every canonical hold in
place, and emit then withholds. Reopen still reaches a stored
row through a short name: it tries the typed spelling first,
then the canonical one.
"""

from __future__ import annotations

import gzip
import json
import re
import shlex
import sqlite3
from datetime import date
from pathlib import Path

from store_harness import SqliteStore
from strict_cli_runner import StrictCliRunner

from dataprune.adapters import ADAPTER_REGISTRY
from dataprune.adapters.protocols import ColumnReport, Known, SchemaColumn
from dataprune.cli.app import cli
from dataprune.cli.config import (
    apply_lineage_guard_default,
    load_config_auto,
    resolve_adapter_options,
)
from dataprune.core.runs import compute_evidence_fingerprint, evidence_config_values

UID = "model.demo.orders"
COLUMN = "cold"


def _setup(tmp_path: Path) -> tuple[Path, Path]:
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "metadata": {
                    "dbt_schema_version": "https://schemas.getdbt.com/dbt/manifest/v12.json",
                    "adapter_type": "duckdb",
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


def _scan(cfg: Path, table: str, store: Path):
    return StrictCliRunner().invoke(
        cli,
        [
            "scan",
            "--adapter",
            "dbt",
            "--table",
            table,
            "--config",
            str(cfg),
            "--store",
            str(store),
            "--no-notify",
        ],
    )


def _rewrite_blob_table(blob: bytes, spelling: str, *, fingerprint: str | None = None) -> bytes:
    """A stored gzip-JSON blob with its table key rewritten."""
    data = json.loads(gzip.decompress(bytes(blob)).decode("utf-8"))
    data["table"] = spelling
    if fingerprint is not None and "evidence_fingerprint" in data:
        data["evidence_fingerprint"] = fingerprint
    return gzip.compress(json.dumps(data, sort_keys=True).encode("utf-8"))


def _rewrite_run_table(store: Path, spelling: str, *, cfg: Path | None = None) -> None:
    """Rewrite a real scan's run rows to a legacy spelling.

    Legacy state: the pre-upgrade scan recorded this run under
    an old spelling. The run row, its record payload, the
    evidence row, and its payload all move to the old spelling;
    the recommendations stay under the canonical key, as a
    legacy store would hold them. With a config, the run's
    evidence fingerprint is recomputed under the old spelling,
    as the legacy scan computed it: reuse compares the stored
    fingerprint against one computed from the run's own table.
    """
    fingerprint = None
    if cfg is not None:
        loaded, source = load_config_auto(str(cfg))
        loaded, _, _, _ = apply_lineage_guard_default(loaded, "dbt")
        resolved = resolve_adapter_options(
            "dbt", flags={}, cfg=loaded, config_label=str(cfg) or source
        )
        fingerprint = compute_evidence_fingerprint(
            adapter="dbt",
            table=spelling,
            adapter_options=resolved.fingerprint_values(),
            config_values=evidence_config_values(loaded.to_dict()),
        )
    # sqlite3's context manager commits but never closes: close explicitly.
    conn = sqlite3.connect(store)
    try:
        for blob, row_id in conn.execute(
            "SELECT record_gzip, seq FROM scan_runs WHERE table_name = ?", (UID,)
        ).fetchall():
            rewritten = _rewrite_blob_table(blob, spelling, fingerprint=fingerprint)
            if fingerprint is None:
                conn.execute(
                    "UPDATE scan_runs SET table_name = ?, record_gzip = ? WHERE seq = ?",
                    (spelling, rewritten, row_id),
                )
            else:
                conn.execute(
                    "UPDATE scan_runs SET table_name = ?, record_gzip = ?,"
                    " evidence_fingerprint = ? WHERE seq = ?",
                    (spelling, rewritten, fingerprint, row_id),
                )
        for blob, seq in conn.execute(
            "SELECT evidence_gzip, run_seq FROM scan_evidence WHERE table_name = ?", (UID,)
        ).fetchall():
            conn.execute(
                "UPDATE scan_evidence SET table_name = ?, evidence_gzip = ? WHERE run_seq = ?",
                (spelling, _rewrite_blob_table(blob, spelling), seq),
            )
        conn.commit()
    finally:
        conn.close()


def _emit(cfg: Path, store: Path, *, table: str | None = None):
    args = ["emit", "--format", "ddl", "--store", str(store)]
    if table is not None:
        args += ["--table", table]
    args += ["--config", str(cfg)]
    return StrictCliRunner().invoke(cli, args)


def test_emit_refuses_run_under_old_spelling(tmp_path: Path, monkeypatch) -> None:
    """Emit refuses a run recorded under an old spelling, with or without --table."""
    monkeypatch.chdir(tmp_path)
    cfg, store = _setup(tmp_path)
    assert _scan(cfg, UID, store).exit_code == 0
    _rewrite_run_table(store, "orders")
    refused = _emit(cfg, store, table="orders")
    assert refused.exit_code != 0, refused.output
    assert "old spelling" in refused.output.lower()
    assert "re-scan" in refused.output.lower()
    assert "DROP" not in refused.output
    refused = _emit(cfg, store)
    assert refused.exit_code != 0, refused.output
    assert "old spelling" in refused.output.lower()
    assert "DROP" not in refused.output


def test_checklist_refuses_run_under_old_spelling(tmp_path: Path, monkeypatch) -> None:
    """Checklist refuses a run recorded under an old spelling."""
    monkeypatch.chdir(tmp_path)
    cfg, store = _setup(tmp_path)
    assert _scan(cfg, UID, store).exit_code == 0
    _rewrite_run_table(store, "orders")
    refused = StrictCliRunner().invoke(
        cli,
        [
            "checklist",
            "--table",
            "orders",
            "--store",
            str(store),
            "--config",
            str(cfg),
        ],
    )
    assert refused.exit_code != 0, refused.output
    assert "old spelling" in refused.output.lower()


def test_evidence_refuses_run_under_old_spelling(tmp_path: Path, monkeypatch) -> None:
    """Evidence reuse refuses a run recorded under an old spelling."""
    monkeypatch.chdir(tmp_path)
    cfg, store = _setup(tmp_path)
    assert _scan(cfg, UID, store).exit_code == 0
    _rewrite_run_table(store, "orders", cfg=cfg)
    refused = StrictCliRunner().invoke(
        cli,
        [
            "evidence",
            "--table",
            "orders",
            "--store",
            str(store),
            "--config",
            str(cfg),
        ],
    )
    assert refused.exit_code != 0, refused.output
    assert "old spelling" in refused.output.lower()


def test_case_variant_run_refusal_never_retires_canonical(tmp_path: Path, monkeypatch) -> None:
    """A case-variant run refuses naming the canonical key; the printed re-scan keeps the hold."""
    monkeypatch.chdir(tmp_path)
    cfg, store = _setup(tmp_path)
    assert _scan(cfg, UID, store).exit_code == 0
    with SqliteStore(store) as db:
        db.decide("dbt", UID, COLUMN, actor="u", action="keep_alive", reason="hold")
    _rewrite_run_table(store, "MODEL.DEMO.ORDERS")
    refused = _emit(cfg, store, table="MODEL.DEMO.ORDERS")
    assert refused.exit_code != 0, refused.output
    assert UID in refused.output
    assert "DROP" not in refused.output
    # Run the printed re-scan command literally.
    match = re.search(r"`(dataprune scan[^`]*)`", refused.output)
    assert match is not None, refused.output
    parts = shlex.split(match.group(1))
    assert parts[0] == "dataprune"
    rescanned = StrictCliRunner().invoke(cli, parts[1:])
    assert rescanned.exit_code == 0, rescanned.output
    withheld = _emit(cfg, store, table=UID)
    assert withheld.exit_code == 0, withheld.output
    assert "DROP" not in withheld.output


def _hostile_adapter(hostile: str):
    """An adapter whose short name canonicalizes to ``hostile``."""

    class _PlugHostile:
        adapter_api_version = 1
        emit_dialect = "duckdb"
        declared_capabilities: dict[str, bool] = {
            "cleanup_list": False,
            "lineage": False,
        }

        def __init__(self, table_name="", **kwargs):
            self.table_name = table_name

        def get_all_columns(self, table):
            return [SchemaColumn(name=COLUMN, kind=Known("native"))]

        def get_column_usage(self, table, window_days):
            return [
                ColumnReport(
                    name=COLUMN,
                    table=table,
                    query_count=Known(0),
                    created_on=Known(date(2020, 1, 1)),
                )
            ]

        @classmethod
        def from_options(cls, options, table_name=""):
            return cls(table_name=table_name)

        @classmethod
        def canonical_table_offline(cls, table, options=None):
            return hostile if table == "orders" else table

    return _PlugHostile


def _refused_emit_with_hostile_canonical(tmp_path: Path, monkeypatch, hostile: str) -> str:
    """Emit output refusing a run under an old spelling of ``hostile``."""
    monkeypatch.setitem(ADAPTER_REGISTRY, "plughostile", _hostile_adapter(hostile))
    monkeypatch.chdir(tmp_path)
    cfg = tmp_path / "cfg.yml"
    cfg.write_text("adapter:\n  type: plughostile\n")
    store = tmp_path / "store.db"
    scanned = StrictCliRunner().invoke(
        cli,
        [
            "scan",
            "--adapter",
            "plughostile",
            "--table",
            "orders",
            "--config",
            str(cfg),
            "--store",
            str(store),
            "--no-notify",
            "--max-prune-fraction",
            "1.0",
        ],
    )
    assert scanned.exit_code == 0, scanned.output
    conn = sqlite3.connect(store)
    try:
        for blob, row_id in conn.execute(
            "SELECT record_gzip, seq FROM scan_runs WHERE table_name = ?", (hostile,)
        ).fetchall():
            conn.execute(
                "UPDATE scan_runs SET table_name = ?, record_gzip = ? WHERE seq = ?",
                ("orders", _rewrite_blob_table(blob, "orders"), row_id),
            )
        for blob, adapter in conn.execute(
            "SELECT evidence_gzip, adapter FROM scan_evidence WHERE table_name = ?", (hostile,)
        ).fetchall():
            conn.execute(
                "UPDATE scan_evidence SET table_name = ?, evidence_gzip = ? "
                "WHERE adapter = ? AND table_name = ?",
                ("orders", _rewrite_blob_table(blob, "orders"), adapter, hostile),
            )
        conn.commit()
    finally:
        conn.close()
    refused = StrictCliRunner().invoke(
        cli,
        [
            "emit",
            "--format",
            "ddl",
            "--table",
            "orders",
            "--store",
            str(store),
            "--config",
            str(cfg),
        ],
    )
    assert refused.exit_code != 0, refused.output
    assert "old spelling" in refused.output.lower()
    return refused.output


def test_rerun_hint_pastes_back_for_hostile_canonical_name(tmp_path: Path, monkeypatch) -> None:
    """The re-run hint pastes back to the exact argv for a hostile canonical name."""
    hostile = 'weird "tbl$ name'
    output = _refused_emit_with_hostile_canonical(tmp_path, monkeypatch, hostile)
    fragments = re.findall(r"`([^`]*)`", output)
    rerun = [fragment for fragment in fragments if fragment.startswith("--table")]
    assert len(rerun) == 1, output
    assert shlex.split(rerun[0]) == ["--table", hostile]


def test_rerun_hint_placeholders_hidden_canonical_name(tmp_path: Path, monkeypatch) -> None:
    """A hidden-character canonical name gets a placeholder plus the exact note."""
    hostile = "tab\u00a0le"
    output = _refused_emit_with_hostile_canonical(tmp_path, monkeypatch, hostile)
    fragments = re.findall(r"`([^`]*)`", output)
    rerun = [fragment for fragment in fragments if fragment.startswith("--table")]
    assert len(rerun) == 1, output
    assert shlex.split(rerun[0]) == ["--table", "<TABLE>"]
    assert "<TABLE>" in output
    assert "exact:" in output
    assert json.dumps(hostile, ensure_ascii=True) in output


def test_stale_run_hint_prints_exact_note_once(tmp_path: Path, monkeypatch) -> None:
    """A stale run's hint carries one exact note, after the last placeholder command."""
    monkeypatch.chdir(tmp_path)
    replacement = "model.demo.cur\u00a0rent"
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
                    },
                    replacement: {
                        "unique_id": replacement,
                        "name": "current",
                        "resource_type": "model",
                        "package_name": "demo",
                        "schema": "analytics",
                        "database": "prod",
                        "alias": "legacy",
                        "columns": {COLUMN: {"name": COLUMN}},
                        "depends_on": {"nodes": []},
                        "compiled_code": "select 1 as cold",
                    },
                },
                "child_map": {},
            }
        )
    )
    cfg = tmp_path / "cfg.yml"
    cfg.write_text(f"adapter:\n  type: dbt\n  manifest: {manifest}\n")
    store = tmp_path / "store.db"
    assert _scan(cfg, UID, store).exit_code == 0
    _rewrite_run_table(store, "model.demo.legacy")
    refused = _emit(cfg, store, table="model.demo.legacy")
    assert refused.exit_code != 0, refused.output
    assert "stale" in refused.output.lower()
    fragments = re.findall(r"`([^`]*)`", refused.output)
    rerun = [fragment for fragment in fragments if fragment.startswith("--table")]
    assert len(rerun) == 1, refused.output
    assert shlex.split(rerun[0]) == ["--table", "<TABLE>"]
    assert refused.output.count("(exact:") == 1, refused.output


class _PlugShort:
    """An adapter whose short table name canonicalizes to a longer one."""

    adapter_api_version = 1
    emit_dialect = "mysql"

    def __init__(self, table_name="", **kwargs):
        self.table_name = table_name

    def get_all_columns(self, table):
        return [SchemaColumn(name="cold", kind=Known("native"))]

    def get_column_usage(self, table, window_days):
        return [
            ColumnReport(
                name="cold", table=table, query_count=Known(0), created_on=Known(date(2020, 1, 1))
            )
        ]

    @classmethod
    def from_options(cls, options, table_name=""):
        return cls(table_name=table_name)

    @classmethod
    def canonical_table_offline(cls, table, options=None):
        return "db.schema.full" if table == "short" else table


def test_reopen_retries_canonical_spelling(tmp_path: Path, monkeypatch) -> None:
    """Reopen of a stored row through a short name finds it via the canonical spelling."""
    monkeypatch.setitem(ADAPTER_REGISTRY, "plugshort", _PlugShort)
    monkeypatch.chdir(tmp_path)
    store = tmp_path / "store.db"
    with SqliteStore(store) as db:
        db.record_observation(
            "plugshort", "db.schema.full", {COLUMN: "INT"}, schema_fingerprint="fp", run_id="run1"
        )
        db.decide("plugshort", "db.schema.full", COLUMN, actor="u", action="reject", reason="no")
    reopened = StrictCliRunner().invoke(
        cli,
        [
            "reopen",
            "--adapter",
            "plugshort",
            "--table",
            "short",
            "--column",
            COLUMN,
            "--reason",
            "retire",
            "--store",
            str(store),
        ],
    )
    assert reopened.exit_code == 0, reopened.output


def test_reopen_without_defaults_refuses_cleanly(tmp_path: Path, monkeypatch) -> None:
    """Reopen with no row and no database/schema default refuses without a traceback.

    The canonical retry cannot compute the canonical spelling
    without the defaults, so the typed spelling stands and the
    command reports that the table has no recommendation.
    """
    monkeypatch.chdir(tmp_path)
    store = tmp_path / "store.db"
    with SqliteStore(store):
        pass
    reopened = StrictCliRunner().invoke(
        cli,
        [
            "reopen",
            "--adapter",
            "snowflake",
            "--table",
            "WIDE_EVENTS",
            "--column",
            COLUMN,
            "--reason",
            "retire",
            "--store",
            str(store),
        ],
    )
    assert reopened.exit_code == 1, reopened.output
    assert "Traceback" not in reopened.output
    assert "No recommendation" in reopened.output


def test_decide_refuses_unknown_config_block_option(tmp_path: Path, monkeypatch) -> None:
    """Approve refuses an unknown adapter option in the config block, instead of ignoring it."""
    monkeypatch.chdir(tmp_path)
    cfg, store = _setup(tmp_path)
    assert _scan(cfg, UID, store).exit_code == 0
    bogus = tmp_path / "bogus.yml"
    bogus.write_text(
        f"adapter:\n  type: dbt\n  manifest: {tmp_path / 'manifest.json'}\n  bogus_opt: 1\n"
    )
    refused = StrictCliRunner().invoke(
        cli,
        [
            "approve",
            "--table",
            UID,
            "--column",
            COLUMN,
            "--reason",
            "ok",
            "--store",
            str(store),
            "--config",
            str(bogus),
        ],
    )
    assert refused.exit_code != 0, refused.output
    assert "Unknown dbt option(s)" in refused.output
    assert "bogus_opt" in refused.output


def test_decide_refuses_unknown_flag_option(tmp_path: Path, monkeypatch) -> None:
    """Approve refuses an unknown adapter option passed as a flag."""
    monkeypatch.chdir(tmp_path)
    store = tmp_path / "store.db"
    refused = StrictCliRunner().invoke(
        cli,
        [
            "approve",
            "--adapter",
            "duckdb",
            "--adapter-option",
            "bogus_opt=x",
            "--table",
            "t",
            "--column",
            COLUMN,
            "--reason",
            "ok",
            "--store",
            str(store),
        ],
    )
    assert refused.exit_code == 2, refused.output
    assert "bogus_opt" in refused.output
