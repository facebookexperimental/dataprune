# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""A rekey merge reports carried EMIT and hold events by their original time.

The merge re-appends carried events stamped now; the removal report,
the re-emit note and the already-emitted warning all read the
original placement instead.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from helpers import deny_notify
from outcomes import assert_ok
from store_harness import SqliteStore

from dataprune.cli.app import cli
from dataprune.cli.commands._emit_context import _emitted_info
from dataprune.core.emit.withheld import _emitted_comment_texts

OLD = "model.demo.old"
NEW = "model.demo.new"
COLUMN = "cold"
PAST = "2020-01-02T03:04:05+00:00"
PAST_DATE = "2020-01-02"
LATER_PAST = "2020-06-07T08:09:10+00:00"
RUN_EMIT = "run-emit-1"


def _setup(tmp_path: Path) -> tuple[Path, Path]:
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "metadata": {
                    "dbt_schema_version": "https://schemas.getdbt.com/dbt/manifest/v12.json"
                },
                "nodes": {
                    NEW: {
                        "unique_id": NEW,
                        "name": "new",
                        "resource_type": "model",
                        "package_name": "demo",
                        "schema": "analytics",
                        "database": "prod",
                        "alias": "orders",
                        "columns": {COLUMN: {"name": COLUMN}},
                        "depends_on": {"nodes": []},
                        "compiled_code": "select 1",
                    }
                },
                "child_map": {},
            }
        ),
        encoding="utf-8",
    )
    cfg = tmp_path / "cfg.yml"
    cfg.write_text(f"adapter:\n  type: dbt\n  manifest: {manifest}\n", encoding="utf-8")
    return cfg, tmp_path / "store.db"


def _seed_old(store: Path, *decisions, relation: str = "db.sch.a") -> None:
    with SqliteStore(store) as db:
        db.propose(
            "dbt", OLD, COLUMN, schema_fingerprint="fp", run_id="run1", relation_name=relation
        )
        for action, extra in decisions:
            db.decide("dbt", OLD, COLUMN, actor="u", action=action, reason="legacy", **extra)


def _seed_new(store: Path, relation: str) -> None:
    with SqliteStore(store) as db:
        db.propose(
            "dbt", NEW, COLUMN, schema_fingerprint="fp", run_id="run1", relation_name=relation
        )


def _backdate_old(store: Path, stamp: str) -> None:
    conn = sqlite3.connect(store)
    try:
        conn.execute(
            "UPDATE decision_events SET recorded_at = ? WHERE recommendation_id IN "
            "(SELECT id FROM recommendations WHERE adapter = 'dbt' AND table_name = ?)",
            (stamp, OLD),
        )
        conn.commit()
    finally:
        conn.close()


def _rekey(cli_runner, cfg: Path, store: Path):
    return cli_runner.invoke(
        cli,
        [
            "hold",
            "rekey",
            "--config",
            str(cfg),
            "--adapter",
            "dbt",
            "--from",
            OLD,
            "--to",
            NEW,
            "--store",
            str(store),
            "--actor",
            "op",
        ],
    )


def _merge_emit_store(tmp_path: Path, monkeypatch, cli_runner, emit_reason: str = "legacy"):
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    cfg, store = _setup(tmp_path)
    _seed_old(store, ("approve", {"force": True}), ("emit", {}), relation="db.sch.a")
    conn = sqlite3.connect(store)
    try:
        conn.execute(
            "UPDATE decision_events SET recorded_at = ?, reason = ? "
            "WHERE action = 'emit' AND recommendation_id IN "
            "(SELECT id FROM recommendations WHERE adapter = 'dbt' AND table_name = ?)",
            (PAST, emit_reason, OLD),
        )
        conn.execute(
            "UPDATE decision_events SET recorded_at = ? "
            "WHERE action != 'emit' AND recommendation_id IN "
            "(SELECT id FROM recommendations WHERE adapter = 'dbt' AND table_name = ?)",
            (PAST, OLD),
        )
        conn.commit()
    finally:
        conn.close()
    _seed_new(store, "db.sch.a")
    result = _rekey(cli_runner, cfg, store)
    assert_ok(result)
    return cfg, store


def _report(cli_runner, store: Path, *extra: str) -> dict:
    result = cli_runner.invoke(cli, ["removal-report", "--store", str(store), "--json", *extra])
    assert_ok(result)
    return json.loads(result.stdout)


def test_merged_emit_reports_original_time(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """A merged emitted row dates by the original EMIT, in and out of a window."""
    _, store = _merge_emit_store(tmp_path, monkeypatch, cli_runner)
    report = _report(cli_runner, store)
    (row,) = [r for r in report["rows"] if r["column"] == COLUMN]
    assert row["bucket"] == "emitted_not_rescanned"
    assert row["emitted_at"] == PAST
    assert row["since"] == PAST
    windowed = _report(cli_runner, store, "--until", "2021-01-01")
    assert [r["column"] for r in windowed["rows"]] == [COLUMN]


def test_merged_hold_bucket_uses_earliest_original_time(
    tmp_path: Path, monkeypatch, cli_runner
) -> None:
    """A merged hold dates by the earlier original placement of its run."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    cfg, store = _setup(tmp_path)
    _seed_old(
        store,
        ("keep_alive", {"expires_at": "2099-06-01"}),
        ("keep_alive", {"expires_at": "2099-01-01"}),
    )
    conn = sqlite3.connect(store)
    try:
        seqs = [
            row[0]
            for row in conn.execute(
                "SELECT seq FROM decision_events WHERE action = 'keep_alive' "
                "AND recommendation_id IN (SELECT id FROM recommendations "
                "WHERE adapter = 'dbt' AND table_name = ?) ORDER BY seq",
                (OLD,),
            ).fetchall()
        ]
        assert len(seqs) == 2
        conn.execute("UPDATE decision_events SET recorded_at = ? WHERE seq = ?", (PAST, seqs[0]))
        conn.execute(
            "UPDATE decision_events SET recorded_at = ? WHERE seq = ?", (LATER_PAST, seqs[1])
        )
        conn.commit()
    finally:
        conn.close()
    _seed_new(store, "db.sch.b")
    assert_ok(_rekey(cli_runner, cfg, store))
    report = _report(cli_runner, store)
    (row,) = [r for r in report["rows"] if r["column"] == COLUMN]
    assert row["bucket"] == "held"
    assert row["since"] == PAST


def test_reemit_note_after_merge_names_original(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """The re-emit note after a merge shows the original date and emitter."""
    _, store = _merge_emit_store(tmp_path, monkeypatch, cli_runner)
    with SqliteStore(store, read_only=True) as db:
        info = _emitted_info(db, "dbt", NEW)
    assert info == {COLUMN: (PAST_DATE, "u")}
    (text,) = _emitted_comment_texts([COLUMN], info, table=NEW)
    assert f"Already emitted ({PAST_DATE} UTC by u)" in text


def test_already_emitted_warning_after_merge_names_original(
    tmp_path: Path, monkeypatch, cli_runner
) -> None:
    """The already-emitted warning after a merge shows the original time and run."""
    cfg, store = _merge_emit_store(
        tmp_path, monkeypatch, cli_runner, emit_reason=f"emitted ddl for run {RUN_EMIT}"
    )
    result = cli_runner.invoke(
        cli,
        [
            "hold",
            "add",
            "--table",
            NEW,
            "--column",
            COLUMN,
            "--reason",
            "another",
            "--adapter",
            "dbt",
            "--config",
            str(cfg),
            "--store",
            str(store),
        ],
    )
    assert result.exit_code == 1
    assert f"already emitted at {PAST}" in result.stderr
    assert f"(run {RUN_EMIT})" in result.stderr
