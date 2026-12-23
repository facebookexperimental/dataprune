# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Without a manifest, only decisions that could be this table's refuse.

A rejection recorded for an unrelated model cannot be this
table's old spelling, so emit and checklist proceed without
a manifest. The refusal stays broad when the canonical
table's own rows carry no relation to match against: then
nothing distinguishes an unrelated key from a renamed
model's, and the run fails closed.
"""

from __future__ import annotations

import json
from pathlib import Path

from store_harness import SqliteStore

from dataprune.cli.app import cli
from dataprune.cli.commands._old_spellings import check_old_decision_rows
from dataprune.core.keep_alive.holds import SpellingSet
from dataprune.core.recommendations import (
    DecisionAction,
    DecisionEvent,
    Recommendation,
    RecommendationState,
)

UID = "model.demo.orders"
OTHER = "model.demo.customers"
COLUMN = "cold"


def _node(uid: str, name: str, columns: dict[str, dict[str, str]]) -> dict:
    return {
        "unique_id": uid,
        "name": name,
        "resource_type": "model",
        "package_name": "demo",
        "schema": "analytics",
        "database": "prod",
        "alias": name,
        "columns": columns,
        "depends_on": {"nodes": []},
        "compiled_code": "select 1 as cold",
    }


def _setup(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    proj = tmp_path / "proj"
    proj.mkdir()
    manifest = proj / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "metadata": {
                    "dbt_schema_version": "https://schemas.getdbt.com/dbt/manifest/v12.json",
                    "adapter_type": "duckdb",
                },
                "nodes": {
                    UID: _node(UID, "orders", {COLUMN: {"name": COLUMN}, "warm": {"name": "warm"}}),
                    OTHER: _node(OTHER, "customers", {COLUMN: {"name": COLUMN}}),
                },
                "child_map": {},
            }
        ),
        encoding="utf-8",
    )
    cfg = proj / "cfg.yml"
    cfg.write_text(f"adapter:\n  type: dbt\n  manifest: {manifest}\n", encoding="utf-8")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    return cfg, tmp_path / "store.db", elsewhere


def test_other_model_rejection_does_not_block_emit_or_checklist(
    tmp_path: Path, monkeypatch, cli_runner
) -> None:
    """An unrelated model's rejection is not this table's old spelling."""
    cfg, store, elsewhere = _setup(tmp_path)
    monkeypatch.chdir(tmp_path / "proj")
    scanned = cli_runner.invoke(
        cli,
        [
            "scan",
            "--adapter",
            "dbt",
            "--table",
            UID,
            "--no-notify",
            "--max-prune-fraction",
            "1.0",
            "--config",
            str(cfg),
            "--store",
            str(store),
        ],
    )
    assert scanned.exit_code == 0, scanned.stdout + scanned.stderr
    approved = cli_runner.invoke(
        cli,
        [
            "approve",
            "--adapter",
            "dbt",
            "--table",
            UID,
            "--column",
            COLUMN,
            "--reason",
            "unused",
            "--config",
            str(cfg),
            "--store",
            str(store),
        ],
    )
    assert approved.exit_code == 0, approved.stdout + approved.stderr
    with SqliteStore(store) as db:
        db.propose("dbt", OTHER, COLUMN, schema_fingerprint="fp", run_id="old", verdict="prune")
        db.decide(
            "dbt",
            OTHER,
            COLUMN,
            actor="x",
            action="reject",
            reason="other model snooze",
            expires_at="2099-01-01",
        )
    monkeypatch.chdir(elsewhere)
    common = ["--store", str(store)]
    emitted = cli_runner.invoke(cli, ["emit", "--format", "ddl", *common])
    assert emitted.exit_code == 0, emitted.stdout + emitted.stderr
    assert "DROP" in emitted.stdout
    checked = cli_runner.invoke(cli, ["checklist", *common])
    assert checked.exit_code == 0, checked.stdout + checked.stderr


def _row(table: str, relation: str | None) -> Recommendation:
    return Recommendation(
        id=f"row-{table}",
        adapter="dbt",
        table=table,
        column=COLUMN,
        schema_fingerprint="fp",
        generation=0,
        state=RecommendationState.REJECTED,
        run_id="run1",
        relation_name=relation,
        events=[
            DecisionEvent(
                recommendation_id=f"row-{table}",
                actor="reviewer",
                recorded_at="2026-01-01T00:00:00Z",
                action=DecisionAction.REJECT,
                new_state=RecommendationState.REJECTED,
                reason="snooze",
                expires_at="2099-01-01",
            )
        ],
    )


class _Service:
    """Recommendation service over fixed rows, by table."""

    def __init__(self, rows_by_table: dict[str, list[Recommendation]]) -> None:
        self._rows = rows_by_table

    def recommendation_tables(self, *, adapter: str | None) -> list[str]:
        return list(self._rows)

    def list(self, *, adapter: str | None, table: str) -> list[Recommendation]:
        return list(self._rows.get(table, []))


def _check(canonical_relation: str | None) -> str | None:
    spelling_set = SpellingSet(
        {UID}, adapter_name="dbt", unclassifiable_reason="manifest is required"
    )
    service = _Service(
        {
            UID: [_row(UID, canonical_relation)],
            OTHER: [_row(OTHER, "prod.analytics.customers")],
        }
    )
    return check_old_decision_rows(
        "dbt",
        UID,
        spelling_set=spelling_set,
        recommendations=service,
        require_manifest=True,
        options={},
    )


def test_unrelated_decision_clears_when_relation_is_known() -> None:
    """With the canonical relation known, a foreign key does not refuse."""
    assert _check("prod.analytics.orders") is None


def test_refusal_stays_broad_when_canonical_row_has_no_relation() -> None:
    """No relation to match against: any foreign decision still refuses."""
    message = _check(None)
    assert message is not None
    assert "without a manifest" in message
