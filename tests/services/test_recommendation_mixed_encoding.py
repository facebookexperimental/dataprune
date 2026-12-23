# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""A store written before the id escaping stays fully usable.

Rows whose names contain ``|`` may sit in a store under the
plain-join id. Lookups key on ``(adapter, table, column)`` and
updates key on the stored id, so those rows are still found,
decided and re-scanned; only a newly inserted row computes an
id, and it computes the escaped one.
"""

from __future__ import annotations

import hashlib
import sqlite3
from pathlib import Path

from store_harness import SqliteStore

from dataprune.core.recommendations import (
    DecisionAction,
    RecommendationState,
    recommendation_id_for,
)

ADAPTER = "snowflake"
TABLE = "a|b"
OTHER_TABLE = "a"
OTHER_COLUMN = "b|c"
FP = "fp"


def _plain_id(table: str, column: str, generation: int) -> str:
    """The unescaped join an older store wrote for this identity."""
    digest = hashlib.sha256(
        "|".join([ADAPTER, table, column, FP, str(generation)]).encode()
    ).hexdigest()[:16]
    return f"rec_{digest}"


def _rewrite_ids_to_plain_join(store: Path) -> None:
    """Store the seeded rows under their plain-join ids, as an older build did."""
    connection = sqlite3.connect(store)
    try:
        rows = connection.execute(
            "SELECT id, table_name, column_name, generation FROM recommendations"
        ).fetchall()
        for rec_id, table, column, generation in rows:
            plain = _plain_id(table, column, generation)
            connection.execute(
                "UPDATE decision_events SET recommendation_id = ? WHERE recommendation_id = ?",
                (plain, rec_id),
            )
            connection.execute("UPDATE recommendations SET id = ? WHERE id = ?", (plain, rec_id))
        connection.commit()
    finally:
        connection.close()


def test_plain_join_row_is_found_decided_rescanned_and_regenerated(tmp_path: Path) -> None:
    """A `|` table stored under the plain-join id works through its whole life."""
    store = tmp_path / "store.db"
    with SqliteStore(store) as db:
        db.record_observation(
            ADAPTER, TABLE, {"c": "INT", "d": "INT"}, schema_fingerprint=FP, run_id="run1"
        )
    _rewrite_ids_to_plain_join(store)

    with SqliteStore(store) as db:
        found = db.get(ADAPTER, TABLE, "c")
        assert found is not None
        assert found.id == _plain_id(TABLE, "c", 0)
        assert found.state == RecommendationState.PROPOSED

        approved = db.decide(
            ADAPTER, TABLE, "c", actor="u", action=DecisionAction.APPROVE, reason="ok"
        )
        assert approved.id == _plain_id(TABLE, "c", 0)
        assert approved.state == RecommendationState.APPROVED
        kept = db.decide(
            ADAPTER, TABLE, "d", actor="u", action=DecisionAction.KEEP_ALIVE, reason="needed"
        )
        assert kept.id == _plain_id(TABLE, "d", 0)
        assert kept.state == RecommendationState.REJECTED

        rescanned = db.record_observation(
            ADAPTER, TABLE, {"c": "INT", "d": "INT"}, schema_fingerprint=FP, run_id="run2"
        )
        assert {row.id for row in rescanned} == {_plain_id(TABLE, "c", 0), _plain_id(TABLE, "d", 0)}
        assert db.get(ADAPTER, TABLE, "c").state == RecommendationState.APPROVED

        db.record_observation(ADAPTER, TABLE, {"d": "INT"}, schema_fingerprint="fp2", run_id="run3")
        regenerated = db.record_observation(
            ADAPTER, TABLE, {"c": "INT", "d": "INT"}, schema_fingerprint="fp2", run_id="run4"
        )
        new_c = next(row for row in regenerated if row.column == "c")
        assert new_c.generation == 1
        assert new_c.id == recommendation_id_for(ADAPTER, TABLE, "c", "fp2", 1)
        assert new_c.state == RecommendationState.PROPOSED
        assert db.get(ADAPTER, TABLE, "c").id == new_c.id


def test_colliding_identity_inserts_beside_plain_join_row(tmp_path: Path) -> None:
    """('a', 'b|c') inserts cleanly beside ('a|b', 'c') stored the plain way."""
    store = tmp_path / "store.db"
    with SqliteStore(store) as db:
        db.record_observation(ADAPTER, TABLE, {"c": "INT"}, schema_fingerprint=FP, run_id="run1")
    _rewrite_ids_to_plain_join(store)

    with SqliteStore(store) as db:
        inserted = db.record_observation(
            ADAPTER, OTHER_TABLE, {OTHER_COLUMN: "INT"}, schema_fingerprint=FP, run_id="run1"
        )
        assert inserted[0].id == recommendation_id_for(ADAPTER, OTHER_TABLE, OTHER_COLUMN, FP, 0)
        assert inserted[0].id != _plain_id(TABLE, "c", 0)
        assert db.get(ADAPTER, TABLE, "c").id == _plain_id(TABLE, "c", 0)
        assert db.get(ADAPTER, OTHER_TABLE, OTHER_COLUMN).id == inserted[0].id
