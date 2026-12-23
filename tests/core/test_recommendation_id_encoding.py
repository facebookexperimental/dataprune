# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Recommendation ids: distinct identities never share an id.

The id hashes the identity parts joined with ``|``. A part that
itself contains ``|`` (or the escape character) could make two
distinct identities join to the same string and share one
primary key, so each part escapes ``\\`` and ``|`` before the
join. Parts without either character hash exactly as before,
so stored ids for ordinary names never change.
"""

from __future__ import annotations

import hashlib
import itertools
import sqlite3
from pathlib import Path

from dataprune.core.recommendations import recommendation_id_for

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


def _plain_id(adapter, table, column, fingerprint, generation) -> str:
    """The unescaped join, for identities with no special part."""
    digest = hashlib.sha256(
        "|".join([adapter, table, column, fingerprint, str(generation)]).encode()
    ).hexdigest()[:16]
    return f"rec_{digest}"


def test_pipe_in_table_and_column_names_gives_distinct_ids() -> None:
    """('a|b', 'c') and ('a', 'b|c') are distinct identities with distinct ids."""
    first = recommendation_id_for("snowflake", "a|b", "c", "fp", 0)
    second = recommendation_id_for("snowflake", "a", "b|c", "fp", 0)
    assert first != second


def test_escape_character_in_names_gives_distinct_ids() -> None:
    """A backslash cannot forge the separator either."""
    first = recommendation_id_for("snowflake", "a\\|b", "c", "fp", 0)
    second = recommendation_id_for("snowflake", "a\\", "b|c", "fp", 0)
    assert first != second
    assert recommendation_id_for("snowflake", "a|b", "c", "fp", 0) != recommendation_id_for(
        "snowflake", "a\\|b", "c", "fp", 0
    )


def test_ordinary_identities_keep_their_ids() -> None:
    """Parts without ``|`` or ``\\`` hash byte for byte as the plain join."""
    identities = [
        ("snowflake", "DB.ANALYTICS.ORDERS", "AMOUNT", "fp", 0),
        ("dbt", "model.jaffle_shop.orders", "amount", "a1b2", 3),
        ("duckdb", "orders", "cold", "", 1),
        ("databricks", "cat.sch.tbl", "col with space", "ff00", 0),
    ]
    for adapter, table, column, fingerprint, generation in identities:
        assert recommendation_id_for(adapter, table, column, fingerprint, generation) == (
            _plain_id(adapter, table, column, fingerprint, generation)
        )


def test_stored_fixture_ids_recompute_unchanged() -> None:
    """Every id stored in the fixture stores recomputes to itself."""
    checked = 0
    for store in sorted(FIXTURES.glob("*-store.db")):
        connection = sqlite3.connect(f"file:{store}?mode=ro", uri=True)
        try:
            rows = connection.execute(
                "SELECT id, adapter, table_name, column_name,"
                " schema_fingerprint, generation FROM recommendations"
            ).fetchall()
        finally:
            connection.close()
        for rec_id, adapter, table, column, fingerprint, generation in rows:
            assert recommendation_id_for(adapter, table, column, fingerprint, generation) == (
                rec_id
            )
            checked += 1
    assert checked > 0


def test_distinct_identities_never_collide() -> None:
    """Generated identities over hostile parts all encode distinctly."""
    parts = ["", "a", "a|b", "a\\b", "a\\|b", "|", "\\", "||", "b|c", "a.b", "a:b"]
    identities = set()
    ids = set()
    for table, column in itertools.product(parts, repeat=2):
        identity = ("snowflake", table, column, "fp", 0)
        identities.add(identity)
        ids.add(recommendation_id_for(*identity))
    assert len(ids) == len(identities)
