# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Schema fingerprints use exact identifiers in an unambiguous serialization.

Renaming quoted ``x`` to `` x `` must change the fingerprint and
reset the approval; separator characters inside names must not
collide. For ordinary names (no surrounding whitespace, no
separator characters) the hash stays exactly what it is today, so
existing approvals survive an upgrade.
"""

from __future__ import annotations

import hashlib
import random
from datetime import date
from pathlib import Path

import pytest
from strict_cli_runner import StrictCliRunner

from dataprune.adapters import ADAPTER_REGISTRY
from dataprune.adapters.protocols import (
    ColumnReport,
    Known,
    SchemaColumn,
    SourceValue,
    Unknown,
    known_or_unknown,
)
from dataprune.cli.app import cli
from dataprune.core.recommendations import schema_fingerprint_for_table

COLUMNS = ["x", "other"]
USAGE = {"x": 0, "other": 50}


def test_fingerprint_distinguishes_surrounding_whitespace() -> None:
    """Quoted `x` and ` x ` are distinct identifiers."""
    assert schema_fingerprint_for_table({" x ": "VARCHAR"}) != schema_fingerprint_for_table(
        {"x": "VARCHAR"}
    )


def test_fingerprint_distinguishes_separator_collisions() -> None:
    """Separators inside names cannot collide with separators between fields."""
    assert schema_fingerprint_for_table({"a:b": "c"}) != schema_fingerprint_for_table({"a": "b:c"})
    assert schema_fingerprint_for_table({"a": "b", "c": "d"}) != schema_fingerprint_for_table(
        {"a": "b\nc:d"}
    )


def test_fingerprint_keeps_hash_for_ordinary_names() -> None:
    """Ordinary names hash exactly as today (compatibility guard)."""
    assert (
        schema_fingerprint_for_table(
            {"account_id": "BIGINT", "email": "VARCHAR", "created_at": "TIMESTAMP"}
        )
        == "21a27da8b11f2f3a09c5fb7e48dcb9bed395188231440115838f9d70b6a54a64"
    )


def test_fingerprint_keeps_hash_for_prefix_pairs_and_struct_kinds() -> None:
    """Shared-prefix names and colon kinds hash exactly as base hashes them."""
    assert (
        schema_fingerprint_for_table(
            {
                "col": "INT",
                "col1": "INT",
                "address": "VARCHAR",
                "address2": "VARCHAR",
                "data": "struct<a:int,b:string>",
            }
        )
        == "d014cf6d79956abdb1d8a1f6b4549017d340f43eb5a578852a278b8011a7b980"
    )


def _old_fingerprint(columns: dict[str, str | None]) -> str:
    """The historic serialization, reimplemented: stripped names, plain join."""
    lines = []
    for name, kind in columns.items():
        lines.append(f"{str(name).strip()}:{'' if kind is None else str(kind).strip().lower()}")
    lines.sort()
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()


def _v2_fingerprint(columns: dict[str, str | None]) -> str:
    """The unambiguous serialization: length-prefixed entries behind a v2 marker."""
    entries = [
        (str(name), "" if kind is None else str(kind).strip().lower())
        for name, kind in columns.items()
    ]
    framed = [
        f"{len(name.encode('utf-8'))}:{name}:{len(kind.encode('utf-8'))}:{kind}"
        for name, kind in sorted(entries)
    ]
    return hashlib.sha256("\n".join(["v2", *framed]).encode("utf-8")).hexdigest()


def test_fingerprint_two_modes_are_disjoint_and_stable() -> None:
    """Ordinary inventories hash exactly as before; the rest use the v2 framing."""
    rng = random.Random(42)
    # Shared-prefix names and colon kinds are ordinary (v1); only
    # strip-changes, colons/newlines in names, or newlines in kinds need v2.
    plain_names = ["a", "b", "col", "col1", "address", "address2", "x_y", "id2", "a-b"]
    kinds = ["INT", "varchar", "TIMESTAMP", None, "  bigint  ", "struct<a:int,b:string>"]
    ordinary: list[dict[str, str | None]] = []
    for _ in range(50):
        ordinary.append(
            {rng.choice(plain_names) + str(rng.randrange(10)): rng.choice(kinds) for _ in range(3)}
        )
    tricky: list[dict[str, str | None]] = []
    for _ in range(50):
        tricky.append(
            {
                rng.choice([" x", "x ", "a:b", "a\nb", "a:b:c", " x "])
                + str(rng.randrange(10)): rng.choice(kinds + ["a\nb"])
                for _ in range(3)
            }
        )
    for _ in range(25):
        tricky.append({rng.choice(plain_names) + str(rng.randrange(10)): "a\nb" for _ in range(3)})
    tricky = list({tuple(sorted(d.items())): d for d in tricky}.values())
    ordinary_hashes = {schema_fingerprint_for_table(inv) for inv in ordinary}
    assert all(schema_fingerprint_for_table(inv) == _old_fingerprint(inv) for inv in ordinary)
    tricky_hashes = {schema_fingerprint_for_table(inv) for inv in tricky}
    assert all(schema_fingerprint_for_table(inv) == _v2_fingerprint(inv) for inv in tricky)
    assert ordinary_hashes.isdisjoint(tricky_hashes)
    assert len(tricky_hashes) == len(tricky)


class _RenameAdapter:
    """Toy adapter with a mutable column list and usage map."""

    adapter_api_version = 1

    def __init__(self, table_name: str = ""):
        self.table_name = table_name

    @classmethod
    def from_options(cls, options, table_name: str = ""):
        return cls(table_name=table_name)

    def get_all_columns(self, table: str) -> list[SchemaColumn]:
        return [SchemaColumn(name=name, kind=Known("native")) for name in COLUMNS]

    def get_column_usage(self, table: str, window_days: int) -> list[ColumnReport]:
        return [
            ColumnReport(
                name=name,
                table=table,
                query_count=known_or_unknown(
                    USAGE.get(name, 0), "usage not reported for this column"
                ),
                created_on=Known(date(2020, 1, 1)),
                data_type=Known("VARCHAR"),
            )
            for name in COLUMNS
        ]

    def get_downstream_consumers(self, table: str, column: str) -> SourceValue[list[str]]:
        return Known([])

    def resolve_owner(self, table: str, column: str) -> SourceValue[str]:
        return Unknown("no team reported for this column")

    def is_keep_alive(self, table: str, column: str) -> SourceValue[bool]:
        return Known(False)

    def get_keep_alive_tags(self, table: str, column: str) -> SourceValue[list[str]]:
        return Known([])

    def is_on_cleanup_list(self, table: str, column: str) -> SourceValue[bool]:
        return Known(False)

    def get_cleanup_list_version(self, table: str, column: str) -> SourceValue[str]:
        return Unknown("no cleanup list version reported")

    def describe(self) -> dict:
        return {"source": "rename-test", "manifest_path": None, "has_catalog": True}

    def get_schema_warnings(self) -> dict:
        return {}


@pytest.fixture(autouse=True)
def _rename_adapter(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setitem(ADAPTER_REGISTRY, "toyrename", _RenameAdapter)
    COLUMNS[:] = ["x", "other"]
    USAGE.clear()
    USAGE.update({"x": 0, "other": 50})
    yield


def _invoke(args: list[str]):
    return StrictCliRunner().invoke(cli, args)


def test_whitespace_rename_resets_the_approval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Renaming `x` to ` x ` resets the approval: fresh approval needed."""
    monkeypatch.chdir(tmp_path)
    config = tmp_path / "cfg.yml"
    config.write_text(
        "adapter: {type: toyrename}\ntable: t\ncircuit_breaker: {max_prune_fraction: 1.0}\n"
        "cleanup_list_guard: {enabled: true, columns: []}\nlineage_guard: {enabled: true}\n",
        encoding="utf-8",
    )
    store = tmp_path / "s.db"
    scanned = _invoke(["scan", "--config", str(config), "--store", str(store), "--no-notify"])
    assert scanned.exit_code == 0, scanned.output
    approved = _invoke(
        [
            "approve",
            "--table",
            "t",
            "--column",
            "x",
            "--reason",
            "remove",
            "--store",
            str(store),
        ]
    )
    assert approved.exit_code == 0, approved.output

    COLUMNS[:] = [" x ", "other"]
    rescanned = _invoke(["scan", "--config", str(config), "--store", str(store), "--no-notify"])
    assert rescanned.exit_code == 0, rescanned.output
    # The schema changed, so both columns re-propose: the renamed
    # column as a new row, the other in a new generation.
    assert "Proposed 2 new" in rescanned.output, rescanned.output

    old = _invoke(["history", "--table", "t", "--column", "x", "--store", str(store)])
    assert old.exit_code == 0, old.output
    assert "not in latest scan" in old.output, old.output

    history = _invoke(["history", "--table", "t", "--column", " x ", "--store", str(store)])
    assert history.exit_code == 0, history.output
    assert "proposed" in history.output.lower(), history.output

    reapproved = _invoke(
        [
            "approve",
            "--table",
            "t",
            "--column",
            " x ",
            "--reason",
            "remove renamed",
            "--store",
            str(store),
        ]
    )
    assert reapproved.exit_code == 0, reapproved.output

    emitted = _invoke(["emit", "--format", "ddl", "--config", str(config), "--store", str(store)])
    assert emitted.exit_code == 0, emitted.output
    assert 'DROP COLUMN " x "' in emitted.output, emitted.output
