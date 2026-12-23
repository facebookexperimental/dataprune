# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Scan header store status and recommendation counts.

The header must say a store "will be created" when it
does not exist yet (the scan itself creates it, so probing at header
time would wrongly say "found"). Parallel scans on one store must
report what actually happened in each run: only the scan that
inserted a column counts it as new.
"""

from __future__ import annotations

import multiprocessing
import os
from datetime import date

from dataprune.adapters import ADAPTER_API_VERSION
from dataprune.adapters.protocols import (
    ColumnReport,
    Known,
    SchemaColumn,
    SourceValue,
    Unknown,
)
from dataprune.cli.app import cli
from dataprune.services.recommendations import RecommendationService

_RACE_READY = None
_RACE_GO = None


def _init_counts_race(ready, go) -> None:
    global _RACE_READY, _RACE_GO
    _RACE_READY = ready
    _RACE_GO = go


def _counts_race_worker(args) -> tuple[int, int, int]:
    """Record one observation the instant both racers hold an open store."""
    from store_harness import SqliteStore

    path_str, run_id = args
    assert _RACE_READY is not None and _RACE_GO is not None
    store = SqliteStore(path_str)
    try:
        _RACE_READY.put(os.getpid())
        assert _RACE_GO.wait(timeout=60)
        result = store.record_observation(
            "duckdb",
            "t",
            {f"c{i}": "INT" for i in range(6)},
            schema_fingerprint="fp",
            run_id=run_id,
            verdicts={f"c{i}": "prune" for i in range(6)},
        )
        return result.new_count, result.unchanged_count, len(result)
    finally:
        store.close()


def test_scan_header_says_new_store_will_be_created(tmp_path, monkeypatch, cli_runner):
    """--store to a missing file prints 'will be created'."""
    monkeypatch.chdir(tmp_path)
    out = cli_runner.invoke(
        cli,
        [
            "scan",
            "--adapter",
            "duckdb",
            "--no-notify",
            "--max-prune-fraction",
            "1",
            "--store",
            "brand-new.db",
        ],
    )
    assert out.exit_code == 0, out.stdout + out.stderr
    assert "Store: brand-new.db (flag; will be created)" in out.stdout
    assert "found" not in out.stdout.split("Store:")[1].split("\n")[0]


def test_scan_header_says_config_store_will_be_created(tmp_path, monkeypatch, cli_runner):
    """A config-based store to a missing file prints 'will be created'."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "dataprune.yml").write_text(
        "adapter: {type: duckdb}\ntable: synthetic_wide_table\n"
        "circuit_breaker: {max_prune_fraction: 1}\n"
        "store: {path: config-new.db}\n"
    )
    out = cli_runner.invoke(cli, ["scan", "--no-notify"])
    assert out.exit_code == 0, out.stdout + out.stderr
    assert "Store: config-new.db (config: dataprune.yml; will be created)" in out.stdout


def test_scan_header_says_existing_store_found(tmp_path, monkeypatch, cli_runner):
    """An existing store still prints 'found'."""
    monkeypatch.chdir(tmp_path)
    from store_harness import SqliteStore

    store_path = tmp_path / "rec.db"
    SqliteStore(store_path).close()
    out = cli_runner.invoke(
        cli,
        [
            "scan",
            "--adapter",
            "duckdb",
            "--no-notify",
            "--max-prune-fraction",
            "1",
            "--store",
            str(store_path),
        ],
    )
    assert out.exit_code == 0, out.stdout + out.stderr
    assert "Store:" in out.stdout
    assert "; found)" in out.stdout


def test_concurrent_observations_count_new_once(tmp_path):
    """Two racing observations on one store count each column new exactly once."""
    path = tmp_path / "race.db"
    from store_harness import SqliteStore

    SqliteStore(path).close()
    ctx = multiprocessing.get_context("spawn")
    ready = ctx.Queue()
    go = ctx.Event()
    with ctx.Pool(2, initializer=_init_counts_race, initargs=(ready, go)) as pool:
        pending = pool.map_async(_counts_race_worker, [(str(path), "run-a"), (str(path), "run-b")])
        for _ in range(2):
            assert ready.get(timeout=60)
        go.set()
        results = pending.get(timeout=120)
    assert sorted(results) == [(0, 6, 6), (6, 0, 6)]
    assert sum(r[0] for r in results) == 6


def test_sequential_observation_counts(tmp_path):
    """A repeat observation counts everything unchanged, a new generation as new."""
    from store_harness import SqliteStore

    store = SqliteStore(tmp_path / "rec.db")
    try:
        columns = {"a": "INT", "b": "INT"}
        first = store.record_observation(
            "duckdb", "t", columns, schema_fingerprint="fp", run_id="run1"
        )
        assert (first.new_count, first.unchanged_count) == (2, 0)
        second = store.record_observation(
            "duckdb", "t", columns, schema_fingerprint="fp", run_id="run2"
        )
        assert (second.new_count, second.unchanged_count) == (0, 2)
        changed = store.record_observation(
            "duckdb", "t", columns, schema_fingerprint="fp2", run_id="run3"
        )
        assert (changed.new_count, changed.unchanged_count) == (2, 0)
    finally:
        store.close()


class _CountingAdapter:
    """Three prunable columns, for the CLI counts test below."""

    adapter_api_version = ADAPTER_API_VERSION

    def __init__(self, table_name: str = ""):
        self.table_name = table_name

    @classmethod
    def from_options(cls, options, table_name: str = "") -> _CountingAdapter:
        return cls(table_name=table_name)

    def get_all_columns(self, table: str) -> list[SchemaColumn]:
        from dataprune.adapters.protocols import SchemaColumn

        return [SchemaColumn(name=c, kind=Known("native")) for c in ("a", "b", "c")]

    def get_column_usage(self, table: str, window_days: int) -> list[ColumnReport]:
        return [
            ColumnReport(
                name=name,
                table=table,
                query_count=Known(0),
                created_on=Known(date(2020, 1, 1)),
                data_type=Known("VARCHAR"),
            )
            for name in (c.name for c in self.get_all_columns(table))
        ]

    def get_downstream_consumers(self, table: str, column: str) -> SourceValue[list[str]]:
        return Known([])

    def resolve_owner(self, table: str, column: str) -> SourceValue[str]:
        return Known("team-x")

    def is_keep_alive(self, table: str, column: str) -> SourceValue[bool]:
        return Known(False)

    def get_keep_alive_tags(self, table: str, column: str) -> SourceValue[list[str]]:
        return Known([])

    def is_on_cleanup_list(self, table: str, column: str) -> SourceValue[bool]:
        return Known(False)

    def get_cleanup_list_version(self, table: str, column: str) -> SourceValue[str]:
        return Unknown("no cleanup list version reported")

    def describe(self) -> dict:
        return {"source": "counting", "manifest_path": None, "has_catalog": True}

    def get_schema_warnings(self) -> dict:
        return {}


def test_cli_scan_uses_in_transaction_counts(tmp_path, monkeypatch, cli_runner):
    """The CLI prints the store's in-transaction counts, not a snapshot's.

    The second scan's pre-propose snapshot is stubbed to empty (as if a
    racing scan had just inserted the rows after the snapshot): if the
    CLI fell back to snapshot counting it would print "3 new", but the
    store counted them unchanged inside its write transaction.
    """
    import yaml

    import dataprune.cli.app as cli_mod

    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(cli_mod.ADAPTER_REGISTRY, "counting", _CountingAdapter)
    config_path = tmp_path / "dataprune.yml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "adapter": {"type": "counting"},
                "tables": [{"name": "t"}],
                "circuit_breaker": {"max_prune_fraction": 1.0},
            },
        )
    )
    store_path = tmp_path / "rec.db"
    first = cli_runner.invoke(
        cli,
        [
            "scan",
            "--config",
            str(config_path),
            "--no-notify",
            "--store",
            str(store_path),
        ],
    )
    assert first.exit_code == 0, first.output
    assert "Proposed 3 new, 0 unchanged" in first.stdout
    monkeypatch.setattr(RecommendationService, "latest_by_column", lambda *args, **kwargs: {})
    second = cli_runner.invoke(
        cli,
        [
            "scan",
            "--config",
            str(config_path),
            "--no-notify",
            "--store",
            str(store_path),
        ],
    )
    assert second.exit_code == 0, second.output
    assert "Proposed 0 new, 3 unchanged" in second.stdout


def test_carried_rejection_counts_as_new_once(tmp_path):
    """A carried rejection opens a new generation: counted new exactly once.

    The carried rejection event lands atomically with the new row: the
    observation returns the new generation already REJECTED, with the
    carried event as its latest event.
    """
    from helpers import _future_expiry
    from store_harness import SqliteStore

    from dataprune.core.recommendations import DecisionAction, RecommendationState

    store = SqliteStore(tmp_path / "rec.db")
    try:
        store.record_observation(
            "duckdb", "t", {"a": "INT"}, schema_fingerprint="fp1", run_id="run1"
        )
        store.decide(
            "duckdb",
            "t",
            "a",
            actor="u",
            action="reject",
            reason="hold off",
            expires_at=_future_expiry(),
        )
        carried = store.record_observation(
            "duckdb", "t", {"a": "INT"}, schema_fingerprint="fp2", run_id="run2"
        )
        assert (carried.new_count, carried.unchanged_count) == (1, 0)
        rec = carried[0]
        assert rec.generation == 1
        assert rec.state == RecommendationState.REJECTED
        event = rec.events[-1]
        assert event.action == DecisionAction.REJECT
        assert event.actor == "system"
        assert event.reason.startswith("carried from gen 0: u 'hold off'")
    finally:
        store.close()
