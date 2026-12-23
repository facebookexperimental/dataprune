# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""`hold rekey` refuses a `--from` the store has no rows for, and counts tables."""

from __future__ import annotations

from pathlib import Path

from helpers import deny_notify
from outcomes import assert_ok, assert_refused
from store_harness import SqliteStore
from test_hold_rekey import (
    HOLD,
    OLD,
    _dbt_args,
    _dbt_setup,
    _err,
    _hold,
    _out,
    _seed,
)

from dataprune.core.recommendations import (
    REKEY_RETIRE_REQUEST_PREFIX,
    REKEY_SUBSUMED_REASON_PREFIX,
    DecisionAction,
    live_keep_alive_hold,
    retired_by_rekey,
)
from dataprune.services.recommendations import DecisionCommand

ORDERS_V1 = "model.demo.orders_v1"


def test_dbt_typo_from_refuses_naming_closest_recorded(
    tmp_path: Path, monkeypatch, cli_runner
) -> None:
    """A typo'd dbt --from refuses, naming the closest recorded spelling."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    cfg, store = _dbt_setup(tmp_path)
    _seed(store, "dbt", ORDERS_V1, HOLD)
    before = store.read_bytes()
    result = _hold(
        [*_dbt_args(cfg), "--from", "model.demo.ordrs", "--to", OLD, "--store", str(store)],
        cli_runner,
    )
    assert_refused(result, message="no rows")
    assert (
        "cannot rekey from 'model.demo.ordrs': adapter dbt records no rows "
        "under that spelling; closest recorded spelling: 'model.demo.orders_v1'"
    ) in _err(result)
    assert store.read_bytes() == before


def test_dbt_typo_from_names_several_close_matches(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """A typo near two recorded spellings names both, closest first."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    cfg, store = _dbt_setup(tmp_path)
    _seed(store, "dbt", ORDERS_V1, HOLD)
    _seed(store, "dbt", "model.demo.orders_v2", HOLD)
    before = store.read_bytes()
    result = _hold(
        [*_dbt_args(cfg), "--from", "model.demo.ordrs", "--to", OLD, "--store", str(store)],
        cli_runner,
    )
    assert_refused(result, message="no rows")
    assert ("closest recorded spellings: 'model.demo.orders_v2', 'model.demo.orders_v1'") in _err(
        result
    )
    assert store.read_bytes() == before


def test_dbt_from_without_close_match_has_no_hint(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """A dbt --from far from every recorded spelling refuses with no hint."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    cfg, store = _dbt_setup(tmp_path)
    _seed(store, "dbt", ORDERS_V1, HOLD)
    before = store.read_bytes()
    result = _hold(
        [*_dbt_args(cfg), "--from", "orders", "--to", OLD, "--store", str(store)],
        cli_runner,
    )
    assert_refused(result, message="no rows")
    assert _err(result).rstrip().endswith("under that spelling")
    assert "closest recorded" not in _err(result)
    assert store.read_bytes() == before


def _duckdb_cfg(tmp_path: Path) -> Path:
    cfg = tmp_path / "duck.yml"
    cfg.write_text("adapter:\n  type: duckdb\n", encoding="utf-8")
    return cfg


def test_duckdb_typo_from_refuses_naming_closest_recorded(
    tmp_path: Path, monkeypatch, cli_runner
) -> None:
    """The same typo shape on DuckDB refuses with the same sentence and hint."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    cfg = _duckdb_cfg(tmp_path)
    store = tmp_path / "store.db"
    _seed(store, "duckdb", "orders", HOLD)
    before = store.read_bytes()
    result = _hold(
        [
            "--config",
            str(cfg),
            "--adapter",
            "duckdb",
            "--from",
            "orderss",
            "--to",
            "orders",
            "--store",
            str(store),
        ],
        cli_runner,
    )
    assert_refused(result, message="no rows")
    assert (
        "cannot rekey from 'orderss': adapter duckdb records no rows "
        "under that spelling; closest recorded spelling: 'orders'"
    ) in _err(result)
    assert store.read_bytes() == before


def test_rerun_completed_move_refuses_naming_target(
    tmp_path: Path, monkeypatch, cli_runner
) -> None:
    """Re-running a completed move refuses: no rows remain under the old spelling."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    cfg, store = _dbt_setup(tmp_path)
    _seed(store, "dbt", ORDERS_V1, HOLD)
    moved = _hold(
        [*_dbt_args(cfg), "--from", ORDERS_V1, "--to", OLD, "--store", str(store)],
        cli_runner,
    )
    assert_ok(moved)
    after_move = store.read_bytes()
    rerun = _hold(
        [*_dbt_args(cfg), "--from", ORDERS_V1, "--to", OLD, "--store", str(store)],
        cli_runner,
    )
    assert_refused(rerun, message="no rows")
    assert (
        f"closest recorded spelling: '{OLD}' "
        "(the --to table: a completed move leaves no rows under the old spelling)"
    ) in _err(rerun)
    assert store.read_bytes() == after_move


def test_not_moved_counts_one_table_for_two_columns(
    tmp_path: Path, monkeypatch, cli_runner
) -> None:
    """One foreign table with two columns prints the singular table summary."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    cfg, store = _dbt_setup(tmp_path)
    _seed(store, "dbt", "model.otherproj.events", HOLD, column="x")
    _seed(store, "dbt", "model.otherproj.events", HOLD, column="y")
    result = _hold([*_dbt_args(cfg), "--store", str(store)], cli_runner)
    assert_ok(result)
    assert (
        "Not moved: 1 table this run cannot place; it can be mapped with --from/--to (shown above)."
    ) in _out(result)
    assert "keys need" not in _out(result)


def test_not_moved_counts_two_tables(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """Two foreign tables print the plural table summary."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    cfg, store = _dbt_setup(tmp_path)
    _seed(store, "dbt", "model.otherproj.events", HOLD, column="x")
    _seed(store, "dbt", "model.otherproj.more", HOLD, column="y")
    result = _hold([*_dbt_args(cfg), "--store", str(store)], cli_runner)
    assert_ok(result)
    assert (
        "Not moved: 2 tables this run cannot place; "
        "each can be mapped with --from/--to (shown above)."
    ) in _out(result)


def test_not_moved_dry_run_counts_tables(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """A dry run with leftovers prints the same table-count summary as the apply."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    cfg, store = _dbt_setup(tmp_path)
    _seed(store, "dbt", "model.otherproj.events", HOLD, column="x")
    _seed(store, "dbt", "model.otherproj.events", HOLD, column="y")
    result = _hold([*_dbt_args(cfg), "--store", str(store), "--dry-run"], cli_runner)
    assert_ok(result)
    assert (
        "Not moved: 1 table this run cannot place; it can be mapped with --from/--to (shown above)."
    ) in _out(result)
    assert "keys need" not in _out(result)


def _retire_column(store: Path, adapter: str, table: str, column: str, target: str) -> None:
    """Retire one column's group as an earlier rekey left it: reopened, history kept."""
    with SqliteStore(store) as db:
        db._service.decide(
            DecisionCommand(
                adapter=adapter,
                table=table,
                column=column,
                actor="op",
                action=DecisionAction.REOPEN,
                reason=f"{REKEY_SUBSUMED_REASON_PREFIX}{target}.{column}",
                request_id=f"{REKEY_RETIRE_REQUEST_PREFIX}seed:2:reopen",
            )
        )


def _move_live_leaving_retired(store: Path, cli_runner, cfg: Path) -> None:
    """Move the live column to OLD; the retired sibling stays retired, history kept."""
    result = _hold(
        [*_dbt_args(cfg), "--from", ORDERS_V1, "--to", OLD, "--store", str(store)],
        cli_runner,
    )
    assert_ok(result)
    with SqliteStore(store, read_only=True) as db:
        moved = db.get("dbt", OLD, "m_live")
        assert moved is not None
        assert live_keep_alive_hold(moved) is not None
        assert db.get("dbt", ORDERS_V1, "m_live") is None
        retired = db.get("dbt", ORDERS_V1, "a_retired")
        assert retired is not None
        assert retired_by_rekey(retired)
        assert [event.action.value for event in retired.events] == [
            "propose",
            "keep_alive",
            "reopen",
        ]


def test_retired_sibling_column_does_not_hide_table(
    tmp_path: Path, monkeypatch, cli_runner
) -> None:
    """A retired column beside a live hold still counts the table as recorded."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    cfg, store = _dbt_setup(tmp_path)
    _seed(store, "dbt", OLD, HOLD)
    _seed(store, "dbt", ORDERS_V1, HOLD, column="a_retired")
    _retire_column(store, "dbt", ORDERS_V1, "a_retired", OLD)
    _seed(store, "dbt", ORDERS_V1, HOLD, column="m_live")
    with SqliteStore(store, read_only=True) as db:
        assert {rec.generation for rec in db.list(adapter="dbt", table=ORDERS_V1)} == {0}
    _move_live_leaving_retired(store, cli_runner, cfg)


def test_recorded_result_ignores_seed_order(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """The live column first, the retired sibling second: the same move applies."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    cfg, store = _dbt_setup(tmp_path)
    _seed(store, "dbt", OLD, HOLD)
    _seed(store, "dbt", ORDERS_V1, HOLD, column="m_live")
    _seed(store, "dbt", ORDERS_V1, HOLD, column="a_retired")
    _retire_column(store, "dbt", ORDERS_V1, "a_retired", OLD)
    with SqliteStore(store, read_only=True) as db:
        assert {rec.generation for rec in db.list(adapter="dbt", table=ORDERS_V1)} == {0}
    _move_live_leaving_retired(store, cli_runner, cfg)


def test_retired_z_column_beside_live_hold(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """A later-named retired column beside a live hold still counts the table."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    cfg, store = _dbt_setup(tmp_path)
    _seed(store, "dbt", OLD, HOLD)
    _seed(store, "dbt", ORDERS_V1, HOLD, column="z_retired")
    _retire_column(store, "dbt", ORDERS_V1, "z_retired", OLD)
    _seed(store, "dbt", ORDERS_V1, HOLD, column="m_live")
    result = _hold(
        [*_dbt_args(cfg), "--from", ORDERS_V1, "--to", OLD, "--store", str(store)],
        cli_runner,
    )
    assert_ok(result)
    with SqliteStore(store, read_only=True) as db:
        assert live_keep_alive_hold(db.get("dbt", OLD, "m_live")) is not None
        assert db.get("dbt", ORDERS_V1, "m_live") is None
        assert retired_by_rekey(db.get("dbt", ORDERS_V1, "z_retired"))


def test_only_retired_table_still_refuses(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """A table with only retired groups is still not recorded, naming the target."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    cfg, store = _dbt_setup(tmp_path)
    _seed(store, "dbt", OLD, HOLD)
    _seed(store, "dbt", ORDERS_V1, HOLD, column="a_retired")
    _retire_column(store, "dbt", ORDERS_V1, "a_retired", OLD)
    before = store.read_bytes()
    result = _hold(
        [*_dbt_args(cfg), "--from", ORDERS_V1, "--to", OLD, "--store", str(store)],
        cli_runner,
    )
    assert_refused(result, message="no rows")
    assert (
        f"closest recorded spelling: '{OLD}' "
        "(the --to table: a completed move leaves no rows under the old spelling)"
    ) in _err(result)
    assert store.read_bytes() == before


def test_from_case_variant_names_stored_spelling(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """A lowercase --from against an uppercase recorded spelling names it as stored."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    cfg = _duckdb_cfg(tmp_path)
    store = tmp_path / "store.db"
    _seed(store, "duckdb", "WIDE_EVENTS", HOLD)
    before = store.read_bytes()
    result = _hold(
        [
            "--config",
            str(cfg),
            "--adapter",
            "duckdb",
            "--from",
            "wide_events",
            "--to",
            "orders",
            "--store",
            str(store),
        ],
        cli_runner,
    )
    assert_refused(result, message="no rows")
    assert "closest recorded spelling: 'WIDE_EVENTS'" in _err(result)
    assert store.read_bytes() == before


def test_only_to_match_carries_to_note(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """Among several close matches, only the --to entry carries the --to note."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    cfg, store = _dbt_setup(tmp_path)
    _seed(store, "dbt", OLD, HOLD)
    _seed(store, "dbt", ORDERS_V1, HOLD)
    _seed(store, "dbt", "model.demo.orders_v2", HOLD)
    before = store.read_bytes()
    result = _hold(
        [*_dbt_args(cfg), "--from", "model.demo.ordrs", "--to", OLD, "--store", str(store)],
        cli_runner,
    )
    assert_refused(result, message="no rows")
    err = _err(result)
    assert (
        f"'{OLD}' (the --to table: a completed move leaves no rows under the old spelling)"
    ) in err
    assert err.count("(the --to table:") == 1
    assert store.read_bytes() == before
