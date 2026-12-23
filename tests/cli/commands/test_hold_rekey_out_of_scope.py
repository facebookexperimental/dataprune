# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""`hold rekey` never blocks on keys it cannot place, and scopes explicit mappings.

An explicit `--from/--to` mapping plans only its source's rows, so
another stale key cannot refuse the run. Keys the run cannot place
(ambiguous, unmappable, unclassifiable) are informational: they list
with their remedies and a `Not moved:` summary, and the other moves
still apply. A refused apply lists its planned moves in planned
wording (`would move`), never past tense.
"""

from __future__ import annotations

import re
import shlex
import shutil
import sqlite3
from pathlib import Path

from helpers import deny_notify
from outcomes import assert_ok, assert_refused, assert_usage_error
from store_harness import SqliteStore
from test_hold_rekey import (
    COLUMN,
    HOLD,
    OLD,
    OTHER,
    SHORT_UNTIL,
    V5_FIXTURE,
    _dbt_args,
    _dbt_setup,
    _dump,
    _err,
    _hold,
    _item_lines,
    _out,
    _seed,
)

from dataprune.cli.app import cli
from dataprune.cli.commands._rekey_common import rekey_id_clash_text
from dataprune.storage.contracts import RekeyIdClashError, StoreBusyError, StoreReadOnlyError

ORDERS_V1 = "model.demo.orders_v1"
CUSTOMERS_V1 = "model.demo.customers_v1"
OTHER_PROJECT_KEY = "model.otherproj.events"
NOT_MOVED_SUMMARY = (
    "Not moved: 1 table this run cannot place; it can be mapped with --from/--to (shown above)."
)


def _two_renames(store: Path) -> None:
    _seed(store, "dbt", ORDERS_V1, HOLD)
    _seed(store, "dbt", CUSTOMERS_V1, HOLD)


def test_explicit_mapping_moves_only_its_source(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """Mapping one renamed table moves it, leaving the other stale key unlisted."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    cfg, store = _dbt_setup(tmp_path)
    _two_renames(store)
    first = _hold(
        [*_dbt_args(cfg), "--from", ORDERS_V1, "--to", OLD, "--store", str(store)],
        cli_runner,
    )
    assert_ok(first)
    assert _item_lines(first) == [f"  Hold {ORDERS_V1}.{COLUMN} -> {OLD}.{COLUMN} (moved)"]
    with SqliteStore(store, read_only=True) as db:
        assert db.get("dbt", OLD, COLUMN) is not None
        assert db.get("dbt", CUSTOMERS_V1, COLUMN) is not None
    second = _hold(
        [*_dbt_args(cfg), "--from", CUSTOMERS_V1, "--to", OTHER, "--store", str(store)],
        cli_runner,
    )
    assert_ok(second)
    assert _item_lines(second) == [f"  Hold {CUSTOMERS_V1}.{COLUMN} -> {OTHER}.{COLUMN} (moved)"]
    with SqliteStore(store, read_only=True) as db:
        assert db.get("dbt", OTHER, COLUMN) is not None


def test_sequential_explicit_mappings_land_identical_stores(
    tmp_path: Path, monkeypatch, cli_runner
) -> None:
    """The same two mappings land identical stores on two copies."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    cfg, _ = _dbt_setup(tmp_path)
    base = tmp_path / "base.db"
    _two_renames(base)
    store_a = tmp_path / "a.db"
    store_b = tmp_path / "b.db"
    shutil.copy(base, store_a)
    shutil.copy(base, store_b)
    for from_table, to_table in ((ORDERS_V1, OLD), (CUSTOMERS_V1, OTHER)):
        first = _hold(
            [*_dbt_args(cfg), "--from", from_table, "--to", to_table, "--store", str(store_a)],
            cli_runner,
        )
        result = _hold(
            [*_dbt_args(cfg), "--from", from_table, "--to", to_table, "--store", str(store_b)],
            cli_runner,
        )
        assert_ok(first)
        assert_ok(result)
        assert _item_lines(result) == _item_lines(first)
    assert _dump(store_b) == _dump(store_a)


def _shared_store(store: Path) -> None:
    _seed(store, "dbt", OTHER_PROJECT_KEY, HOLD, column="x")
    _seed(store, "dbt", "orders", HOLD, column="cold")


def test_adapter_run_moves_own_key_listing_other_project_key(
    tmp_path: Path, monkeypatch, cli_runner
) -> None:
    """Adapter-wide: the own key moves, the other project's key lists, exit 0."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    cfg, store = _dbt_setup(tmp_path)
    _shared_store(store)
    result = _hold([*_dbt_args(cfg), "--store", str(store)], cli_runner)
    assert_ok(result)
    out = _out(result)
    assert f"Hold orders.cold -> {OLD}.cold (moved)" in out
    assert OTHER_PROJECT_KEY in out
    assert NOT_MOVED_SUMMARY in out
    with SqliteStore(store, read_only=True) as db:
        assert db.get("dbt", OLD, "cold") is not None
        assert db.get("dbt", OTHER_PROJECT_KEY, "x") is not None


def test_explicit_mapping_hides_other_project_key(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """An explicit mapping of the own key never mentions the other project's key."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    cfg, store = _dbt_setup(tmp_path)
    _shared_store(store)
    result = _hold(
        [*_dbt_args(cfg), "--from", "orders", "--to", OLD, "--store", str(store)],
        cli_runner,
    )
    assert_ok(result)
    assert "otherproj" not in _out(result) + _err(result)
    with SqliteStore(store, read_only=True) as db:
        assert db.get("dbt", OLD, "cold") is not None


def test_table_scope_leaves_other_project_key_alone(
    tmp_path: Path, monkeypatch, cli_runner
) -> None:
    """`--table` still moves the own key past another project's key."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    cfg, store = _dbt_setup(tmp_path)
    _shared_store(store)
    result = _hold([*_dbt_args(cfg), "--table", OLD, "--store", str(store)], cli_runner)
    assert_ok(result)
    assert "otherproj" not in _out(result) + _err(result)
    with SqliteStore(store, read_only=True) as db:
        assert db.get("dbt", OLD, "cold") is not None


def test_scan_stale_warning_rekey_round_trip(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """The scan's stale warning pastes end to end, and the next scan is quiet."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    cfg, store = _dbt_setup(tmp_path)
    _seed(store, "dbt", "model.demo.legacy", HOLD)
    scanned = cli_runner.invoke(
        cli,
        ["scan", *_dbt_args(cfg), "--table", OLD, "--store", str(store), "--no-notify"],
    )
    assert_ok(scanned)
    text = _out(scanned) + _err(scanned)
    remedies = re.findall(r"`(dataprune hold rekey --adapter dbt --from .*?)`", text)
    assert remedies, text
    assert "Stale store decisions" in text
    pasted = remedies[0].replace("<old table>", "model.demo.legacy").replace("<current table>", OLD)
    moved = cli_runner.invoke(
        cli, [*shlex.split(pasted)[1:], "--store", str(store), "--config", str(cfg)]
    )
    assert_ok(moved)
    rescanned = cli_runner.invoke(
        cli,
        ["scan", *_dbt_args(cfg), "--table", OLD, "--store", str(store), "--no-notify"],
    )
    assert_ok(rescanned)
    rescan_text = _out(rescanned) + _err(rescanned)
    assert "Stale store decisions" not in rescan_text
    assert "hold rekey" not in rescan_text


def _v5_store_with_stale_key(tmp_path: Path) -> Path:
    """A v5 store holding one key no table matches, through raw SQL (no migration)."""
    path = tmp_path / "v5.db"
    conn = sqlite3.connect(path)
    try:
        conn.executescript(V5_FIXTURE.read_text(encoding="utf-8"))
        conn.execute(
            "INSERT INTO recommendations VALUES("
            "'rec_aaa111','dbt','model.demo.legacy','cold','fp',0,'run1',NULL,"
            "'2026-01-01T00:00:00+00:00','run1',NULL,NULL,NULL,NULL,NULL,2)"
        )
        conn.execute(
            "INSERT INTO decision_events VALUES(NULL,'rec_aaa111','system',"
            "'2026-01-01T00:00:00+00:00','propose','proposed by scan run run1',"
            "NULL,'proposed',NULL,0,NULL,NULL,'scan',NULL)"
        )
        conn.execute(
            "INSERT INTO decision_events VALUES(NULL,'rec_aaa111','alice',"
            "'2026-01-01T00:00:00+00:00','keep_alive','needed',"
            "'proposed','rejected','2099-12-31',0,NULL,NULL,'human',NULL)"
        )
        conn.commit()
    finally:
        conn.close()
    return path


def _user_version(path: Path) -> int:
    conn = sqlite3.connect(path)
    try:
        return int(conn.execute("PRAGMA user_version").fetchone()[0])
    finally:
        conn.close()


def test_informational_only_apply_leaves_v5_store_untouched(
    tmp_path: Path, monkeypatch, cli_runner
) -> None:
    """An informational-only apply exits 0, printing the summary, writing nothing."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    cfg, _ = _dbt_setup(tmp_path)
    store = _v5_store_with_stale_key(tmp_path)
    before = store.read_bytes()
    result = _hold([*_dbt_args(cfg), "--store", str(store)], cli_runner)
    assert_ok(result)
    out = _out(result)
    assert "model.demo.legacy" in out
    assert NOT_MOVED_SUMMARY in out
    assert store.read_bytes() == before
    assert _user_version(store) == 5


def _conflict_seed(store: Path) -> None:
    _seed(store, "dbt", "orders", HOLD, column="c1")
    _seed(store, "dbt", OLD, ("keep_alive", {"expires_at": SHORT_UNTIL}), column="c2")
    _seed(store, "dbt", "orders", HOLD, column="c2")


def test_refused_apply_reports_planned_moves(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """A blocked apply lists planned moves in planned wording, never past tense."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    cfg, store = _dbt_setup(tmp_path)
    _conflict_seed(store)
    result = _hold([*_dbt_args(cfg), "--table", OLD, "--store", str(store)], cli_runner)
    assert_refused(result, message="Nothing was changed.")
    out = _out(result)
    assert f"Hold orders.c1 -> {OLD}.c1 (would move)" in out
    assert "(moved)" not in out


def test_dry_run_that_would_refuse_reports_refusal(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """A dry run of a refusing plan keeps its lines and adds the refusal summary."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    cfg, store = _dbt_setup(tmp_path)
    _conflict_seed(store)
    copy = tmp_path / "copy.db"
    shutil.copy(store, copy)
    dry = _hold(
        [*_dbt_args(cfg), "--table", OLD, "--store", str(store), "--dry-run"],
        cli_runner,
    )
    assert_ok(dry)
    again = _hold(
        [*_dbt_args(cfg), "--table", OLD, "--store", str(copy), "--dry-run"],
        cli_runner,
    )
    assert_ok(again)
    assert _item_lines(dry) == _item_lines(again)
    assert "A real run would refuse: 1 item above blocks it, so nothing would change." in _out(dry)


def test_dry_run_with_leftovers_reports_not_moved(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """A dry run with informational leftovers prints the same summary as the apply."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    cfg, store = _dbt_setup(tmp_path)
    _shared_store(store)
    result = _hold([*_dbt_args(cfg), "--store", str(store), "--dry-run"], cli_runner)
    assert_ok(result)
    out = _out(result)
    assert f"Hold orders.cold -> {OLD}.cold (moved)" in out
    assert OTHER_PROJECT_KEY in out
    assert NOT_MOVED_SUMMARY in out


def test_adapter_run_counts_leftover_keys(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """Two unplaceable keys share one plural summary line."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    cfg, store = _dbt_setup(tmp_path)
    _seed(store, "dbt", OTHER_PROJECT_KEY, HOLD, column="x")
    _seed(store, "dbt", "model.otherproj.more", HOLD, column="y")
    result = _hold([*_dbt_args(cfg), "--store", str(store)], cli_runner)
    assert_ok(result)
    assert (
        "Not moved: 2 tables this run cannot place; "
        "each can be mapped with --from/--to (shown above)."
    ) in _out(result)


def test_dry_run_counts_blocking_items(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """Two blockers share one plural refusal summary on a dry run."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    cfg, store = _dbt_setup(tmp_path)
    _seed(store, "dbt", OLD, ("keep_alive", {"expires_at": SHORT_UNTIL}), column="c1")
    _seed(store, "dbt", "orders", HOLD, column="c1")
    _seed(store, "dbt", OLD, ("keep_alive", {"expires_at": SHORT_UNTIL}), column="c2")
    _seed(store, "dbt", "orders", HOLD, column="c2")
    result = _hold(
        [*_dbt_args(cfg), "--table", OLD, "--store", str(store), "--dry-run"], cli_runner
    )
    assert_ok(result)
    assert "A real run would refuse: 2 items above block it, so nothing would change." in _out(
        result
    )


def test_row_read_busy_store_refuses(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """A busy store on the row read refuses with the busy message."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    cfg, store = _dbt_setup(tmp_path)
    _seed(store, "dbt", "orders", HOLD)
    _failing_services(monkeypatch, StoreBusyError("locked"), on_read=True)
    result = _hold([*_dbt_args(cfg), "--table", OLD, "--store", str(store)], cli_runner)
    assert result.exit_code == 1, _out(result) + _err(result)
    assert "store is busy" in _err(result)


def test_row_read_read_only_store_refuses(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """A read-only store on the row read refuses naming the store."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    cfg, store = _dbt_setup(tmp_path)
    _seed(store, "dbt", "orders", HOLD)
    _failing_services(monkeypatch, StoreReadOnlyError("denied", definitive=True), on_read=True)
    result = _hold([*_dbt_args(cfg), "--table", OLD, "--store", str(store)], cli_runner)
    assert result.exit_code == 1, _out(result) + _err(result)
    assert "could not be opened" in _err(result)


def test_ambiguous_to_spelling_exits_2(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """An ambiguous --to spelling is a usage error."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    import dataprune.cli.commands.hold_rekey as hold_rekey
    from dataprune.adapters.protocols import AmbiguousTableError

    cfg, store = _dbt_setup(tmp_path)
    _seed(store, "dbt", "orders", HOLD)

    def ambiguous(*args, **kwargs):
        raise AmbiguousTableError("which orders?")

    monkeypatch.setattr(hold_rekey, "hold_table_key", ambiguous)
    result = _hold(
        [*_dbt_args(cfg), "--from", "orders", "--to", OLD, "--store", str(store)],
        cli_runner,
    )
    assert_usage_error(result, message="which orders?")


def test_invalid_to_spelling_refuses(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """A --to spelling the key rule rejects refuses with its words."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    import dataprune.cli.commands.hold_rekey as hold_rekey

    cfg, store = _dbt_setup(tmp_path)
    _seed(store, "dbt", "orders", HOLD)

    def invalid(*args, **kwargs):
        raise ValueError("not a key")

    monkeypatch.setattr(hold_rekey, "hold_table_key", invalid)
    result = _hold(
        [*_dbt_args(cfg), "--from", "orders", "--to", OLD, "--store", str(store)],
        cli_runner,
    )
    assert_refused(result, message="not a key")


def _refusing_key(monkeypatch, exc: BaseException):
    import dataprune.cli.commands.hold_rekey as hold_rekey

    def refuse(*args, **kwargs):
        raise exc

    monkeypatch.setattr(hold_rekey, "hold_table_key", refuse)


def test_contract_failure_to_spelling_exits_1(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """A contract failure resolving --to exits 1 with its message."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    from dataprune.adapters._contract import AdapterContractError

    cfg, store = _dbt_setup(tmp_path)
    _seed(store, "dbt", "orders", HOLD)
    _refusing_key(monkeypatch, AdapterContractError("bad hook shape"))
    result = _hold(
        [*_dbt_args(cfg), "--from", "orders", "--to", OLD, "--store", str(store)],
        cli_runner,
    )
    assert_refused(result, message="bad hook shape")


def test_adapter_failure_to_spelling_refuses(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """An adapter failure resolving --to refuses with its words."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    from dataprune.adapters.protocols import AdapterError

    cfg, store = _dbt_setup(tmp_path)
    _seed(store, "dbt", "orders", HOLD)
    _refusing_key(monkeypatch, AdapterError("adapter is down"))
    result = _hold(
        [*_dbt_args(cfg), "--from", "orders", "--to", OLD, "--store", str(store)],
        cli_runner,
    )
    assert_refused(result, message="adapter is down")


def test_hook_failure_to_spelling_names_canonical(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """A raising hook resolving --to reports the canonical-hook failure."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    cfg, store = _dbt_setup(tmp_path)
    _seed(store, "dbt", "orders", HOLD)
    _refusing_key(monkeypatch, RuntimeError("hook blew up"))
    result = _hold(
        [*_dbt_args(cfg), "--from", "orders", "--to", OLD, "--store", str(store)],
        cli_runner,
    )
    assert_refused(result, message="could not canonicalize table")


def _failing_services(monkeypatch, exc: BaseException, *, on_read: bool = False) -> None:
    """Run hold rekey with the apply (or the read) raising `exc`."""
    """Run hold rekey with the apply (or the read) raising `exc`."""
    import dataprune.cli.commands.hold_rekey as hold_rekey

    real = hold_rekey.open_services_or_exit

    class _Recommendations:
        def rekey_rows(self, *args, **kwargs):
            raise exc

    class _Services:
        recommendations = _Recommendations()

    class _WriteContext:
        def __enter__(self):
            return _Services()

        def __exit__(self, *args):
            return False

    def fake(path, *, read_only: bool = False, **kwargs):
        if on_read and read_only:
            raise exc
        if read_only:
            return real(path, read_only=True, **kwargs)
        if on_read:
            return real(path, read_only=False, **kwargs)
        return _WriteContext()

    monkeypatch.setattr(hold_rekey, "open_services_or_exit", fake)


def test_apply_failure_reports_rerun_leaving_store_untouched(
    tmp_path: Path, monkeypatch, cli_runner
) -> None:
    """A failed apply names the error, keeps Nothing was changed, and writes nothing."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    cfg, store = _dbt_setup(tmp_path)
    _seed(store, "dbt", "orders", HOLD)
    before = store.read_bytes()
    _failing_services(monkeypatch, RuntimeError("boom"))
    result = _hold([*_dbt_args(cfg), "--table", OLD, "--store", str(store)], cli_runner)
    assert_refused(result, message="Nothing was changed.")
    assert (
        "could not rekey store rows: boom. Nothing was changed. Re-run `dataprune hold rekey"
        in _err(result)
    )
    assert store.read_bytes() == before


def test_apply_id_clash_reports_unrepairable_store(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """An id clash refuses with today's unrepairable-store text."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    cfg, store = _dbt_setup(tmp_path)
    _seed(store, "dbt", "orders", HOLD)
    clash = RekeyIdClashError("dbt", "orders", COLUMN, OLD, "rec1", OLD)
    _failing_services(monkeypatch, clash)
    result = _hold([*_dbt_args(cfg), "--table", OLD, "--store", str(store)], cli_runner)
    assert_refused(result, message="cannot be repaired automatically")
    assert rekey_id_clash_text(clash) in _err(result)


def test_apply_busy_store_refuses(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """A busy store on the apply refuses with the busy message."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    cfg, store = _dbt_setup(tmp_path)
    _seed(store, "dbt", "orders", HOLD)
    _failing_services(monkeypatch, StoreBusyError("locked"))
    result = _hold([*_dbt_args(cfg), "--table", OLD, "--store", str(store)], cli_runner)
    assert result.exit_code == 1, _out(result) + _err(result)
    assert "store is busy" in _err(result)


def test_apply_read_only_store_refuses(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """A read-only store on the apply refuses naming the store."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    cfg, store = _dbt_setup(tmp_path)
    _seed(store, "dbt", "orders", HOLD)
    _failing_services(monkeypatch, StoreReadOnlyError("denied", definitive=True))
    result = _hold([*_dbt_args(cfg), "--table", OLD, "--store", str(store)], cli_runner)
    assert result.exit_code == 1, _out(result) + _err(result)
    assert "could not be opened" in _err(result)


def test_row_read_failure_reports_store(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """A failed row read names the store it could not read."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    cfg, store = _dbt_setup(tmp_path)
    _seed(store, "dbt", "orders", HOLD)
    _failing_services(monkeypatch, OSError("disk gone"), on_read=True)
    result = _hold([*_dbt_args(cfg), "--table", OLD, "--store", str(store)], cli_runner)
    assert_refused(result, message="could not read store rows from")
    assert str(store) in _err(result)


def test_plan_needing_information_refuses(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """A plan that needs more information refuses with its own words."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    import dataprune.cli.commands.hold_rekey as hold_rekey
    from dataprune.core.keep_alive.holds import RekeyNeedsInformationError

    cfg, store = _dbt_setup(tmp_path)
    _seed(store, "dbt", "orders", HOLD)

    def need_more(*args, **kwargs):
        raise RekeyNeedsInformationError("rekey needs a manifest to place these keys")

    monkeypatch.setattr(hold_rekey, "plan_store_rekey", need_more)
    result = _hold([*_dbt_args(cfg), "--table", OLD, "--store", str(store)], cli_runner)
    assert_refused(result, message="rekey needs a manifest")


def test_plan_failure_names_canonical_hook(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """A raising plan reports the canonical-hook failure, scoped or not."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    import dataprune.cli.commands.hold_rekey as hold_rekey

    cfg, store = _dbt_setup(tmp_path)
    _seed(store, "dbt", "orders", HOLD)

    def blow_up(*args, **kwargs):
        raise RuntimeError("hook blew up")

    monkeypatch.setattr(hold_rekey, "plan_store_rekey", blow_up)
    scoped = _hold([*_dbt_args(cfg), "--table", OLD, "--store", str(store)], cli_runner)
    assert_refused(scoped, message="could not canonicalize table")
    wide = _hold([*_dbt_args(cfg), "--store", str(store)], cli_runner)
    assert_refused(wide, message="could not canonicalize a table spelling")
