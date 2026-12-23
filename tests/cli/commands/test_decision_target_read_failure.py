# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""A store listing failure on the decision paths refuses cleanly.

Every wrap around a decision-resolver listing — the
old-spelling row check (both its table listing and its row
listings), the stored-spelling preference (both its raw and
its canonical listings), adapter resolution, the lift hold
lookup, the remove live-decision check, and the command
pre-resolution — refuses with exit 1, one escaped line on
stderr naming the table and the failure, and nothing
recorded. A storage failure keeps its own refusal path.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from store_harness import SqliteStore

from dataprune.adapters._registry import ADAPTER_REGISTRY
from dataprune.cli.app import cli
from dataprune.cli.commands import decide as decide_module
from dataprune.core.recommendations import DecisionAction
from dataprune.services.errors import DecisionTargetReadError
from dataprune.services.recommendation_decisions import DecisionEngine
from dataprune.services.recommendations import RecommendationService
from dataprune.storage.contracts import StoreUnavailableError

UID = "model.demo.orders"
COLUMN = "cold"


class _ListingError(RuntimeError):
    """A non-storage listing failure, with terminal-active content."""


def _setup(tmp_path: Path) -> tuple[Path, Path, Path]:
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
                    }
                },
                "child_map": {},
            }
        )
    )
    cfg = tmp_path / "cfg.yml"
    cfg.write_text(f"adapter:\n  type: dbt\n  manifest: {manifest}\n")
    return cfg, tmp_path / "store.db"


def _scan(cli_runner, cfg: Path, store: Path):
    return cli_runner.invoke(
        cli,
        [
            "scan",
            "--adapter",
            "dbt",
            "--table",
            "orders",
            "--config",
            str(cfg),
            "--store",
            str(store),
            "--no-notify",
        ],
    )


def _hold_add_args(cfg: Path, store: Path, *, adapter: bool) -> list[str]:
    args = ["hold", "add", "--table", UID, "--column", COLUMN, "--reason", "hold"]
    if adapter:
        args += ["--adapter", "dbt"]
    return [*args, "--config", str(cfg), "--store", str(store)]


def _hold_remove_args(cfg: Path, store: Path, *, adapter: bool) -> list[str]:
    args = ["hold", "remove", "--table", UID, "--column", COLUMN, "--reason", "hold over"]
    if adapter:
        args += ["--adapter", "dbt"]
    return [*args, "--config", str(cfg), "--store", str(store)]


def _assert_clean_refusal(result, table: str, exc_name: str = "_ListingError") -> None:
    assert result.exit_code == 1, result.output
    assert "Traceback" not in result.stderr
    assert result.stderr.strip().count("\n") == 0
    assert f"could not read decisions for table '{table}'" in result.stderr
    assert exc_name in result.stderr
    assert "boom\\n\\u001b[31mred" in result.stderr
    assert "\x1b[31m" not in result.stderr
    assert "could not read decisions" not in result.stdout


def _snapshot(store: Path):
    with SqliteStore(store, read_only=True) as db:
        rec = db.get("dbt", UID, COLUMN)
        assert rec is not None
        return rec.state, rec.events


def _fail_service_lists(monkeypatch) -> None:
    _fail_service_lists_as(monkeypatch, _ListingError)


def _fail_service_lists_as(monkeypatch, exc_cls: type[BaseException]) -> None:
    def _boom(self, *, adapter=None, table=None, state=None):
        raise exc_cls("boom\n\x1b[31mred")

    monkeypatch.setattr(RecommendationService, "list", _boom)


def _fail_engine_lists_for_table(monkeypatch, target_table: str) -> None:
    """Fail the decision engine's listings for one table spelling only."""
    original = DecisionEngine.list

    def _listing(self, *, adapter=None, table=None):
        if table == target_table:
            raise _ListingError("boom\n\x1b[31mred")
        return original(self, adapter=adapter, table=table)

    monkeypatch.setattr(DecisionEngine, "list", _listing)


def _reopen_args(cfg: Path, store: Path, *, table: str = UID) -> list[str]:
    return [
        "reopen",
        "--adapter",
        "dbt",
        "--table",
        table,
        "--column",
        COLUMN,
        "--reason",
        "hold over",
        "--config",
        str(cfg),
        "--store",
        str(store),
    ]


def _fail_engine_lists_always(monkeypatch) -> None:
    def _boom(self, *, adapter=None, table=None):
        raise _ListingError("boom\n\x1b[31mred")

    monkeypatch.setattr(DecisionEngine, "list", _boom)


def _fail_engine_lists_on(monkeypatch, call_number: int) -> None:
    original = DecisionEngine.list
    calls = {"n": 0}

    def _listing(self, *, adapter=None, table=None):
        calls["n"] += 1
        if calls["n"] == call_number:
            raise _ListingError("boom\n\x1b[31mred")
        return original(self, adapter=adapter, table=table)

    monkeypatch.setattr(DecisionEngine, "list", _listing)


@pytest.mark.parametrize("command", ["hold-add", "hold-remove"])
def test_old_spelling_row_check_listing_failure_refuses_cleanly(
    tmp_path: Path, monkeypatch, cli_runner, command: str
) -> None:
    """A listing failure in the old-spelling row check refuses, recording nothing."""
    monkeypatch.chdir(tmp_path)
    cfg, store = _setup(tmp_path)
    assert _scan(cli_runner, cfg, store).exit_code == 0
    if command == "hold-remove":
        assert cli_runner.invoke(cli, _hold_add_args(cfg, store, adapter=True)).exit_code == 0
        before = _snapshot(store)
        assert before[1][-1].action == DecisionAction.KEEP_ALIVE
        _fail_service_lists(monkeypatch)
        result = cli_runner.invoke(cli, _hold_remove_args(cfg, store, adapter=True))
        _assert_clean_refusal(result, UID)
        assert _snapshot(store) == before
        return
    before = _snapshot(store)
    _fail_service_lists(monkeypatch)
    result = cli_runner.invoke(cli, _hold_add_args(cfg, store, adapter=True))
    _assert_clean_refusal(result, UID)
    assert _snapshot(store) == before


@pytest.mark.parametrize("command", ["hold-add", "hold-remove"])
def test_stored_spelling_listing_failure_refuses_cleanly(
    tmp_path: Path, monkeypatch, cli_runner, command: str
) -> None:
    """A listing failure in the stored-spelling preference refuses, recording nothing."""
    monkeypatch.chdir(tmp_path)
    cfg, store = _setup(tmp_path)
    assert _scan(cli_runner, cfg, store).exit_code == 0
    if command == "hold-remove":
        assert cli_runner.invoke(cli, _hold_add_args(cfg, store, adapter=True)).exit_code == 0
    before = _snapshot(store)
    _fail_engine_lists_on(monkeypatch, 1)
    args = (
        _hold_add_args(cfg, store, adapter=False)
        if command == "hold-add"
        else _hold_remove_args(cfg, store, adapter=False)
    )
    result = cli_runner.invoke(cli, args)
    _assert_clean_refusal(result, UID)
    assert _snapshot(store) == before


@pytest.mark.parametrize("command", ["hold-add", "hold-remove"])
def test_adapter_resolution_listing_failure_refuses_cleanly(
    tmp_path: Path, monkeypatch, cli_runner, command: str
) -> None:
    """A listing failure in adapter resolution refuses, recording nothing."""
    monkeypatch.chdir(tmp_path)
    cfg, store = _setup(tmp_path)
    assert _scan(cli_runner, cfg, store).exit_code == 0
    if command == "hold-remove":
        assert cli_runner.invoke(cli, _hold_add_args(cfg, store, adapter=True)).exit_code == 0
    before = _snapshot(store)
    _fail_engine_lists_on(monkeypatch, 2)
    args = (
        _hold_add_args(cfg, store, adapter=False)
        if command == "hold-add"
        else _hold_remove_args(cfg, store, adapter=False)
    )
    result = cli_runner.invoke(cli, args)
    _assert_clean_refusal(result, UID)
    assert _snapshot(store) == before


def test_listing_storage_error_keeps_its_own_refusal(
    tmp_path: Path, monkeypatch, cli_runner
) -> None:
    """A storage listing failure at the row check takes the store-read refusal."""
    monkeypatch.chdir(tmp_path)
    cfg, store = _setup(tmp_path)
    assert _scan(cli_runner, cfg, store).exit_code == 0

    def _boom(self, *, adapter=None, table=None, state=None):
        raise StoreUnavailableError("boom")

    before = _snapshot(store)
    monkeypatch.setattr(RecommendationService, "list", _boom)
    result = cli_runner.invoke(cli, _hold_add_args(cfg, store, adapter=True))
    assert result.exit_code != 0, result.output
    assert "Traceback" not in result.stderr
    assert "could not be read" in result.stderr.lower()
    assert "could not read decisions" not in result.stderr
    assert _snapshot(store) == before


def test_old_spelling_tables_listing_failure_refuses_cleanly(
    tmp_path: Path, monkeypatch, cli_runner
) -> None:
    """A listing failure in the table listing refuses, recording nothing."""
    monkeypatch.chdir(tmp_path)
    cfg, store = _setup(tmp_path)
    assert _scan(cli_runner, cfg, store).exit_code == 0

    def _boom(self, adapter=None):
        raise _ListingError("boom\n\x1b[31mred")

    before = _snapshot(store)
    monkeypatch.setattr(RecommendationService, "recommendation_tables", _boom)
    result = cli_runner.invoke(cli, _hold_add_args(cfg, store, adapter=True))
    _assert_clean_refusal(result, UID)
    assert _snapshot(store) == before


@pytest.mark.parametrize("exc_cls", [RuntimeError, ValueError])
def test_hold_remove_hold_lookup_listing_failure_refuses_cleanly(
    tmp_path: Path, monkeypatch, cli_runner, exc_cls: type[BaseException]
) -> None:
    """A listing failure in the hold lookup refuses, recording nothing."""
    monkeypatch.chdir(tmp_path)
    cfg, store = _setup(tmp_path)
    assert _scan(cli_runner, cfg, store).exit_code == 0
    assert cli_runner.invoke(cli, _hold_add_args(cfg, store, adapter=True)).exit_code == 0
    before = _snapshot(store)
    _fail_service_lists_as(monkeypatch, exc_cls)
    result = cli_runner.invoke(cli, _hold_remove_args(cfg, store, adapter=False))
    _assert_clean_refusal(result, UID, exc_cls.__name__)
    assert _snapshot(store) == before


def test_pre_resolution_listing_failure_refuses_cleanly(
    tmp_path: Path, monkeypatch, cli_runner
) -> None:
    """A listing failure in command pre-resolution refuses through its own catch."""
    monkeypatch.chdir(tmp_path)
    cfg, store = _setup(tmp_path)
    assert _scan(cli_runner, cfg, store).exit_code == 0
    calls: list[DecisionTargetReadError] = []
    original = decide_module.exit_decision_read_error

    def _recording(exc: DecisionTargetReadError):
        calls.append(exc)
        return original(exc)

    monkeypatch.setattr(decide_module, "exit_decision_read_error", _recording)
    before = _snapshot(store)
    _fail_service_lists(monkeypatch)
    result = cli_runner.invoke(cli, _hold_add_args(cfg, store, adapter=False))
    _assert_clean_refusal(result, UID)
    assert len(calls) == 1
    assert calls[0].table == UID
    assert _snapshot(store) == before


def test_reopen_listing_failure_refuses_cleanly(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """A listing failure in the reopen check refuses, naming the table."""
    monkeypatch.chdir(tmp_path)
    cfg, store = _setup(tmp_path)
    assert _scan(cli_runner, cfg, store).exit_code == 0
    before = _snapshot(store)
    _fail_engine_lists_always(monkeypatch)
    result = cli_runner.invoke(cli, _reopen_args(cfg, store))
    _assert_clean_refusal(result, UID)
    assert _snapshot(store) == before


def test_reopen_canonical_listing_failure_refuses_cleanly(
    tmp_path: Path, monkeypatch, cli_runner
) -> None:
    """A listing failure in the reopen canonical check refuses, naming the table."""
    monkeypatch.chdir(tmp_path)
    cfg, store = _setup(tmp_path)
    assert _scan(cli_runner, cfg, store).exit_code == 0
    monkeypatch.setitem(ADAPTER_REGISTRY, "fakealias", _FakeCanonicalAdapter)
    before = _snapshot(store)
    _fail_engine_lists_for_table(monkeypatch, UID)
    result = cli_runner.invoke(cli, _reopen_args(cfg, store, table="orders"))
    _assert_clean_refusal(result, UID)
    assert _snapshot(store) == before


def test_reopen_pre_resolution_listing_failure_refuses_cleanly(
    tmp_path: Path, monkeypatch, cli_runner
) -> None:
    """A listing failure in reopen pre-resolution refuses, naming the table."""
    monkeypatch.chdir(tmp_path)
    cfg, store = _setup(tmp_path)
    assert _scan(cli_runner, cfg, store).exit_code == 0
    before = _snapshot(store)
    _fail_service_lists(monkeypatch)
    result = cli_runner.invoke(cli, _reopen_args(cfg, store))
    _assert_clean_refusal(result, UID)
    assert _snapshot(store) == before


def _fail_service_lists_for_table(monkeypatch, target_table: str) -> None:
    """Fail the service listings for one table spelling only."""
    original = RecommendationService.list

    def _listing(self, *, adapter=None, table=None, state=None):
        if table == target_table:
            raise _ListingError("boom\n\x1b[31mred")
        return original(self, adapter=adapter, table=table, state=state)

    monkeypatch.setattr(RecommendationService, "list", _listing)


def _fail_unfiltered_lists(monkeypatch) -> None:
    """Fail only unfiltered listings, as a corrupt row in another table would."""
    original = RecommendationService.list

    def _listing(self, *, adapter=None, table=None, state=None):
        if adapter is None and table is None:
            raise _ListingError("boom\n\x1b[31mred")
        return original(self, adapter=adapter, table=table, state=state)

    monkeypatch.setattr(RecommendationService, "list", _listing)


def test_reopen_pre_resolution_canonical_listing_failure_refuses_cleanly(
    tmp_path: Path, monkeypatch, cli_runner
) -> None:
    """A listing failure in the pre-resolution canonical check refuses, naming the table."""
    monkeypatch.chdir(tmp_path)
    cfg, store = _setup(tmp_path)
    assert _scan(cli_runner, cfg, store).exit_code == 0
    before = _snapshot(store)
    _fail_service_lists_for_table(monkeypatch, UID)
    result = cli_runner.invoke(cli, _reopen_args(cfg, store, table="orders"))
    _assert_clean_refusal(result, UID)
    assert _snapshot(store) == before


def test_missing_name_listing_failure_refuses_cleanly_without_adapter(
    tmp_path: Path, monkeypatch, cli_runner
) -> None:
    """A corrupt other table refuses cleanly when the name lookup lists every row."""
    monkeypatch.chdir(tmp_path)
    cfg, store = _setup(tmp_path)
    assert _scan(cli_runner, cfg, store).exit_code == 0
    before = _snapshot(store)
    _fail_unfiltered_lists(monkeypatch)
    result = cli_runner.invoke(
        cli,
        [
            "hold",
            "add",
            "--table",
            "zzz",
            "--column",
            COLUMN,
            "--reason",
            "hold",
            "--config",
            str(cfg),
            "--store",
            str(store),
        ],
    )
    _assert_clean_refusal(result, "zzz")
    assert _snapshot(store) == before


def test_missing_name_listing_failure_refuses_cleanly_after_recording(
    tmp_path: Path, monkeypatch, cli_runner
) -> None:
    """A corrupt other table refuses cleanly when the record lookup finds nothing."""
    monkeypatch.chdir(tmp_path)
    cfg, store = _setup(tmp_path)
    assert _scan(cli_runner, cfg, store).exit_code == 0
    before = _snapshot(store)
    _fail_unfiltered_lists(monkeypatch)
    result = cli_runner.invoke(
        cli,
        [
            "approve",
            "--adapter",
            "dbt",
            "--table",
            "model.demo.other",
            "--column",
            COLUMN,
            "--reason",
            "ok",
            "--config",
            str(cfg),
            "--store",
            str(store),
        ],
    )
    _assert_clean_refusal(result, "model.demo.other")
    assert _snapshot(store) == before


def test_hold_remove_missing_name_listing_failure_refuses_cleanly(
    tmp_path: Path, monkeypatch, cli_runner
) -> None:
    """A corrupt other table refuses cleanly in the hold-remove not-found message."""
    monkeypatch.chdir(tmp_path)
    cfg, store = _setup(tmp_path)
    assert _scan(cli_runner, cfg, store).exit_code == 0
    before = _snapshot(store)
    # Steer the hold lookup to its not-found branch: the read-back
    # finds nothing for a table with no rows, so the not-found
    # message runs and lists every row for its suggestion.
    monkeypatch.setattr(RecommendationService, "get", lambda self, *args, **kwargs: None)
    _fail_unfiltered_lists(monkeypatch)
    result = cli_runner.invoke(
        cli,
        [
            "hold",
            "remove",
            "--adapter",
            "dbt",
            "--table",
            "model.demo.other",
            "--column",
            COLUMN,
            "--reason",
            "hold over",
            "--config",
            str(cfg),
            "--store",
            str(store),
        ],
    )
    _assert_clean_refusal(result, "model.demo.other")
    # The read-back patch stays active until teardown: undo it so
    # the after-check reads through the real service.
    monkeypatch.undo()
    assert _snapshot(store) == before


def test_history_missing_name_listing_failure_refuses_cleanly(
    tmp_path: Path, monkeypatch, cli_runner
) -> None:
    """A corrupt other table refuses cleanly in the history not-found message."""
    monkeypatch.chdir(tmp_path)
    cfg, store = _setup(tmp_path)
    assert _scan(cli_runner, cfg, store).exit_code == 0
    _fail_unfiltered_lists(monkeypatch)
    result = cli_runner.invoke(
        cli,
        [
            "history",
            "--table",
            "zzz",
            "--column",
            COLUMN,
            "--config",
            str(cfg),
            "--store",
            str(store),
        ],
    )
    _assert_clean_refusal(result, "zzz")


def test_history_listing_failure_refuses_cleanly(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """A listing failure in the history read refuses, naming the table."""
    monkeypatch.chdir(tmp_path)
    cfg, store = _setup(tmp_path)
    assert _scan(cli_runner, cfg, store).exit_code == 0
    _fail_service_lists(monkeypatch)
    result = cli_runner.invoke(
        cli,
        [
            "history",
            "--table",
            UID,
            "--column",
            COLUMN,
            "--config",
            str(cfg),
            "--store",
            str(store),
        ],
    )
    _assert_clean_refusal(result, UID)


def test_hold_remove_adapter_table_listing_failure_refuses_cleanly(
    tmp_path: Path, monkeypatch, cli_runner
) -> None:
    """Corrupt rows in the named table refuse cleanly in the hold-remove not-found message."""
    monkeypatch.chdir(tmp_path)
    cfg, store = _setup(tmp_path)
    assert _scan(cli_runner, cfg, store).exit_code == 0
    before = _snapshot(store)
    # Steer the hold lookup to its not-found branch: the read-back
    # finds nothing, so the not-found message runs its first listing.
    monkeypatch.setattr(RecommendationService, "get", lambda self, *args, **kwargs: None)
    _fail_service_lists_for_table(monkeypatch, UID)
    result = cli_runner.invoke(
        cli,
        [
            "hold",
            "remove",
            "--adapter",
            "dbt",
            "--table",
            UID,
            "--column",
            "missing_col",
            "--reason",
            "hold over",
            "--config",
            str(cfg),
            "--store",
            str(store),
        ],
    )
    _assert_clean_refusal(result, UID)
    # The read-back patch stays active until teardown: undo it so
    # the after-check reads through the real service.
    monkeypatch.undo()
    assert _snapshot(store) == before


def test_history_any_adapter_listing_failure_refuses_cleanly(
    tmp_path: Path, monkeypatch, cli_runner
) -> None:
    """Corrupt rows under another adapter refuse cleanly in the history message."""
    monkeypatch.chdir(tmp_path)
    cfg, store = _setup(tmp_path)
    # The table's only row sits under another adapter: the store
    # is built by proposing it directly, never scanned under dbt.
    with SqliteStore(store) as db:
        db.propose("duckdb", UID, COLUMN, schema_fingerprint="fp", run_id="run1")
    original = RecommendationService.list

    def _listing(self, *, adapter=None, table=None, state=None):
        if adapter is None and table == UID:
            raise _ListingError("boom\n\x1b[31mred")
        return original(self, adapter=adapter, table=table, state=state)

    monkeypatch.setattr(RecommendationService, "list", _listing)
    result = cli_runner.invoke(
        cli,
        [
            "history",
            "--adapter",
            "dbt",
            "--table",
            UID,
            "--column",
            "missing_col",
            "--config",
            str(cfg),
            "--store",
            str(store),
        ],
    )
    _assert_clean_refusal(result, UID)


class _FakeCanonicalAdapter:
    """Adapter whose canonical hook maps the short name without a manifest."""

    @classmethod
    def canonical_table_offline(cls, table, options=None):
        return UID if table == "orders" else table


def test_stored_spelling_canonical_listing_failure_refuses_cleanly(
    tmp_path: Path, monkeypatch, cli_runner
) -> None:
    """A listing failure in the canonical branch refuses, recording nothing."""
    monkeypatch.chdir(tmp_path)
    cfg, store = _setup(tmp_path)
    assert _scan(cli_runner, cfg, store).exit_code == 0
    monkeypatch.setitem(ADAPTER_REGISTRY, "fakealias", _FakeCanonicalAdapter)
    before = _snapshot(store)
    _fail_engine_lists_for_table(monkeypatch, UID)
    result = cli_runner.invoke(
        cli,
        [
            "hold",
            "add",
            "--table",
            "orders",
            "--column",
            COLUMN,
            "--reason",
            "hold",
            "--config",
            str(cfg),
            "--store",
            str(store),
        ],
    )
    _assert_clean_refusal(result, UID)
    assert _snapshot(store) == before
