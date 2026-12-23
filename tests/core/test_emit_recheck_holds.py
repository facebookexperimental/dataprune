# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Emit rechecks holds, state, and version inside the recording transaction.

Setup in every test: scan, force-approve one column, then emit.
Between selection and recording, the hook adds a hold, a tag, or a
newer scan that changes the verdict. No interleaving may let emit
print a DROP for the column and still exit 0; the fixed behavior
records nothing, prints no DROP, and exits non-zero.

Seam note: the hook wraps ``RecommendationService.record_emit_once``
(the per-column recording step emit calls after selection and
rendering). If the per-column recording step moves, move this
wrapper to the new recording entry point; the interleavings and
the assertions stay the same.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path
from unittest.mock import patch

import pytest
from store_harness import SqliteStore
from strict_cli_runner import StrictCliRunner

from dataprune.adapters import ADAPTER_REGISTRY
from dataprune.adapters.protocols import (
    AdapterError,
    ColumnReport,
    Known,
    SchemaColumn,
    SourceValue,
    Unknown,
)
from dataprune.cli.app import cli
from dataprune.core.recommendations import (
    DecisionAction,
    DecisionEvent,
    Recommendation,
    RecommendationState,
)
from dataprune.services.errors import EmitRecheckRefusalError
from dataprune.services.recommendations import RecommendationService
from dataprune.services.runs import RunService

COLUMNS = ["x", "other"]
USAGE = {"x": 0, "other": 50}


class _EmitAdapter:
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
                query_count=Known(USAGE.get(name, 0)),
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
        return {"source": "emit-test", "manifest_path": None, "has_catalog": True}

    def get_schema_warnings(self) -> dict:
        return {}


@pytest.fixture(autouse=True)
def _toy_adapter(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setitem(ADAPTER_REGISTRY, "toyemit", _EmitAdapter)
    COLUMNS[:] = ["x", "other"]
    USAGE.clear()
    USAGE.update({"x": 0, "other": 50})
    yield


def _invoke(args: list[str]):
    return StrictCliRunner().invoke(cli, args)


def _setup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    columns: tuple[str, ...] = ("x",),
    store: Path | None = None,
) -> tuple[Path, Path]:
    """Scan, force-approve the columns; return (config, store)."""
    monkeypatch.chdir(tmp_path)
    config = tmp_path / "cfg.yml"
    config.write_text(
        "adapter: {type: toyemit}\ntable: t\ncircuit_breaker: {max_prune_fraction: 1.0}\n"
        "cleanup_list_guard: {enabled: true, columns: []}\nlineage_guard: {enabled: true}\n",
        encoding="utf-8",
    )
    if store is None:
        store = tmp_path / "s.db"
    scanned = _invoke(["scan", "--config", str(config), "--store", str(store), "--no-notify"])
    assert scanned.exit_code == 0, scanned.output
    for column in columns:
        approved = _invoke(
            [
                "approve",
                "--table",
                "t",
                "--column",
                column,
                "--reason",
                "remove",
                "--store",
                str(store),
                "--force",
            ]
        )
        assert approved.exit_code == 0, approved.output
    return config, store


def _emit_with_interleave(
    monkeypatch: pytest.MonkeyPatch,
    *,
    config: Path,
    store: Path,
    interleave,
):
    """Run emit with a hook that interleaves once, before the first recording."""
    original = RecommendationService.record_emit_once
    state = {"done": False}

    def wrapper(self, adapter, table, column, *, actor, reason, run_id, **kwargs):
        if not state["done"]:
            state["done"] = True
            interleave()
        return original(
            self, adapter, table, column, actor=actor, reason=reason, run_id=run_id, **kwargs
        )

    monkeypatch.setattr(RecommendationService, "record_emit_once", wrapper)
    return _invoke(["emit", "--format", "ddl", "--config", str(config), "--store", str(store)])


def _assert_no_emission(result, *, store: Path) -> None:
    """Nothing escaped (no DROP), nothing recorded, exit non-zero."""
    assert result.exit_code != 0, result.output
    assert "DROP COLUMN" not in result.output, result.output
    probe = SqliteStore(store)
    try:
        rec = probe.get("toyemit", "t", "x")
    finally:
        probe.close()
    assert rec is not None
    assert not [e for e in rec.events if e.action == DecisionAction.EMIT]


def test_hold_added_between_selection_and_recording_blocks_emit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A decision hold added after selection withholds the column."""
    config, store = _setup(tmp_path, monkeypatch)

    def interleave() -> None:
        holder = SqliteStore(store)
        try:
            holder.decide(
                "toyemit",
                "t",
                "x",
                actor="tester",
                action=DecisionAction.KEEP_ALIVE,
                reason="late hold",
            )
        finally:
            holder.close()

    result = _emit_with_interleave(monkeypatch, config=config, store=store, interleave=interleave)
    _assert_no_emission(result, store=store)


def test_newer_scan_changing_the_verdict_blocks_emit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A rescan that flips the verdict to KEEP supersedes the approval."""
    config, store = _setup(tmp_path, monkeypatch)

    def interleave() -> None:
        USAGE["x"] = 50
        rescanned = _invoke(["scan", "--config", str(config), "--store", str(store), "--no-notify"])
        assert rescanned.exit_code == 0, rescanned.output

    result = _emit_with_interleave(monkeypatch, config=config, store=store, interleave=interleave)
    _assert_no_emission(result, store=store)


def test_batch_absence_refusal_names_the_column(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An absence landing after recording refuses the batch, naming the column.

    The absence is observed under the same run id, so no newer run
    exists: the batch recheck reaches the absence check instead of
    the currency check.
    """
    USAGE["other"] = 0
    config, store = _setup(tmp_path, monkeypatch, columns=("x", "other"))
    original = RecommendationService.record_emit_once
    state = {"done": False, "absent": None}

    def wrapper(self, adapter, table, column, *, actor, reason, run_id, **kwargs):
        result = original(
            self, adapter, table, column, actor=actor, reason=reason, run_id=run_id, **kwargs
        )
        if not state["done"]:
            state["done"] = True
            state["absent"] = column
            observer = SqliteStore(store)
            try:
                kept = {"x": "VARCHAR", "other": "VARCHAR"}
                kept.pop(column)
                row = observer.get("toyemit", "t", column)
                assert row is not None
                observer.record_observation(
                    "toyemit", "t", kept, schema_fingerprint=row.schema_fingerprint, run_id=run_id
                )
            finally:
                observer.close()
        return result

    monkeypatch.setattr(RecommendationService, "record_emit_once", wrapper)
    result = _invoke(["emit", "--format", "ddl", "--config", str(config), "--store", str(store)])
    assert result.exit_code != 0, result.output
    assert "DROP COLUMN" not in result.output, result.output
    assert f"cannot emit {state['absent']}: absent since run" in result.output, result.output
    assert "Traceback" not in result.output, result.output


def test_newer_run_after_last_recording_refuses_in_batch_recheck(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A newer run committing after the last recording refuses in the batch recheck.

    The per-column currency check already passed (no newer run yet
    when the only column recorded); only the batch currency check
    sees the newer run. Deleting it prints the old run's DROP.
    """
    config, store = _setup(tmp_path, monkeypatch)
    original = RecommendationService.record_emit_once
    state = {"done": False}

    def wrapper(self, adapter, table, column, *, actor, reason, run_id, **kwargs):
        result = original(
            self, adapter, table, column, actor=actor, reason=reason, run_id=run_id, **kwargs
        )
        if not state["done"]:
            state["done"] = True
            rescanned = _invoke(
                ["scan", "--config", str(config), "--store", str(store), "--no-notify"]
            )
            assert rescanned.exit_code == 0, rescanned.output
        return result

    monkeypatch.setattr(RecommendationService, "record_emit_once", wrapper)
    result = _invoke(["emit", "--format", "ddl", "--config", str(config), "--store", str(store)])
    assert result.exit_code != 0, result.output
    assert "DROP COLUMN" not in result.output, result.output
    assert "no longer the latest run" in result.output, result.output
    assert "Traceback" not in result.output, result.output
    probe = SqliteStore(store)
    try:
        rec = probe.get("toyemit", "t", "x")
        assert rec is not None
        assert [e for e in rec.events if e.action == DecisionAction.EMIT]
    finally:
        probe.close()


def test_reopen_after_recording_refuses_in_batch_recheck(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A reopen after recording refuses in the batch recheck: the state check fires.

    The column is EMITTED when recorded and PROPOSED when re-read;
    only the batch state check sees the change. Deleting it prints
    the DROP (no hold, no absence, no version check in the batch).
    """
    config, store = _setup(tmp_path, monkeypatch)
    original = RecommendationService.record_emit_once
    state = {"done": False}

    def wrapper(self, adapter, table, column, *, actor, reason, run_id, **kwargs):
        result = original(
            self, adapter, table, column, actor=actor, reason=reason, run_id=run_id, **kwargs
        )
        if not state["done"]:
            state["done"] = True
            holder = SqliteStore(store)
            try:
                holder.decide(
                    "toyemit",
                    "t",
                    column,
                    actor="tester",
                    action=DecisionAction.REOPEN,
                    reason="reopen after recording",
                )
            finally:
                holder.close()
        return result

    monkeypatch.setattr(RecommendationService, "record_emit_once", wrapper)
    result = _invoke(["emit", "--format", "ddl", "--config", str(config), "--store", str(store)])
    assert result.exit_code != 0, result.output
    assert "DROP COLUMN" not in result.output, result.output
    assert "no longer EMITTED (state proposed)" in result.output, result.output
    assert "Traceback" not in result.output, result.output


def test_reopen_after_render_refuses_reprint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A reopen landing after render refuses the reprint: the state check fires.

    The column was EMITTED at selection, so it is rendered and
    rechecked; the reopen drops it to PROPOSED before the recheck.
    """
    config, store = _setup(tmp_path, monkeypatch)
    first = _invoke(["emit", "--format", "ddl", "--config", str(config), "--store", str(store)])
    assert first.exit_code == 0, first.output
    assert 'DROP COLUMN "x"' in first.output
    import dataprune.cli.commands.emit as emit_module

    render_original = emit_module._render_emit_output

    def late_reopen(*args, **kwargs):
        output = render_original(*args, **kwargs)
        holder = SqliteStore(store)
        try:
            holder.decide(
                "toyemit",
                "t",
                "x",
                actor="tester",
                action=DecisionAction.REOPEN,
                reason="reopen after render",
            )
        finally:
            holder.close()
        return output

    monkeypatch.setattr(emit_module, "_render_emit_output", late_reopen)
    reprinted = _invoke(
        [
            "emit",
            "--format",
            "ddl",
            "--include-emitted",
            "--config",
            str(config),
            "--store",
            str(store),
        ]
    )
    assert reprinted.exit_code != 0, reprinted.output
    assert "DROP COLUMN" not in reprinted.output, reprinted.output
    assert "no longer EMITTED (state proposed)" in reprinted.output, reprinted.output
    assert "Traceback" not in reprinted.output, reprinted.output


def test_unreadable_run_store_refuses(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A run store that cannot be read fails closed as a refusal, not a pass.

    The currency check converts any non-busy read failure into a
    recheck refusal; it must never let an unreadable run store
    pass the check.
    """
    config, store = _setup(tmp_path, monkeypatch)
    original = RecommendationService.record_emit_once
    state = {"done": False}

    def wrapper(self, adapter, table, column, *, actor, reason, run_id, **kwargs):
        if not state["done"]:
            state["done"] = True

            def unreadable(*args, **kwargs):
                raise RuntimeError("store unreadable")

            monkeypatch.setattr(RunService, "latest_run", unreadable)
        return original(
            self, adapter, table, column, actor=actor, reason=reason, run_id=run_id, **kwargs
        )

    monkeypatch.setattr(RecommendationService, "record_emit_once", wrapper)
    result = _invoke(["emit", "--format", "ddl", "--config", str(config), "--store", str(store)])
    assert result.exit_code != 0, result.output
    assert "DROP COLUMN" not in result.output, result.output
    assert "could not confirm" in result.output, result.output
    assert "Traceback" not in result.output, result.output
    probe = SqliteStore(store)
    try:
        rec = probe.get("toyemit", "t", "x")
        assert rec is not None
        assert not [e for e in rec.events if e.action == DecisionAction.EMIT]
    finally:
        probe.close()


def test_newer_crashed_run_blocks_older_emit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A newer crashed scan committing between selection and recording blocks the emit.

    Currency is validated inside the recording transaction: the
    emit refuses cleanly (no DROP, rescan remedy) instead of
    printing the old run's DROP.
    """
    config, store = _setup(tmp_path, monkeypatch)
    original = RecommendationService.record_emit_once
    state = {"done": False}

    def wrapper(self, adapter, table, column, *, actor, reason, run_id, **kwargs):
        if not state["done"]:
            state["done"] = True

            def failing_columns(_self, _table):
                raise AdapterError("new scan cannot read authoritative schema")

            with patch.object(_EmitAdapter, "get_all_columns", failing_columns):
                failed = _invoke(
                    ["scan", "--config", str(config), "--store", str(store), "--no-notify"]
                )
            assert failed.exit_code == 1, failed.output
        return original(
            self, adapter, table, column, actor=actor, reason=reason, run_id=run_id, **kwargs
        )

    monkeypatch.setattr(RecommendationService, "record_emit_once", wrapper)
    result = _invoke(["emit", "--format", "ddl", "--config", str(config), "--store", str(store)])
    assert result.exit_code != 0, result.output
    assert "DROP COLUMN" not in result.output, result.output
    assert "no longer the latest run" in result.output, result.output
    assert "re-scan" in result.output, result.output
    assert "Traceback" not in result.output, result.output
    probe = SqliteStore(store)
    try:
        rec = probe.get("toyemit", "t", "x")
        assert rec is not None
        assert not [e for e in rec.events if e.action == DecisionAction.EMIT]
    finally:
        probe.close()


def test_same_run_id_newer_attempt_blocks_emit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A newer crashed attempt sharing the run id blocks the emit.

    Currency compares the attempt seq, not just the run id: the
    newer attempt committed after selection refuses, even though
    the run id is unchanged.
    """
    import dataprune.cli.commands.emit as emit_module
    from dataprune.core.runs import RunRecord
    from dataprune.services.scan_save import save_table_scan

    config, store = _setup(tmp_path, monkeypatch)
    original = emit_module._record_emit
    state = {"done": False}

    def wrapper(ctx, **kwargs):
        if not state["done"]:
            state["done"] = True
            newer = RunRecord.from_failure(
                table="t",
                adapter="toyemit",
                run_id=ctx.emit_rec.run_id,
                error="AdapterError: warehouse unavailable",
                failed_stage="discover",
            )
            save_table_scan(ctx.services.runs, ctx.services.recommendations, newer)
        return original(ctx, **kwargs)

    monkeypatch.setattr(emit_module, "_record_emit", wrapper)
    result = _invoke(["emit", "--format", "ddl", "--config", str(config), "--store", str(store)])
    assert result.exit_code != 0, result.output
    assert "DROP COLUMN" not in result.output, result.output
    assert "no longer the latest run" in result.output, result.output
    assert "Traceback" not in result.output, result.output
    probe = SqliteStore(store)
    try:
        rec = probe.get("toyemit", "t", "x")
        assert rec is not None
        assert not [e for e in rec.events if e.action == DecisionAction.EMIT]
    finally:
        probe.close()


def test_same_run_id_newer_attempt_blocks_reprint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The same-id attempt check also guards reprints, which record nothing.

    A newer crashed attempt sharing the run id, committed after
    selection, refuses the reprint in the batch currency check.
    """
    import dataprune.cli.commands.emit as emit_module
    from dataprune.core.runs import RunRecord
    from dataprune.services.scan_save import save_table_scan

    config, store = _setup(tmp_path, monkeypatch)
    first = _invoke(["emit", "--format", "ddl", "--config", str(config), "--store", str(store)])
    assert first.exit_code == 0, first.output
    assert 'DROP COLUMN "x"' in first.output
    original = emit_module._record_emit
    state = {"done": False}

    def wrapper(ctx, **kwargs):
        if not state["done"]:
            state["done"] = True
            newer = RunRecord.from_failure(
                table="t",
                adapter="toyemit",
                run_id=ctx.emit_rec.run_id,
                error="AdapterError: warehouse unavailable",
                failed_stage="discover",
            )
            save_table_scan(ctx.services.runs, ctx.services.recommendations, newer)
        return original(ctx, **kwargs)

    monkeypatch.setattr(emit_module, "_record_emit", wrapper)
    reprinted = _invoke(
        [
            "emit",
            "--format",
            "ddl",
            "--include-emitted",
            "--config",
            str(config),
            "--store",
            str(store),
        ]
    )
    assert reprinted.exit_code != 0, reprinted.output
    assert "DROP COLUMN" not in reprinted.output, reprinted.output
    assert "no longer the latest run" in reprinted.output, reprinted.output
    assert "Traceback" not in reprinted.output, reprinted.output


def test_newer_run_between_snapshot_and_reverify_refuses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A newer run attempted between snapshot and re-verify refuses.

    The snapshot and the re-verify run inside the publication
    boundary, so the newer scan's writer blocks on the store lock
    and fails instead of landing between them.
    """
    from dataprune.cli.app import open_sqlite_services
    from dataprune.core.runs import RunRecord
    from dataprune.services.scan_save import save_table_scan

    USAGE["other"] = 0
    config, store = _setup(tmp_path, monkeypatch, columns=("x", "other"))
    monkeypatch.setenv("DATAPRUNE_STORE_BUSY_TIMEOUT", "0.5")
    original = RecommendationService.snapshot_emit_batch
    state = {"done": False}

    def snapshot(self, adapter, table, columns, *, run_currency_check=None):
        fingerprint = original(
            self,
            adapter,
            table,
            columns,
            run_currency_check=run_currency_check,
        )
        if not state["done"]:
            state["done"] = True
            newer = RunRecord.from_failure(
                table="t",
                adapter="toyemit",
                run_id="job-s",
                error="AdapterError: failed newer scan",
                failed_stage="discover",
            )
            services = open_sqlite_services(store)
            try:
                save_table_scan(services.runs, services.recommendations, newer)
            finally:
                services.close()
        return fingerprint

    monkeypatch.setattr(RecommendationService, "snapshot_emit_batch", snapshot)
    result = _invoke(["emit", "--format", "ddl", "--config", str(config), "--store", str(store)])
    assert result.exit_code != 0, result.output
    assert "DROP COLUMN" not in result.output, result.output
    assert "store is busy" in result.output, result.output
    assert "nothing was printed" in result.output, result.output
    assert "Traceback" not in result.output, result.output


def test_newer_run_between_snapshot_and_reverify_refuses_reprint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The boundary also guards reprints, which record nothing."""
    from dataprune.cli.app import open_sqlite_services
    from dataprune.core.runs import RunRecord
    from dataprune.services.scan_save import save_table_scan

    USAGE["other"] = 0
    config, store = _setup(tmp_path, monkeypatch, columns=("x", "other"))
    first = _invoke(["emit", "--format", "ddl", "--config", str(config), "--store", str(store)])
    assert first.exit_code == 0, first.output
    assert 'DROP COLUMN "x"' in first.output
    monkeypatch.setenv("DATAPRUNE_STORE_BUSY_TIMEOUT", "0.5")
    original = RecommendationService.snapshot_emit_batch
    state = {"done": False}

    def snapshot(self, adapter, table, columns, *, run_currency_check=None):
        fingerprint = original(
            self,
            adapter,
            table,
            columns,
            run_currency_check=run_currency_check,
        )
        if not state["done"]:
            state["done"] = True
            newer = RunRecord.from_failure(
                table="t",
                adapter="toyemit",
                run_id="job-s",
                error="AdapterError: failed newer scan",
                failed_stage="discover",
            )
            services = open_sqlite_services(store)
            try:
                save_table_scan(services.runs, services.recommendations, newer)
            finally:
                services.close()
        return fingerprint

    monkeypatch.setattr(RecommendationService, "snapshot_emit_batch", snapshot)
    reprinted = _invoke(
        [
            "emit",
            "--format",
            "ddl",
            "--include-emitted",
            "--config",
            str(config),
            "--store",
            str(store),
        ]
    )
    assert reprinted.exit_code != 0, reprinted.output
    assert "DROP COLUMN" not in reprinted.output, reprinted.output
    assert "store is busy" in reprinted.output, reprinted.output
    assert "nothing was printed" in reprinted.output, reprinted.output
    assert "Traceback" not in reprinted.output, reprinted.output


def _recheck_rec(*, events, generation=0, absent=None) -> Recommendation:
    """A recommendation row for direct recheck pins."""
    return Recommendation(
        id="r1",
        adapter="a",
        table="t",
        column="c",
        schema_fingerprint="fp",
        generation=generation,
        state=RecommendationState.APPROVED,
        run_id="run1",
        events=events,
        absent_since_run_id=absent,
    )


def _recheck_event(action, state, seq, reason=None) -> DecisionEvent:
    return DecisionEvent(
        recommendation_id="r1",
        actor="u",
        recorded_at="",
        action=action,
        new_state=state,
        reason=reason,
        seq=seq,
    )


def test_recheck_refuses_absent_column_directly() -> None:
    """The absence recheck fires even with a matching version (defense in depth)."""
    rec = _recheck_rec(
        events=[_recheck_event(DecisionAction.APPROVE, RecommendationState.APPROVED, 1)],
        absent="run-x",
    )
    with pytest.raises(EmitRecheckRefusalError, match="absent"):
        RecommendationService._recheck_emit(rec, "c", expected_version=(0, 1))


def test_recheck_refuses_decision_hold_directly() -> None:
    """The decision-hold recheck fires even with a matching version (defense in depth)."""
    rec = _recheck_rec(
        events=[
            _recheck_event(DecisionAction.APPROVE, RecommendationState.APPROVED, 1),
            _recheck_event(
                DecisionAction.KEEP_ALIVE, RecommendationState.REJECTED, 2, reason="hold"
            ),
        ],
    )
    with pytest.raises(EmitRecheckRefusalError, match="decision hold"):
        RecommendationService._recheck_emit(rec, "c", expected_version=(0, 2))


def test_reopen_between_snapshot_and_reverify_refuses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A reopen attempted between the snapshot and the re-verify refuses.

    The snapshot and the re-verify run inside the publication
    boundary, so the reopen writer blocks on the store lock and
    fails instead of landing between them. The reopen never
    lands: the column stays EMITTED, nothing prints, and the
    refusal names the recovery line.
    """
    config, store = _setup(tmp_path, monkeypatch)
    monkeypatch.setenv("DATAPRUNE_STORE_BUSY_TIMEOUT", "0.5")
    original = RecommendationService.snapshot_emit_batch
    state = {"done": False}

    def snapshot(self, adapter, table, columns, *, run_currency_check=None):
        fingerprint = original(
            self,
            adapter,
            table,
            columns,
            run_currency_check=run_currency_check,
        )
        if not state["done"]:
            state["done"] = True
            holder = SqliteStore(store)
            try:
                holder.decide(
                    "toyemit",
                    "t",
                    "x",
                    actor="tester",
                    action=DecisionAction.REOPEN,
                    reason="reopen between snapshot and re-verify",
                )
            finally:
                holder.close()
        return fingerprint

    monkeypatch.setattr(RecommendationService, "snapshot_emit_batch", snapshot)
    result = _invoke(["emit", "--format", "ddl", "--config", str(config), "--store", str(store)])
    assert result.exit_code != 0, result.output
    assert "DROP COLUMN" not in result.output, result.output
    assert "store is busy" in result.output, result.output
    assert "nothing was printed" in result.output, result.output
    assert "Traceback" not in result.output, result.output
    probe = SqliteStore(store)
    try:
        rec = probe.get("toyemit", "t", "x")
        assert rec is not None
        assert rec.state == RecommendationState.EMITTED
        assert [e for e in rec.events if e.action == DecisionAction.EMIT]
    finally:
        probe.close()


def _run_emit_with_tampered_verify(monkeypatch, *, config, store, tamper):
    """Run emit with verify's decisions read tampered after the snapshot.

    The tamper fakes a decision change the boundary did not
    commit: only the fingerprint comparison can see it. The
    snapshot reads real decisions; the re-verify reads the
    tampered ones.
    """
    original_snapshot = RecommendationService.snapshot_emit_batch
    original_latest = RecommendationService.latest_by_column
    state = {"snapshot_done": False, "tampered": False}

    def snapshot(self, adapter, table, columns, *, run_currency_check=None):
        fingerprint = original_snapshot(
            self,
            adapter,
            table,
            columns,
            run_currency_check=run_currency_check,
        )
        state["snapshot_done"] = True
        return fingerprint

    def latest(self, adapter, table):
        result = original_latest(self, adapter, table)
        if state["snapshot_done"] and not state["tampered"]:
            state["tampered"] = True
            result = dict(result)
            result["x"] = tamper(result["x"])
        return result

    monkeypatch.setattr(RecommendationService, "snapshot_emit_batch", snapshot)
    monkeypatch.setattr(RecommendationService, "latest_by_column", latest)
    return _invoke(["emit", "--format", "ddl", "--config", str(config), "--store", str(store)])


def test_verify_fingerprint_refuses_tampered_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A state change between snapshot and re-verify refuses on the fingerprint.

    Only the fingerprint comparison sees a state the boundary did
    not commit: without the compare, the DROP would print.
    """
    from dataclasses import replace

    config, store = _setup(tmp_path, monkeypatch)

    def tamper(rec):
        return replace(rec, state=RecommendationState.PROPOSED)

    result = _run_emit_with_tampered_verify(monkeypatch, config=config, store=store, tamper=tamper)
    assert result.exit_code != 0, result.output
    assert "DROP COLUMN" not in result.output, result.output
    assert "emit inputs changed" in result.output, result.output
    assert "nothing was printed" in result.output, result.output
    assert "Traceback" not in result.output, result.output


def test_verify_fingerprint_refuses_tampered_last_seq(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A last-event change between snapshot and re-verify refuses on the fingerprint.

    Only the fingerprint's last-event coverage sees a change
    that moves neither state, generation, absence, tags, nor
    currency: without it, the DROP would print.
    """
    from dataclasses import replace

    config, store = _setup(tmp_path, monkeypatch)

    def tamper(rec):
        last = rec.events[-1]
        return replace(rec, events=[*rec.events[:-1], replace(last, seq=last.seq + 1000)])

    result = _run_emit_with_tampered_verify(monkeypatch, config=config, store=store, tamper=tamper)
    assert result.exit_code != 0, result.output
    assert "DROP COLUMN" not in result.output, result.output
    assert "emit inputs changed" in result.output, result.output
    assert "nothing was printed" in result.output, result.output
    assert "Traceback" not in result.output, result.output


def test_busy_store_refuses_at_publication(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A store held by another writer refuses at publication, with the recovery line.

    The holder takes the store lock after recording, so the
    publication transaction blocks past the busy timeout. The
    emission stands (EMITs recorded), nothing prints, and the
    refusal names the recovery line.
    """
    import sqlite3
    import threading
    import time

    import dataprune.cli.commands.emit as emit_module

    config, store = _setup(tmp_path, monkeypatch)
    monkeypatch.setenv("DATAPRUNE_STORE_BUSY_TIMEOUT", "0.5")
    original_record = emit_module._record_emit
    state = {"acquired": None, "thread": None}

    def _hold():
        conn = sqlite3.connect(str(store))
        try:
            conn.execute("BEGIN EXCLUSIVE")
            state["acquired"].set()
            time.sleep(3)
            conn.execute("ROLLBACK")
        finally:
            conn.close()

    def record(ctx, **kwargs):
        result = original_record(ctx, **kwargs)
        acquired = threading.Event()
        state["acquired"] = acquired
        holder = threading.Thread(target=_hold, daemon=True)
        state["thread"] = holder
        holder.start()
        assert acquired.wait(timeout=10), "holder never acquired the store lock"
        return result

    monkeypatch.setattr(emit_module, "_record_emit", record)
    try:
        result = _invoke(
            ["emit", "--format", "ddl", "--config", str(config), "--store", str(store)]
        )
    finally:
        if state["thread"] is not None:
            state["thread"].join(timeout=10)
    assert result.exit_code != 0, result.output
    assert "DROP COLUMN" not in result.output, result.output
    assert "store is busy" in result.output, result.output
    assert "nothing was printed" in result.output, result.output
    assert "Traceback" not in result.output, result.output
    probe = SqliteStore(store)
    try:
        rec = probe.get("toyemit", "t", "x")
        assert rec is not None
        assert [e for e in rec.events if e.action == DecisionAction.EMIT]
    finally:
        probe.close()


def _run_emit_with_failing_currency(monkeypatch, *, config, store, fail_at):
    """Run emit with the run-currency read failing at one flagged call site.

    ``fail_at`` is ``"snapshot"``, ``"verify-first"``, or
    ``"verify-second"``: the wrapped currency read raises a
    disk-I/O error, while every other read passes through.
    """
    from dataprune.services.runs import RunService
    from dataprune.storage.contracts import StoreUnavailableError

    original_snapshot = RecommendationService.snapshot_emit_batch
    original_verify = RecommendationService.verify_emit_snapshot
    original_latest = RunService.latest_run
    state = {"phase": None, "verify_calls": 0}

    def snapshot(self, adapter, table, columns, *, run_currency_check=None):
        state["phase"] = "snapshot"
        try:
            return original_snapshot(
                self,
                adapter,
                table,
                columns,
                run_currency_check=run_currency_check,
            )
        finally:
            state["phase"] = None

    def verify(self, *args, **kwargs):
        state["phase"] = "verify"
        state["verify_calls"] = 0
        try:
            return original_verify(self, *args, **kwargs)
        finally:
            state["phase"] = None

    def latest(self, adapter, table):
        if state["phase"] == "snapshot" and fail_at == "snapshot":
            raise StoreUnavailableError(OSError("disk I/O error"))
        if state["phase"] == "verify":
            state["verify_calls"] += 1
            if (fail_at == "verify-first" and state["verify_calls"] == 1) or (
                fail_at == "verify-second" and state["verify_calls"] == 2
            ):
                raise StoreUnavailableError(OSError("disk I/O error"))
        return original_latest(self, adapter, table)

    monkeypatch.setattr(RecommendationService, "snapshot_emit_batch", snapshot)
    monkeypatch.setattr(RecommendationService, "verify_emit_snapshot", verify)
    monkeypatch.setattr(RunService, "latest_run", latest)
    return _invoke(["emit", "--format", "ddl", "--config", str(config), "--store", str(store)])


@pytest.mark.requires_nonroot
def test_making_directory_writable_after_read_only_refusal_clears_emit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Following the read-only advice (make the directory writable) lets emit succeed.

    The refusal names the store; making its directory writable lets
    the journal be created and the same emit prints the DROP.
    """
    USAGE["other"] = 0
    work = tmp_path / "work"
    work.mkdir()
    store = work / "s.db"
    config, store = _setup(work, monkeypatch, columns=("x", "other"), store=store)
    work.chmod(0o555)
    try:
        refused = _invoke(
            ["emit", "--format", "ddl", "--config", str(config), "--store", str(store)]
        )
    finally:
        work.chmod(0o755)
    from outcomes import assert_ok, assert_refused

    assert_refused(refused, message="readonly")
    emitted = _invoke(["emit", "--format", "ddl", "--config", str(config), "--store", str(store)])
    assert_ok(emitted)
    assert 'DROP COLUMN "x"' in emitted.output, emitted.output


def _assert_batch_currency_refusal(result, *, store: Path) -> None:
    """A batch currency-read failure refuses cleanly, with the recovery line."""
    assert result.exit_code != 0, result.output
    assert "DROP COLUMN" not in result.output, result.output
    assert "could not confirm" in result.output, result.output
    assert "nothing was printed" in result.output, result.output
    assert "Traceback" not in result.output, result.output
    probe = SqliteStore(store)
    try:
        rec = probe.get("toyemit", "t", "x")
        assert rec is not None
        assert [e for e in rec.events if e.action == DecisionAction.EMIT]
    finally:
        probe.close()


def test_snapshot_currency_read_failure_refuses_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A disk-I/O failure in the snapshot's currency read refuses cleanly."""
    config, store = _setup(tmp_path, monkeypatch)
    result = _run_emit_with_failing_currency(
        monkeypatch, config=config, store=store, fail_at="snapshot"
    )
    _assert_batch_currency_refusal(result, store=store)


def test_verify_first_currency_read_failure_refuses_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A disk-I/O failure in the re-verify's first currency read refuses cleanly."""
    config, store = _setup(tmp_path, monkeypatch)
    result = _run_emit_with_failing_currency(
        monkeypatch, config=config, store=store, fail_at="verify-first"
    )
    _assert_batch_currency_refusal(result, store=store)


def test_verify_second_currency_read_failure_refuses_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A disk-I/O failure in the re-verify's second currency read refuses cleanly."""
    config, store = _setup(tmp_path, monkeypatch)
    result = _run_emit_with_failing_currency(
        monkeypatch, config=config, store=store, fail_at="verify-second"
    )
    _assert_batch_currency_refusal(result, store=store)


def test_recheck_refuses_version_mismatch_directly() -> None:
    """The version recheck fires even with no hold and no absence (defense in depth)."""
    rec = _recheck_rec(
        events=[_recheck_event(DecisionAction.APPROVE, RecommendationState.APPROVED, 1)],
    )
    with pytest.raises(EmitRecheckRefusalError, match="changed since selection"):
        RecommendationService._recheck_emit(rec, "c", expected_version=(0, 2))
    RecommendationService._recheck_emit(rec, "c", expected_version=(0, 1))


class _PipeStdout:
    """A stdout standing in for a pipe: fileno only, encoding UTF-8."""

    def __init__(self, fd: int) -> None:
        self._fd = fd
        self.encoding = "utf-8"

    def fileno(self) -> int:
        return self._fd


def test_writer_proceeds_while_emit_stdout_is_stalled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A writer proceeds while emit's stdout is stalled on a full pipe: the locks are released before printing.

    Emit records, rechecks, and assembles the lines under the
    boundary, then releases every lock before writing. The write
    blocks on the full pipe, but a store write succeeds during
    the stall. Only after it succeeds does the test drain the
    pipe, so the writer's success proves the locks were released,
    not waited out.
    """
    import fcntl
    import io
    import os
    import select
    import sys
    import threading
    import time

    from dataprune.cli.app import open_sqlite_services
    from dataprune.cli.commands.emit import emit_removal_instructions

    config, store = _setup(tmp_path, monkeypatch)

    # Fill a pipe so the emit output write blocks.
    read_fd, write_fd = os.pipe()
    flags = fcntl.fcntl(write_fd, fcntl.F_GETFL)
    fcntl.fcntl(write_fd, fcntl.F_SETFL, flags | os.O_NONBLOCK)
    filled = 0
    try:
        while True:
            filled += os.write(write_fd, b"x" * 65536)
    except BlockingIOError:
        pass
    # Back to blocking: the write must block on the full pipe,
    # not fail with EAGAIN.
    fcntl.fcntl(write_fd, fcntl.F_SETFL, flags)

    errors: list[BaseException] = []

    def run_emit() -> None:
        old_stdout, old_stderr = sys.stdout, sys.stderr
        sys.stdout = _PipeStdout(write_fd)  # type: ignore[assignment]
        sys.stderr = io.StringIO()  # type: ignore[assignment]
        try:
            emit_removal_instructions(
                output_format="ddl",
                dialect=None,
                store_path=str(store),
                config_path=str(config),
                table="t",
                run_id=None,
                include_emitted=False,
                acknowledge_unevaluated=None,
                reason=None,
                open_services=open_sqlite_services,
            )
        except BaseException as e:  # noqa: BLE001 - the test reports the emit failure
            errors.append(e)
        finally:
            sys.stdout, sys.stderr = old_stdout, old_stderr

    emit_thread = threading.Thread(target=run_emit, daemon=True)
    emit_thread.start()

    # Wait until emit has recorded: it is past the boundary and
    # blocked in the write, or about to be.
    recorded_deadline = time.monotonic() + 60
    while True:
        probe = SqliteStore(store)
        try:
            rec = probe.get("toyemit", "t", "x")
            recorded = rec is not None and [
                e for e in rec.events if e.action == DecisionAction.EMIT
            ]
        finally:
            probe.close()
        if recorded or time.monotonic() >= recorded_deadline:
            break
        time.sleep(0.1)
    assert recorded, f"emit never recorded; emit errors: {errors}"

    # The writer: a store write (store transaction) succeeds during the stall.
    holder = SqliteStore(store)
    try:
        holder.propose("toyemit", "t", "other", schema_fingerprint="fp", run_id="run_stall")
        assert holder.get("toyemit", "t", "other") is not None
    finally:
        holder.close()

    # Drain the pipe: the fill bytes first, then emit's output.
    drained = b""
    drain_deadline = time.monotonic() + 60
    try:
        while time.monotonic() < drain_deadline:
            readable, _, _ = select.select([read_fd], [], [], 5)
            if readable:
                chunk = os.read(read_fd, 65536)
                if not chunk:
                    break
                drained += chunk
                continue
            if not emit_thread.is_alive():
                break
        emit_thread.join(timeout=60)
        assert not emit_thread.is_alive(), "emit never finished after the drain"
        assert not errors, f"emit raised: {errors}"
    finally:
        os.close(read_fd)
        os.close(write_fd)

    reprint = _invoke(
        [
            "emit",
            "--format",
            "ddl",
            "--config",
            str(config),
            "--store",
            str(store),
            "--include-emitted",
        ]
    )
    assert reprint.exit_code == 0, reprint.output
    assert drained[filled:] == reprint.output.encode("utf-8"), "the stalled emit lost bytes"


def _stalled_emit_with_writer(
    config: Path,
    store: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    writer_argv: list[str] | None = None,
    writer_env: dict[str, str] | None = None,
    writer_command: list[str] | None = None,
    expected_fragment: str,
) -> None:
    """Run emit against a full pipe while a writer lands on the rendered column.

    A clean emit first records the EMIT and captures the verified
    bytes. The stalled reprint then blocks on the full pipe; the
    writer starts only after verification returned, so its hold
    lands after the snapshot but before the DROP line is written.
    The writer must see the already-emitted warning, emit must
    exit 1 with the post-print warning on stderr only, and stdout
    must stay whole lines, byte-identical to the verified output.
    A raw ``writer_command`` runs instead of a dataprune writer:
    it makes no already-emitted warning, so none is expected.
    """
    import fcntl
    import io
    import os
    import select
    import subprocess
    import sys
    import threading
    import time

    from dataprune.cli.app import open_sqlite_services
    from dataprune.cli.commands.emit import emit_removal_instructions

    clean = _invoke(["emit", "--format", "ddl", "--config", str(config), "--store", str(store)])
    assert clean.exit_code == 0, clean.output
    assert "Warning: the statements above" not in clean.output

    verified = threading.Event()
    original_verify = RecommendationService.verify_emit_snapshot

    def verify_and_signal(self, *args, **kwargs):  # type: ignore[no-untyped-def]
        try:
            return original_verify(self, *args, **kwargs)
        finally:
            verified.set()

    monkeypatch.setattr(RecommendationService, "verify_emit_snapshot", verify_and_signal)

    read_fd, write_fd = os.pipe()
    flags = fcntl.fcntl(write_fd, fcntl.F_GETFL)
    fcntl.fcntl(write_fd, fcntl.F_SETFL, flags | os.O_NONBLOCK)
    filled = 0
    try:
        while True:
            filled += os.write(write_fd, b"x" * 65536)
    except BlockingIOError:
        pass
    fcntl.fcntl(write_fd, fcntl.F_SETFL, flags)

    errors: list[BaseException] = []
    captured_err = io.StringIO()

    def run_emit() -> None:
        old_stdout, old_stderr = sys.stdout, sys.stderr
        sys.stdout = _PipeStdout(write_fd)  # type: ignore[assignment]
        sys.stderr = captured_err  # type: ignore[assignment]
        try:
            emit_removal_instructions(
                output_format="ddl",
                dialect=None,
                store_path=str(store),
                config_path=str(config),
                table="t",
                run_id=None,
                include_emitted=True,
                acknowledge_unevaluated=None,
                reason=None,
                open_services=open_sqlite_services,
            )
        except BaseException as e:  # noqa: BLE001 - the test reports the emit failure
            errors.append(e)
        finally:
            sys.stdout, sys.stderr = old_stdout, old_stderr

    emit_thread = threading.Thread(target=run_emit, daemon=True)
    emit_thread.start()
    assert verified.wait(timeout=60), f"emit never verified; emit errors: {errors}"

    src = Path(__file__).resolve().parents[2] / "src"
    if writer_command is not None:
        written = subprocess.run(
            writer_command,
            cwd=tmp_path,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert written.returncode == 0, written.stderr
    else:
        assert writer_argv is not None
        written = subprocess.run(
            [sys.executable, "-m", "dataprune", *writer_argv],
            cwd=tmp_path,
            env=dict(os.environ, PYTHONPATH=str(src), **(writer_env or {})),
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert written.returncode == 0, written.stderr
        assert "already emitted at" in written.stderr, written.stderr
        assert "make sure it isn't executed" in written.stderr, written.stderr

    drained = b""
    drain_deadline = time.monotonic() + 60
    try:
        while time.monotonic() < drain_deadline:
            readable, _, _ = select.select([read_fd], [], [], 5)
            if readable:
                chunk = os.read(read_fd, 65536)
                if not chunk:
                    break
                drained += chunk
                continue
            if not emit_thread.is_alive():
                break
        emit_thread.join(timeout=60)
        assert not emit_thread.is_alive(), "emit never finished after the drain"
    finally:
        os.close(read_fd)
        os.close(write_fd)
    assert len(errors) == 1, f"emit errors: {errors}"
    assert isinstance(errors[0], SystemExit) and errors[0].code == 1, errors
    assert drained[filled:] == clean.output.encode("utf-8"), "stalled emit bytes changed"
    assert drained[filled:].endswith(b"\n"), "stalled emit cut a line"
    emitted_stderr = captured_err.getvalue()
    assert expected_fragment in emitted_stderr, emitted_stderr
    assert "do not run them" in emitted_stderr, emitted_stderr
    assert "re-run" in emitted_stderr and "--include-emitted" in emitted_stderr, emitted_stderr
    assert "DROP COLUMN" not in emitted_stderr, emitted_stderr


def test_reopen_on_rendered_column_during_stalled_print_warns_and_exits_1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A reopen landing on the rendered column mid-print warns twice and exits 1."""
    config, store = _setup(tmp_path, monkeypatch)
    _stalled_emit_with_writer(
        config,
        store,
        tmp_path,
        monkeypatch,
        writer_argv=[
            "reopen",
            "--table",
            "t",
            "--column",
            "x",
            "--reason",
            "recheck",
            "--store",
            str(store),
        ],
        writer_env={},
        expected_fragment="stopped being approved for emission",
    )


def test_healthy_emit_stays_byte_identical_with_exit_0(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A healthy emit prints no post-print warning and reprints byte-identical output."""
    config, store = _setup(tmp_path, monkeypatch)
    first = _invoke(["emit", "--format", "ddl", "--config", str(config), "--store", str(store)])
    assert first.exit_code == 0, first.output
    assert "Warning: the statements above" not in first.output
    reprint = _invoke(
        [
            "emit",
            "--format",
            "ddl",
            "--config",
            str(config),
            "--store",
            str(store),
            "--include-emitted",
        ]
    )
    assert reprint.exit_code == 0, reprint.output
    assert reprint.output == first.output
    assert "Warning: the statements above" not in reprint.output


def test_hold_add_store_warns_once_when_drop_already_emitted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An audited add warns once, then refuses the transition from EMITTED."""
    config, store = _setup(tmp_path, monkeypatch)
    emitted = _invoke(["emit", "--format", "ddl", "--config", str(config), "--store", str(store)])
    assert emitted.exit_code == 0, emitted.output
    added = _invoke(
        [
            "hold",
            "add",
            "--table",
            "t",
            "--column",
            "x",
            "--reason",
            "hold",
            "--store",
            str(store),
        ]
    )
    assert added.exit_code == 1, added.output
    assert added.output.count("already emitted at") == 1, added.output
    assert "make sure it isn't executed" in added.output
    assert "cannot keep_alive" in added.output


def test_reject_warns_when_drop_already_emitted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A rejection warns on stderr, then refuses the transition from EMITTED."""
    config, store = _setup(tmp_path, monkeypatch)
    emitted = _invoke(["emit", "--format", "ddl", "--config", str(config), "--store", str(store)])
    assert emitted.exit_code == 0, emitted.output
    rejected = _invoke(
        [
            "reject",
            "--table",
            "t",
            "--column",
            "x",
            "--reason",
            "used after all",
            "--store",
            str(store),
        ]
    )
    assert rejected.exit_code == 1, rejected.output
    assert "a DROP for `t.x` was already emitted at" in rejected.output
    assert "make sure it isn't executed" in rejected.output
    assert "cannot reject" in rejected.output


def test_reopen_warns_when_drop_already_emitted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A reopen warns on stderr when the column's DROP was already emitted."""
    config, store = _setup(tmp_path, monkeypatch)
    emitted = _invoke(["emit", "--format", "ddl", "--config", str(config), "--store", str(store)])
    assert emitted.exit_code == 0, emitted.output
    reopened = _invoke(
        [
            "reopen",
            "--table",
            "t",
            "--column",
            "x",
            "--reason",
            "recheck",
            "--store",
            str(store),
        ]
    )
    assert reopened.exit_code == 0, reopened.output
    assert "a DROP for `t.x` was already emitted at" in reopened.output
    assert "make sure it isn't executed" in reopened.output


def test_already_emitted_warning_read_failure_stays_silent(capsys) -> None:
    """A warning-read failure never blocks the protective write it guards."""
    from dataprune.cli.store import warn_if_already_emitted

    class _Failing:
        def list(self, *, adapter, table):
            raise RuntimeError("read boom")

    assert warn_if_already_emitted(_Failing(), "dbt", "t", "c") is None
    assert capsys.readouterr().err == ""


def test_broken_pipe_exits_cleanly_with_recovery_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A broken pipe exits cleanly with the already-recorded recovery line."""
    import io
    import os
    import sys

    from dataprune.cli.app import open_sqlite_services
    from dataprune.cli.commands.emit import emit_removal_instructions

    config, store = _setup(tmp_path, monkeypatch)
    read_fd, write_fd = os.pipe()
    os.close(read_fd)  # no reader: the first write gets EPIPE
    old_stdout, old_stderr = sys.stdout, sys.stderr
    captured_err = io.StringIO()
    sys.stdout = _PipeStdout(write_fd)  # type: ignore[assignment]
    sys.stderr = captured_err  # type: ignore[assignment]
    try:
        with pytest.raises(SystemExit) as excinfo:
            emit_removal_instructions(
                output_format="ddl",
                dialect=None,
                store_path=str(store),
                config_path=str(config),
                table="t",
                run_id=None,
                include_emitted=False,
                acknowledge_unevaluated=None,
                reason=None,
                open_services=open_sqlite_services,
            )
    finally:
        sys.stdout, sys.stderr = old_stdout, old_stderr
        os.close(write_fd)
    assert excinfo.value.code == 1
    err = captured_err.getvalue()
    assert "Emission recorded" in err, err
    assert "--include-emitted" in err, err
    assert "Traceback" not in err, err
    probe = SqliteStore(store)
    try:
        rec = probe.get("toyemit", "t", "x")
        assert rec is not None
        assert [e for e in rec.events if e.action == DecisionAction.EMIT]
    finally:
        probe.close()


def test_fifo_with_no_reader_exits_cleanly_with_recovery_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A named FIFO whose reader left exits cleanly with the recovery line, and never hangs."""
    import io
    import os
    import sys
    import threading

    from dataprune.cli.app import open_sqlite_services
    from dataprune.cli.commands.emit import emit_removal_instructions

    config, store = _setup(tmp_path, monkeypatch)
    fifo = tmp_path / "emit_fifo"
    os.mkfifo(fifo)
    opened: list[int] = []

    def open_writer() -> None:
        opened.append(os.open(str(fifo), os.O_WRONLY))

    opener = threading.Thread(target=open_writer, daemon=True)
    opener.start()
    read_fd = os.open(str(fifo), os.O_RDONLY)  # unblocks the writer
    opener.join(timeout=60)
    assert not opener.is_alive(), "the FIFO writer never opened"
    write_fd = opened[0]
    os.close(read_fd)  # the reader leaves: no reader now
    old_stdout, old_stderr = sys.stdout, sys.stderr
    captured_err = io.StringIO()
    sys.stdout = _PipeStdout(write_fd)  # type: ignore[assignment]
    sys.stderr = captured_err  # type: ignore[assignment]
    try:
        with pytest.raises(SystemExit) as excinfo:
            emit_removal_instructions(
                output_format="ddl",
                dialect=None,
                store_path=str(store),
                config_path=str(config),
                table="t",
                run_id=None,
                include_emitted=False,
                acknowledge_unevaluated=None,
                reason=None,
                open_services=open_sqlite_services,
            )
    finally:
        sys.stdout, sys.stderr = old_stdout, old_stderr
        os.close(write_fd)
    assert excinfo.value.code == 1
    err = captured_err.getvalue()
    assert "Emission recorded" in err, err
    assert "--include-emitted" in err, err
    assert "Traceback" not in err, err


def test_prelude_and_tail_preserved(tmp_path: Path) -> None:
    """`{ echo prelude; emit; echo tail; } > f` keeps prelude, emit output and tail in order.

    The file run ends with the completion line the captured
    reprint lacks. Emit runs as a subprocess here (a real
    `python -m dataprune`), so the record uses the real duckdb
    adapter: a subprocess cannot see the toy adapter registered
    in this process.
    """
    import os
    import shlex
    import subprocess
    import sys
    from pathlib import Path

    from helpers import make_run_record, seed_run

    rec = make_run_record(["x"], table="events_wide", adapter="duckdb", run_id="run_prelude")
    store = tmp_path / "rec.db"
    seed_run(store, rec)
    holder = SqliteStore(store)
    try:
        holder.propose("duckdb", "events_wide", "x", schema_fingerprint="fp", run_id="run_prelude")
        holder.decide(
            "duckdb", "events_wide", "x", actor="tester", action="approve", reason="remove"
        )
    finally:
        holder.close()
    src = Path(__file__).resolve().parents[2] / "src"
    out = tmp_path / "out.txt"
    script = (
        "{ echo prelude; "
        f"{shlex.quote(sys.executable)} -m dataprune emit --format ddl "
        f"--store {shlex.quote(str(store))}; "
        f"echo tail; }} > {shlex.quote(str(out))}"
    )
    proc = subprocess.run(
        ["sh", "-c", script],
        cwd=tmp_path,
        env=dict(os.environ, PYTHONPATH=str(src)),
        stderr=subprocess.PIPE,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    assert "Traceback" not in proc.stderr, proc.stderr
    reprint = _invoke(["emit", "--format", "ddl", "--store", str(store), "--include-emitted"])
    assert reprint.exit_code == 0, reprint.output
    assert out.read_bytes() == (
        b"prelude\n"
        + reprint.output.encode("utf-8")
        + b"-- End of DataPrune DDL output: 1 statement.\n"
        + b"tail\n"
    )


def test_stdout_flags_unchanged_after_emit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Emit never touches the stdout fd's flags: the write uses the existing fd as-is."""
    import fcntl
    import io
    import os
    import sys

    from dataprune.cli.app import open_sqlite_services
    from dataprune.cli.commands.emit import emit_removal_instructions

    config, store = _setup(tmp_path, monkeypatch)
    read_fd, write_fd = os.pipe()
    before = fcntl.fcntl(write_fd, fcntl.F_GETFL)
    old_stdout, old_stderr = sys.stdout, sys.stderr
    sys.stdout = _PipeStdout(write_fd)  # type: ignore[assignment]
    sys.stderr = io.StringIO()  # type: ignore[assignment]
    try:
        emit_removal_instructions(
            output_format="ddl",
            dialect=None,
            store_path=str(store),
            config_path=str(config),
            table="t",
            run_id=None,
            include_emitted=False,
            acknowledge_unevaluated=None,
            reason=None,
            open_services=open_sqlite_services,
        )
    finally:
        sys.stdout, sys.stderr = old_stdout, old_stderr
    after = fcntl.fcntl(write_fd, fcntl.F_GETFL)
    assert before == after, "emit changed the stdout fd's flags"
    assert not (after & os.O_NONBLOCK)
    os.close(write_fd)
    received = b""
    while True:
        chunk = os.read(read_fd, 65536)
        if not chunk:
            break
        received += chunk
    os.close(read_fd)
    reprint = _invoke(
        [
            "emit",
            "--format",
            "ddl",
            "--config",
            str(config),
            "--store",
            str(store),
            "--include-emitted",
        ]
    )
    assert reprint.exit_code == 0, reprint.output
    assert received == reprint.output.encode("utf-8"), "the emit output changed"


def test_long_statement_on_pipe_refuses_before_recording(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A SQL statement line longer than PIPE_BUF refuses before recording, when stdout is a pipe."""
    import io
    import os
    import select
    import sys

    from dataprune.cli.app import open_sqlite_services
    from dataprune.cli.commands.emit import emit_removal_instructions

    long_name = "L" * 5000
    COLUMNS[:] = [long_name]
    USAGE.clear()
    USAGE[long_name] = 0
    config, store = _setup(tmp_path, monkeypatch, columns=(long_name,))
    read_fd, write_fd = os.pipe()
    old_stdout, old_stderr = sys.stdout, sys.stderr
    captured_err = io.StringIO()
    sys.stdout = _PipeStdout(write_fd)  # type: ignore[assignment]
    sys.stderr = captured_err  # type: ignore[assignment]
    try:
        with pytest.raises(SystemExit) as excinfo:
            emit_removal_instructions(
                output_format="ddl",
                dialect=None,
                store_path=str(store),
                config_path=str(config),
                table="t",
                run_id=None,
                include_emitted=False,
                acknowledge_unevaluated=None,
                reason=None,
                open_services=open_sqlite_services,
            )
    finally:
        sys.stdout, sys.stderr = old_stdout, old_stderr
    assert excinfo.value.code == 1
    err = captured_err.getvalue()
    assert "Refusing:" in err, err
    assert "atomic-write limit" in err, err
    assert "Traceback" not in err, err
    # Nothing written: the pipe is empty while the write end is still open.
    assert select.select([read_fd], [], [], 0) == ([], [], [])
    os.close(read_fd)
    os.close(write_fd)
    probe = SqliteStore(store)
    try:
        rec = probe.get("toyemit", "t", long_name)
        assert rec is not None
        assert not [e for e in rec.events if e.action == DecisionAction.EMIT]
    finally:
        probe.close()


def test_long_statement_to_regular_file_prints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The same long statement to a regular file prints: the check is pipes only."""
    import io
    import os
    import sys

    from dataprune.cli.app import open_sqlite_services
    from dataprune.cli.commands.emit import emit_removal_instructions

    long_name = "L" * 5000
    COLUMNS[:] = [long_name]
    USAGE.clear()
    USAGE[long_name] = 0
    config, store = _setup(tmp_path, monkeypatch, columns=(long_name,))
    out_path = tmp_path / "emit.txt"
    fd = os.open(str(out_path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC)
    old_stdout, old_stderr = sys.stdout, sys.stderr
    captured_err = io.StringIO()
    sys.stdout = _PipeStdout(fd)  # type: ignore[assignment]
    sys.stderr = captured_err  # type: ignore[assignment]
    try:
        emit_removal_instructions(
            output_format="ddl",
            dialect=None,
            store_path=str(store),
            config_path=str(config),
            table="t",
            run_id=None,
            include_emitted=False,
            acknowledge_unevaluated=None,
            reason=None,
            open_services=open_sqlite_services,
        )
    finally:
        sys.stdout, sys.stderr = old_stdout, old_stderr
        os.close(fd)
    assert "Traceback" not in captured_err.getvalue(), captured_err.getvalue()
    written = out_path.read_bytes()
    assert f'DROP COLUMN "{long_name}"'.encode() in written
    reprint = _invoke(
        [
            "emit",
            "--format",
            "ddl",
            "--config",
            str(config),
            "--store",
            str(store),
            "--include-emitted",
        ]
    )
    assert reprint.exit_code == 0, reprint.output
    assert written == (
        reprint.output.encode("utf-8") + b"-- End of DataPrune DDL output: 1 statement.\n"
    ), "the file output changed"


def test_statement_lines_at_pipe_buf_boundary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Statement lines at the pipe atomic-write limit: PIPE_BUF - 1 and PIPE_BUF print, PIPE_BUF + 1 refuses.

    The DROP line is 32 + len(name) bytes, including the newline.
    """
    import io
    import os
    import select
    import sys

    from dataprune.cli.app import open_sqlite_services
    from dataprune.cli.commands.emit import emit_removal_instructions

    pipe_buf = select.PIPE_BUF
    cases = [
        ("under", pipe_buf - 1 - 32, False),
        ("at", pipe_buf - 32, False),
        ("over", pipe_buf + 1 - 32, True),
    ]
    for label, name_len, refuses in cases:
        name = "B" * name_len
        COLUMNS[:] = [name]
        USAGE.clear()
        USAGE[name] = 0
        sub = tmp_path / label
        sub.mkdir()
        config, store = _setup(sub, monkeypatch, columns=(name,))
        read_fd, write_fd = os.pipe()
        old_stdout, old_stderr = sys.stdout, sys.stderr
        captured_err = io.StringIO()
        sys.stdout = _PipeStdout(write_fd)  # type: ignore[assignment]
        sys.stderr = captured_err  # type: ignore[assignment]
        try:
            if refuses:
                with pytest.raises(SystemExit) as excinfo:
                    emit_removal_instructions(
                        output_format="ddl",
                        dialect=None,
                        store_path=str(store),
                        config_path=str(config),
                        table="t",
                        run_id=None,
                        include_emitted=False,
                        acknowledge_unevaluated=None,
                        reason=None,
                        open_services=open_sqlite_services,
                    )
                assert excinfo.value.code == 1
                assert "atomic-write limit" in captured_err.getvalue(), captured_err.getvalue()
            else:
                emit_removal_instructions(
                    output_format="ddl",
                    dialect=None,
                    store_path=str(store),
                    config_path=str(config),
                    table="t",
                    run_id=None,
                    include_emitted=False,
                    acknowledge_unevaluated=None,
                    reason=None,
                    open_services=open_sqlite_services,
                )
        finally:
            sys.stdout, sys.stderr = old_stdout, old_stderr
        if refuses:
            assert select.select([read_fd], [], [], 0) == ([], [], [])
            probe = SqliteStore(store)
            try:
                rec = probe.get("toyemit", "t", name)
                assert rec is not None
                assert not [e for e in rec.events if e.action == DecisionAction.EMIT]
            finally:
                probe.close()
            os.close(write_fd)
            os.close(read_fd)
        else:
            os.close(write_fd)
            received = b""
            while True:
                chunk = os.read(read_fd, 65536)
                if not chunk:
                    break
                received += chunk
            os.close(read_fd)
            reprint = _invoke(
                [
                    "emit",
                    "--format",
                    "ddl",
                    "--config",
                    str(config),
                    "--store",
                    str(store),
                    "--include-emitted",
                ]
            )
            assert reprint.exit_code == 0, reprint.output
            assert received == reprint.output.encode("utf-8"), f"line at {label} changed the output"


def test_disk_full_rolls_back_partial_line(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A disk-full write to a regular file rolls back the partial line, leaving no partial statement.

    The statement line's first write is short (part of the line),
    then the next write fails with ENOSPC, as a real disk does;
    the file ends at the first line (whole), not mid-statement.
    The emission stands, with the already-recorded recovery line.
    """
    import errno
    import io
    import os
    import sys

    from dataprune.cli.app import open_sqlite_services
    from dataprune.cli.commands.emit import emit_removal_instructions

    config, store = _setup(tmp_path, monkeypatch)
    out_path = tmp_path / "emit.txt"
    fd = os.open(str(out_path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC)
    real_write = os.write
    state = {"short_written": False}

    def failing_write(fd_arg: int, data: bytes) -> int:
        if state["short_written"]:
            # The disk stays full after the first failure.
            raise OSError(errno.ENOSPC, "No space left on device")
        if b"DROP COLUMN" in bytes(data):
            # Short first, as a real disk does: write part of the
            # line and return the short count; the next write
            # fails, and the rollback removes the partial line.
            part = bytes(data)[: len(data) // 2]
            written = real_write(fd_arg, part)
            state["short_written"] = True
            return written
        return real_write(fd_arg, data)

    monkeypatch.setattr(os, "write", failing_write)
    old_stdout, old_stderr = sys.stdout, sys.stderr
    captured_err = io.StringIO()
    sys.stdout = _PipeStdout(fd)  # type: ignore[assignment]
    sys.stderr = captured_err  # type: ignore[assignment]
    try:
        with pytest.raises(SystemExit) as excinfo:
            emit_removal_instructions(
                output_format="ddl",
                dialect=None,
                store_path=str(store),
                config_path=str(config),
                table="t",
                run_id=None,
                include_emitted=False,
                acknowledge_unevaluated=None,
                reason=None,
                open_services=open_sqlite_services,
            )
    finally:
        sys.stdout, sys.stderr = old_stdout, old_stderr
        os.close(fd)
    assert excinfo.value.code == 1
    err = captured_err.getvalue()
    assert "Emission recorded" in err, err
    assert "--include-emitted" in err, err
    assert "Traceback" not in err, err
    written = out_path.read_bytes()
    # The header (first line) stands; the statement line is gone,
    # not cut mid-statement.
    assert b"DROP COLUMN" not in written, written
    assert written.endswith(b"\n"), written
    reprint = _invoke(
        [
            "emit",
            "--format",
            "ddl",
            "--config",
            str(config),
            "--store",
            str(store),
            "--include-emitted",
        ]
    )
    assert reprint.exit_code == 0, reprint.output
    assert written == reprint.output.encode("utf-8").splitlines(keepends=True)[0]


@pytest.mark.parametrize("post_record_delay", [0, 1])
def test_ctrl_c_during_stalled_print_exits_130_with_recovery_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, post_record_delay: float
) -> None:
    """Ctrl-C during a stalled print exits 130 with the already-recorded recovery line.

    The patched ``os.write`` on stdout's fd sets ``write_started``
    and spins instead of blocking on a full pipe; a thread calls
    ``_thread.interrupt_main(signal.SIGINT)`` once that event is
    set, so the interrupt always lands inside the print's
    handler. The print catches the interrupt, prints the
    recovery line, and exits 130.

    A launcher that ignores SIGINT would make the interrupt a
    no-op and the stalled write hang forever, so the test
    restores the interrupting handler first, and a 30-second
    alarm bounds the wait so a stuck print fails instead.

    ``post_record_delay`` widens the post-record window before
    the print by sleeping in the batch snapshot: with a 1 s
    delay, the old poll-plus-sleep synchronization sent SIGINT
    during the snapshot and the interrupt escaped, crashing
    the worker. The write-started event makes the delay
    irrelevant: the interrupt waits for the print either way.

    The stall is simulated, not a real full pipe: a real
    blocking ``os.write`` races the interrupt (a signal landing
    after the write-started event but before the syscall, or
    delivered to another thread by process-directed ``kill``,
    leaves the main thread blocked with the handler deferred
    until the alarm). The patched write spins in Python, and
    the interrupter raises in the main thread directly, so the
    interrupt lands inside the stalled write every time.
    """
    import _thread
    import io
    import os
    import signal
    import sys
    import threading
    import time

    from dataprune.cli.app import open_sqlite_services
    from dataprune.cli.commands.emit import emit_removal_instructions

    config, store = _setup(tmp_path, monkeypatch)
    # The pipe is never filled: the stall below is simulated in
    # the patched write, so no real blocking syscall is involved.
    read_fd, write_fd = os.pipe()
    if post_record_delay:
        # Widen the post-record window: the snapshot runs after
        # recording and before the print, so sleeping here holds
        # the interrupt's old landing spot open.
        from dataprune.services.recommendations import RecommendationService

        real_snapshot = RecommendationService.snapshot_emit_batch

        def _delayed_snapshot(self, *args, **kwargs):
            time.sleep(post_record_delay)
            return real_snapshot(self, *args, **kwargs)

        monkeypatch.setattr(RecommendationService, "snapshot_emit_batch", _delayed_snapshot)
    done = threading.Event()
    write_started = threading.Event()
    kill_lock = threading.Lock()

    def send_interrupt() -> None:
        # Wait until emit is provably inside the print's handler
        # window: the first write to stdout's fd. The old
        # poll-until-recorded plus a fixed sleep guessed at that
        # point and lost under load, so the interrupt landed in
        # the post-record work and escaped the test, crashing the
        # worker. Interrupt the main thread directly: a
        # process-directed kill can be delivered to another
        # thread, deferring the handler past the stalled write.
        # The done check and the interrupt run under one lock
        # the main thread also takes to set done, so no
        # interrupt can land after emit has finished.
        deadline = time.monotonic() + 60
        while not write_started.wait(timeout=0.1):
            if done.is_set() or time.monotonic() >= deadline:
                return
        with kill_lock:
            if not done.is_set():
                _thread.interrupt_main(signal.SIGINT)

    interrupter = threading.Thread(target=send_interrupt, daemon=True)
    interrupter.start()
    old_stdout, old_stderr = sys.stdout, sys.stderr
    captured_err = io.StringIO()
    sys.stdout = _PipeStdout(write_fd)  # type: ignore[assignment]
    sys.stderr = captured_err  # type: ignore[assignment]
    previous_sigint = signal.getsignal(signal.SIGINT)
    if previous_sigint in (signal.SIG_IGN, signal.SIG_DFL):
        # A non-interrupting handler is inherited: SIGINT ignored
        # at launch (nohup-style or background launchers) makes
        # the self-interrupt a no-op, and SIG_DFL — left behind
        # by an earlier test driving main() through a Ctrl-C,
        # which restores the default handler before exiting 130
        # — kills the worker outright. Either way the test needs
        # the interrupting handler to see the interrupt at all.
        signal.signal(signal.SIGINT, signal.default_int_handler)

    def _stalled_print_timed_out(signum, frame) -> None:
        # pytest.fail, not an OSError: emit's write-error path would
        # catch a TimeoutError and exit 1, hiding the stall behind
        # a bare exit-code assertion.
        pytest.fail("the stalled print did not finish within 30 s")

    previous_sigalrm = signal.getsignal(signal.SIGALRM)
    signal.signal(signal.SIGALRM, _stalled_print_timed_out)
    signal.alarm(30)
    # Stall the first write to stdout's fd in Python: emit
    # writes the assembled lines with os.write on stdout's fd,
    # inside the print's KeyboardInterrupt handler, so the event
    # fires only once the interrupt is guaranteed to land in
    # that handler. Spinning here, instead of blocking in the
    # real write on a full pipe, leaves the main thread in
    # Python code, where interrupt_main's handler runs at once:
    # a real syscall has no such guarantee (see the docstring).
    real_write = os.write

    def stalling_write(fd_arg, data):
        if fd_arg == write_fd:
            write_started.set()
            while not done.is_set():
                time.sleep(0.05)
            return len(data)
        return real_write(fd_arg, data)

    monkeypatch.setattr(os, "write", stalling_write)
    try:
        with pytest.raises(SystemExit) as excinfo:
            emit_removal_instructions(
                output_format="ddl",
                dialect=None,
                store_path=str(store),
                config_path=str(config),
                table="t",
                run_id=None,
                include_emitted=False,
                acknowledge_unevaluated=None,
                reason=None,
                open_services=open_sqlite_services,
            )
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous_sigalrm)
        if previous_sigint in (signal.SIG_IGN, signal.SIG_DFL):
            signal.signal(signal.SIGINT, previous_sigint)
        sys.stdout, sys.stderr = old_stdout, old_stderr
        with kill_lock:
            done.set()
        os.close(read_fd)
        os.close(write_fd)
    interrupter.join(timeout=60)
    assert not interrupter.is_alive(), "the interrupter thread never finished"
    assert excinfo.value.code == 130, excinfo.value.code
    err = captured_err.getvalue()
    assert "Emission recorded" in err, err
    assert "--include-emitted" in err, err
    assert "Traceback" not in err, err
    probe = SqliteStore(store)
    try:
        rec = probe.get("toyemit", "t", "x")
        assert rec is not None
        assert [e for e in rec.events if e.action == DecisionAction.EMIT]
    finally:
        probe.close()


def test_statement_check_uses_512_when_pipe_buf_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without `select.PIPE_BUF` (Windows), the statement check falls back to 512 instead of crashing.

    A statement line longer than 512 bytes refuses, with the
    fallback limit named in the message. Nothing is recorded.
    """
    import io
    import os
    import select
    import sys

    from dataprune.cli.app import open_sqlite_services
    from dataprune.cli.commands.emit import emit_removal_instructions

    name = "M" * 968  # DROP line of 1,000 bytes: over 512, under the Unix limit.
    COLUMNS[:] = [name]
    USAGE.clear()
    USAGE[name] = 0
    config, store = _setup(tmp_path, monkeypatch, columns=(name,))
    monkeypatch.delattr(select, "PIPE_BUF")
    read_fd, write_fd = os.pipe()
    old_stdout, old_stderr = sys.stdout, sys.stderr
    captured_err = io.StringIO()
    sys.stdout = _PipeStdout(write_fd)  # type: ignore[assignment]
    sys.stderr = captured_err  # type: ignore[assignment]
    try:
        with pytest.raises(SystemExit) as excinfo:
            emit_removal_instructions(
                output_format="ddl",
                dialect=None,
                store_path=str(store),
                config_path=str(config),
                table="t",
                run_id=None,
                include_emitted=False,
                acknowledge_unevaluated=None,
                reason=None,
                open_services=open_sqlite_services,
            )
    finally:
        sys.stdout, sys.stderr = old_stdout, old_stderr
        os.close(read_fd)
        os.close(write_fd)
    assert excinfo.value.code == 1
    err = captured_err.getvalue()
    assert "Refusing:" in err, err
    assert "512 bytes" in err, err
    assert "Traceback" not in err, err
    assert "AttributeError" not in err, err
    probe = SqliteStore(store)
    try:
        rec = probe.get("toyemit", "t", name)
        assert rec is not None
        assert not [e for e in rec.events if e.action == DecisionAction.EMIT]
    finally:
        probe.close()


def test_kill_mid_write_receives_only_whole_lines() -> None:
    """A child killed mid-write leaves only whole lines in the pipe.

    The child writes many lines into a slow pipe reader; the
    parent kills it after receiving 8 KiB. Each line goes out
    with one write of at most PIPE_BUF bytes, so a kill between
    writes cannot cut a statement, and a kill during a line's
    atomic write cannot either. A writer that sent the whole
    output in one write would leave a partial line.
    """
    import contextlib
    import os
    import select
    import signal
    import subprocess
    import sys
    import time
    from pathlib import Path

    src = Path(__file__).resolve().parents[2] / "src"
    child_code = (
        "import os, sys, select as select_module\n"
        "sys.path.insert(0, os.environ.get('PYTHONPATH', ''))\n"
        "import dataprune.cli.commands.emit as emit_module\n"
        "line_len = select_module.PIPE_BUF - 12\n"
        "lines = []\n"
        "for i in range(200):\n"
        "    name = f'k{i:05d}_' + 'y' * (line_len - 39)\n"
        '    lines.append(f\'ALTER TABLE "t" DROP COLUMN "{name}";\\n\')\n'
        "emit_module._write_emit_output_lines(lines)\n"
    )
    read_fd, write_fd = os.pipe()
    child: subprocess.Popen | None = None
    try:
        child = subprocess.Popen(
            [sys.executable, "-c", child_code],
            stdout=write_fd,
            stderr=subprocess.PIPE,
            stdin=subprocess.DEVNULL,
            env={**os.environ, "PYTHONPATH": str(src)},
            close_fds=True,
        )
        os.close(write_fd)
        write_fd = -1
        # Slow reader: 1 KiB at a time, so the child is blocked
        # mid-write when killed. Wait on progress, not a fixed sleep:
        # keep waiting until 8192 bytes have arrived or the deadline
        # passes, however slow the child is to start. A single quiet
        # interval is not a failure.
        received = b""
        deadline = time.monotonic() + 120
        exited_early = False
        while len(received) < 8192:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            ready, _, _ = select.select([read_fd], [], [], remaining)
            if not ready:
                continue
            chunk = os.read(read_fd, 1024)
            if not chunk:
                exited_early = True
                break
            received += chunk
        if len(received) < 8192:
            status = child.poll()
            err = b""
            if status is not None and child.stderr is not None:
                err = child.stderr.read()
            raise AssertionError(
                f"the child never wrote enough to kill mid-write "
                f"(received {len(received)} bytes; exited_early={exited_early}, "
                f"child status={status}, stderr={err!r}); "
                "it may never have started"
            )
        assert child.poll() is None, "the child finished before the kill"
        os.kill(child.pid, signal.SIGKILL)
        assert child.wait(timeout=60) == -signal.SIGKILL, "the child did not die from SIGKILL"
        assert child.stderr is not None
        assert child.stderr.read() == b"", "the child printed to stderr"
        # Drain whatever the child wrote before dying.
        while True:
            chunk = os.read(read_fd, 65536)
            if not chunk:
                break
            received += chunk
    finally:
        if child is not None and child.poll() is None:
            child.kill()
            child.wait()
        if child is not None and child.stderr is not None:
            child.stderr.close()
        for fd in (read_fd, write_fd):
            if fd >= 0:
                with contextlib.suppress(OSError):
                    os.close(fd)
        if child is not None and child.stderr is not None:
            child.stderr.close()
    # Whole-line prefix of the child's output: the line length is
    # just under PIPE_BUF, so a slot-aligned cut lands mid-line.
    pipe_buf = select.PIPE_BUF - 12
    expected = b"".join(
        f'ALTER TABLE "t" DROP COLUMN "k{i:05d}_{"y" * (pipe_buf - 39)}";\n'.encode()
        for i in range(200)
    )
    assert received, "the reader received nothing before the kill"
    assert expected.startswith(received), "the pipe holds a prefix of the whole output"
    assert received.endswith(b"\n"), "the pipe ends mid-line"


def test_append_mode_file_never_truncated_on_disk_full(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On `>>`, a disk-full write never truncates the file: the existing content is untouched.

    With an append-mode target the offset is not emit's: a
    rollback to `lseek(SEEK_CUR)` (0 before the first write)
    would wipe the existing file. The write fails with ENOSPC
    on the first line, the file keeps its old content, and
    emit exits with the recovery line.
    """
    import errno
    import io
    import os
    import sys

    from dataprune.cli.app import open_sqlite_services
    from dataprune.cli.commands.emit import emit_removal_instructions

    config, store = _setup(tmp_path, monkeypatch)
    out_path = tmp_path / "emit.txt"
    existing = b"old line 1\nold line 2\n" + b"x" * 3000 + b"\n"
    out_path.write_bytes(existing)
    fd = os.open(str(out_path), os.O_WRONLY | os.O_APPEND)

    def failing_write(fd_arg: int, data: bytes) -> int:
        # The disk is full from the start: the first write fails
        # with nothing written.
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(os, "write", failing_write)
    old_stdout, old_stderr = sys.stdout, sys.stderr
    captured_err = io.StringIO()
    sys.stdout = _PipeStdout(fd)  # type: ignore[assignment]
    sys.stderr = captured_err  # type: ignore[assignment]
    try:
        with pytest.raises(SystemExit) as excinfo:
            emit_removal_instructions(
                output_format="ddl",
                dialect=None,
                store_path=str(store),
                config_path=str(config),
                table="t",
                run_id=None,
                include_emitted=False,
                acknowledge_unevaluated=None,
                reason=None,
                open_services=open_sqlite_services,
            )
    finally:
        sys.stdout, sys.stderr = old_stdout, old_stderr
        os.close(fd)
    assert excinfo.value.code == 1
    err = captured_err.getvalue()
    assert "Emission recorded" in err, err
    assert "--include-emitted" in err, err
    assert "Traceback" not in err, err
    assert out_path.read_bytes() == existing, "the append-mode file was truncated"


def test_grouped_redirect_rollback_has_no_nul_gap(tmp_path: Path) -> None:
    """A grouped redirect after a disk-full rollback has no NUL gap: prelude plus header plus tail.

    The shell shares one open file description across echo, emit
    and echo. Emit's rollback truncates the partial line and
    puts the offset back at the line's start, so the tail lands
    right after the header with no NUL gap. Emit runs as a
    subprocess (a real `python` with an injected ENOSPC), so the
    record uses the real duckdb adapter.
    """
    import os
    import shlex
    import subprocess
    import sys
    from pathlib import Path

    from helpers import make_run_record, seed_run

    rec = make_run_record(["x"], table="events_wide", adapter="duckdb", run_id="run_grouped")
    store = tmp_path / "rec.db"
    seed_run(store, rec)
    holder = SqliteStore(store)
    try:
        holder.propose("duckdb", "events_wide", "x", schema_fingerprint="fp", run_id="run_grouped")
        holder.decide(
            "duckdb", "events_wide", "x", actor="tester", action="approve", reason="remove"
        )
    finally:
        holder.close()
    src = Path(__file__).resolve().parents[2] / "src"
    inject = tmp_path / "inject_enospc.py"
    inject.write_text(
        "import errno\n"
        "import os\n"
        "real_write = os.write\n"
        "state = {'short_written': False}\n"
        "def failing_write(fd, data):\n"
        "    if state['short_written']:\n"
        "        raise OSError(errno.ENOSPC, 'No space left on device')\n"
        "    if b'DROP COLUMN' in bytes(data):\n"
        "        part = bytes(data)[: len(data) // 2]\n"
        "        written = real_write(fd, part)\n"
        "        state['short_written'] = True\n"
        "        return written\n"
        "    return real_write(fd, data)\n"
        "os.write = failing_write\n"
        "from dataprune.cli.app import cli\n"
        "cli()\n",
        encoding="utf-8",
    )
    out = tmp_path / "out.txt"
    script = (
        "{ echo prelude; "
        f"{shlex.quote(sys.executable)} {shlex.quote(str(inject))} emit --format ddl "
        f"--store {shlex.quote(str(store))}; "
        f"echo tail; }} > {shlex.quote(str(out))}"
    )
    proc = subprocess.run(
        ["sh", "-c", script],
        cwd=tmp_path,
        env=dict(os.environ, PYTHONPATH=str(src)),
        stderr=subprocess.PIPE,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    assert "Traceback" not in proc.stderr, proc.stderr
    assert "Emission recorded" in proc.stderr, proc.stderr
    content = out.read_bytes()
    assert b"\x00" not in content, "NUL gap after the rollback"
    assert content.startswith(b"prelude\n"), content
    assert content.endswith(b"tail\n"), content
    assert b"DROP COLUMN" not in content, content
    reprint = _invoke(["emit", "--format", "ddl", "--store", str(store), "--include-emitted"])
    assert reprint.exit_code == 0, reprint.output
    lines = reprint.output.encode("utf-8").splitlines(keepends=True)
    assert b"DROP COLUMN" in lines[-1], "the DROP is not the last line"
    # Everything before the DROP (the header lines) stands; the
    # partial DROP was rolled back.
    assert content == b"prelude\n" + b"".join(lines[:-1]) + b"tail\n"


def test_foreign_write_between_short_write_and_failure_is_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A foreign write between emit's short write and the failure leaves the foreign bytes intact.

    Another process writing to the same descriptor (`exec 3>f`)
    moves the offset past the line's start plus emit's own
    bytes, so the rollback must not run: truncating would lose
    that writer's line. The file keeps the partial statement
    and the foreign bytes, and emit exits with the recovery line.
    """
    import errno
    import io
    import os
    import sys

    from dataprune.cli.app import open_sqlite_services
    from dataprune.cli.commands.emit import emit_removal_instructions

    config, store = _setup(tmp_path, monkeypatch)
    out_path = tmp_path / "emit.txt"
    fd = os.open(str(out_path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC)
    real_write = os.write
    state = {"short_written": False}
    foreign = b"FOREIGN\n"

    def failing_write(fd_arg: int, data: bytes) -> int:
        if state["short_written"]:
            raise OSError(errno.ENOSPC, "No space left on device")
        if b"DROP COLUMN" in bytes(data):
            part = bytes(data)[: len(data) // 2]
            written = real_write(fd_arg, part)
            # A foreign writer on the same descriptor, between
            # emit's short write and the failure.
            real_write(fd_arg, foreign)
            state["short_written"] = True
            return written
        return real_write(fd_arg, data)

    monkeypatch.setattr(os, "write", failing_write)
    old_stdout, old_stderr = sys.stdout, sys.stderr
    captured_err = io.StringIO()
    sys.stdout = _PipeStdout(fd)  # type: ignore[assignment]
    sys.stderr = captured_err  # type: ignore[assignment]
    try:
        with pytest.raises(SystemExit) as excinfo:
            emit_removal_instructions(
                output_format="ddl",
                dialect=None,
                store_path=str(store),
                config_path=str(config),
                table="t",
                run_id=None,
                include_emitted=False,
                acknowledge_unevaluated=None,
                reason=None,
                open_services=open_sqlite_services,
            )
    finally:
        sys.stdout, sys.stderr = old_stdout, old_stderr
        os.close(fd)
    assert excinfo.value.code == 1
    err = captured_err.getvalue()
    assert "Emission recorded" in err, err
    assert "--include-emitted" in err, err
    assert "Traceback" not in err, err
    reprint = _invoke(
        [
            "emit",
            "--format",
            "ddl",
            "--config",
            str(config),
            "--store",
            str(store),
            "--include-emitted",
        ]
    )
    assert reprint.exit_code == 0, reprint.output
    lines = reprint.output.encode("utf-8").splitlines(keepends=True)
    header = lines[0]
    drop = lines[-1]
    assert b"DROP COLUMN" in drop
    # The rollback was skipped: the partial statement and the
    # foreign bytes both stand.
    assert out_path.read_bytes() == header + drop[: len(drop) // 2] + foreign


def test_failing_ftruncate_leaves_the_offset_where_it_was(tmp_path: Path) -> None:
    """A failing ftruncate leaves the offset where it was: no lseek reset, and the partial line stands.

    The shell shares one open file description across echo, emit
    and echo. Emit's rollback cannot truncate (ftruncate fails),
    so the offset must stay after the partial line: the tail
    then lands right after it, instead of overwriting it.
    Emit runs as a subprocess (a real `python` with injected
    failures), so the record uses the real duckdb adapter.
    """
    import os
    import shlex
    import subprocess
    import sys
    from pathlib import Path

    from helpers import make_run_record, seed_run

    rec = make_run_record(["x"], table="events_wide", adapter="duckdb", run_id="run_ftruncate")
    store = tmp_path / "rec.db"
    seed_run(store, rec)
    holder = SqliteStore(store)
    try:
        holder.propose(
            "duckdb", "events_wide", "x", schema_fingerprint="fp", run_id="run_ftruncate"
        )
        holder.decide(
            "duckdb", "events_wide", "x", actor="tester", action="approve", reason="remove"
        )
    finally:
        holder.close()
    src = Path(__file__).resolve().parents[2] / "src"
    inject = tmp_path / "inject_ftruncate.py"
    inject.write_text(
        "import errno\n"
        "import os\n"
        "real_write = os.write\n"
        "state = {'short_written': False}\n"
        "def failing_write(fd, data):\n"
        "    if state['short_written']:\n"
        "        raise OSError(errno.ENOSPC, 'No space left on device')\n"
        "    if b'DROP COLUMN' in bytes(data):\n"
        "        part = bytes(data)[: len(data) // 2]\n"
        "        written = real_write(fd, part)\n"
        "        state['short_written'] = True\n"
        "        return written\n"
        "    return real_write(fd, data)\n"
        "def failing_ftruncate(fd, length):\n"
        "    raise OSError(errno.EPERM, 'ftruncate failed')\n"
        "os.write = failing_write\n"
        "os.ftruncate = failing_ftruncate\n"
        "from dataprune.cli.app import cli\n"
        "cli()\n",
        encoding="utf-8",
    )
    out = tmp_path / "out.txt"
    script = (
        "{ echo prelude; "
        f"{shlex.quote(sys.executable)} {shlex.quote(str(inject))} emit --format ddl "
        f"--store {shlex.quote(str(store))}; "
        f"echo tail; }} > {shlex.quote(str(out))}"
    )
    proc = subprocess.run(
        ["sh", "-c", script],
        cwd=tmp_path,
        env=dict(os.environ, PYTHONPATH=str(src)),
        stderr=subprocess.PIPE,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    assert "Traceback" not in proc.stderr, proc.stderr
    assert "Emission recorded" in proc.stderr, proc.stderr
    content = out.read_bytes()
    assert b"\x00" not in content, "NUL gap after the failed rollback"
    assert content.startswith(b"prelude\n"), content
    assert content.endswith(b"tail\n"), content
    reprint = _invoke(["emit", "--format", "ddl", "--store", str(store), "--include-emitted"])
    assert reprint.exit_code == 0, reprint.output
    lines = reprint.output.encode("utf-8").splitlines(keepends=True)
    header_lines = [line for line in lines if b"DROP COLUMN" not in line]
    drop = next(line for line in lines if b"DROP COLUMN" in line)
    # The partial statement stands (ftruncate failed), the tail
    # lands right after it (the offset was not reset), and the
    # header lines stand.
    assert content == b"prelude\n" + b"".join(header_lines) + drop[: len(drop) // 2] + b"tail\n"
