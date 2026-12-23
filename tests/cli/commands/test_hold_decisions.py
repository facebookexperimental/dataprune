# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Hold decisions: shorter holds never win, and an expired hold falls back
to a live reject.

Reached through the CLI (hold add, hold remove, reopen, hold list,
scan, approve, emit) plus the store helpers the pipeline calls directly.
Dates are relative so the suite never ages out.
"""

from __future__ import annotations

import json
import textwrap
from pathlib import Path

import pytest
from guard_contexts import make_guard_context
from helpers import _future_expiry, _past_expiry
from store_harness import SqliteStore
from strict_cli_runner import StrictCliRunner

from dataprune.cli.app import cli
from dataprune.core.recommendations import (
    DecisionAction,
    RecommendationState,
    live_keep_alive_hold,
    operative_reject,
)

TABLE = "orders"
UID = "model.test.orders"
COLUMN = "amount"


SHORT = _future_expiry(30)
LONG = _future_expiry(365)
PAST = _past_expiry(30)
PAST_FAR = _past_expiry(90)
PAST_MID = _past_expiry(60)
PAST_RECENT = _past_expiry(10)


@pytest.fixture
def workdir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """File tags land in the working directory; keep them out of the repo."""
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _write_manifest(tmp_path: Path) -> Path:
    manifest = {
        "metadata": {
            "dbt_schema_version": "https://schemas.getdbt.com/dbt/manifest/v12.json",
            "adapter_type": "duckdb",
        },
        "nodes": {
            "model.test.orders": {
                "unique_id": "model.test.orders",
                "name": TABLE,
                "resource_type": "model",
                "package_name": "test",
                "schema": "analytics",
                "database": "prod",
                "alias": "orders",
                "columns": {
                    "amount": {"name": "amount", "data_type": "DECIMAL"},
                    "status": {"name": "status", "data_type": "VARCHAR"},
                },
                "depends_on": {"nodes": []},
                "compiled_code": "select 1",
            },
        },
        "child_map": {},
    }
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    return path


def _scan(tmp_path: Path, store: Path, track: Path | None = None):
    args = [
        "scan",
        "--adapter",
        "dbt",
        "--table",
        TABLE,
        "--adapter-option",
        f"manifest={str(_write_manifest(tmp_path))}",
        "--no-notify",
        "--store",
        str(store),
    ]
    result = StrictCliRunner().invoke(cli, args)
    assert result.exit_code == 0, f"scan failed: {result.output}\n{result.exception}"
    if track is not None:
        exported = StrictCliRunner().invoke(
            cli,
            [
                "runs",
                "export",
                "--latest",
                "--store",
                str(store),
                "--output",
                str(track),
            ],
        )
        assert exported.exit_code == 0, exported.output
    return result


def _open(store: Path) -> SqliteStore:
    return SqliteStore(store)


# --- (b) decision holds: longest live expiry wins ---


def _hold(
    store: SqliteStore,
    actor: str,
    reason: str,
    expires_at: str | None,
):
    return store.decide(
        "dbt",
        UID,
        COLUMN,
        actor=actor,
        action=DecisionAction.KEEP_ALIVE,
        reason=reason,
        expires_at=expires_at,
    )


def _lapsed_hold(
    store: SqliteStore,
    actor: str,
    reason: str,
    expires_at: str,
):
    """Insert a hold that was recorded live and has since lapsed.

    decide() refuses an already-past expiry, so scenarios needing a
    lapsed hold build it with the shared helper instead of recording
    a past expiry directly.
    """
    from helpers import insert_lapsed_keep_alive_hold

    insert_lapsed_keep_alive_hold(store, "dbt", UID, COLUMN, expires_at, actor=actor, reason=reason)


@pytest.mark.parametrize(
    ("first", "second", "note", "effective"),
    [
        (LONG, SHORT, True, LONG),
        (LONG, PAST, False, LONG),
        (LONG, None, False, None),
        (SHORT, LONG, False, LONG),
        (PAST, SHORT, False, SHORT),
        (PAST, PAST, False, None),
        (None, SHORT, True, None),
        (None, PAST, False, None),
        (SHORT, None, False, None),
        (SHORT, SHORT, False, SHORT),
    ],
)
def test_decision_hold_orderings(
    workdir: Path,
    monkeypatch: pytest.MonkeyPatch,
    first: str | None,
    second: str | None,
    note: bool,
    effective: str | None,
):
    store_path = workdir / "rec.db"
    _scan(workdir, store_path)

    def argv(who: str, why: str, exp: str | None) -> list[str]:
        return [
            "hold",
            "add",
            "--table",
            UID,
            "--column",
            COLUMN,
            "-r",
            why,
            "--store",
            str(store_path),
        ] + (["-e", exp] if exp else [])

    # A hold with an already-past expiry is refused, not recorded: only
    # holds that were accepted count toward the event log and the
    # effective hold. Rows with PAST exercise the refusal; the other
    # hold (if any) stands unchanged.
    monkeypatch.setenv("DATAPRUNE_ACTOR", "first")
    first_out = StrictCliRunner().invoke(cli, argv("first", "first hold", first))
    if first == PAST:
        assert first_out.exit_code != 0, first_out.output
        assert "already in the past" in first_out.output
    else:
        assert first_out.exit_code == 0, first_out.output
    monkeypatch.setenv("DATAPRUNE_ACTOR", "second")
    second_out = StrictCliRunner().invoke(cli, argv("second", "second hold", second))
    if second == PAST:
        assert second_out.exit_code != 0, second_out.output
        assert "already in the past" in second_out.output
    else:
        assert second_out.exit_code == 0, second_out.output
    if note:
        want = f"until {first}" if first is not None else "with no expiry"
        assert f"existing hold by first {want}" in second_out.output, second_out.output
        assert "remains in effect" in second_out.output, second_out.output
        assert (
            "dataprune hold remove --table model.test.orders --column amount --store"
            in second_out.output
        )
    else:
        assert "remains in effect" not in second_out.output, second_out.output
    accepted = sum(1 for exp in (first, second) if exp != PAST)
    store = _open(store_path)
    try:
        rec = store.get("dbt", UID, COLUMN)
        assert rec is not None
        # A shorter accepted hold is still recorded, even when it does
        # not win; a refused past-expiry hold is not recorded at all.
        assert [e.action for e in rec.events].count(DecisionAction.KEEP_ALIVE) == accepted
        hold = live_keep_alive_hold(rec)
        if accepted == 0:
            assert hold is None
            assert rec.state == RecommendationState.PROPOSED
        else:
            assert hold is not None
            assert hold.expires_at == effective
            assert rec.state == RecommendationState.REJECTED
    finally:
        store.close()


def test_shorter_hold_leaves_column_held(workdir: Path, monkeypatch: pytest.MonkeyPatch):
    store_path = workdir / "rec.db"
    track = workdir / "runs.jsonl"
    _scan(workdir, store_path)
    monkeypatch.setenv("DATAPRUNE_ACTOR", "holder")
    for why, exp in (("long hold", LONG), ("short hold", SHORT)):
        out = StrictCliRunner().invoke(
            cli,
            [
                "hold",
                "add",
                "--table",
                UID,
                "--column",
                COLUMN,
                "-r",
                why,
                "-e",
                exp,
                "--store",
                str(store_path),
            ],
        )
        assert out.exit_code == 0, out.output
    refused = StrictCliRunner().invoke(
        cli,
        ["approve", "--table", UID, "--column", COLUMN, "-r", "x", "--store", str(store_path)],
    )
    assert refused.exit_code == 1, refused.output
    assert LONG in refused.output, refused.output
    _scan(workdir, store_path, track)
    record = json.loads(track.read_text().splitlines()[-1])
    assert COLUMN not in record["prunable"]
    emitted = StrictCliRunner().invoke(
        cli,
        [
            "emit",
            "--format",
            "ddl",
            "--store",
            str(store_path),
        ],
    )
    assert f'DROP COLUMN "{COLUMN}"' not in emitted.output, emitted.output


def test_longer_hold_carries_across_generations(workdir: Path):
    store_path = workdir / "rec.db"
    _scan(workdir, store_path)
    store = _open(store_path)
    try:
        _hold(store, "long", "long hold", LONG)
        _hold(store, "short", "short hold", SHORT)
        carried = store.propose(
            "dbt",
            UID,
            COLUMN,
            schema_fingerprint="changed-schema",
            run_id="run2",
        )
        assert carried.state == RecommendationState.REJECTED
        hold = live_keep_alive_hold(carried)
        assert hold is not None
        assert hold.expires_at == LONG
        assert "long" in (hold.reason or "")
    finally:
        store.close()


# --- (b) provider tags: longest live expiry wins ---


def test_guard_reason_names_latest_tag_expiry():
    from dataprune.core.guards.keep_alive import KeepAliveGuard, KeepAliveGuardConfig
    from dataprune.core.models import ColumnMetadata

    class _TwoTags:
        def is_keep_alive(self, table, column):
            return True

        def get_keep_alive_tags(self, table, column):
            return [
                {"tag": "keep", "reason": "short", "expires_at": SHORT},
                {"tag": "keep", "reason": "long", "expires_at": LONG},
            ]

    guard = KeepAliveGuard()
    col = ColumnMetadata(name=COLUMN, table=UID, query_count=0, created_date="2020-01-01")
    result = guard.run(
        [col],
        KeepAliveGuardConfig(enabled=True),
        context=make_guard_context(keep_alive_provider=_TwoTags()),
    )
    assert result.failed and result.failed[0].name == COLUMN
    assert f"protected until {LONG}" in result.reasons[COLUMN]


# --- (c) an expired hold falls back to a live reject ---


def _reject(store: SqliteStore, actor: str, expires_at: str | None):
    return store.decide(
        "dbt",
        UID,
        COLUMN,
        actor=actor,
        action=DecisionAction.REJECT,
        reason=f"reject by {actor}",
        expires_at=expires_at,
    )


def _lapsed_reject(store: SqliteStore, actor: str, expires_at: str):
    """Insert a rejection that was recorded live and has since lapsed.

    decide() refuses an already-past expiry, so scenarios needing a
    lapsed rejection build it with the shared helper instead of recording
    a past expiry directly.
    """
    from helpers import insert_lapsed_rejection

    insert_lapsed_rejection(
        store, "dbt", UID, COLUMN, expires_at, actor=actor, reason=f"reject by {actor}"
    )


def test_expired_hold_falls_back_to_live_reject(workdir: Path):
    store_path = workdir / "rec.db"
    track = workdir / "runs.jsonl"
    _scan(workdir, store_path)
    store = _open(store_path)
    try:
        _reject(store, "bob", LONG)
        _lapsed_hold(store, "amy", "amy hold", PAST)
        updated = store.note_keep_alive_expired("dbt", UID, COLUMN)
        assert updated is not None and updated.state == RecommendationState.REJECTED
        rej = operative_reject(updated.events)
        assert rej is not None and rej.actor == "bob"
        assert live_keep_alive_hold(updated) is None
    finally:
        store.close()
    _scan(workdir, store_path, track)
    record = json.loads(track.read_text().splitlines()[-1])
    assert COLUMN not in record["prunable"]
    emitted = StrictCliRunner().invoke(
        cli,
        [
            "emit",
            "--format",
            "ddl",
            "--store",
            str(store_path),
        ],
    )
    assert emitted.exit_code != 0, emitted.output
    assert f'DROP COLUMN "{COLUMN}"' not in emitted.output


def test_expired_hold_then_expired_reject_reenters_review(workdir: Path):
    store_path = workdir / "rec.db"
    _scan(workdir, store_path)
    store = _open(store_path)
    try:
        _lapsed_reject(store, "bob", PAST)
        _lapsed_hold(store, "amy", "amy hold", PAST)
        updated = store.note_keep_alive_expired("dbt", UID, COLUMN)
        assert updated is not None and updated.state == RecommendationState.PROPOSED
    finally:
        store.close()


def test_no_expiry_reject_resumes_after_hold_expiry(workdir: Path):
    store_path = workdir / "rec.db"
    _scan(workdir, store_path)
    store = _open(store_path)
    try:
        _reject(store, "bob", None)
        _lapsed_hold(store, "amy", "amy hold", PAST)
        updated = store.note_keep_alive_expired("dbt", UID, COLUMN)
        assert updated is not None and updated.state == RecommendationState.REJECTED
        rej = operative_reject(updated.events)
        assert rej is not None and rej.actor == "bob" and rej.expires_at is None
    finally:
        store.close()


def test_live_hold_still_supersedes_live_reject(workdir: Path):
    store_path = workdir / "rec.db"
    _scan(workdir, store_path)
    store = _open(store_path)
    try:
        _reject(store, "bob", LONG)
        _hold(store, "amy", "amy hold", LONG)
        rec = store.get("dbt", UID, COLUMN)
        assert rec is not None
        assert operative_reject(rec.events) is None
        hold = live_keep_alive_hold(rec)
        assert hold is not None and hold.actor == "amy"
    finally:
        store.close()


def test_reject_after_expired_hold_stands(workdir: Path):
    store_path = workdir / "rec.db"
    _scan(workdir, store_path)
    store = _open(store_path)
    try:
        _lapsed_hold(store, "amy", "amy hold", PAST)
        _reject(store, "bob", LONG)
        rec = store.get("dbt", UID, COLUMN)
        assert rec is not None and rec.state == RecommendationState.REJECTED
        rej = operative_reject(rec.events)
        assert rej is not None and rej.actor == "bob"
        assert live_keep_alive_hold(rec) is None
    finally:
        store.close()


def test_lift_over_expired_hold_keeps_live_reject(workdir: Path):
    store_path = workdir / "rec.db"
    _scan(workdir, store_path)
    store = _open(store_path)
    try:
        _reject(store, "bob", LONG)
        _lapsed_hold(store, "amy", "amy hold", PAST)
        lifted = store.decide(
            "dbt",
            UID,
            COLUMN,
            actor="amy",
            action=DecisionAction.LIFT,
            reason="hold over",
        )
        assert lifted.state == RecommendationState.REJECTED
        rej = operative_reject(lifted.events)
        assert rej is not None and rej.actor == "bob"
    finally:
        store.close()


def test_reject_does_not_carry_but_hold_does(workdir: Path):
    store_path = workdir / "rec.db"
    _scan(workdir, store_path)
    store = _open(store_path)
    try:
        _reject(store, "bob", LONG)
        _hold(store, "amy", "amy hold", LONG)
        carried = store.propose(
            "dbt",
            UID,
            COLUMN,
            schema_fingerprint="changed-schema",
            run_id="run2",
        )
        assert carried.state == RecommendationState.REJECTED
        assert live_keep_alive_hold(carried) is not None
        assert operative_reject(carried.events) is None
    finally:
        store.close()


# --- no-expiry holds read permanent everywhere ---


def _guard_reason(tags: list[dict]) -> str:
    from dataprune.core.guards.keep_alive import KeepAliveGuard, KeepAliveGuardConfig
    from dataprune.core.models import ColumnMetadata

    class _Tags:
        def is_keep_alive(self, table, column):
            return True

        def get_keep_alive_tags(self, table, column):
            return tags

    col = ColumnMetadata(name=COLUMN, table=UID, query_count=0, created_date="2020-01-01")
    result = KeepAliveGuard().run(
        [col],
        KeepAliveGuardConfig(enabled=True),
        context=make_guard_context(keep_alive_provider=_Tags()),
    )
    assert result.failed and result.failed[0].name == COLUMN
    return result.reasons[COLUMN]


def test_guard_reason_permanent_when_no_expiry_tag_present():
    reason = _guard_reason(
        [
            {"tag": "keep", "reason": "dated", "expires_at": SHORT},
            {"tag": "keep", "reason": "dateless"},
        ]
    )
    assert "permanently excluded" in reason, reason
    assert "protected until" not in reason, reason


def test_guard_reason_permanent_for_decision_style_mix():
    reason = _guard_reason(
        [
            {"tag": "keep", "reason": "dated hold", "expires_at": SHORT},
            {"tag": "keep", "reason": "dateless hold", "actor": "amy"},
        ]
    )
    assert "permanently excluded" in reason, reason


def test_held_column_expiry_none_when_undated_tag_present():
    from types import SimpleNamespace

    from dataprune.core.pipeline import DataPrunePipeline

    guard_result = SimpleNamespace(
        failed=[SimpleNamespace(name=COLUMN)],
        metadata={
            "valid_tags_map": {
                COLUMN: [
                    {"tag": "keep", "expires_at": SHORT},
                    {"tag": "keep", "expires_at": None},
                ]
            }
        },
    )
    kept_on_request = DataPrunePipeline._keep_alive_kept_on_request(
        SimpleNamespace(), {"keep_alive": guard_result}
    )
    assert len(kept_on_request) == 1
    assert kept_on_request[0].expires_at is None


def test_guard_tie_names_newest_reason():
    reason = _guard_reason(
        [
            {"tag": "keep", "reason": "older hold", "expires_at": SHORT},
            {"tag": "keep", "reason": "newer hold", "expires_at": SHORT},
        ]
    )
    assert "reason=newer hold" in reason, reason


# --- expiry notes date the hold that governed ---


def test_expiry_note_uses_longest_hold_expiry(workdir: Path):
    store_path = workdir / "rec.db"
    _scan(workdir, store_path)
    store = _open(store_path)
    try:
        _lapsed_reject(store, "bob", PAST_FAR)
        _lapsed_hold(store, "amy", "amy hold", PAST_RECENT)
        _lapsed_hold(store, "eri", "eri hold", PAST_MID)
        updated = store.note_keep_alive_expired("dbt", UID, COLUMN)
        assert updated is not None and updated.state == RecommendationState.PROPOSED
        assert updated.events[-1].reason == (
            f"keep-alive expired on {PAST_RECENT}; column re-enters review"
        )
    finally:
        store.close()


def test_expiry_note_names_reject_when_it_ended_last(workdir: Path):
    store_path = workdir / "rec.db"
    _scan(workdir, store_path)
    store = _open(store_path)
    try:
        _lapsed_reject(store, "bob", PAST_RECENT)
        _lapsed_hold(store, "amy", "amy hold", PAST_MID)
        updated = store.note_keep_alive_expired("dbt", UID, COLUMN)
        assert updated is not None and updated.state == RecommendationState.PROPOSED
        assert updated.events[-1].reason == (
            f"reject expired on {PAST_RECENT}; column re-enters review"
        )
    finally:
        store.close()


def test_expired_short_hold_note_skipped_under_longer_hold(workdir: Path):
    store_path = workdir / "rec.db"
    _scan(workdir, store_path)
    store = _open(store_path)
    try:
        _hold(store, "amy", "amy hold", LONG)
        _lapsed_hold(store, "eri", "eri hold", PAST)
        before = store.get("dbt", UID, COLUMN)
        assert before is not None
        updated = store.note_keep_alive_expired("dbt", UID, COLUMN)
        assert updated is not None and updated.state == RecommendationState.REJECTED
        assert len(updated.events) == len(before.events)
    finally:
        store.close()


# --- lifts dispose rejects durably ---


def _lift(store: SqliteStore, actor: str = "amy"):
    return store.decide(
        "dbt",
        UID,
        COLUMN,
        actor=actor,
        action=DecisionAction.LIFT,
        reason="hold over",
    )


def test_lift_out_of_rejected_bars_older_reject(workdir: Path):
    store_path = workdir / "rec.db"
    _scan(workdir, store_path)
    store = _open(store_path)
    try:
        _lapsed_reject(store, "bob", PAST)
        _lapsed_hold(store, "amy", "amy hold", PAST)
        lifted = _lift(store)
        assert lifted.state == RecommendationState.PROPOSED
        # The disposed reject stays disposed: no later expired hold
        # resurrects it through the lift.
        assert operative_reject(lifted.events) is None
        _lapsed_hold(store, "eri", "eri hold", PAST)
        rec = store.get("dbt", UID, COLUMN)
        assert rec is not None
        assert operative_reject(rec.events) is None
    finally:
        store.close()


def test_no_spurious_reject_note_on_proposed_column(workdir: Path, monkeypatch: pytest.MonkeyPatch):
    store_path = workdir / "rec.db"
    _scan(workdir, store_path)
    store = _open(store_path)
    try:
        _lapsed_reject(store, "bob", PAST)
        _lapsed_hold(store, "amy", "amy hold", PAST)
        lifted = _lift(store)
        assert lifted.state == RecommendationState.PROPOSED
        _hold(store, "tara", "store hold", LONG)
    finally:
        store.close()
    rescan = StrictCliRunner().invoke(
        cli,
        [
            "scan",
            "--adapter",
            "dbt",
            "--table",
            UID,
            "--adapter-option",
            f"manifest={str(_write_manifest(workdir))}",
            "--no-notify",
            "--store",
            str(store_path),
        ],
    )
    assert rescan.exit_code == 0, rescan.output
    assert "Rejection expired" not in rescan.output, rescan.output


def test_lift_over_expired_hold_names_no_superseded_reject(workdir: Path):
    from dataprune.cli.commands._decision_lift import _superseded_reject

    store_path = workdir / "rec.db"
    _scan(workdir, store_path)
    store = _open(store_path)
    try:
        _hold(store, "amy", "amy hold", LONG)
        _reject(store, "bob", LONG)
        _lapsed_hold(store, "eri", "eri hold", PAST)
        # Pre-lift events: post-lift the run stops at the LIFT, which
        # would make the None vacuous.
        before = store.get("dbt", UID, COLUMN)
        assert before is not None
        lifted = _lift(store)
        assert lifted.state == RecommendationState.REJECTED
        assert _superseded_reject(before.events) is None
    finally:
        store.close()


# --- reopen drops only the hold it follows ---


def test_reopen_keeps_older_longer_hold(workdir: Path, monkeypatch: pytest.MonkeyPatch):
    store_path = workdir / "rec.db"
    _scan(workdir, store_path)
    monkeypatch.setenv("DATAPRUNE_ACTOR", "amy")
    store = _open(store_path)
    try:
        _hold(store, "amy", "amy hold", LONG)
        _lapsed_hold(store, "eri", "eri hold", PAST)
        reopened = store.decide(
            "dbt",
            UID,
            COLUMN,
            actor="amy",
            action=DecisionAction.REOPEN,
            reason="undo short hold",
        )
        assert reopened.state == RecommendationState.PROPOSED
        hold = live_keep_alive_hold(reopened)
        assert hold is not None and hold.actor == "amy" and hold.expires_at == LONG
    finally:
        store.close()


def test_reopen_note_names_remaining_hold_despite_tag_copy(
    workdir: Path, monkeypatch: pytest.MonkeyPatch
):
    store_path = workdir / "rec.db"
    _scan(workdir, store_path)
    monkeypatch.setenv("DATAPRUNE_ACTOR", "amy")
    for why, exp in (("long hold", LONG), ("short hold", SHORT)):
        out = StrictCliRunner().invoke(
            cli,
            [
                "hold",
                "add",
                "--table",
                UID,
                "--column",
                COLUMN,
                "-r",
                why,
                "-e",
                exp,
                "--store",
                str(store_path),
            ],
        )
        assert out.exit_code == 0, out.output
    reopened = StrictCliRunner().invoke(
        cli,
        [
            "reopen",
            "--table",
            UID,
            "--column",
            COLUMN,
            "-r",
            "undo short hold",
            "--store",
            str(store_path),
        ],
    )
    assert reopened.exit_code == 0, reopened.output
    assert "remains" in reopened.output, reopened.output
    assert LONG in reopened.output, reopened.output


def test_hold_after_reopen_stays_live(workdir: Path):
    store_path = workdir / "rec.db"
    _scan(workdir, store_path)
    store = _open(store_path)
    try:
        _hold(store, "amy", "amy hold", LONG)
        store.decide(
            "dbt",
            UID,
            COLUMN,
            actor="amy",
            action=DecisionAction.REOPEN,
            reason="undo hold",
        )
        _hold(store, "eri", "eri hold", LONG)
        rec = store.get("dbt", UID, COLUMN)
        assert rec is not None
        hold = live_keep_alive_hold(rec)
        assert hold is not None and hold.actor == "eri"
    finally:
        store.close()


# --- cross-mechanism note and hostile input ---


# --- dated holds pick the latest, hostile owners stay literal ---


def _held_expiry_for(tags_map: dict) -> object:
    from types import SimpleNamespace

    from dataprune.core.pipeline import DataPrunePipeline

    guard_result = SimpleNamespace(
        failed=[SimpleNamespace(name=COLUMN)],
        metadata={"valid_tags_map": {COLUMN: tags_map}},
    )
    (kept_on_request,) = DataPrunePipeline._keep_alive_kept_on_request(
        SimpleNamespace(), {"keep_alive": guard_result}
    )
    return kept_on_request.expires_at


def test_held_column_ranks_date_only_by_aoe_deadline():
    """Kept on request ranks a date-only hold by D+1 12:00 UTC, not D 00:00.

    A date-only hold on 2030-06-10 outlives a 2030-06-10T18:00:00Z
    datetime hold, so KeptOnRequestColumn must show the date-only expiry.
    """
    assert (
        _held_expiry_for(
            [
                {
                    "tag": "keep",
                    "reason": "timed",
                    "expires_at": "2030-06-10T18:00:00Z",
                },  # date-literal: parse-only
                {
                    "tag": "keep",
                    "reason": "date-only",
                    "expires_at": "2030-06-10",
                },  # date-literal: parse-only
            ]
        )
        == "2030-06-10"  # date-literal: parse-only
    )


def test_held_column_picks_latest_of_two_dated_decision_tags():
    assert (
        _held_expiry_for(
            [
                {
                    "tag": "keep",
                    "reason": "short hold",
                    "actor": "amy",
                    "created_at": "2026-01-01T00:00:00+00:00",
                    "expires_at": SHORT,
                },
                {
                    "tag": "keep",
                    "reason": "long hold",
                    "actor": "eri",
                    "created_at": "2026-01-02T00:00:00+00:00",
                    "expires_at": LONG,
                },
            ]
        )
        == LONG
    )


HOSTILE_OWNERS = [
    ("a[/x]b", "a[/x]b"),
    ("a\nb", "a\\nb"),
    ("a\u2028b", "a\\u2028b"),
    ("a`b", "a`b"),
]


@pytest.mark.parametrize(("owner", "shown"), HOSTILE_OWNERS)
def test_longer_hold_note_escapes_hostile_owner(
    workdir: Path, monkeypatch: pytest.MonkeyPatch, owner: str, shown: str
):
    store_path = workdir / "rec.db"
    _scan(workdir, store_path)
    monkeypatch.setenv("DATAPRUNE_ACTOR", owner)
    first = StrictCliRunner().invoke(
        cli,
        [
            "hold",
            "add",
            "--table",
            UID,
            "--column",
            COLUMN,
            "-r",
            "long hold",
            "-e",
            LONG,
            "--store",
            str(store_path),
        ],
    )
    assert first.exit_code == 0, first.output
    monkeypatch.setenv("DATAPRUNE_ACTOR", "second")
    second = StrictCliRunner().invoke(
        cli,
        [
            "hold",
            "add",
            "--table",
            UID,
            "--column",
            COLUMN,
            "-r",
            "short hold",
            "-e",
            SHORT,
            "--store",
            str(store_path),
        ],
    )
    assert second.exit_code == 0, second.output
    assert "remains in effect" in second.output, second.output
    assert shown in second.output, second.output


def _hold_remove_output(workdir: Path, store_path: Path) -> object:
    return StrictCliRunner().invoke(
        cli,
        [
            "hold",
            "remove",
            "--table",
            UID,
            "--column",
            COLUMN,
            "--store",
            str(store_path),
            "--reason",
            "hold over",
        ],
    )


def test_superseded_note_names_reject_discarded_by_newest_hold(
    workdir: Path, monkeypatch: pytest.MonkeyPatch
):
    store_path = workdir / "rec.db"
    _scan(workdir, store_path)
    monkeypatch.setenv("DATAPRUNE_ACTOR", "amy")
    store = _open(store_path)
    try:
        _hold(store, "amy", "amy hold", LONG)
        _reject(store, "bob", LONG)
        _hold(store, "eri", "eri hold", SHORT)
    finally:
        store.close()
    lifted = _hold_remove_output(workdir, store_path)
    assert lifted.exit_code == 0, lifted.output
    assert "bob's earlier rejection" in lifted.output, lifted.output


def test_superseded_note_skips_reject_ended_by_approval(
    workdir: Path, monkeypatch: pytest.MonkeyPatch
):
    store_path = workdir / "rec.db"
    _scan(workdir, store_path)
    monkeypatch.setenv("DATAPRUNE_ACTOR", "amy")
    store = _open(store_path)
    try:
        _reject(store, "bob", LONG)
        _hold(store, "amy", "amy hold", LONG)
        store.decide(
            "dbt",
            UID,
            COLUMN,
            actor="amy",
            action=DecisionAction.APPROVE,
            reason="ship it",
            force=True,
        )
        _reject(store, "cat", LONG)
        _hold(store, "eri", "eri hold", SHORT)
    finally:
        store.close()
    lifted = _hold_remove_output(workdir, store_path)
    assert lifted.exit_code == 0, lifted.output
    assert "cat's earlier rejection" in lifted.output, lifted.output
    assert "bob's earlier rejection" not in lifted.output, lifted.output


def test_superseded_note_names_newer_reject_over_older(
    workdir: Path, monkeypatch: pytest.MonkeyPatch
):
    store_path = workdir / "rec.db"
    _scan(workdir, store_path)
    monkeypatch.setenv("DATAPRUNE_ACTOR", "amy")
    store = _open(store_path)
    try:
        _reject(store, "bob", LONG)
        _hold(store, "amy", "amy hold", LONG)
        _reject(store, "cat", LONG)
        _hold(store, "eri", "eri hold", SHORT)
    finally:
        store.close()
    lifted = _hold_remove_output(workdir, store_path)
    assert lifted.exit_code == 0, lifted.output
    assert "cat's earlier rejection" in lifted.output, lifted.output
    assert "bob's earlier rejection" not in lifted.output, lifted.output


def test_superseded_note_names_reject_of_lifted_run(workdir: Path, monkeypatch: pytest.MonkeyPatch):
    store_path = workdir / "rec.db"
    _scan(workdir, store_path)
    monkeypatch.setenv("DATAPRUNE_ACTOR", "amy")
    store = _open(store_path)
    try:
        _reject(store, "bob", LONG)
        _hold(store, "amy", "amy hold", LONG)
        _reject(store, "cat", LONG)
        _hold(store, "eri", "eri hold", LONG)
        store.decide(
            "dbt",
            UID,
            COLUMN,
            actor="amy",
            action=DecisionAction.REOPEN,
            reason="undo eri hold",
        )
    finally:
        store.close()
    lifted = StrictCliRunner().invoke(
        cli,
        [
            "hold",
            "remove",
            "--table",
            UID,
            "--column",
            COLUMN,
            "--store",
            str(store_path),
            "--reason",
            "hold over",
        ],
    )
    assert lifted.exit_code == 0, lifted.output
    assert "bob's earlier rejection" in lifted.output, lifted.output
    assert "cat's earlier rejection" not in lifted.output, lifted.output


def test_scan_words_expiry_by_which_hold_ended(workdir: Path):
    store_path = workdir / "rec.db"
    _scan(workdir, store_path)
    store = _open(store_path)
    try:
        _lapsed_reject(store, "bob", PAST_RECENT)
        _lapsed_hold(store, "amy", "amy hold", PAST_MID)
    finally:
        store.close()
    rescan = StrictCliRunner().invoke(
        cli,
        [
            "scan",
            "--adapter",
            "dbt",
            "--table",
            UID,
            "--adapter-option",
            f"manifest={str(_write_manifest(workdir))}",
            "--no-notify",
            "--store",
            str(store_path),
        ],
    )
    assert rescan.exit_code == 0, rescan.output
    assert "Rejection expired for 1 column(s)" in rescan.output, rescan.output
    assert "Keep-alive expired" not in rescan.output, rescan.output


def test_scan_keeps_keep_alive_wording_for_hold_expiry(workdir: Path):
    store_path = workdir / "rec.db"
    _scan(workdir, store_path)
    store = _open(store_path)
    try:
        _lapsed_hold(store, "amy", "amy hold", PAST)
    finally:
        store.close()
    rescan = StrictCliRunner().invoke(
        cli,
        [
            "scan",
            "--adapter",
            "dbt",
            "--table",
            UID,
            "--adapter-option",
            f"manifest={str(_write_manifest(workdir))}",
            "--no-notify",
            "--store",
            str(store_path),
        ],
    )
    assert rescan.exit_code == 0, rescan.output
    assert "Keep-alive expired for 1 column(s)" in rescan.output, rescan.output


@pytest.mark.parametrize("command", ["reject", "hold-add"])
def test_unregistered_adapter_warning_names_adapter(workdir: Path, command: str):
    """Decide commands warn 'adapter', never the internal resolved name."""
    store = workdir / "rec.db"
    _scan(workdir, store)
    argv = {"hold-add": ["hold", "add"]}.get(command, [command])
    result = StrictCliRunner().invoke(
        cli,
        [
            *argv,
            "--table",
            UID,
            "--column",
            COLUMN,
            "--reason",
            "test",
            "--adapter",
            "nosuch",
            "--store",
            str(store),
        ],
    )
    assert result.exit_code == 1, result.output
    assert "Warning: adapter 'nosuch'" in result.output
    assert "resolved_adapter" not in result.output


def test_hold_add_pinned_adapter_breaks_spelling_tie(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """A config that types an adapter breaks a hold-add spelling tie, with no refusal."""
    from dataprune.adapters import ADAPTER_REGISTRY

    class _AlphaAdapter:
        @classmethod
        def canonical_table_offline(cls, table, options=None):
            return table if table.startswith("ALPHA:") else f"ALPHA:{table}"

    class _BetaAdapter:
        @classmethod
        def canonical_table_offline(cls, table, options=None):
            return table if table.startswith("BETA:") else f"BETA:{table}"

    monkeypatch.setitem(ADAPTER_REGISTRY, "alpha", _AlphaAdapter)
    monkeypatch.setitem(ADAPTER_REGISTRY, "beta", _BetaAdapter)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATAPRUNE_ACTOR", "amy")
    store_path = tmp_path / "rec.db"
    store = SqliteStore(store_path)
    try:
        store.propose("alpha", "ALPHA:t", "c", schema_fingerprint="fp", run_id="run1")
        store.propose("beta", "BETA:t", "c", schema_fingerprint="fp", run_id="run1")
    finally:
        store.close()
    cfg = tmp_path / "cfg.yml"
    cfg.write_text("adapter:\n  type: beta\n", encoding="utf-8")
    result = StrictCliRunner().invoke(
        cli,
        [
            "hold",
            "add",
            "--table",
            "t",
            "--column",
            "c",
            "--reason",
            "hold",
            "--store",
            str(store_path),
            "--config",
            str(cfg),
        ],
    )
    assert result.exit_code == 0, result.output
    store = SqliteStore(store_path, read_only=True)
    try:
        events = store.events("beta", "BETA:t", "c")
    finally:
        store.close()
    assert events[-1].action == DecisionAction.KEEP_ALIVE


def test_hold_remove_pinned_adapter_breaks_tie(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """A config that types an adapter breaks a hold-remove tie, with no refusal."""
    from dataprune.adapters import ADAPTER_REGISTRY

    class _BetaAdapter:
        adapter_api_version = 1

        def get_all_columns(self, table):
            return []

        def get_column_usage(self, table, window_days):
            return []

    monkeypatch.setitem(ADAPTER_REGISTRY, "beta", _BetaAdapter)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATAPRUNE_ACTOR", "amy")
    store_path = tmp_path / "rec.db"
    store = SqliteStore(store_path)
    try:
        for adapter in ("alpha", "beta"):
            store.propose(adapter, "t", "c", schema_fingerprint="fp", run_id="run1")
            store.record_decision(
                adapter,
                "t",
                "c",
                actor="amy",
                action=DecisionAction.KEEP_ALIVE,
                reason="hold",
            )
    finally:
        store.close()
    cfg = tmp_path / "cfg.yml"
    cfg.write_text("adapter:\n  type: beta\n", encoding="utf-8")
    result = StrictCliRunner().invoke(
        cli,
        [
            "hold",
            "remove",
            "--table",
            "t",
            "--column",
            "c",
            "--reason",
            "done",
            "--store",
            str(store_path),
            "--config",
            str(cfg),
        ],
    )
    assert result.exit_code == 0, result.output
    store = SqliteStore(store_path, read_only=True)
    try:
        beta_events = store.events("beta", "t", "c")
        alpha_events = store.events("alpha", "t", "c")
    finally:
        store.close()
    assert beta_events[-1].action == DecisionAction.LIFT
    assert all(e.action != DecisionAction.LIFT for e in alpha_events)


def test_hold_remove_two_adapters_refuses_with_disambiguation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    """Hold remove without --adapter refuses when two adapters hold the column, naming --adapter."""
    from outcomes import assert_usage_error

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATAPRUNE_ACTOR", "amy")
    store_path = tmp_path / "rec.db"
    store = SqliteStore(store_path)
    try:
        for adapter in ("duckdb", "snowflake"):
            store.propose(adapter, "t", "c", schema_fingerprint="fp", run_id="run1")
    finally:
        store.close()
    result = cli_runner.invoke(
        cli,
        [
            "hold",
            "remove",
            "--table",
            "t",
            "--column",
            "c",
            "--reason",
            "done",
            "--store",
            str(store_path),
        ],
    )
    assert_usage_error(result, message="has recommendations under multiple adapters")


def test_unregistered_adapter_warning_names_adapter_on_reopen(workdir: Path):
    """Reopen warns 'adapter' too, after a decision exists to undo."""
    store = workdir / "rec.db"
    _scan(workdir, store)
    rejected = StrictCliRunner().invoke(
        cli,
        [
            "reject",
            "--table",
            UID,
            "--column",
            COLUMN,
            "--reason",
            "test",
            "--store",
            str(store),
        ],
    )
    assert rejected.exit_code == 0, rejected.output
    result = StrictCliRunner().invoke(
        cli,
        [
            "reopen",
            "--table",
            UID,
            "--column",
            COLUMN,
            "--reason",
            "test",
            "--adapter",
            "nosuch",
            "--store",
            str(store),
        ],
    )
    assert result.exit_code == 1, result.output
    assert "Warning: adapter 'nosuch'" in result.output
    assert "resolved_adapter" not in result.output


def _scan_config(tmp_path: Path) -> str:
    path = tmp_path / "dataprune.yml"
    path.write_text(
        textwrap.dedent(
            """\
            adapter: {type: duckdb}
            table: orders
            lineage_guard: {enabled: true}
            cleanup_list_guard: {enabled: true}
            circuit_breaker:
              max_prune_fraction: 0.99
            notification:
              type: stdout
            """
        )
    )
    return str(path)


def _scan_with_store(tmp_path: Path) -> Path:
    store = tmp_path / "dataprune.db"
    result = StrictCliRunner().invoke(
        cli,
        [
            "scan",
            "--no-notify",
            "--config",
            _scan_config(tmp_path),
            "--store",
            str(store),
        ],
    )
    assert result.exit_code == 0, result.output
    return store


def test_hold_add_refuses_unknown_column_with_suggestion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.chdir(tmp_path)
    store = _scan_with_store(tmp_path)
    result = StrictCliRunner().invoke(
        cli,
        [
            "hold",
            "add",
            "--table",
            "orders",
            "--column",
            "fax_numbr",
            "--reason",
            "legal hold",
            "--store",
            str(store),
        ],
    )
    assert result.exit_code != 0
    assert "No recommendation for column 'fax_numbr'" in result.output
    assert "Did you mean 'ssn_number'?" in result.output
