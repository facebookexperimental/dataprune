# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Source flagging: terminal-active and hidden names are flagged at scan time."""

from __future__ import annotations

from pathlib import Path

from hostile_scan_adapter import HostileAdapter

from dataprune.adapters import ADAPTER_REGISTRY
from dataprune.cli.app import cli
from dataprune.core.models import ColumnMetadata, EvidenceCard, FunnelStage, PipelineResult, Verdict
from dataprune.core.recommendations import RecommendationState
from dataprune.services.scan import _flag_unsafe_names


def _card(name: str, verdict: Verdict) -> EvidenceCard:
    return EvidenceCard(
        column=ColumnMetadata(name=name, table="t", query_count=0, created_date="2020-01-01"),
        verdict=verdict,
    )


def _result(
    cards: list[EvidenceCard],
    *,
    prunable: list[str],
    kept: list[str],
    needs_review: list[str],
    scheduled: list[str],
    table: str = "t",
    relation_name: str | None = None,
) -> PipelineResult:
    return PipelineResult(
        table=table,
        total_columns=len(cards),
        funnel=[FunnelStage(name="final_prunable", count=len(prunable), columns=list(prunable))],
        evidence_cards=cards,
        prunable=list(prunable),
        kept=list(kept),
        needs_review=list(needs_review),
        already_scheduled=list(scheduled),
        relation_name=relation_name,
    )


def test_flagging_leaves_healthy_result_identical():
    """No flagged names: order, members and funnel stay exactly as set."""
    result = _result(
        [_card("a", Verdict.PRUNE), _card("b", Verdict.KEEP), _card("c", Verdict.PRUNE)],
        prunable=["c", "a"],
        kept=["b"],
        needs_review=[],
        scheduled=[],
    )
    _flag_unsafe_names(result)
    assert result.prunable == ["c", "a"]
    assert result.kept == ["b"]
    assert result.needs_review == []
    assert result.already_scheduled == []
    assert result.funnel[0].count == 2
    assert result.funnel[0].columns == ["c", "a"]
    assert [card.verdict for card in result.evidence_cards] == [
        Verdict.PRUNE,
        Verdict.KEEP,
        Verdict.PRUNE,
    ]
    assert all(card.checks == [] for card in result.evidence_cards)


def test_flagging_leaves_result_without_cards_unchanged():
    """List members with no evidence card are never dropped or reordered."""
    result = _result(
        [],
        prunable=["a", "b"],
        kept=["k1", "k2", "k3"],
        needs_review=[],
        scheduled=["s1"],
    )
    _flag_unsafe_names(result)
    assert result.prunable == ["a", "b"]
    assert result.kept == ["k1", "k2", "k3"]
    assert result.needs_review == []
    assert result.already_scheduled == ["s1"]
    assert result.funnel[0].count == 2
    assert result.funnel[0].columns == ["a", "b"]


def test_flagged_columns_move_without_reordering_the_rest():
    """Only flagged columns move, appended to the target list's end."""
    hidden = "x\u200by"
    refused = "evil\u202ecol"
    result = _result(
        [
            _card("a", Verdict.PRUNE),
            _card(hidden, Verdict.PRUNE),
            _card("r1", Verdict.REVIEW),
            _card("k1", Verdict.KEEP),
            _card(refused, Verdict.REVIEW),
            _card("s1", Verdict.ALREADY_SCHEDULED),
        ],
        prunable=[hidden, "a"],
        kept=["k1"],
        needs_review=["r1", refused],
        scheduled=["s1"],
    )
    _flag_unsafe_names(result)
    assert result.prunable == ["a"]
    assert result.kept == ["k1", refused]
    assert result.needs_review == ["r1", hidden]
    assert result.already_scheduled == ["s1"]
    assert result.funnel[0].count == 1
    assert result.funnel[0].columns == ["a"]
    verdicts = {card.column.name: card.verdict for card in result.evidence_cards}
    assert verdicts[hidden] == Verdict.REVIEW
    assert verdicts[refused] == Verdict.KEEP
    guards = {
        card.column.name: {check.guard for check in card.checks} for card in result.evidence_cards
    }
    assert guards[hidden] == {"hidden_name"}
    assert guards[refused] == {"unsafe_name"}


def test_refuse_table_moves_every_column_to_kept_in_card_order():
    """A terminal-active table name keeps every column, in card order."""
    result = _result(
        [_card("a", Verdict.PRUNE), _card("b", Verdict.REVIEW)],
        prunable=["b", "a"],
        kept=["k1"],
        needs_review=["b"],
        scheduled=[],
        table="evil\u202etable",
    )
    _flag_unsafe_names(result)
    assert result.prunable == []
    assert result.kept == ["k1", "a", "b"]
    assert result.needs_review == []
    assert all(card.verdict == Verdict.KEEP for card in result.evidence_cards)


def _scan(cli_runner, cfg: Path, store: Path, table: str, monkeypatch):
    monkeypatch.setitem(ADAPTER_REGISTRY, "hostile", HostileAdapter)
    return cli_runner.invoke(
        cli,
        ["scan", "--table", table, "--config", str(cfg), "--store", str(store)],
    )


def _cfg(tmp_path: Path) -> Path:
    path = tmp_path / "cfg.yml"
    path.write_text(
        "adapter: {type: hostile}\ncircuit_breaker: {max_prune_fraction: 1.0}\n",
        encoding="utf-8",
    )
    return path


def _verdict(store: Path, column: str, table: str = "t"):
    from store_harness import SqliteStore

    db = SqliteStore(store)
    try:
        rec = db.get("hostile", table, column)
        assert rec is not None
        return rec.scan_verdict, rec.scan_verdict_blockers, rec.state
    finally:
        db.close()


def test_scan_flags_terminal_active_column_keep_with_unsafe_name_blocker(
    tmp_path: Path, cli_runner, monkeypatch
):
    monkeypatch.setenv("HOSTILE_COLUMN", "evil\u202ecol")
    cfg = _cfg(tmp_path)
    store = tmp_path / "s.db"
    result = _scan(cli_runner, cfg, store, "t", monkeypatch)
    assert result.exit_code == 0, result.output
    verdict, blockers, state = _verdict(store, "evil\u202ecol")
    assert verdict == "keep"
    assert "unsafe_name" in (blockers or [])
    assert state == RecommendationState.PROPOSED


def test_scan_routes_hidden_column_to_review(tmp_path: Path, cli_runner, monkeypatch):
    monkeypatch.setenv("HOSTILE_COLUMN", "x\u200by")
    cfg = _cfg(tmp_path)
    store = tmp_path / "s.db"
    result = _scan(cli_runner, cfg, store, "t", monkeypatch)
    assert result.exit_code == 0, result.output
    verdict, blockers, _state = _verdict(store, "x\u200by")
    assert verdict == "review"
    assert "hidden_name" in (blockers or [])


def test_scan_routes_hidden_table_to_review(tmp_path: Path, cli_runner, monkeypatch):
    monkeypatch.setenv("HOSTILE_TABLE", "ord\u200bers")
    cfg = _cfg(tmp_path)
    store = tmp_path / "s.db"
    result = _scan(cli_runner, cfg, store, "ord\u200bers", monkeypatch)
    assert result.exit_code == 0, result.output
    verdict, blockers, _state = _verdict(store, "cold", table="ord\u200bers")
    assert verdict == "review"
    assert "hidden_name" in (blockers or [])


def test_flagging_routes_hidden_relation_to_review():
    result = _result(
        [_card("cold", Verdict.PRUNE)],
        prunable=["cold"],
        kept=[],
        needs_review=[],
        scheduled=[],
        relation_name="prod.analytics.ord\u200bers",
    )
    _flag_unsafe_names(result)
    assert result.prunable == []
    assert result.needs_review == ["cold"]
    card = result.evidence_cards[0]
    assert card.verdict == Verdict.REVIEW
    assert [check.guard for check in card.checks] == ["hidden_name"]
    assert "prod.analytics.ord\\u200bers" in card.checks[0].reason


def test_scan_flags_refuse_table_name_for_every_column(tmp_path: Path, cli_runner, monkeypatch):
    monkeypatch.setenv("HOSTILE_TABLE", "evil\u202etable")
    cfg = _cfg(tmp_path)
    store = tmp_path / "s.db"
    result = _scan(cli_runner, cfg, store, "evil\u202etable", monkeypatch)
    assert result.exit_code == 0, result.output
    verdict, blockers, _state = _verdict(store, "cold", table="evil\u202etable")
    assert verdict == "keep"
    assert "unsafe_name" in (blockers or [])


def test_approve_refuses_terminal_active_column_even_with_force(tmp_path: Path, cli_runner):
    from helpers import make_run_record, seed_run
    from store_harness import SqliteStore

    name = "evil\u202ecol"
    record = make_run_record(
        prunable=[name],
        table="t",
        run_id="r1",
        funnel={"discovered": 1, "final_prunable": 1},
    )
    store_path = tmp_path / "rec.db"
    seed_run(store_path, record)
    store = SqliteStore(store_path)
    try:
        store.propose("duckdb", "t", name, schema_fingerprint="fp", run_id="r1")
    finally:
        store.close()
    result = cli_runner.invoke(
        cli,
        [
            "approve",
            "--table",
            "t",
            "--column",
            name,
            "--reason",
            "ok",
            "--force",
            "--store",
            str(store_path),
        ],
    )
    from output_safety_harness import cli_captured

    out, err = cli_captured(result)
    assert result.exit_code == 1, out + err
    assert name not in out + err
    db = SqliteStore(store_path)
    try:
        rec = db.get("duckdb", "t", name)
        assert rec is not None
        assert rec.state == RecommendationState.PROPOSED
    finally:
        db.close()


def test_approve_refuses_terminal_active_effective_table_even_with_force(
    tmp_path: Path, cli_runner
):
    from helpers import make_run_record, seed_run
    from store_harness import SqliteStore

    store_path = tmp_path / "rec.db"
    seed_run(
        store_path,
        make_run_record(
            prunable=["ok_col"],
            table="t",
            run_id="r1",
            funnel={"discovered": 1, "final_prunable": 1},
        ),
    )
    store = SqliteStore(store_path)
    try:
        store.propose(
            "duckdb",
            "t",
            "ok_col",
            schema_fingerprint="fp",
            run_id="r1",
            relation_name="prod.analytics.evil\u202eorders",
        )
    finally:
        store.close()
    result = cli_runner.invoke(
        cli,
        [
            "approve",
            "--table",
            "t",
            "--column",
            "ok_col",
            "--reason",
            "ok",
            "--force",
            "--store",
            str(store_path),
        ],
    )
    from output_safety_harness import cli_captured

    out, err = cli_captured(result)
    assert result.exit_code == 1, out + err
    assert "Refusing to approve" in out + err


def test_reason_with_lone_surrogate_is_refused_before_recording(tmp_path: Path, cli_runner):
    from helpers import make_run_record, seed_run
    from output_safety_harness import cli_captured
    from store_harness import SqliteStore

    name = "ok_col"
    store_path = tmp_path / "rec.db"
    seed_run(store_path, make_run_record([name], table="t", run_id="r1"))
    store = SqliteStore(store_path)
    try:
        store.propose("duckdb", "t", name, schema_fingerprint="fp", run_id="r1")
    finally:
        store.close()
    for command in ("approve", "reject"):
        result = cli_runner.invoke(
            cli,
            [
                command,
                "--table",
                "t",
                "--column",
                name,
                "--reason",
                "bad\udcff",
                "--store",
                str(store_path),
            ],
        )
        out, err = cli_captured(result)
        assert result.exit_code == 2, out + err
        assert "Traceback" not in out + err
        assert "lone surrogate" in out + err
    db = SqliteStore(store_path)
    try:
        rec = db.get("duckdb", "t", name)
        assert rec is not None
        assert rec.state == RecommendationState.PROPOSED
    finally:
        db.close()


def test_table_option_refuses_lone_surrogate(tmp_path: Path, cli_runner):
    from output_safety_harness import cli_captured

    result = cli_runner.invoke(cli, ["scan", "--table", "t\udcff"])
    out, err = cli_captured(result)
    assert result.exit_code == 2
    assert "Traceback" not in out + err
    assert "lone surrogate" in out + err


def test_column_option_refuses_lone_surrogate(tmp_path: Path, cli_runner):
    from output_safety_harness import cli_captured

    result = cli_runner.invoke(
        cli,
        ["history", "--table", "t", "--column", "c\udcff", "--store", str(tmp_path / "s.db")],
    )
    out, err = cli_captured(result)
    assert result.exit_code == 2
    assert "Traceback" not in out + err
    assert "lone surrogate" in out + err
