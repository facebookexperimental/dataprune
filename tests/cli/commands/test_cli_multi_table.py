# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Multi-table scan behaviour.

Partial-failure safety: one table blowing up must not discard the tables that
already scanned cleanly, nor skip the tables queued behind it. The run still
reports failure via the exit code, but only after every table was attempted.
"""

from __future__ import annotations

import yaml
from strict_cli_runner import StrictCliRunner

import dataprune.cli.commands.scan as scan_mod
from dataprune.cli.app import cli
from dataprune.core.models import FunnelStage, PipelineResult


def _config(tmp_path, tables):
    p = tmp_path / "dataprune.yml"
    p.write_text(
        yaml.safe_dump({"adapter": {"type": "duckdb"}, "tables": [{"name": t} for t in tables]})
    )
    return str(p)


def _ok(table):
    return PipelineResult(
        table=table,
        total_columns=3,
        funnel=[FunnelStage(name="discovered", count=3, columns=["a", "b", "c"])],
        evidence_cards=[],
        prunable=[],
        kept=["a", "b", "c"],
        halted=False,
    )


def _patch_run(monkeypatch, behaviour):
    """behaviour: table name -> PipelineResult, or an Exception to raise."""
    seen = []

    def fake_run(self, table, clock=None):
        seen.append(table)
        out = behaviour(table)
        if isinstance(out, Exception):
            raise out
        return out

    monkeypatch.setattr(scan_mod.DataPrunePipeline, "run", fake_run)
    return seen


def test_all_tables_succeed(tmp_path, monkeypatch):
    seen = _patch_run(monkeypatch, lambda t: _ok(t))
    r = StrictCliRunner().invoke(
        cli,
        ["scan", "--config", _config(tmp_path, ["t1", "t2", "t3"]), "--no-notify"],
    )
    assert seen == ["t1", "t2", "t3"]
    assert r.exit_code == 0, r.output


def test_middle_table_failure_does_not_abort_the_rest(tmp_path, monkeypatch):
    seen = _patch_run(
        monkeypatch,
        lambda t: RuntimeError("provider exploded") if t == "t2" else _ok(t),
    )
    r = StrictCliRunner().invoke(
        cli,
        ["scan", "--config", _config(tmp_path, ["t1", "t2", "t3"]), "--no-notify"],
    )

    # Every table attempted, including the one queued behind the failure.
    assert seen == ["t1", "t2", "t3"], "a failing table must not skip later tables"
    # Failure is still surfaced, and named.
    assert r.exit_code == 1, r.output
    assert "t2" in r.output
    assert "provider exploded" in r.output
    # And the successful tables were still reported, not discarded.
    assert "2 table(s) completed" in r.output


def test_every_table_failing_exits_nonzero(tmp_path, monkeypatch):
    seen = _patch_run(monkeypatch, lambda t: RuntimeError("down"))
    r = StrictCliRunner().invoke(
        cli, ["scan", "--config", _config(tmp_path, ["t1", "t2"]), "--no-notify"]
    )
    assert seen == ["t1", "t2"]
    assert r.exit_code == 1, r.output


def test_circuit_breaker_halt_outranks_a_table_failure(tmp_path, monkeypatch):
    """Exit 4 is what automation keys on for a halt; it must win over exit 1."""

    def behaviour(t):
        if t == "t1":
            res = _ok(t)
            res.halted = True
            res.halt_reason = "circuit breaker: 90% would be pruned"
            return res
        return RuntimeError("down")

    _patch_run(monkeypatch, behaviour)
    r = StrictCliRunner().invoke(
        cli, ["scan", "--config", _config(tmp_path, ["t1", "t2"]), "--no-notify"]
    )
    assert r.exit_code == 4, r.output


def test_table_flag_overrides_config(tmp_path, monkeypatch):
    seen = _patch_run(monkeypatch, lambda t: _ok(t))
    r = StrictCliRunner().invoke(
        cli,
        [
            "scan",
            "--config",
            _config(tmp_path, ["t1", "t2"]),
            "--table",
            "override_tbl",
            "--no-notify",
        ],
    )
    assert r.exit_code == 0, r.output
    assert seen == ["override_tbl"], f"--table must override config tables, got {seen}"
