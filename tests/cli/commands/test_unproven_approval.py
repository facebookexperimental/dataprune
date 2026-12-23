# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Unproven scans never revoke approvals."""

from datetime import date

from store_harness import SqliteStore

from dataprune.adapters._registry import ADAPTER_REGISTRY
from dataprune.adapters.protocols import ColumnReport, Known, SchemaColumn
from dataprune.cli.app import cli
from dataprune.core.recommendations import RecommendationState

USAGE = {"cold": 0, "hot": 99, "ssn_number": 0}


class _Acme:
    adapter_api_version = 1
    declared_capabilities = {"cleanup_list": False}

    def __init__(self, options=None, table_name=""):
        pass

    @classmethod
    def from_options(cls, options, table_name=""):
        return cls()

    def get_all_columns(self, table):
        return [SchemaColumn(c, kind=Known("native")) for c in USAGE]

    def get_column_usage(self, table, window_days):
        return [
            ColumnReport(c, table, Known(q), created_on=Known(date(2020, 1, 1)))
            for c, q in USAGE.items()
            if q is not None
        ]

    def get_downstream_consumers(self, table, column):
        return Known([])


def setup(tmp_path, monkeypatch, fraction="1.0"):
    monkeypatch.setitem(ADAPTER_REGISTRY, "acme", _Acme)
    monkeypatch.chdir(tmp_path)
    USAGE.update(cold=0, hot=99, ssn_number=0)
    cfg = tmp_path / "cfg.yml"
    cfg.write_text(
        f"adapter:\n  type: acme\ntable: t\ncircuit_breaker:\n  max_prune_fraction: {fraction}\n"
    )
    return cfg, tmp_path / "s.db"


def invoke(cli_runner, cfg, store, *args):
    return cli_runner.invoke(cli, [*args, "--config", str(cfg), "--store", str(store)])


def approved(tmp_path, monkeypatch, cli_runner):
    cfg, store = setup(tmp_path, monkeypatch)
    assert invoke(cli_runner, cfg, store, "scan", "--no-notify").exit_code == 0
    result = invoke(
        cli_runner,
        cfg,
        store,
        "approve",
        "--table",
        "t",
        "--column",
        "cold",
        "--reason",
        "unused",
    )
    assert result.exit_code == 0, result.stdout + result.stderr
    return cfg, store


def stored(store, column="cold"):
    """The latest stored row for a column."""
    with SqliteStore(store, read_only=True) as db:
        return db.get("acme", "t", column)


def test_halted_scan_keeps_approval(tmp_path, monkeypatch, cli_runner):
    """A breaker halt withholds the column but never revokes its approval."""
    cfg, store = approved(tmp_path, monkeypatch, cli_runner)
    cfg.write_text(cfg.read_text().replace("1.0", "0.05"))
    result = invoke(cli_runner, cfg, store, "scan", "--no-notify")
    assert result.exit_code == 4, result.stdout + result.stderr
    assert "Approval revoked" not in result.stdout + result.stderr
    rec = stored(store)
    assert rec.state == RecommendationState.APPROVED and rec.scan_verdict == "prune"


def test_unknown_usage_keeps_approval_and_emit_withholds(tmp_path, monkeypatch, cli_runner):
    """Usage absent from the next scan proves nothing: the approval stands, emit waits."""
    cfg, store = approved(tmp_path, monkeypatch, cli_runner)
    USAGE["cold"] = None
    result = invoke(cli_runner, cfg, store, "scan", "--no-notify")
    assert result.exit_code == 0, result.stdout + result.stderr
    assert "Approval revoked" not in result.stdout + result.stderr
    rec = stored(store)
    assert rec.state == RecommendationState.APPROVED and rec.scan_verdict == "prune"
    emitted = invoke(cli_runner, cfg, store, "emit", "--format", "ddl")
    assert (
        "cold withheld because the latest scan could not prove its evidence; the approval stands"
    ) in " ".join(emitted.stderr.split())
    assert "cold" not in emitted.stdout


def test_proven_keep_still_revokes(tmp_path, monkeypatch, cli_runner):
    """Known high usage is proven evidence: the approval is revoked, as before."""
    cfg, store = approved(tmp_path, monkeypatch, cli_runner)
    USAGE["cold"] = 99
    result = invoke(cli_runner, cfg, store, "scan", "--no-notify")
    assert result.exit_code == 0, result.stdout + result.stderr
    assert "Approval revoked" in result.stdout + result.stderr
    rec = stored(store)
    assert rec.state == RecommendationState.PROPOSED and rec.scan_verdict == "keep"


def test_pii_review_not_blocker(tmp_path, monkeypatch, cli_runner):
    """A pii flag sends a column to review; after reject and reopen, approve still works."""
    cfg, store = setup(tmp_path, monkeypatch)
    assert invoke(cli_runner, cfg, store, "scan", "--no-notify").exit_code == 0
    for args in (["reject", "--table", "t", "--column", "ssn_number", "--reason", "no"],):
        assert invoke(cli_runner, cfg, store, *args).exit_code == 0
    assert invoke(cli_runner, cfg, store, "scan", "--no-notify").exit_code == 0
    assert (
        invoke(
            cli_runner,
            cfg,
            store,
            "reopen",
            "--table",
            "t",
            "--column",
            "ssn_number",
            "--reason",
            "again",
        ).exit_code
        == 0
    )
    result = invoke(
        cli_runner,
        cfg,
        store,
        "approve",
        "--table",
        "t",
        "--column",
        "ssn_number",
        "--reason",
        "unused",
    )
    assert result.exit_code == 0, result.stdout + result.stderr
    assert "blocked by pii" not in result.stdout + result.stderr
