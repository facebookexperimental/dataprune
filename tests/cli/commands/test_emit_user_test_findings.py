# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Emit wording: refusal guard keys, checklist counts, format choices,
withheld summary, and review-only records."""

from __future__ import annotations

from helpers import make_run_record
from strict_cli_runner import StrictCliRunner

from dataprune.cli.app import cli
from dataprune.core.emit import emit_cleanup_list, emit_ddl, emit_markdown
from dataprune.core.runs import RunRecord


def _record(**kwargs) -> RunRecord:
    kwargs.setdefault("run_id", "run_findings")
    kwargs.setdefault("table", "events_wide")
    kwargs.setdefault("funnel", {"discovered": 10, "final_prunable": 3})
    kwargs.setdefault("prunable", ["col_a", "col_b", "col_c"])
    return make_run_record(**kwargs)


def test_refusal_names_exact_guard_config_keys():
    rec = _record(
        not_evaluated=["column_kind", "cleanup_list", "lineage"],
        warnings={"lineage": "lineage guard disabled"},
    )
    out = emit_ddl(rec, rec.to_dict(), approved_columns=rec.prunable)
    assert "lineage_guard.enabled: true" in out
    assert "cleanup_list_guard.enabled: true" in out
    assert "column_kind_guard.enabled: true" in out


def test_refusal_hint_names_no_enabled_key_without_one():
    rec = _record(
        not_evaluated=["usage", "recency", "critical"],
        warnings={"usage": "usage provider unavailable"},
    )
    out = emit_ddl(rec, rec.to_dict(), approved_columns=rec.prunable)
    assert "usage_guard.enabled" not in out
    assert "recency_guard.enabled" not in out
    assert "critical_guard.enabled" not in out
    assert "already enabled" in out
    assert "see Warnings" in out


def test_refusal_hint_points_at_warnings_only_when_warnings_set():
    rec = _record(not_evaluated=["lineage"], warnings={})
    out = emit_ddl(rec, rec.to_dict(), approved_columns=rec.prunable)
    assert "lineage_guard.enabled: true" in out
    assert "see Warnings" not in out
    assert "Warnings" not in out


def test_checklist_header_shows_prunable_and_approved_counts():
    rec = _record()
    md = emit_markdown(rec, rec.to_dict(), approved_columns=["col_a"])
    assert "**Prunable columns:** 3" in md
    assert "**Approved columns:** 1" in md
    review = _record(prunable=[], needs_review=["rev_a"])
    md = emit_markdown(review, review.to_dict(), approved_columns=["rev_a"])
    assert "**Prunable columns:** 0" in md
    assert "**Approved columns:** 1" in md


def test_emit_format_markdown_is_unknown_value():
    runner = StrictCliRunner()
    help_result = runner.invoke(cli, ["emit", "--help"])
    assert help_result.exit_code == 0
    assert "markdown" not in help_result.output
    rejected = runner.invoke(cli, ["emit", "--format", "markdown"])
    assert rejected.exit_code == 2
    assert "Invalid value" in rejected.output
    assert "not one of" in rejected.output
    bogus = runner.invoke(cli, ["emit", "--format", "bogus"])
    assert bogus.exit_code != 0
    assert "ddl" in bogus.output and "cleanup-list" in bogus.output
    assert "markdown" not in bogus.output


def test_withheld_list_summarized_in_ddl_and_cleanup_list():
    blocked = [f"col_{i:02d}" for i in range(15)]
    rec = _record(prunable=["col_a", *blocked])
    ddl = emit_ddl(rec, rec.to_dict(), approved_columns=["col_a"])
    assert "Withheld pending approval: 15 column(s)" in ddl
    assert "col_09" in ddl
    assert "col_10" not in ddl
    cfg = emit_cleanup_list(rec, rec.to_dict(), approved_columns=["col_a"])
    assert "Withheld pending approval: 15 column(s)" in cfg
    assert "col_10" not in cfg
    assert "--store" in ddl
    md = emit_markdown(rec, rec.to_dict(), approved_columns=["col_a"])
    for name in blocked:
        assert f"`{name}`" in md


def test_review_only_record_without_store_is_not_clean():
    rec = _record(prunable=[], needs_review=["rev_a", "rev_b"])
    raw = rec.to_dict()
    for out in (
        emit_ddl(rec, raw, approved_columns=rec.prunable),
        emit_cleanup_list(rec, raw, approved_columns=rec.prunable),
        emit_markdown(rec, raw, approved_columns=rec.prunable),
    ):
        assert "clean record" not in out
        assert "2" in out and "review" in out.lower()
        assert "none was approved" not in out
        assert "pending approval" in out.lower() or "needs review" in out.lower()
    for out in (
        emit_ddl(rec, raw, approved_columns=rec.prunable),
        emit_cleanup_list(rec, raw, approved_columns=rec.prunable),
    ):
        assert "dataprune approve" in out
    checklist = emit_markdown(rec, raw, approved_columns=rec.prunable)
    assert "**Approved columns:** 0" in checklist
    clean = _record(prunable=[])
    ddl = emit_ddl(clean, clean.to_dict(), approved_columns=clean.prunable)
    assert "clean record" in ddl


def test_review_only_record_with_unchecked_approvals_names_the_hint():
    rec = _record(prunable=[], needs_review=["rev_a", "rev_b"])
    raw = rec.to_dict()
    for out in (
        emit_ddl(rec, raw, approved_columns=None),
        emit_cleanup_list(rec, raw, approved_columns=None),
        emit_markdown(rec, raw, approved_columns=None),
    ):
        assert "approvals were not checked; pass --store to check them" in out
        assert "clean record" not in out
