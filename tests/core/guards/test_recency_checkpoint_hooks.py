# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Recency guard: a checkpoint result from context proves the threshold.

A checkpoint naming the column proves it present at the checkpoint,
and its max_as_of lands in metadata — without any provider in the loop.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from guard_contexts import make_guard_context

from dataprune.core.guards.base import is_checkpoint_ok
from dataprune.core.guards.recency import RecencyGuard, RecencyGuardConfig
from dataprune.core.models import ColumnMetadata


def test_checkpoint_result_proves_threshold_and_reports_max_ds():
    col = ColumnMetadata(
        name="old_col",
        table="t",
        query_count=0,
        created_date="",
        data_type="VARCHAR",
    )
    checkpoint = SimpleNamespace(
        columns={"old_col"},
        checkpoint_as_of="2026-08-20",
        warning=None,
        status="ok",
        max_as_of="2026-08-21",
        unproven_reasons={},
    )
    result = RecencyGuard().run(
        [col],
        RecencyGuardConfig(min_age_days=90),
        context=make_guard_context(recency_checkpoint=checkpoint),
    )
    assert [c.name for c in result.passed] == ["old_col"]
    assert result.failed == []
    assert result.metadata["threshold_proven"] == ["old_col"]
    assert result.metadata["max_as_of"] == "2026-08-21"
    assert result.reasons["old_col"] == "present at checkpoint ds=2026-08-20 (>= 90d)"


def test_warning_without_status_does_not_prove_age():
    """A warning without a status is unavailable even when age was proven and column present."""
    col = ColumnMetadata(
        name="old_col",
        table="t",
        query_count=0,
        created_date="",
        data_type="VARCHAR",
        proven_age_ge_days=90,
        proven_checkpoint_as_of="2026-05-20",
    )
    # No status attribute: the checkpoint result type does not always carry one.
    checkpoint = SimpleNamespace(
        columns={"old_col"},
        checkpoint_as_of="2026-05-20",
        warning="Recency checkpoint unavailable — age query failed: statement timeout",
        max_as_of=None,
        unproven_reasons={},
    )
    result = RecencyGuard().run(
        [col],
        RecencyGuardConfig(min_age_days=90),
        context=make_guard_context(recency_checkpoint=checkpoint),
    )
    assert [c.name for c in result.failed] == ["old_col"]
    assert result.passed == []
    assert "checkpoint unavailable" in result.reasons["old_col"].lower()


def test_warning_without_status_defers_for_static_review():
    """Static-lineage usage with a warning and no status defers to REVIEW, never PRUNE."""
    col = ColumnMetadata(
        name="old_col",
        table="t",
        query_count=0,
        created_date="",
        data_type="VARCHAR",
        proven_age_ge_days=90,
        proven_checkpoint_as_of="2026-05-20",
    )
    # No status attribute: the checkpoint result type does not always carry one.
    checkpoint = SimpleNamespace(
        columns={"old_col"},
        checkpoint_as_of="2026-05-20",
        warning="Recency checkpoint unavailable — age query failed: statement timeout",
        max_as_of=None,
        unproven_reasons={},
    )
    result = RecencyGuard().run(
        [col],
        RecencyGuardConfig(min_age_days=90),
        context=make_guard_context(
            recency_checkpoint=checkpoint,
            static_lineage_review=True,
        ),
    )
    assert [c.name for c in result.passed] == ["old_col"]
    assert result.failed == []
    assert result.metadata["recency_unknown_deferred"] == ["old_col"]
    assert "REVIEW" in result.reasons["old_col"]


def test_checkpoint_present_passes_recency():
    """Part 2: a column present in the checkpoint partition passes recency."""
    from dataprune.core.guards.recency import RecencyGuard, RecencyGuardConfig
    from dataprune.core.models import ColumnMetadata

    col = ColumnMetadata(
        name="old_col",
        table="events_wide",
        query_count=0,
        created_date="",  # unknown exact, but proven via checkpoint
        proven_age_ge_days=90,
        proven_checkpoint_as_of="2026-05-20",
    )
    guard = RecencyGuard()
    cfg = RecencyGuardConfig(min_age_days=90)
    result = guard.run([col], cfg, context=make_guard_context())
    assert len(result.passed) == 1
    assert col.name in {c.name for c in result.passed}
    assert "checkpoint" in result.reasons[col.name].lower()


def test_checkpoint_absent_fails_recency():
    """A column absent from checkpoint partition does not pass recency."""
    from dataprune.core.guards.recency import RecencyGuard, RecencyGuardConfig
    from dataprune.core.models import ColumnMetadata

    col = ColumnMetadata(
        name="new_col",
        table="events_wide",
        query_count=0,
        created_date="",  # unknown, not proven
    )
    guard = RecencyGuard()
    cfg = RecencyGuardConfig(min_age_days=90)
    result = guard.run([col], cfg, context=make_guard_context())
    assert len(result.failed) == 1
    assert len(result.passed) == 0
    assert "unknown" in result.reasons[col.name].lower()


def test_checkpoint_absent_via_context_fails():
    """Same via context injection (offline test helper)."""
    from types import SimpleNamespace

    from dataprune.core.guards.recency import RecencyGuard, RecencyGuardConfig
    from dataprune.core.models import ColumnMetadata

    col = ColumnMetadata(name="col_a", table="t", query_count=0, created_date="")
    guard = RecencyGuard()
    cfg = RecencyGuardConfig(min_age_days=90)
    # checkpoint contains col_b but not col_a
    checkpoint = SimpleNamespace(
        columns={"col_b"},
        checkpoint_as_of="2026-05-20",
        status="ok",
        warning=None,
        max_as_of=None,
    )
    result = guard.run(
        [col],
        cfg,
        context=make_guard_context(recency_checkpoint=checkpoint),
    )
    assert len(result.failed) == 1
    assert len(result.passed) == 0


def test_checkpoint_present_via_context_passes():
    from types import SimpleNamespace

    from dataprune.core.guards.recency import RecencyGuard, RecencyGuardConfig
    from dataprune.core.models import ColumnMetadata

    col = ColumnMetadata(name="col_a", table="t", query_count=0, created_date="")
    guard = RecencyGuard()
    cfg = RecencyGuardConfig(min_age_days=90)
    checkpoint = SimpleNamespace(
        columns={"col_a", "col_b"},
        checkpoint_as_of="2026-05-20",
        status="ok",
        warning=None,
        max_as_of=None,
    )
    result = guard.run(
        [col],
        cfg,
        context=make_guard_context(recency_checkpoint=checkpoint),
    )
    assert len(result.passed) == 1


@pytest.mark.parametrize("warning", ["", "   ", 0, [], object()])
def test_warning_without_status_never_proves_age(warning):
    """Any warning without a status proves nothing, blank or non-string included."""
    assert is_checkpoint_ok(None, warning) is False
    col = ColumnMetadata(
        name="old_col",
        table="t",
        query_count=0,
        created_date="",
        data_type="VARCHAR",
        proven_age_ge_days=90,
        proven_checkpoint_as_of="2026-05-20",
    )
    # No status attribute: the checkpoint result type does not always carry one.
    checkpoint = SimpleNamespace(
        columns={"old_col"},
        checkpoint_as_of="2026-05-20",
        warning=warning,
        max_as_of=None,
        unproven_reasons={},
    )
    result = RecencyGuard().run(
        [col],
        RecencyGuardConfig(min_age_days=90),
        context=make_guard_context(recency_checkpoint=checkpoint),
    )
    assert [c.name for c in result.failed] == ["old_col"]
    assert result.passed == []
    assert "checkpoint unavailable" in result.reasons["old_col"].lower()


@pytest.mark.parametrize("warning", [None, "absent"])
def test_no_warning_without_status_proves_age(warning):
    """Only None or an absent warning attribute counts as ok without a status."""
    assert is_checkpoint_ok(None, None) is True
    col = ColumnMetadata(name="col_a", table="t", query_count=0, created_date="")
    fields: dict[str, object] = {
        "columns": {"col_a"},
        "checkpoint_as_of": "2026-05-20",
        "max_as_of": None,
        "unproven_reasons": {},
    }
    if warning != "absent":
        fields["warning"] = warning
    checkpoint = SimpleNamespace(**fields)
    result = RecencyGuard().run(
        [col],
        RecencyGuardConfig(min_age_days=90),
        context=make_guard_context(recency_checkpoint=checkpoint),
    )
    assert [c.name for c in result.passed] == ["col_a"]


def test_current_checkpoint_refusal_beats_carried_proof():
    """A checkpoint that denies the column wins over a proven age carried from an earlier scan."""
    col = ColumnMetadata(
        name="old_col",
        table="t",
        query_count=0,
        created_date="",
        data_type="VARCHAR",
        proven_age_ge_days=90,
        proven_checkpoint_as_of="2026-05-20",
    )
    checkpoint = SimpleNamespace(
        columns={"other_col"},
        checkpoint_as_of="2026-05-20",
        status="ok",
        warning=None,
        max_as_of=None,
        unproven_reasons={},
    )
    result = RecencyGuard().run(
        [col],
        RecencyGuardConfig(min_age_days=90),
        context=make_guard_context(recency_checkpoint=checkpoint),
    )
    assert [c.name for c in result.failed] == ["old_col"]
    assert result.passed == []
    assert "too recent" in result.reasons["old_col"].lower()


@pytest.mark.parametrize("columns_value", [(("col_a", "col_b")), frozenset({"col_a", "col_b"})])
def test_tuple_and_frozenset_checkpoint_columns_accepted(columns_value):
    """Tuple and frozenset columns are accepted exactly like set and list."""
    col = ColumnMetadata(name="col_a", table="t", query_count=0, created_date="")
    checkpoint = SimpleNamespace(
        columns=columns_value,
        checkpoint_as_of="2026-05-20",
        status="ok",
        warning=None,
        max_as_of=None,
        unproven_reasons={},
    )
    result = RecencyGuard().run(
        [col],
        RecencyGuardConfig(min_age_days=90),
        context=make_guard_context(recency_checkpoint=checkpoint),
    )
    assert [c.name for c in result.passed] == ["col_a"]


def test_non_string_warning_with_failing_status_does_not_crash():
    """A failing status with a non-string warning names the warning, never crashes."""
    col = ColumnMetadata(name="col_a", table="t", query_count=0, created_date="")
    checkpoint = SimpleNamespace(
        columns=set(),
        checkpoint_as_of=None,
        status="checkpoint_query_failed",
        warning=42,
        max_as_of=None,
        unproven_reasons={},
    )
    result = RecencyGuard().run(
        [col],
        RecencyGuardConfig(min_age_days=90),
        context=make_guard_context(recency_checkpoint=checkpoint),
    )
    assert [c.name for c in result.failed] == ["col_a"]
    assert "checkpoint unavailable" in result.reasons["col_a"].lower()
    assert "42" in result.reasons["col_a"]


def test_valid_proven_age_proves_threshold_without_checkpoint():
    """A genuine int proven age proves the threshold when the checkpoint is silent."""
    col = ColumnMetadata(
        name="old_col",
        table="t",
        query_count=0,
        created_date="",
        data_type="VARCHAR",
        proven_age_ge_days=90,
        proven_checkpoint_as_of="2026-05-20",
    )
    result = RecencyGuard().run(
        [col],
        RecencyGuardConfig(min_age_days=1),
        context=make_guard_context(),
    )
    assert [c.name for c in result.passed] == ["old_col"]
    assert result.failed == []
    assert result.reasons["old_col"] == "present at checkpoint ds=2026-05-20 (>= 90d, threshold 1d)"


@pytest.mark.parametrize("bad_age", [True, False, -1, 1.5, "90"])
def test_non_int_proven_age_never_proves_threshold(bad_age):
    """Carried proven age that is not a non-negative int proves nothing, even past the boundary."""
    col = ColumnMetadata(
        name="old_col",
        table="t",
        query_count=0,
        created_date="",
        data_type="VARCHAR",
        proven_age_ge_days=bad_age,
    )
    result = RecencyGuard().run(
        [col],
        RecencyGuardConfig(min_age_days=1),
        context=make_guard_context(),
    )
    assert [c.name for c in result.failed] == ["old_col"]
    assert result.passed == []
    assert "recency unknown" in result.reasons["old_col"]
