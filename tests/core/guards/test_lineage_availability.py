# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Lineage availability semantics — the guard's fail-closed rules.

The safety rule these tests pin down: an empty consumer list means the lineage
query ran and found no downstream consumers outside the mirror family
(genuinely unconsumed). While an unavailable backend means we do not know
(never prunable). Collapsing the two is how an outage turns live,
consumed columns into deletion candidates.

Rules enforced by the guard:
- An empty consumer list passes the column
- LineageUnavailableError fails closed, never prunable
- Any other provider error fails closed too
"""

from __future__ import annotations

import pytest
from guard_contexts import make_guard_context
from helpers import make_column

from dataprune.adapters._contract import LineageUnavailableError
from dataprune.core.guards.lineage import LineageGuard, LineageGuardConfig
from dataprune.core.models import ColumnMetadata

# ---------------------------------------------------------------------------
# Fake client returning canned query responses
# ---------------------------------------------------------------------------


def _col(name: str) -> ColumnMetadata:
    return make_column(name, table="events_wide", age_days=400)


# ---------- provider ----------


# ---------- guard ----------


class _Provider:
    def __init__(self, result=None, exc=None):
        self._result = result
        self._exc = exc

    def get_downstream_consumers(self, table, column):
        if self._exc:
            raise self._exc
        return self._result


def _run(provider):
    context = (
        make_guard_context(lineage_provider=provider)
        if provider is not None
        else make_guard_context()
    )
    return LineageGuard().run(
        [_col("col_a")],
        LineageGuardConfig(enabled=True),
        context=context,
    )


def test_guard_passes_column_with_no_consumers():
    r = _run(_Provider(result=[]))
    assert [c.name for c in r.passed] == ["col_a"]
    assert r.failed == []
    assert r.metadata["unavailable"] == []


def _run_static(provider):
    return LineageGuard().run(
        [_col("col_a")],
        LineageGuardConfig(enabled=True),
        context=make_guard_context(lineage_provider=provider, static_lineage_review=True),
    )


def test_static_review_without_label_uses_neutral_wording():
    r = _run_static(_Provider(result=[]))
    assert [c.name for c in r.passed] == ["col_a"]
    assert r.reasons["col_a"] == (
        "not read by any downstream consumer, check warehouse usage before removing"
    )


def test_static_review_uses_provider_consumer_label():
    class _Labelled(_Provider):
        lineage_consumer_label = "warehouse view"

    r = _run_static(_Labelled(result=[]))
    assert r.reasons["col_a"] == (
        "not read by any warehouse view, check warehouse usage before removing"
    )


@pytest.mark.parametrize("label", [42, None, "   "])
def test_static_review_malformed_label_uses_neutral_wording(label):
    class _MalformedLabel(_Provider):
        pass

    _MalformedLabel.lineage_consumer_label = label
    r = _run_static(_MalformedLabel(result=[]))
    assert r.reasons["col_a"] == (
        "not read by any downstream consumer, check warehouse usage before removing"
    )


def test_guard_fails_closed_when_lineage_unavailable():
    """The regression this module exists for: outage must not read as 'prunable'."""
    r = _run(_Provider(exc=LineageUnavailableError("provider down")))
    assert r.passed == [], "a column with unknown lineage must never be prunable"
    assert [c.name for c in r.failed] == ["col_a"]
    assert r.metadata["unavailable"] == ["col_a"]
    assert "unavailable" in r.reasons["col_a"]


def test_guard_fails_closed_on_unexpected_provider_error():
    r = _run(_Provider(exc=ValueError("boom")))
    assert r.passed == []
    assert r.metadata["unavailable"] == ["col_a"]


@pytest.mark.parametrize("bad_value", ["not-a-list", None, [123], 42])
def test_malformed_consumers_answer_is_provider_error(bad_value):
    """A malformed downstream answer is a provider error: kept, failure recorded."""

    class _Malformed:
        def get_downstream_consumers(self, table, column):
            return bad_value

    r = _run(_Malformed())
    assert [c.name for c in r.failed] == ["col_a"]
    assert r.passed == []
    assert r.metadata["unavailable"] == ["col_a"]
    assert "expected list[str]" in r.metadata["provider_errors"]["col_a"]
    assert [f.check for f in r.metadata["data_source_failures"]] == ["lineage"]


def test_tuple_consumers_answer_is_accepted_as_list():
    """A tuple of strings is accepted, converted to a list, matching the checkpoint rule."""

    class _Tuple:
        def get_downstream_consumers(self, table, column):
            return ("downstream_a", "downstream_b")

    r = _run(_Tuple())
    assert [c.name for c in r.failed] == ["col_a"]
    assert r.metadata["downstream_map"]["col_a"] == ["downstream_a", "downstream_b"]
    assert r.metadata["provider_errors"] == {}


def test_empty_tuple_consumers_answer_is_no_consumers():
    """An empty tuple means no consumers."""

    class _EmptyTuple:
        def get_downstream_consumers(self, table, column):
            return ()

    r = _run(_EmptyTuple())
    assert [c.name for c in r.passed] == ["col_a"]
    assert r.metadata["downstream_map"]["col_a"] == []


@pytest.mark.parametrize(
    "bad_value",
    [b"downstream_a", {"a": 1}, {"a"}, (x for x in ["a"]), ("a", 42)],
)
def test_refused_consumers_shapes_stay_refused(bad_value):
    """Bytes, dict, set, generator, and a tuple with a non-string entry stay refused."""

    class _Refused:
        def get_downstream_consumers(self, table, column):
            return bad_value

    r = _run(_Refused())
    assert [c.name for c in r.failed] == ["col_a"]
    assert r.metadata["provider_errors"]["col_a"] == (
        "lineage check errored (get_downstream_consumers returned "
        f"{type(bad_value).__name__}, expected list[str] or tuple[str])"
    )


def test_non_blocking_consumers_failure_is_recorded_without_changing_verdict():
    """A failing extras hook is a provider error, not a silent empty list."""

    class _ExtrasFailing(_Provider):
        def get_non_blocking_consumers(self, table, column):
            raise RuntimeError("extras down")

    r = _run(_ExtrasFailing(result=[]))
    assert [c.name for c in r.passed] == ["col_a"]
    assert r.failed == []
    assert r.metadata["provider_errors"]["col_a"] == (
        "get_non_blocking_consumers failed: extras down"
    )
    assert [f.check for f in r.metadata["data_source_failures"]] == ["lineage"]
    assert r.metadata["data_source_failures"][0].columns == ["col_a"]
    assert "extras down" in r.metadata["data_source_failures"][0].cause


def test_non_blocking_consumers_malformed_is_recorded_without_changing_verdict():
    """A malformed extras answer is a provider error, not iterated as consumers."""

    class _ExtrasMalformed(_Provider):
        def get_non_blocking_consumers(self, table, column):
            return "not-a-list"

    r = _run(_ExtrasMalformed(result=[]))
    assert [c.name for c in r.passed] == ["col_a"]
    assert r.failed == []
    assert r.metadata["provider_errors"]["col_a"] == (
        "get_non_blocking_consumers returned str, expected list"
    )
    assert r.metadata["downstream_map"]["col_a"] == []


def test_guard_no_provider_hoisted_for_all_candidates():
    """Provider presence is invariant across columns — check once, fail all closed."""
    cols = [_col("col_a"), _col("col_b"), _col("col_c")]
    result = LineageGuard().run(
        cols,
        LineageGuardConfig(enabled=True),
        context=make_guard_context(),  # no lineage_provider
    )
    assert result.passed == []
    assert len(result.failed) == 3
    assert set(result.metadata["unavailable"]) == {"col_a", "col_b", "col_c"}
    assert result.metadata["downstream_map"] == {}
    assert all("unavailable" in result.reasons[c.name] for c in cols)


def test_data_prune_config_default_lineage_disabled():
    """Top-level config default must also be disabled."""
    from dataprune.core.config import DataPruneConfig

    cfg = DataPruneConfig(table="synthetic_wide_table")
    assert cfg.lineage_guard.enabled is False


# ---------- Fix 1: structural flag, not prose matching ----------


def test_lineage_not_evaluated_structural_flag_not_prose():
    from dataprune.core.evidence import build_evidence_cards, generate_markdown_report
    from dataprune.core.guards.base import GuardResult
    from dataprune.core.models import FunnelStage, PipelineResult

    col = _col("col_a")
    guard_result = GuardResult(
        passed=[col],
        failed=[],
        reasons={col.name: "lineage disabled for now"},
        metadata={
            "enabled": False,
            "warning": "lineage guard is off - no source wired",
            "not_evaluated": True,
            "downstream_map": {},
            "unavailable": [],
        },
    )

    cards = build_evidence_cards(
        prunable=[col],
        kept=[],
        guard_results={"lineage": guard_result},
        downstream_map={},
        owner_team_map={},
    )
    assert len(cards) == 1
    lineage_chk = [c for c in cards[0].checks if c.guard == "lineage"][0]
    assert lineage_chk.metadata.get("not_evaluated") is True, (
        "GuardCheckDetail.metadata must contain not_evaluated=True (structural, not prose)"
    )

    result = PipelineResult(
        table="t",
        total_columns=1,
        funnel=[FunnelStage(name="lineage_passed", count=1, columns=[col.name])],
        evidence_cards=cards,
        prunable=[col.name],
        kept=[],
        needs_review=[],
        warnings={"lineage": "lineage guard is off - no source wired"},
    )
    md = generate_markdown_report(result)
    assert "Downstream: NOT EVALUATED" in md, (
        "Evidence must still render NOT EVALUATED after rewording warning — structural flag must be used"
    )
    assert "NOT EVALUATED" in md
    assert "| 0 |" not in md or "NOT EVALUATED" in md


def test_check_was_evaluated_missing_flag_is_not_evaluated():
    """A check without the evaluated flag reads as not evaluated."""
    from dataprune.core.evidence import _check_was_evaluated
    from dataprune.core.models import GuardCheckDetail

    check = GuardCheckDetail(guard="lineage", passed=False, reason="blocked by earlier guard")
    assert _check_was_evaluated(check) is False
    assert (
        _check_was_evaluated(
            GuardCheckDetail(
                guard="lineage",
                passed=True,
                reason="ok",
                metadata={"evaluated": True},
            )
        )
        is True
    )


def test_check_was_evaluated_non_bool_is_not_evaluated():
    """Only an exact True counts as evaluated; truthy non-bools fail closed."""
    from dataprune.core.evidence import _check_was_evaluated
    from dataprune.core.models import GuardCheckDetail

    for value in ("false", "True", 1, 1.0, ["True"]):
        check = GuardCheckDetail(
            guard="lineage",
            passed=True,
            reason="ok",
            metadata={"evaluated": value},
        )
        assert _check_was_evaluated(check) is False, value


def test_build_evidence_cards_non_bool_evaluated_is_not_evaluated():
    """The card builder reads a non-bool evaluated flag as not evaluated.

    Top-level `"false"` (a truthy string) and per-column `1` (a truthy
    int) must both land as not evaluated in the built check.
    """
    from dataprune.core.evidence import build_evidence_cards
    from dataprune.core.guards.base import GuardResult
    from dataprune.core.models import ColumnMetadata

    col = ColumnMetadata(name="col_a", table="t", query_count=0, created_date="2020-01-01")
    for metadata in ({"evaluated": "false"}, {"evaluated_per_column": {"col_a": 1}}):
        cards = build_evidence_cards(
            [col],
            [],
            {"lineage": GuardResult(passed=[col], failed=[], reasons={}, metadata=metadata)},
            {},
            {},
        )
        chk = next(c for c in cards[0].checks if c.guard == "lineage")
        assert chk.metadata["evaluated"] is False, metadata


def test_lineage_not_evaluated_ignores_old_key():
    """The old not_evaluated key no longer decides; only evaluated does."""
    from dataprune.core.evidence import _is_lineage_not_evaluated
    from dataprune.core.models import EvidenceCard, GuardCheckDetail, Verdict

    def _card(metadata):
        return EvidenceCard(
            column=_col("col_a"),
            verdict=Verdict.PRUNE,
            checks=[GuardCheckDetail(guard="lineage", passed=False, reason="x", metadata=metadata)],
        )

    assert _is_lineage_not_evaluated(_card({})) is True
    assert _is_lineage_not_evaluated(_card({"not_evaluated": True})) is True
    assert _is_lineage_not_evaluated(_card({"evaluated": False})) is True
    assert _is_lineage_not_evaluated(_card({"evaluated": True})) is False
    assert _is_lineage_not_evaluated(_card({"evaluated": True, "not_evaluated": True})) is False


def test_build_evidence_cards_propagates_not_evaluated_metadata():
    """build_evidence_cards must propagate GuardResult.metadata.not_evaluated to GuardCheckDetail."""
    from dataprune.core.evidence import build_evidence_cards
    from dataprune.core.guards.base import GuardResult

    col = _col("col_a")
    gr = GuardResult(
        passed=[col],
        failed=[],
        reasons={col.name: "whatever"},
        metadata={"not_evaluated": True, "enabled": False},
    )
    cards = build_evidence_cards(
        prunable=[col],
        kept=[],
        guard_results={"lineage": gr},
        downstream_map={},
        owner_team_map={},
    )
    chk = cards[0].checks[0]
    assert chk.metadata.get("not_evaluated") is True
    assert chk.metadata.get("enabled") is False


# ---------- Fix 2: machine-readable card must not say passed:true when not evaluated ----------


def test_machine_readable_card_contains_not_evaluated_flag():
    from dataprune.adapters.duckdb_adapter import DuckDBAdapter
    from dataprune.core.config import DataPruneConfig
    from dataprune.core.keep_alive.providers import adapter_keep_alive_provider
    from dataprune.core.pipeline import DataPrunePipeline

    adapter = DuckDBAdapter(table_name="synthetic_wide_table", num_columns=10, seed=1)
    config = DataPruneConfig(table="synthetic_wide_table")
    config.lineage_guard.enabled = False
    config.circuit_breaker.max_prune_fraction = 1.0
    config.critical_guard.protected_columns = []
    config.critical_guard.protected_patterns = []
    if hasattr(config, "pii_guard"):
        config.pii_guard.enabled = False
    if hasattr(config, "keep_alive_guard"):
        config.keep_alive_guard.enabled = False
    if hasattr(config, "cleanup_list_guard"):
        config.cleanup_list_guard.enabled = False

    pipeline = DataPrunePipeline(
        usage_provider=adapter,
        schema_provider=adapter,
        lineage_provider=adapter,
        owner_provider=adapter,
        keep_alive_provider=adapter_keep_alive_provider(adapter, "duckdb"),
        cleanup_list_provider=adapter,
        config=config,
    )
    result = pipeline.run("synthetic_wide_table")
    prunable_card = next(c for c in result.evidence_cards if c.column.name in result.prunable)
    d = prunable_card.to_dict()
    lineage_check_dict = next(chk for chk in d["checks"] if chk["guard"] == "lineage")
    assert lineage_check_dict["metadata"].get("not_evaluated") is True, (
        "checks[].metadata must contain not_evaluated=True for machine consumers"
    )
    assert lineage_check_dict["passed"] is True
    assert "NOT EVALUATED" in lineage_check_dict["reason"]
    assert d["downstream_consumers"] == []
