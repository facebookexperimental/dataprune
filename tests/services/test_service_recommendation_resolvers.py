# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""RecommendationResolver: canonicalization, stored spelling, adapter resolution."""

from __future__ import annotations

import pytest
from fakes_storage import FakeDecisionRepo

from dataprune.adapters._contract import AdapterContractError
from dataprune.adapters._registry import ADAPTER_REGISTRY
from dataprune.core.recommendations import (
    DecisionAction,
    Recommendation,
    RecommendationNotFoundError,
    RecommendationState,
)
from dataprune.services.errors import AmbiguousDecisionAdapterError, DecisionInputError
from dataprune.services.recommendation_resolvers import (
    AdapterRecommendationResolver,
    ResolvedRecommendation,
)
from dataprune.services.recommendations import DecisionCommand, RecommendationService


class _HookedAdapter:
    display_name = "Hooked"

    def __init__(self, *args, **kwargs):
        raise AssertionError("hook lookup must not instantiate the adapter")

    @classmethod
    def canonical_table_offline(cls, table, options=None):
        # Canonicalization is a fixed point, as real hooks are:
        # the canonical form canonicalizes to itself.
        return table if table.startswith("CANON:") else f"CANON:{table}"

    @classmethod
    def keep_alive_tag_matcher(cls, options=None, for_removal=False):
        return lambda stored_table, stored_column, table, column: (
            stored_table,
            stored_column,
            table,
            column,
            for_removal,
        )


class _HooklessAdapter:
    def __init__(self, *args, **kwargs):
        raise AssertionError("hook lookup must not instantiate the adapter")


class _BadCanonAdapter:
    def __init__(self, *args, **kwargs):
        raise AssertionError("hook lookup must not instantiate the adapter")

    @classmethod
    def canonical_table_offline(cls, table, options=None):
        return 123  # non-str result: a contract error


@pytest.fixture
def _adapters(monkeypatch):
    monkeypatch.setitem(ADAPTER_REGISTRY, "hooked", _HookedAdapter)
    monkeypatch.setitem(ADAPTER_REGISTRY, "hookless", _HooklessAdapter)
    monkeypatch.setitem(ADAPTER_REGISTRY, "badcanon", _BadCanonAdapter)


def _rec(*, adapter="duckdb", table="t", column="c"):
    return Recommendation(
        id=f"{adapter}.{table}.{column}",
        adapter=adapter,
        table=table,
        column=column,
        schema_fingerprint="fp",
        generation=1,
        state=RecommendationState.PROPOSED,
        run_id="run1",
    )


class _Reader:
    def __init__(self, recs=()):
        self._recs = list(recs)

    def list(self, *, adapter=None, table=None):
        return [
            r
            for r in self._recs
            if (adapter is None or r.adapter == adapter) and (table is None or r.table == table)
        ]


def _resolver():
    return AdapterRecommendationResolver()


def test_resolve_explicit_adapter_canonicalizes(_adapters) -> None:
    resolved = _resolver().resolve(_Reader(), "hooked", "t", "c", {})
    assert resolved == ResolvedRecommendation(adapter="hooked", table="CANON:t")


def test_resolve_explicit_adapter_without_hook_unchanged(_adapters) -> None:
    resolved = _resolver().resolve(_Reader(), "hookless", "t", "c", {})
    assert resolved == ResolvedRecommendation(adapter="hookless", table="t")


def test_resolve_explicit_adapter_option_usage_error(_adapters) -> None:
    with pytest.raises(DecisionInputError) as excinfo:
        _resolver().resolve(_Reader(), "hookless", "t", "c", {"x": "1"})
    assert excinfo.value.usage is True
    assert "does not accept --adapter-option" in str(excinfo.value)


def test_resolve_adapter_accepting_options_takes_them(_adapters) -> None:
    resolved = _resolver().resolve(_Reader(), "hooked", "t", "c", {"x": "1"})
    assert resolved == ResolvedRecommendation(adapter="hooked", table="CANON:t")


def test_resolve_prefers_stored_spelling(_adapters) -> None:
    reader = _Reader([_rec(adapter="hooked", table="CANON:t")])
    resolved = _resolver().resolve(reader, None, "t", "c", {})
    assert resolved == ResolvedRecommendation(adapter="hooked", table="CANON:t")


def test_resolve_ambiguous_stored_spellings_refuses(monkeypatch) -> None:
    """Store hits under two different canonical spellings refuse as ambiguous."""
    from dataprune.adapters.protocols import AmbiguousTableError

    class _OtherAdapter:
        @classmethod
        def canonical_table_offline(cls, table, options=None):
            return table if table.startswith("OTHER:") else f"OTHER:{table}"

    monkeypatch.setitem(ADAPTER_REGISTRY, "hooked", _HookedAdapter)
    monkeypatch.setitem(ADAPTER_REGISTRY, "other", _OtherAdapter)
    reader = _Reader(
        [
            _rec(adapter="hooked", table="CANON:t"),
            _rec(adapter="other", table="OTHER:t"),
        ]
    )
    with pytest.raises(AmbiguousTableError) as excinfo:
        _resolver().resolve(reader, None, "t", "c", {})
    assert "CANON:t" in str(excinfo.value)
    assert "OTHER:t" in str(excinfo.value)
    assert excinfo.value.candidates == ("CANON:t", "OTHER:t")


def test_resolve_pinned_adapter_breaks_spelling_ties(monkeypatch) -> None:
    """A pinned adapter's spelling wins over an ambiguous store hit, with no refusal."""

    class _OtherAdapter:
        @classmethod
        def canonical_table_offline(cls, table, options=None):
            return table if table.startswith("OTHER:") else f"OTHER:{table}"

    monkeypatch.setitem(ADAPTER_REGISTRY, "hooked", _HookedAdapter)
    monkeypatch.setitem(ADAPTER_REGISTRY, "other", _OtherAdapter)
    reader = _Reader(
        [
            _rec(adapter="hooked", table="CANON:t"),
            _rec(adapter="other", table="OTHER:t"),
        ]
    )
    resolved = _resolver().resolve(reader, None, "t", "c", {}, pinned_adapter="other")
    assert resolved == ResolvedRecommendation(adapter="other", table="OTHER:t")


def test_resolve_pinned_adapter_not_among_hits_still_refuses(monkeypatch) -> None:
    """A pin for an adapter with no store hit does not break the tie."""

    class _OtherAdapter:
        @classmethod
        def canonical_table_offline(cls, table, options=None):
            return table if table.startswith("OTHER:") else f"OTHER:{table}"

    from dataprune.adapters.protocols import AmbiguousTableError

    monkeypatch.setitem(ADAPTER_REGISTRY, "hooked", _HookedAdapter)
    monkeypatch.setitem(ADAPTER_REGISTRY, "other", _OtherAdapter)
    reader = _Reader(
        [
            _rec(adapter="hooked", table="CANON:t"),
            _rec(adapter="other", table="OTHER:t"),
        ]
    )
    with pytest.raises(AmbiguousTableError):
        _resolver().resolve(reader, None, "t", "c", {}, pinned_adapter="duckdb")


def test_resolve_decision_adapter_pinned_breaks_tie() -> None:
    """The pinned adapter wins when several adapters hold the column."""
    from dataprune.services.recommendation_resolvers import resolve_decision_adapter

    reader = _Reader([_rec(adapter="duckdb"), _rec(adapter="snowflake")])
    assert resolve_decision_adapter(reader, None, "t", "c", "snowflake") == "snowflake"
    assert resolve_decision_adapter(reader, None, "t", "c", "duckdb") == "duckdb"
    with pytest.raises(AmbiguousDecisionAdapterError, match="multiple adapters"):
        resolve_decision_adapter(reader, None, "t", "c", "dbt")


def test_resolve_decision_adapter_pinned_does_not_override_single() -> None:
    """A pin for an absent adapter leaves a single holder's resolution alone."""
    from dataprune.services.recommendation_resolvers import resolve_decision_adapter

    reader = _Reader([_rec(adapter="snowflake")])
    assert resolve_decision_adapter(reader, None, "t", "c", "duckdb") == "snowflake"


def test_agreeing_stored_spellings_return_the_spelling(monkeypatch) -> None:
    """Adapters agreeing on one spelling return it: only disagreement refuses.

    Tested through the helper directly: full resolution refuses
    multi-adapter rows next, before the spelling choice is observable.
    """
    from dataprune.services.recommendation_resolvers import _prefer_stored_spelling

    class _AgreeingAdapter:
        @classmethod
        def canonical_table_offline(cls, table, options=None):
            return table if table.startswith("CANON:") else f"CANON:{table}"

    monkeypatch.setitem(ADAPTER_REGISTRY, "hooked", _HookedAdapter)
    monkeypatch.setitem(ADAPTER_REGISTRY, "agreeing", _AgreeingAdapter)
    reader = _Reader(
        [
            _rec(adapter="hooked", table="CANON:t"),
            _rec(adapter="agreeing", table="CANON:t"),
        ]
    )
    assert _prefer_stored_spelling(reader, "t", "c", {}) == "CANON:t"


def test_resolve_adapter_from_store() -> None:
    reader = _Reader([_rec()])
    resolved = _resolver().resolve(reader, None, "t", "c", {})
    assert resolved == ResolvedRecommendation(adapter="duckdb", table="t")


def test_resolve_no_candidate_raises_not_found() -> None:
    with pytest.raises(RecommendationNotFoundError):
        _resolver().resolve(_Reader(), None, "t", "c", {})


def test_resolve_two_adapters_raises_ambiguous_adapter() -> None:
    reader = _Reader([_rec(adapter="duckdb"), _rec(adapter="snowflake")])
    with pytest.raises(AmbiguousDecisionAdapterError, match="multiple adapters"):
        _resolver().resolve(reader, None, "t", "c", {})


def test_ambiguous_adapter_error_is_a_typed_internal_error() -> None:
    """Adapter ambiguity is an internal error, never ValueError."""
    from dataprune.errors import DataPruneError

    assert issubclass(AmbiguousDecisionAdapterError, DataPruneError)
    assert not issubclass(AmbiguousDecisionAdapterError, ValueError)


def test_resolve_explicit_adapter_wins() -> None:
    reader = _Reader([_rec(adapter="duckdb")])
    resolved = _resolver().resolve(reader, "hooked", "t", "c", {})
    assert resolved.adapter == "hooked"


def test_resolve_malformed_canonical_hook_raises_contract(_adapters) -> None:
    with pytest.raises(AdapterContractError):
        _resolver().resolve(_Reader(), "badcanon", "t", "c", {})


def test_resolve_uses_given_hook_options(monkeypatch) -> None:
    """The resolver canonicalizes with the hook options it is given, not a CLI call."""
    seen: list = []

    class _RecordingAdapter:
        @classmethod
        def canonical_table_offline(cls, table, options=None):
            seen.append(options)
            return f"CANON:{table}"

    monkeypatch.setitem(ADAPTER_REGISTRY, "recording", _RecordingAdapter)
    resolved = _resolver().resolve(_Reader(), "recording", "t", "c", {}, {"database": "db"})
    assert resolved == ResolvedRecommendation(adapter="recording", table="CANON:t")
    assert seen == [{"database": "db"}]


def test_resolve_does_not_print_or_exit(capsys: pytest.CaptureFixture) -> None:
    """The resolver raises typed errors; it never prints or exits."""
    resolved = _resolver().resolve(_Reader(), "nosuchadapter", "t", "c", {})
    assert resolved == ResolvedRecommendation(adapter="nosuchadapter", table="t")
    assert capsys.readouterr().out == ""


def _service(*, resolver=None):
    return RecommendationService(FakeDecisionRepo(), resolver=resolver)


def _seed(service, *, adapter="duckdb", table="t") -> None:
    service.record_observation(
        adapter, table, {"c": "VARCHAR"}, schema_fingerprint="fp", run_id="run1"
    )


def _command(*, adapter=None, table="t", **overrides):
    values = {
        "table": table,
        "column": "c",
        "action": DecisionAction.APPROVE,
        "actor": "u",
        "reason": "ok",
        "adapter": adapter,
    }
    values.update(overrides)
    return DecisionCommand(**values)


def test_decide_resolves_unresolved_adapter() -> None:
    service = _service(resolver=_resolver())
    _seed(service)
    outcome = service.decide(_command())
    assert outcome.recommendation.state == RecommendationState.APPROVED


def test_decide_resolves_short_table(_adapters) -> None:
    service = _service(resolver=_resolver())
    _seed(service, adapter="hooked", table="CANON:t")
    outcome = service.decide(_command())
    assert outcome.recommendation.state == RecommendationState.APPROVED
    assert outcome.recommendation.table == "CANON:t"
    assert outcome.recommendation.adapter == "hooked"


def test_decide_without_resolver_still_requires_adapter() -> None:
    service = _service()
    _seed(service)
    with pytest.raises(DecisionInputError, match="resolved adapter"):
        service.decide(_command())
