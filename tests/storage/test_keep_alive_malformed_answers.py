# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Keep-alive providers answering with the wrong type are provider failures.

`is_keep_alive` must return a bool and `get_keep_alive_tags` must return
a list. A malformed answer keeps the column, records the cause, and
marks the guard not evaluated — it must never read as "not held" and
prune the column with no failure recorded.
"""

from __future__ import annotations

import pytest

from dataprune.core.guards.base import GuardContext
from dataprune.core.guards.keep_alive import KeepAliveGuard, KeepAliveGuardConfig
from dataprune.core.models import ColumnMetadata


def _col(name: str = "c") -> ColumnMetadata:
    return ColumnMetadata(name=name, table="t", query_count=0, created_date="2020-01-01")


class _Provider:
    def __init__(self, *, is_keep=None, tags=None):
        self._is_keep = is_keep
        self._tags = tags

    def is_keep_alive(self, table: str, column: str):
        return self._is_keep

    def get_keep_alive_tags(self, table: str, column: str):
        return self._tags


def _check_failed(result, col_name: str, cause_substr: str) -> None:
    assert [c.name for c in result.failed] == [col_name]
    assert col_name in result.metadata["provider_errors"]
    assert cause_substr in result.metadata["provider_errors"][col_name]
    assert result.metadata["evaluated_per_column"] == {col_name: False}
    assert result.metadata["evaluated"] is False
    failures = result.metadata["data_source_failures"]
    assert len(failures) == 1
    assert failures[0].check == "keep_alive"
    assert col_name in failures[0].columns
    assert cause_substr in failures[0].cause


@pytest.mark.parametrize("answer", [None, 0, "", "yes", 1])
def test_is_keep_alive_non_bool_keeps_column_and_records_failure(answer) -> None:
    provider = _Provider(is_keep=answer, tags=[])
    context = GuardContext(keep_alive_provider=provider)
    result = KeepAliveGuard().run([_col()], KeepAliveGuardConfig(), context=context)
    _check_failed(result, "c", "is_keep_alive returned")


@pytest.mark.parametrize("answer", [{"tag": "keep"}, "keep", 42, None])
def test_get_keep_alive_tags_non_list_keeps_column_and_records_failure(answer) -> None:
    provider = _Provider(is_keep=True, tags=answer)
    context = GuardContext(keep_alive_provider=provider)
    result = KeepAliveGuard().run([_col()], KeepAliveGuardConfig(), context=context)
    _check_failed(result, "c", "get_keep_alive_tags returned")


def test_well_typed_answers_still_work() -> None:
    provider = _Provider(is_keep=False, tags=[])
    context = GuardContext(keep_alive_provider=provider)
    result = KeepAliveGuard().run([_col()], KeepAliveGuardConfig(), context=context)
    assert [c.name for c in result.passed] == ["c"]
    assert result.metadata["provider_errors"] == {}
    assert result.metadata["evaluated"] is True


# The wrappers between the adapter and the guard must validate the raw
# fallback answer and raise, not coerce it: bool(None) reads as not held,
# and (tags or []) reads None tags as no tags, while a str/dict answer
# extends per character/key. With no live decision the raise propagates
# so the guard records a provider failure; with a live decision the
# decision tag still protects on its own.


class _EmptyStore:
    def get(self, adapter, table, column):
        return None


def _decision_provider(fallback):
    from dataprune.core.keep_alive.providers import DecisionKeepAliveProvider

    return DecisionKeepAliveProvider(_EmptyStore(), "duckdb", fallback_provider=fallback)


@pytest.mark.parametrize("answer", [None, 0, "", "yes", 1])
def test_decision_wrapper_is_keep_alive_non_bool_raises(answer) -> None:
    provider = _decision_provider(_Provider(is_keep=answer, tags=[]))
    with pytest.raises(TypeError, match="is_keep_alive returned .* expected bool"):
        provider.is_keep_alive("t", "c")


@pytest.mark.parametrize("answer", [None, "keep", {"tag": "keep"}, 42])
def test_decision_wrapper_tags_non_list_raises(answer) -> None:
    provider = _decision_provider(_Provider(is_keep=True, tags=answer))
    with pytest.raises(TypeError, match="get_keep_alive_tags returned .* expected list"):
        provider.get_keep_alive_tags("t", "c")


def test_decision_wrapper_malformed_tags_swallowed_with_live_decision(tmp_path) -> None:
    from store_harness import SqliteStore

    from dataprune.core.keep_alive.providers import DecisionKeepAliveProvider
    from dataprune.core.recommendations import DecisionAction

    store = SqliteStore(tmp_path / "rec.db")
    try:
        store.propose(
            adapter="duckdb", table="t", column="c", schema_fingerprint="fp1", run_id="run1"
        )
        store.decide(
            "duckdb",
            "t",
            "c",
            actor="tester",
            action=DecisionAction.KEEP_ALIVE,
            reason="contract hold",
            expires_at="2999-01-01",
        )
        provider = DecisionKeepAliveProvider(
            store, "duckdb", fallback_provider=_Provider(is_keep=True, tags=None)
        )
        assert provider.is_keep_alive("t", "c") is True
        tags = provider.get_keep_alive_tags("t", "c")
        assert len(tags) == 1
        assert tags[0]["tag"] == "keep"
    finally:
        store.close()
