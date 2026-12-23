# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Accessors for the probed-name hooks that still have one.

Each accessor pins the absent-default and error behavior of the call
site it replaces, so a later call-site switch cannot drift. The
remaining probes have no accessor: call sites read them directly
with getattr and record their own failures.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import pytest

from dataprune.adapters import _accessors as accessors
from dataprune.adapters._accessors import (
    adapter_artifact_warnings,
    adapter_canonical_table,
    adapter_close,
    adapter_driver_available,
    adapter_driver_extra,
    adapter_has_canonical_table,
    adapter_has_close,
    adapter_set_scan_context,
    adapter_table_aliases,
    adapter_usage_latency_note,
    drain_failed_closes,
)
from dataprune.adapters._contract import AdapterContractError, validate_adapter_hooks
from dataprune.adapters.databricks import DatabricksAdapter
from dataprune.adapters.dbt_adapter import DbtAdapter
from dataprune.adapters.duckdb_adapter import DuckDBAdapter
from dataprune.adapters.protocols import ScanContext
from dataprune.cli.commands.list_adapters import _adapter_list_row

_SCAN_NOW = datetime(2024, 3, 15, 12, 0, tzinfo=UTC)
_SCAN_TODAY = _SCAN_NOW.astimezone().date()


def _probe(**attrs: Any) -> Any:
    """Object answering probe names from instance attributes."""

    class _Probe:
        pass

    probe = _Probe()
    for name, value in attrs.items():
        setattr(probe, name, value)
    return probe


def _boom(*args: Any, **kwargs: Any) -> Any:
    raise RuntimeError("probe failed")


def _matcher(*args: Any, **kwargs: Any) -> bool:
    return True


def test_driver_available_true_when_probe_returns_true() -> None:
    class _Cls:
        @classmethod
        def driver_available(cls) -> bool:
            return True

        driver_extra = "pkg[driver]"

    assert adapter_driver_available(_Cls) is True


def test_driver_available_false_when_probe_raises() -> None:
    class _Cls:
        @classmethod
        def driver_available(cls) -> bool:
            raise RuntimeError("probe failed")

        driver_extra = "pkg[driver]"

    assert adapter_driver_available(_Cls) is False


def test_driver_available_none_when_probe_absent() -> None:
    assert adapter_driver_available(DbtAdapter) is None
    assert adapter_driver_available(DuckDBAdapter) is None


def test_driver_extra_returns_declared_extra() -> None:
    assert adapter_driver_extra(DatabricksAdapter) == "dataprune[databricks]"


def test_driver_extra_none_when_blank_or_absent() -> None:
    class _Blank:
        driver_extra = ""

    assert adapter_driver_extra(_Blank) is None
    assert adapter_driver_extra(DbtAdapter) is None


def test_list_row_suffix_when_driver_missing() -> None:
    class _Cls:
        @classmethod
        def driver_available(cls) -> bool:
            return False

        driver_extra = "pkg[driver]"

    assert (
        '(driver not installed: pip install "pkg[driver]")' in _adapter_list_row("toy", _Cls).plain
    )


def test_list_row_suffix_uses_checkout_form_for_builtin_extra() -> None:
    class _Cls:
        @classmethod
        def driver_available(cls) -> bool:
            return False

        driver_extra = "dataprune[snowflake]"

    assert (
        '(driver not installed: pip install -e ".[snowflake]" from your DataPrune checkout)'
        in _adapter_list_row("toy", _Cls).plain
    )


def test_list_row_no_suffix_when_driver_present_or_unprobed() -> None:
    class _Present:
        @classmethod
        def driver_available(cls) -> bool:
            return True

        driver_extra = "pkg[driver]"

    assert "driver not installed" not in _adapter_list_row("toy", _Present).plain
    assert "driver not installed" not in _adapter_list_row("dbt", DbtAdapter).plain


def test_artifact_warnings_returns_warnings_and_none_when_absent() -> None:
    probe = _probe(get_artifact_warnings=lambda t: {"k": "v"})
    assert adapter_artifact_warnings(probe, "t") == {"k": "v"}
    assert adapter_artifact_warnings(_probe(), "t") is None


def test_artifact_warnings_propagates_provider_errors() -> None:
    with pytest.raises(RuntimeError, match="probe failed"):
        adapter_artifact_warnings(_probe(get_artifact_warnings=_boom), "t")


def test_artifact_warnings_hook_that_cannot_take_table_fails_registration() -> None:
    class NoTable:
        def get_artifact_warnings(self) -> dict[str, str]:
            return {}

    with pytest.raises(AdapterContractError, match="get_artifact_warnings"):
        validate_adapter_hooks("no-table", NoTable)


@pytest.mark.parametrize("bad", [None, ["k"], {"k": 1}, {1: "v"}])
def test_artifact_warnings_malformed_result_is_a_contract_error(bad: Any) -> None:
    with pytest.raises(AdapterContractError, match="get_artifact_warnings"):
        adapter_artifact_warnings(_probe(get_artifact_warnings=lambda t: bad), "t")


def test_artifact_warnings_type_error_inside_hook_is_not_a_contract_error() -> None:
    def hook(table: str) -> dict[str, str]:
        raise TypeError("bug inside the hook")

    with pytest.raises(TypeError, match="bug inside the hook"):
        adapter_artifact_warnings(_probe(get_artifact_warnings=hook), "t")


def test_set_scan_context_calls_hook_and_skips_absent() -> None:
    seen: list[ScanContext] = []
    context = ScanContext(
        tables=("t",),
        usage_window_days=30,
        min_age_days=90,
        lineage_enabled=False,
        now=_SCAN_NOW,
        today=_SCAN_TODAY,
    )
    adapter_set_scan_context(_probe(set_scan_context=seen.append), context)
    assert seen == [context]
    adapter_set_scan_context(_probe(), context)


def test_set_scan_context_propagates_hook_errors() -> None:
    context = ScanContext(
        tables=("t",),
        usage_window_days=30,
        min_age_days=90,
        lineage_enabled=False,
        now=_SCAN_NOW,
        today=_SCAN_TODAY,
    )
    with pytest.raises(RuntimeError, match="probe failed"):
        adapter_set_scan_context(_probe(set_scan_context=_boom), context)


def test_canonical_table_returns_canonical_or_none() -> None:
    probe = _probe(canonical_table=lambda t: f"db.{t}")
    assert adapter_canonical_table(probe, "t") == "db.t"
    assert adapter_canonical_table(_probe(), "t") is None


def test_canonical_table_raising_hook_is_a_contract_error() -> None:
    with pytest.raises(AdapterContractError, match="probe failed"):
        adapter_canonical_table(_probe(canonical_table=_boom), "t")


def test_canonical_table_rejects_non_string_or_none() -> None:
    with pytest.raises(AdapterContractError, match="expected a non-empty str or None"):
        adapter_canonical_table(_probe(canonical_table=lambda t: 123), "t")
    assert adapter_canonical_table(_probe(canonical_table=lambda t: None), "t") is None


def test_table_aliases_returns_list_of_strings_or_empty() -> None:
    assert adapter_table_aliases(_probe(table_aliases=lambda t: ["a", "b"]), "t") == ["a", "b"]
    assert adapter_table_aliases(_probe(table_aliases=lambda t: []), "t") == []
    assert adapter_table_aliases(_probe(), "t") == []


@pytest.mark.parametrize(
    ("bad", "match"),
    [
        ("orders", "expected list\\[str\\]"),
        (42, "expected list\\[str\\]"),
        (("a",), "expected list\\[str\\]"),
        (None, "expected list\\[str\\]"),
        (["a", 42], "element 1"),
    ],
)
def test_table_aliases_rejects_malformed_answers(bad: Any, match: str) -> None:
    """A string answer must not split into characters in the spelling set."""
    with pytest.raises(AdapterContractError, match=match):
        adapter_table_aliases(_probe(table_aliases=lambda t: bad), "t")


def test_table_aliases_raising_hook_is_a_contract_error() -> None:
    with pytest.raises(AdapterContractError, match="probe failed"):
        adapter_table_aliases(_probe(table_aliases=_boom), "t")


def test_has_canonical_table_true_when_hook_present() -> None:
    assert adapter_has_canonical_table(_probe(canonical_table=lambda t: t)) is True


def test_has_canonical_table_false_when_absent_or_non_callable() -> None:
    assert adapter_has_canonical_table(_probe()) is False
    assert adapter_has_canonical_table(_probe(canonical_table="not-callable")) is False


def test_usage_latency_note_strips_and_ignores_non_string() -> None:
    probe = _probe(usage_latency_note="  up to ~1 h ago ")
    assert adapter_usage_latency_note(probe) == "up to ~1 h ago"
    assert adapter_usage_latency_note(_probe(usage_latency_note="  ")) is None
    assert adapter_usage_latency_note(_probe()) is None
    assert (adapter_usage_latency_note(DatabricksAdapter) or "").startswith("Databricks usage")


def test_close_calls_hook_and_skips_absent() -> None:
    called: list[None] = []
    adapter_close(_probe(close=lambda: called.append(None)))
    assert called == [None]
    adapter_close(_probe())


def test_close_propagates_hook_errors() -> None:
    with pytest.raises(RuntimeError, match="probe failed"):
        adapter_close(_probe(close=_boom))


def test_failed_close_retried_once_by_backstop() -> None:
    calls: list[None] = []

    def _fail_once() -> None:
        calls.append(None)
        if len(calls) == 1:
            raise RuntimeError("close failed")

    probe = _probe(close=_fail_once)
    with pytest.raises(RuntimeError, match="close failed"):
        adapter_close(probe)
    assert calls == [None]
    drain_failed_closes()
    assert calls == [None, None]
    drain_failed_closes()
    assert calls == [None, None]


def test_failed_close_survives_collection_until_drain() -> None:
    import gc

    calls: list[None] = []

    def _fail_once() -> None:
        calls.append(None)
        if len(calls) == 1:
            raise RuntimeError("close failed")

    probe = _probe(close=_fail_once)
    with pytest.raises(RuntimeError, match="close failed"):
        adapter_close(probe)
    del probe
    gc.collect()
    drain_failed_closes()
    assert calls == [None, None]


def test_persistently_failing_close_dropped_after_one_drain() -> None:
    calls: list[None] = []

    def _always_fail() -> None:
        calls.append(None)
        raise RuntimeError("close failed")

    probe = _probe(close=_always_fail)
    with pytest.raises(RuntimeError, match="close failed"):
        adapter_close(probe)
    assert calls == [None]
    drain_failed_closes()
    assert calls == [None, None]
    drain_failed_closes()
    assert calls == [None, None]


def test_always_failing_close_attempted_twice_with_one_warning(caplog, capsys) -> None:
    calls: list[None] = []

    def _always_fail() -> None:
        calls.append(None)
        raise RuntimeError("close failed")

    probe = _probe(close=_always_fail)
    with pytest.raises(RuntimeError, match="close failed"):
        adapter_close(probe)
    assert calls == [None]
    drain_failed_closes(probe)
    assert calls == [None, None]
    drain_failed_closes(probe)
    assert calls == [None, None]
    warnings = [
        record
        for record in caplog.records
        if record.getMessage() == "Failed to close adapter connection: close failed"
    ]
    assert len(warnings) == 1
    assert "Traceback" not in capsys.readouterr().err


def test_equal_adapters_close_separately() -> None:
    class _EqualAdapter:
        def __init__(self) -> None:
            self.calls: list[None] = []

        def __eq__(self, other: object) -> bool:
            return isinstance(other, _EqualAdapter)

        def __hash__(self) -> int:
            return hash("equal-adapter")

        def close(self) -> None:
            self.calls.append(None)

    first = _EqualAdapter()
    second = _EqualAdapter()
    assert first == second and first is not second
    adapter_close(first)
    adapter_close(second)
    assert first.calls == [None]
    assert second.calls == [None]


def test_unhashable_adapter_close_retried() -> None:
    calls: list[None] = []

    class _UnhashableAdapter:
        __hash__ = None

        def __eq__(self, other: object) -> bool:
            return isinstance(other, _UnhashableAdapter)

        def close(self) -> None:
            calls.append(None)
            if len(calls) == 1:
                raise RuntimeError("close failed")

    probe = _UnhashableAdapter()
    with pytest.raises(RuntimeError, match="close failed"):
        adapter_close(probe)
    assert calls == [None]
    drain_failed_closes()
    assert calls == [None, None]


def test_slots_adapter_close_tracked_exactly_once() -> None:
    """A __slots__ adapter without __weakref__ still closes exactly once."""

    class _SlotsAdapter:
        __slots__ = ("calls",)

        def __init__(self) -> None:
            self.calls: list[None] = []

        def close(self) -> None:
            self.calls.append(None)

    probe = _SlotsAdapter()
    adapter_close(probe)
    adapter_close(probe)
    assert probe.calls == [None]
    drain_failed_closes(probe)
    assert probe.calls == [None]


def test_slots_adapter_failed_close_retried_once() -> None:
    """A failed slots-adapter close retries once at drain, then drops."""

    class _SlotsAdapter:
        __slots__ = ("calls",)

        def __init__(self) -> None:
            self.calls: list[None] = []

        def close(self) -> None:
            self.calls.append(None)
            if len(self.calls) == 1:
                raise RuntimeError("close failed")

    probe = _SlotsAdapter()
    with pytest.raises(RuntimeError, match="close failed"):
        adapter_close(probe)
    assert probe.calls == [None]
    drain_failed_closes()
    assert probe.calls == [None, None]
    drain_failed_closes()
    assert probe.calls == [None, None]


def _fresh_close_tables(monkeypatch) -> None:
    """Empty close tables for one test, restored afterwards."""
    for name in ("_closed_adapters", "_failed_close_adapters", "_drain_attempted"):
        monkeypatch.setattr(accessors, name, {})


def _slots_adapters(calls: list[int], *, failing: bool = False) -> Any:
    """A __slots__ adapter class without __weakref__, counting closes."""

    class _SlotsAdapter:
        __slots__ = ("n",)

        def __init__(self, n: int) -> None:
            self.n = n

        def close(self) -> None:
            calls[self.n] += 1
            if failing:
                raise RuntimeError(f"close {self.n} failed")

    return _SlotsAdapter


def test_slots_adapter_close_retention_is_bounded(monkeypatch) -> None:
    """Closed slots adapters are held strongly only up to a bound."""
    _fresh_close_tables(monkeypatch)
    calls = [0] * 2000
    adapter = _slots_adapters(calls)
    first = adapter(0)
    adapter_close(first)
    for n in range(1, 2000):
        adapter_close(adapter(n))
    assert len(accessors._closed_adapters) == 1024
    assert calls == [1] * 2000
    # The oldest entry dropped past the bound, so its close runs again:
    # a slots adapter without __weakref__ makes close() idempotent.
    adapter_close(first)
    assert calls[0] == 2
    assert len(accessors._closed_adapters) == 1024


def test_recently_closed_slots_adapter_stays_tracked(monkeypatch) -> None:
    """A repeated close refreshes an entry, so active adapters stay once-only."""
    _fresh_close_tables(monkeypatch)
    calls = [0] * 1025
    adapter = _slots_adapters(calls)
    first, second = adapter(0), adapter(1)
    adapter_close(first)
    adapter_close(second)
    for n in range(2, 1024):
        adapter_close(adapter(n))
    adapter_close(first)
    adapter_close(adapter(1024))
    adapter_close(first)
    assert calls[0] == 1
    adapter_close(second)
    assert calls[1] == 2


def test_failed_close_retention_is_bounded_with_a_warning_per_drop(monkeypatch, caplog) -> None:
    """Raising closes retry the oldest once past the bound, then drop it."""
    _fresh_close_tables(monkeypatch)
    calls = [0] * 2000

    class _FailingAdapter:
        def __init__(self, n: int) -> None:
            self.n = n

        def close(self) -> None:
            calls[self.n] += 1
            raise RuntimeError(f"close {self.n} failed")

    for n in range(2000):
        with pytest.raises(RuntimeError, match=f"close {n} failed"):
            adapter_close(_FailingAdapter(n))
    assert len(accessors._failed_close_adapters) == 1024
    assert calls[:976] == [2] * 976
    assert calls[976:] == [1] * 1024
    warnings = [
        record.getMessage()
        for record in caplog.records
        if record.getMessage().startswith("Failed to close adapter connection:")
    ]
    assert warnings == [f"Failed to close adapter connection: close {n} failed" for n in range(976)]


def test_slots_failed_close_and_drain_retention_are_bounded(monkeypatch, caplog) -> None:
    """Draining slots adapters never moves the leak into the attempted table."""
    _fresh_close_tables(monkeypatch)
    calls = [0] * 2000
    adapter = _slots_adapters(calls, failing=True)
    for n in range(2000):
        with pytest.raises(RuntimeError, match=f"close {n} failed"):
            adapter_close(adapter(n))
    assert len(accessors._failed_close_adapters) == 1024
    drain_failed_closes()
    assert accessors._failed_close_adapters == {}
    assert len(accessors._drain_attempted) == 1024
    assert calls == [2] * 2000
    warnings = [
        record
        for record in caplog.records
        if record.getMessage().startswith("Failed to close adapter connection:")
    ]
    assert len(warnings) == 2000


def test_has_close_true_when_hook_present() -> None:
    assert adapter_has_close(_probe(close=lambda: None)) is True


def test_has_close_false_when_absent_or_non_callable() -> None:
    assert adapter_has_close(_probe()) is False
    assert adapter_has_close(_probe(close="not-callable")) is False
