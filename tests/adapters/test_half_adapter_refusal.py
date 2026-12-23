# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""A half keep-alive adapter is refused at registration.

An adapter that implements `is_keep_alive` without `get_keep_alive_tags`
is refused: direct registration raises, entry-point discovery warns and
skips it. Full adapters (both methods) and adapters with neither method
still register.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import pytest
from strict_cli_runner import StrictCliRunner

from dataprune.adapters import ADAPTER_REGISTRY, register_adapter
from dataprune.adapters import discovery as discovery_mod
from dataprune.adapters._contract import AdapterContractError
from dataprune.adapters.discovery import (
    REJECTED_ENTRY_POINTS,
    check_adapter_contract,
    discover_adapters,
)
from dataprune.adapters.protocols import ADAPTER_API_VERSION, Known
from dataprune.cli.app import cli
from dataprune.core.keep_alive.providers import adapter_keep_alive_provider


class _HalfAdapter:
    adapter_api_version = ADAPTER_API_VERSION

    def get_all_columns(self, table):
        return []

    def get_column_usage(self, table, window_days):
        return []

    def is_keep_alive(self, table, column):
        return Known(False)


class _FullAdapter(_HalfAdapter):
    def get_keep_alive_tags(self, table, column):
        return Known([])


class _TagsOnlyAdapter:
    adapter_api_version = ADAPTER_API_VERSION

    def get_all_columns(self, table):
        return []

    def get_column_usage(self, table, window_days):
        return []

    def get_keep_alive_tags(self, table, column):
        return Known([{"tag": "keep", "reason": "hold"}])


class _NeitherAdapter:
    adapter_api_version = ADAPTER_API_VERSION

    def get_all_columns(self, table):
        return []

    def get_column_usage(self, table, window_days):
        return []


class _FakeEntryPoint:
    def __init__(self, name, loaded=None, error=None):
        self.name = name
        self._loaded = loaded
        self._error = error

    def load(self):
        if self._error is not None:
            raise self._error
        return self._loaded


def _patch_entry_points(monkeypatch, points):
    monkeypatch.setattr(
        discovery_mod,
        "_metadata_entry_points",
        lambda **kwargs: list(points),
    )
    discovery_mod._SEEN_ENTRY_POINTS.clear()


def _refusal(adapter_name: str, present: str, missing: str) -> str:
    return (
        f"Adapter {adapter_name!r}: implements {present!r} without {missing!r} "
        "— a half keep-alive adapter is refused; "
        "implement both keep-alive methods, or neither"
    )


@pytest.mark.parametrize(
    "adapter_cls,missing",
    [(_HalfAdapter, "get_keep_alive_tags"), (_TagsOnlyAdapter, "is_keep_alive")],
)
def test_register_adapter_refuses_half_adapter_either_direction(adapter_cls, missing: str) -> None:
    with pytest.raises(AdapterContractError) as excinfo:
        register_adapter("half-test", adapter_cls)
    assert "'half-test'" in str(excinfo.value)
    assert missing in str(excinfo.value)
    assert "half-test" not in ADAPTER_REGISTRY


def test_full_and_neither_adapters_register() -> None:
    try:
        assert register_adapter("full-test", _FullAdapter) is _FullAdapter
        assert register_adapter("neither-test", _NeitherAdapter) is _NeitherAdapter
        assert ADAPTER_REGISTRY["full-test"] is _FullAdapter
        assert ADAPTER_REGISTRY["neither-test"] is _NeitherAdapter
    finally:
        ADAPTER_REGISTRY.pop("full-test", None)
        ADAPTER_REGISTRY.pop("neither-test", None)


def test_discovery_skips_half_entry_point(monkeypatch) -> None:
    _patch_entry_points(monkeypatch, [_FakeEntryPoint("half-plugin", _HalfAdapter)])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        found = discover_adapters()
    assert all(name != "half-plugin" for name, _ in found)
    assert "get_keep_alive_tags" in REJECTED_ENTRY_POINTS["half-plugin"]
    assert any(
        "half-plugin" in str(w.message) and "get_keep_alive_tags" in str(w.message) for w in caught
    )


def test_discovery_skips_tags_only_entry_point(monkeypatch) -> None:
    _patch_entry_points(monkeypatch, [_FakeEntryPoint("tags-only-plugin", _TagsOnlyAdapter)])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        found = discover_adapters()
    assert all(name != "tags-only-plugin" for name, _ in found)
    assert "is_keep_alive" in REJECTED_ENTRY_POINTS["tags-only-plugin"]
    assert any(
        "tags-only-plugin" in str(w.message) and "is_keep_alive" in str(w.message) for w in caught
    )


def test_fallback_refuses_half_adapter_bypass() -> None:
    """A half adapter inserted straight into the registry (bypassing
    validation) is refused by the fallback backstop, not silently unwired."""
    with pytest.raises(AdapterContractError) as excinfo:
        adapter_keep_alive_provider(_HalfAdapter(), "bypasshalf")
    assert "bypasshalf" in str(excinfo.value)
    assert "get_keep_alive_tags" in str(excinfo.value)
    with pytest.raises(AdapterContractError) as excinfo:
        adapter_keep_alive_provider(_TagsOnlyAdapter(), "bypasshalf")
    assert "is_keep_alive" in str(excinfo.value)


class _BypassHalfAdapter:
    """Constructible half adapter: builds like a real adapter, is_keep_alive only."""

    adapter_api_version = ADAPTER_API_VERSION

    def __init__(self, table_name: str = "synthetic_wide_table"):
        self._table_name = table_name

    def get_all_columns(self, table):
        return []

    def get_column_usage(self, table, window_days):
        return []

    def is_keep_alive(self, table, column):
        return Known(True)


def test_cli_scan_refuses_registry_bypass_half_adapter(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setitem(ADAPTER_REGISTRY, "bypasshalf", _BypassHalfAdapter)
    monkeypatch.chdir(tmp_path)
    result = StrictCliRunner().invoke(
        cli, ["scan", "--adapter", "bypasshalf", "--table", "t", "--no-notify"]
    )
    assert result.exit_code == 1, result.output
    assert "bypasshalf" in result.output
    assert "get_keep_alive_tags" in result.output


def test_half_refusal_reports_hostile_name_literally() -> None:
    with pytest.raises(AdapterContractError) as excinfo:
        check_adapter_contract("ad[/x]apter\x1b", _HalfAdapter)
    message = str(excinfo.value)
    assert "ad[/x]apter" in message
    assert chr(92) + "x1b" in message
    assert chr(27) not in message


def test_cli_scan_unknown_for_half_adapter(tmp_path: Path, monkeypatch) -> None:
    _patch_entry_points(monkeypatch, [_FakeEntryPoint("half-cli-test", _HalfAdapter)])
    monkeypatch.chdir(tmp_path)
    result = StrictCliRunner().invoke(cli, ["scan", "--adapter", "half-cli-test", "--no-notify"])
    assert result.exit_code == 2, result.output
    assert "Unknown adapter" in result.output


@pytest.mark.parametrize(
    ("present", "missing"),
    [("is_keep_alive", "get_keep_alive_tags"), ("get_keep_alive_tags", "is_keep_alive")],
)
def test_fallback_refuses_an_instance_only_half_adapter(present: str, missing: str) -> None:
    adapter = _NeitherAdapter()
    if present == "is_keep_alive":
        adapter.is_keep_alive = lambda table, column: Known(True)
    else:
        adapter.get_keep_alive_tags = lambda table, column: Known([])
    with pytest.raises(AdapterContractError) as excinfo:
        adapter_keep_alive_provider(adapter, "instancehalf")
    assert str(excinfo.value) == _refusal("instancehalf", present, missing)


def test_fallback_uses_a_class_and_instance_keep_alive_pair() -> None:
    class _ClassKeepAliveAdapter(_NeitherAdapter):
        def __init__(self):
            self.calls: list[str] = []

        def is_keep_alive(self, table, column):
            self.calls.append(f"is_keep_alive:{table}:{column}")
            return Known(True)

    adapter = _ClassKeepAliveAdapter()

    def get_keep_alive_tags(table, column):
        adapter.calls.append(f"get_keep_alive_tags:{table}:{column}")
        return Known([{"tag": "keep", "reason": "hold"}])

    adapter.get_keep_alive_tags = get_keep_alive_tags
    provider = adapter_keep_alive_provider(adapter, "instancepair")
    assert provider is not None
    assert provider.is_keep_alive("orders", "col_a") is True
    assert provider.get_keep_alive_tags("orders", "col_a") == [{"tag": "keep", "reason": "hold"}]
    assert adapter.calls == [
        "is_keep_alive:orders:col_a",
        "get_keep_alive_tags:orders:col_a",
    ]


def test_fallback_refuses_a_keep_alive_method_set_to_none_on_the_instance() -> None:
    adapter = _FullAdapter()
    adapter.is_keep_alive = None
    with pytest.raises(AdapterContractError) as excinfo:
        adapter_keep_alive_provider(adapter, "instancehalf")
    assert str(excinfo.value) == _refusal("instancehalf", "get_keep_alive_tags", "is_keep_alive")


def test_registration_ignores_a_metaclass_keep_alive_method() -> None:
    class _KeepAliveMeta(type):
        def is_keep_alive(cls, table, column):
            return Known(True)

    class _MetaclassKeepAliveAdapter(_TagsOnlyAdapter, metaclass=_KeepAliveMeta):
        pass

    with pytest.raises(AdapterContractError) as excinfo:
        register_adapter("metakeepalive", _MetaclassKeepAliveAdapter)
    assert str(excinfo.value) == _refusal("metakeepalive", "get_keep_alive_tags", "is_keep_alive")
    assert "metakeepalive" not in ADAPTER_REGISTRY
