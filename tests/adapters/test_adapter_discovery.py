# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Adapter API versioning and entry-point discovery."""

from __future__ import annotations

import importlib
import sys
import warnings
from itertools import permutations
from typing import Any

import pytest
import yaml
from helpers import TESTS_DIR
from strict_cli_runner import StrictCliRunner
from toy_adapter import ToyAdapter

from dataprune.adapters import (
    ADAPTER_API_VERSION,
    ADAPTER_REGISTRY,
    DbtAdapter,
    DuckDBAdapter,
    SnowflakeAdapter,
    get_adapter,
    register_adapter,
)
from dataprune.adapters import discovery as discovery_mod
from dataprune.adapters._contract import (
    AdapterApiVersionError,
    AdapterContractError,
    provides_protocol,
)
from dataprune.adapters._registry import lookup_adapter_class
from dataprune.cli.app import cli


class _GoodPlugin:
    adapter_api_version = ADAPTER_API_VERSION

    def get_all_columns(self, table):
        return []

    def get_column_usage(self, table, window_days):
        return []


class _OtherGoodPlugin(_GoodPlugin):
    """A second valid plugin, for collision tests."""


class _ThirdGoodPlugin(_GoodPlugin):
    """A third valid plugin, for collision tests."""


class _PluginError(BaseException):
    """A non-Exception failure from a plugin."""


def _raising_meta(error):
    class _RaisingMeta(type):
        def __getattribute__(cls, name):
            if name == "adapter_api_version":
                raise error
            return super().__getattribute__(name)

    return _RaisingMeta


class _SystemExitPlugin(metaclass=_raising_meta(SystemExit(0))):
    """Raises SystemExit(0) when validation reads its API version."""

    def get_all_columns(self, table):
        return []

    def get_column_usage(self, table, window_days):
        return []


class _GeneratorExitPlugin(metaclass=_raising_meta(GeneratorExit())):
    """Raises GeneratorExit when validation reads its API version."""


class _KeyboardInterruptPlugin(metaclass=_raising_meta(KeyboardInterrupt())):
    """Raises KeyboardInterrupt when validation reads its API version."""


class _UnhashableMeta(type):
    """Metaclass with __eq__ and no __hash__: classes using it are unhashable."""

    def __eq__(cls, other):
        return cls is other


class _UnhashableToy(ToyAdapter, metaclass=_UnhashableMeta):
    """ToyAdapter whose class cannot be hashed."""


class _UnhashablePlugin(metaclass=_UnhashableMeta):
    """A valid plugin whose class cannot be hashed."""

    adapter_api_version = ADAPTER_API_VERSION

    def get_all_columns(self, table):
        return []

    def get_column_usage(self, table, window_days):
        return []


class _ExitOnHashMeta(type):
    """Metaclass whose __hash__ raises SystemExit."""

    def __hash__(cls):
        raise SystemExit(0)


class _ExitOnHashPlugin(metaclass=_ExitOnHashMeta):
    """A valid plugin whose class raises SystemExit when hashed."""

    adapter_api_version = ADAPTER_API_VERSION

    def get_all_columns(self, table):
        return []

    def get_column_usage(self, table, window_days):
        return []


class _RaisingClassObj:
    """Loaded object whose __class__ cannot be inspected."""

    @property
    def __class__(self):
        raise RuntimeError("boom")

    def get_all_columns(self, table):
        return []

    def get_column_usage(self, table, window_days):
        return []


class _StalePlugin:
    adapter_api_version = 0


class _UnversionedPlugin:
    pass


class _VersionOnlyPlugin:
    # Correct version, but implements neither required provider.

    adapter_api_version = ADAPTER_API_VERSION


class _MissingUsagePlugin:
    # Correct version, but implements only half the required pair.

    adapter_api_version = ADAPTER_API_VERSION

    def get_all_columns(self, table):
        return []


class _BoolVersionPlugin(_GoodPlugin):
    adapter_api_version = True


class _FloatVersionPlugin(_GoodPlugin):
    adapter_api_version = 1.0


class _StrVersionPlugin(_GoodPlugin):
    adapter_api_version = "1"


class _NoneVersionPlugin(_GoodPlugin):
    adapter_api_version = None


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
    discovery_mod._LOADED_ENTRY_POINTS = None


def _unwrapped(text: str) -> str:
    """Collapse Rich line wrapping so phrases survive line breaks."""
    return " ".join(text.split())


def _ignoring_warnings(records) -> list:
    """UserWarnings from rejected entry points, as the warnings system saw them."""
    return [
        record
        for record in records
        if issubclass(record.category, UserWarning)
        and str(record.message).startswith("Ignoring adapter entry point ")
    ]


def test_api_version_is_a_pinned_integer():
    assert isinstance(ADAPTER_API_VERSION, int)
    assert ADAPTER_API_VERSION == 1


def test_builtin_adapters_declare_current_version():
    for name in ("duckdb", "dbt", "snowflake", "databricks"):
        cls = ADAPTER_REGISTRY[name]
        assert cls.adapter_api_version == ADAPTER_API_VERSION
        assert get_adapter(name) is cls
    assert DuckDBAdapter.adapter_api_version == ADAPTER_API_VERSION
    assert DbtAdapter.adapter_api_version == ADAPTER_API_VERSION
    assert SnowflakeAdapter.adapter_api_version == ADAPTER_API_VERSION


def test_get_adapter_unknown_is_none():
    assert get_adapter("no-such-adapter-xyz") is None


def test_register_adapter_rejects_mismatch_and_leaves_registry_unchanged():
    with pytest.raises(AdapterApiVersionError):
        register_adapter("stale-xyz", _StalePlugin)
    with pytest.raises(AdapterApiVersionError):
        register_adapter("unversioned-xyz", _UnversionedPlugin)
    with pytest.raises(AdapterApiVersionError):
        register_adapter("notaclass-xyz", _GoodPlugin())
    with pytest.raises(AdapterApiVersionError):
        register_adapter("", _GoodPlugin)
    for name in ("stale-xyz", "unversioned-xyz", "notaclass-xyz", ""):
        assert name not in ADAPTER_REGISTRY


def test_register_adapter_rejects_missing_required_providers():
    with pytest.raises(AdapterContractError):
        register_adapter("version-only-xyz", _VersionOnlyPlugin)
    with pytest.raises(AdapterContractError):
        register_adapter("missing-usage-xyz", _MissingUsagePlugin)
    for name in ("version-only-xyz", "missing-usage-xyz"):
        assert name not in ADAPTER_REGISTRY


def test_discover_skips_missing_required_providers_with_warnings(monkeypatch):
    _patch_entry_points(
        monkeypatch,
        [
            _FakeEntryPoint("mine-version-only", _VersionOnlyPlugin),
            _FakeEntryPoint("mine-missing-usage", _MissingUsagePlugin),
        ],
    )
    registry: dict[str, type] = {}
    with pytest.warns(UserWarning) as records:
        discovery_mod.register_discovered_adapters(registry)
    assert registry == {}
    assert len(records) == 2


def test_discover_valid_plugin_registers_into_given_registry(monkeypatch):
    _patch_entry_points(monkeypatch, [_FakeEntryPoint("mine-good", _GoodPlugin)])
    registry: dict[str, type] = {}
    out = discovery_mod.register_discovered_adapters(registry)
    assert out["mine-good"] is _GoodPlugin


def test_discover_skips_bad_plugins_with_warnings(monkeypatch):
    _patch_entry_points(
        monkeypatch,
        [
            _FakeEntryPoint("mine-stale", _StalePlugin),
            _FakeEntryPoint("mine-unversioned", _UnversionedPlugin),
            _FakeEntryPoint("mine-broken", error=ImportError("boom")),
            _FakeEntryPoint("mine-notaclass", loaded=_GoodPlugin()),
        ],
    )
    registry: dict[str, type] = {}
    with pytest.warns(UserWarning) as records:
        discovery_mod.register_discovered_adapters(registry)
    assert registry == {}
    assert len(records) == 4


def test_discover_builtin_name_collision_keeps_builtin(monkeypatch):
    from dataprune.adapters.discovery import AdapterDiscoveryWarning

    _patch_entry_points(monkeypatch, [_FakeEntryPoint("duckdb", _GoodPlugin)])
    registry: dict[str, type] = {"duckdb": DuckDBAdapter}
    with pytest.warns(AdapterDiscoveryWarning, match="already owns that name"):
        discovery_mod.register_discovered_adapters(registry)
    assert registry["duckdb"] is DuckDBAdapter


def test_discover_same_class_reregistration_is_silent(monkeypatch):
    """Own-distribution entry points resolve to the registered built-in."""
    _patch_entry_points(monkeypatch, [_FakeEntryPoint("duckdb", DuckDBAdapter)])
    registry: dict[str, type] = {"duckdb": DuckDBAdapter}
    with warnings.catch_warnings(record=True) as records:
        warnings.simplefilter("always")
        out = discovery_mod.register_discovered_adapters(registry)
    assert out["duckdb"] is DuckDBAdapter
    assert records == []


def test_register_discovered_is_idempotent(monkeypatch):
    _patch_entry_points(monkeypatch, [_FakeEntryPoint("mine-once", _GoodPlugin)])
    registry: dict[str, type] = {}
    discovery_mod.register_discovered_adapters(registry)
    with warnings.catch_warnings(record=True) as records:
        warnings.simplefilter("always")
        discovery_mod.register_discovered_adapters(registry)
    assert registry["mine-once"] is _GoodPlugin
    assert records == []


def test_register_discovered_fills_each_fresh_registry(monkeypatch):
    """Every fresh registry gets the same plugins, not only the first."""
    _patch_entry_points(
        monkeypatch,
        [
            _FakeEntryPoint("mine-good", _GoodPlugin),
            _FakeEntryPoint("MineOther", _OtherGoodPlugin),
            _FakeEntryPoint("duckdb", DuckDBAdapter),
        ],
    )
    first: dict[str, type] = {}
    second: dict[str, type] = {}
    assert discovery_mod.register_discovered_adapters(first) is first
    assert discovery_mod.register_discovered_adapters(second) is second
    expected = {
        "mine-good": _GoodPlugin,
        "mineother": _OtherGoodPlugin,
        "duckdb": DuckDBAdapter,
    }
    assert first == expected
    assert second == expected


def test_register_discovered_after_global_registration_fills_fresh_registry(monkeypatch):
    """Registering into the global registry leaves plugins available to a fresh one."""
    _patch_entry_points(monkeypatch, [_FakeEntryPoint("mine-good", _GoodPlugin)])
    discovery_mod.register_discovered_adapters()
    assert ADAPTER_REGISTRY["mine-good"] is _GoodPlugin
    fresh: dict[str, type] = {}
    discovery_mod.register_discovered_adapters(fresh)
    assert fresh == {"mine-good": _GoodPlugin}


def test_discovery_loads_entry_points_once_and_warns_once(monkeypatch):
    """Repeated registration reuses the loaded entry points and warns once per rejection."""
    loads: list[str] = []

    class _CountingEntryPoint(_FakeEntryPoint):
        def load(self):
            loads.append(self.name)
            return super().load()

    _patch_entry_points(
        monkeypatch,
        [
            _CountingEntryPoint("mine-good", _GoodPlugin),
            _CountingEntryPoint("mine-stale", _StalePlugin),
            _CountingEntryPoint("mine-broken", error=ImportError("boom")),
        ],
    )
    discovery_mod.REJECTED_ENTRY_POINTS.clear()
    registries: list[dict[str, type]] = [{}, {}, {}]
    with warnings.catch_warnings(record=True) as records:
        warnings.simplefilter("always")
        for registry in registries:
            discovery_mod.register_discovered_adapters(registry)
    assert loads == ["mine-good", "mine-stale", "mine-broken"]
    assert len(_ignoring_warnings(records)) == 2
    assert registries == [{"mine-good": _GoodPlugin}] * 3
    assert "declares adapter_api_version=0" in discovery_mod.REJECTED_ENTRY_POINTS["mine-stale"]
    assert "failed to load" in discovery_mod.REJECTED_ENTRY_POINTS["mine-broken"]


def test_fresh_registries_never_register_reserved_or_ambiguous_names(monkeypatch):
    """Reserved and ambiguous names stay out of every caller-supplied registry."""
    _patch_entry_points(
        monkeypatch,
        [
            _FakeEntryPoint("duckdb", _GoodPlugin),
            _FakeEntryPoint("Dup-Xyz", _GoodPlugin),
            _FakeEntryPoint("DUP-XYZ", _OtherGoodPlugin),
            _FakeEntryPoint("mine-good", _ThirdGoodPlugin),
        ],
    )
    discovery_mod.REJECTED_ENTRY_POINTS.clear()
    first: dict[str, type] = {}
    second: dict[str, type] = {}
    with warnings.catch_warnings(record=True) as records:
        warnings.simplefilter("always")
        discovery_mod.register_discovered_adapters(first)
        discovery_mod.register_discovered_adapters(second)
    assert first == {"mine-good": _ThirdGoodPlugin}
    assert second == {"mine-good": _ThirdGoodPlugin}
    # One reserved warning and one per ambiguous claimant, across both calls.
    assert len(_ignoring_warnings(records)) == 3
    assert "reserved built-in adapter name" in discovery_mod.REJECTED_ENTRY_POINTS["duckdb"]
    assert "ambiguous" in discovery_mod.REJECTED_ENTRY_POINTS["Dup-Xyz"]


def test_colliding_registry_warns_once_and_fresh_registry_still_fills(monkeypatch):
    """An existing entry wins its registry without claiming the plugin for later ones."""
    _patch_entry_points(monkeypatch, [_FakeEntryPoint("mine-good", _GoodPlugin)])
    fresh: dict[str, type] = {}
    discovery_mod.register_discovered_adapters(fresh)
    assert fresh == {"mine-good": _GoodPlugin}
    colliding: dict[str, type] = {"mine-good": _OtherGoodPlugin}
    colliding_again: dict[str, type] = {"mine-good": _OtherGoodPlugin}
    later: dict[str, type] = {}
    with warnings.catch_warnings(record=True) as records:
        warnings.simplefilter("always")
        discovery_mod.register_discovered_adapters(colliding)
        discovery_mod.register_discovered_adapters(colliding_again)
        discovery_mod.register_discovered_adapters(later)
    assert colliding == {"mine-good": _OtherGoodPlugin}
    assert colliding_again == {"mine-good": _OtherGoodPlugin}
    assert later == {"mine-good": _GoodPlugin}
    assert len(_ignoring_warnings(records)) == 1


def test_adapter_protocol_docs_do_not_send_users_to_internal_discovery():
    """The protocol doc promises automatic CLI discovery, not an internal function.

    The discovery function is not in the stable-imports table, so the
    adapter-author doc must not instruct anyone to call it.
    """
    doc = (TESTS_DIR.parent / "docs" / "adapter-protocol.md").read_text()
    assert "register_discovered_adapters" not in doc
    assert "pick plugins up automatically" in doc


def test_list_adapters_shows_api_versions():
    result = StrictCliRunner().invoke(cli, ["list-adapters"])
    assert result.exit_code == 0, result.output
    assert "(api v1)" in result.output


def test_api_version_check_requires_strict_int():
    """True and 1.0 equal 1 in Python — both must still be rejected."""
    from dataprune.adapters.discovery import check_adapter_api_version

    for cls, rendered in (
        (_BoolVersionPlugin, "True"),
        (_FloatVersionPlugin, "1.0"),
        (_StrVersionPlugin, "'1'"),
        (_NoneVersionPlugin, "None"),
    ):
        with pytest.raises(AdapterApiVersionError, match="expected 1"):
            check_adapter_api_version("variant-xyz", cls)
        try:
            check_adapter_api_version("variant-xyz", cls)
        except AdapterApiVersionError as exc:
            assert f"declares adapter_api_version={rendered}" in str(exc)
    check_adapter_api_version("good-xyz", _GoodPlugin)


def test_list_adapters_renders_normalized_int(monkeypatch):
    from dataprune.adapters.discovery import normalized_adapter_api_version

    assert normalized_adapter_api_version(_GoodPlugin) == 1
    assert normalized_adapter_api_version(_BoolVersionPlugin) is None
    assert normalized_adapter_api_version(_UnversionedPlugin) is None

    # Doubles injected straight into the registry bypass registration;
    # the list must still not print (api vTrue).
    monkeypatch.setitem(ADAPTER_REGISTRY, "bool-xyz", _BoolVersionPlugin)
    result = StrictCliRunner().invoke(cli, ["list-adapters", "-a", "bool-xyz"])
    assert result.exit_code == 0, result.output
    assert "(api v?)" in result.output
    assert "vTrue" not in result.output


def test_contract_error_names_only_missing_methods():
    from dataprune.adapters.discovery import check_adapter_contract

    with pytest.raises(AdapterContractError) as one:
        check_adapter_contract("missing-usage-xyz", _MissingUsagePlugin)
    assert "UsageProvider.get_column_usage" in str(one.value)
    assert "get_all_columns" not in str(one.value)

    with pytest.raises(AdapterContractError) as both:
        check_adapter_contract("version-only-xyz", _VersionOnlyPlugin)
    assert "SchemaProvider.get_all_columns" in str(both.value)
    assert "UsageProvider.get_column_usage" in str(both.value)


def test_adapter_docs_state_version_and_required_pair():
    """README example carries the version attr and required-vs-optional
    wording; the protocol doc states default-off lineage and kind semantics."""
    repo = TESTS_DIR.parent
    readme = (repo / "README.md").read_text()
    assert "adapter_api_version = 1" in readme
    assert "SchemaProvider" in readme and "UsageProvider" in readme
    assert "required" in readme.lower()

    doc = (repo / "docs" / "adapter-protocol.md").read_text()
    assert "off by default" in doc and "NOT EVALUATED" in doc
    assert "without a provider fails closed" in doc
    assert "absent provider" in doc.lower() and "keeps that column fail-closed" in doc


def test_unknown_adapter_error_includes_rejection_reason(monkeypatch):
    _patch_entry_points(monkeypatch, [_FakeEntryPoint("rejected-xyz", _StalePlugin)])
    discovery_mod.REJECTED_ENTRY_POINTS.clear()
    # Capture what the warnings system actually saw: checking only the
    # console text would pass spuriously under pytest's own capture.
    with warnings.catch_warnings(record=True) as records:
        warnings.simplefilter("always")
        scan = StrictCliRunner().invoke(cli, ["scan", "--adapter", "rejected-xyz", "--no-notify"])
        listed = StrictCliRunner().invoke(cli, ["list-adapters", "-a", "rejected-xyz"])
    assert _ignoring_warnings(records) == []
    assert scan.exit_code == 2
    scan_text = _unwrapped(scan.output)
    assert "Unknown adapter 'rejected-xyz'" in scan_text
    assert "was rejected at registration" in scan_text
    assert "declares adapter_api_version=0" in scan_text
    assert scan_text.count("declares adapter_api_version=0") == 1

    assert listed.exit_code == 2
    listed_text = _unwrapped(listed.output)
    assert "was rejected at registration" in listed_text
    assert "declares adapter_api_version=0" in listed_text


def test_unknown_adapter_error_survives_long_known_adapter_list(monkeypatch):
    _patch_entry_points(monkeypatch, [_FakeEntryPoint("rejected-xyz", _StalePlugin)])
    discovery_mod.REJECTED_ENTRY_POINTS.clear()
    monkeypatch.setitem(ADAPTER_REGISTRY, "a-very-long-named-adapter-xyz", _GoodPlugin)
    with warnings.catch_warnings(record=True) as records:
        warnings.simplefilter("always")
        scan = StrictCliRunner().invoke(cli, ["scan", "--adapter", "rejected-xyz", "--no-notify"])
        listed = StrictCliRunner().invoke(cli, ["list-adapters", "-a", "rejected-xyz"])
    assert _ignoring_warnings(records) == []
    assert scan.exit_code == 2
    scan_text = _unwrapped(scan.output)
    assert "a-very-long-named-adapter-xyz" in scan_text
    assert "Unknown adapter 'rejected-xyz'" in scan_text
    assert "was rejected at registration" in scan_text
    assert "declares adapter_api_version=0" in scan_text
    assert scan_text.count("declares adapter_api_version=0") == 1

    assert listed.exit_code == 2
    listed_text = _unwrapped(listed.output)
    assert "was rejected at registration" in listed_text
    assert "declares adapter_api_version=0" in listed_text


def test_builtin_adapters_match_pyproject_entry_points():
    import tomllib

    repo = TESTS_DIR.parent
    with (repo / "pyproject.toml").open("rb") as handle:
        declared = tomllib.load(handle)["project"]["entry-points"]["dataprune.adapters"]
    # Third-party adapters are declared in their own distributions,
    # not the root pyproject, so they are not in this comparison;
    # every registered built-in must be declared.
    in_tree = {
        name
        for name, cls in ADAPTER_REGISTRY.items()
        if cls.__module__.startswith("dataprune.adapters.")
    }
    assert in_tree == set(declared)
    for name, value in declared.items():
        module_name, _, attr = value.partition(":")
        assert ADAPTER_REGISTRY[name] is getattr(importlib.import_module(module_name), attr)


class _DeprecatingEntryPoint:
    def __init__(self, name, loaded):
        self.name = name
        self._loaded = loaded

    def load(self):
        warnings.warn("old plugin API", DeprecationWarning, stacklevel=2)
        return self._loaded


def test_builtin_shadow_and_deprecation_warnings_are_not_hidden(tmp_path, monkeypatch):
    """A plugin shadowing a built-in stays visible when that built-in is
    requested, and a plugin's DeprecationWarning is re-emitted, not
    printed as a plain console warning."""
    monkeypatch.chdir(tmp_path)
    _patch_entry_points(
        monkeypatch,
        [
            _FakeEntryPoint("duckdb", _GoodPlugin),
            _DeprecatingEntryPoint("mine-dep", _GoodPlugin),
        ],
    )
    discovery_mod.REJECTED_ENTRY_POINTS.clear()
    with warnings.catch_warnings(record=True) as records:
        warnings.simplefilter("always")
        result = StrictCliRunner().invoke(
            cli,
            ["scan", "--adapter", "duckdb", "--no-notify", "--max-prune-fraction", "0.5"],
        )
    assert result.exit_code == 0, result.output
    assert "already owns that name" in _unwrapped(result.output)
    assert any(
        issubclass(record.category, DeprecationWarning) and "old plugin" in str(record.message)
        for record in records
    )


def test_rejected_plugin_shown_once_cleanly_for_other_adapter(tmp_path, monkeypatch):
    """A rejected plugin unrelated to the requested adapter is warned
    about once, cleanly — via the console, not the warnings system."""
    monkeypatch.chdir(tmp_path)
    _patch_entry_points(monkeypatch, [_FakeEntryPoint("rejected-xyz", _StalePlugin)])
    discovery_mod.REJECTED_ENTRY_POINTS.clear()
    with warnings.catch_warnings(record=True) as records:
        warnings.simplefilter("always")
        result = StrictCliRunner().invoke(
            cli,
            ["scan", "--adapter", "duckdb", "--no-notify", "--max-prune-fraction", "0.5"],
        )
    assert result.exit_code == 0, result.output
    assert _ignoring_warnings(records) == []
    normalized = _unwrapped(result.output)
    assert "Ignoring adapter entry point 'rejected-xyz'" in normalized
    assert normalized.count("declares adapter_api_version=0") == 1


def test_discover_reserved_builtin_name_rejected_when_builtin_absent(monkeypatch):
    """A plugin under a built-in name is rejected when the built-in is not registered."""
    _patch_entry_points(
        monkeypatch,
        [
            _FakeEntryPoint("duckdb", _GoodPlugin),
            _FakeEntryPoint("DuckDB", _GoodPlugin),
        ],
    )
    registry: dict[str, type] = {}
    with warnings.catch_warnings(record=True) as records:
        warnings.simplefilter("always")
        discovery_mod.register_discovered_adapters(registry)
    assert registry == {}
    reserved = [
        record
        for record in records
        if issubclass(record.category, UserWarning)
        and "reserved built-in adapter name" in str(record.message)
    ]
    assert len(reserved) == 2


def test_discover_own_entry_points_register_into_caller_supplied_registry(monkeypatch):
    """Own-distribution entry points register into a caller-supplied registry."""
    _patch_entry_points(
        monkeypatch,
        [
            _FakeEntryPoint("duckdb", DuckDBAdapter),
            _FakeEntryPoint("dbt", DbtAdapter),
            _FakeEntryPoint("snowflake", SnowflakeAdapter),
        ],
    )
    registry: dict[str, type] = {}
    with warnings.catch_warnings(record=True) as records:
        warnings.simplefilter("always")
        out = discovery_mod.register_discovered_adapters(registry)
    assert out == {
        "duckdb": DuckDBAdapter,
        "dbt": DbtAdapter,
        "snowflake": SnowflakeAdapter,
    }
    assert records == []


def test_discover_reserved_rejection_recorded(monkeypatch):
    """A reserved-name rejection is recorded so the unknown-adapter error names it."""
    _patch_entry_points(monkeypatch, [_FakeEntryPoint("duckdb", _GoodPlugin)])
    discovery_mod.REJECTED_ENTRY_POINTS.clear()
    registry: dict[str, type] = {}
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        discovery_mod.register_discovered_adapters(registry)
    assert registry == {}
    assert "reserved built-in adapter name" in discovery_mod.REJECTED_ENTRY_POINTS["duckdb"]


def test_discover_collision_rejection_recorded(monkeypatch):
    """A built-in collision rejection is recorded so the unknown-adapter error names it."""
    _patch_entry_points(monkeypatch, [_FakeEntryPoint("duckdb", _GoodPlugin)])
    discovery_mod.REJECTED_ENTRY_POINTS.clear()
    registry: dict[str, type] = {"duckdb": DuckDBAdapter}
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        discovery_mod.register_discovered_adapters(registry)
    assert registry["duckdb"] is DuckDBAdapter
    assert "already owns that name" in discovery_mod.REJECTED_ENTRY_POINTS["duckdb"]


# ---------------------------------------------------------------------------
# Name normalization: registration, discovery, and lookup share one key
# ---------------------------------------------------------------------------


def test_register_adapter_normalizes_name():
    register_adapter("Mixed-Case-XYZ", _GoodPlugin)
    try:
        assert ADAPTER_REGISTRY["mixed-case-xyz"] is _GoodPlugin
        assert "Mixed-Case-XYZ" not in ADAPTER_REGISTRY
        assert get_adapter("MIXED-CASE-XYZ") is _GoodPlugin
        assert get_adapter("  mixed-case-xyz  ") is _GoodPlugin
        assert lookup_adapter_class("Mixed-Case-XYZ") is _GoodPlugin
    finally:
        del ADAPTER_REGISTRY["mixed-case-xyz"]


def test_register_adapter_rejects_blank_and_case_collision():
    with pytest.raises(AdapterApiVersionError, match="blank"):
        register_adapter("   ", _GoodPlugin)
    assert "   " not in ADAPTER_REGISTRY
    assert "" not in ADAPTER_REGISTRY
    register_adapter("Case-Xyz", _GoodPlugin)
    try:
        with pytest.raises(AdapterApiVersionError, match="collides"):
            register_adapter("CASE-XYZ", _OtherGoodPlugin)
        # Re-registering the same class under a case variant is a no-op.
        assert register_adapter("CASE-XYZ", _GoodPlugin) is _GoodPlugin
    finally:
        del ADAPTER_REGISTRY["case-xyz"]


def test_get_adapter_normalizes_and_rejects_blank():
    assert get_adapter("  DUCKDB ") is DuckDBAdapter
    assert get_adapter("   ") is None
    assert get_adapter("") is None
    assert get_adapter(None) is None  # type: ignore[arg-type]
    assert get_adapter(123) is None  # type: ignore[arg-type]


def test_register_discovered_normalizes_entry_point_name(monkeypatch):
    _patch_entry_points(monkeypatch, [_FakeEntryPoint("CamelWarehouse", _GoodPlugin)])
    registry: dict[str, type] = {}
    discovery_mod.register_discovered_adapters(registry)
    assert registry == {"camelwarehouse": _GoodPlugin}


def test_discover_rejects_blank_entry_point(monkeypatch):
    _patch_entry_points(monkeypatch, [_FakeEntryPoint("   ", _GoodPlugin)])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        found = discovery_mod.discover_adapters()
    assert found == []
    assert len(_ignoring_warnings(caught)) == 1
    assert discovery_mod.REJECTED_ENTRY_POINTS["   "] == "blank name"


def test_register_discovered_rejects_every_case_colliding_claimant(monkeypatch):
    """Two plugins differing only by case: neither registers, order aside."""
    _patch_entry_points(
        monkeypatch,
        [
            _FakeEntryPoint("Dup-Xyz", _GoodPlugin),
            _FakeEntryPoint("DUP-XYZ", _OtherGoodPlugin),
        ],
    )
    registry: dict[str, type] = {}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        discovery_mod.register_discovered_adapters(registry)
    assert registry == {}
    assert len(_ignoring_warnings(caught)) == 2
    assert discovery_mod.REJECTED_ENTRY_POINTS["Dup-Xyz"] == (
        "ambiguous: 2 entry points claim adapter name 'dup-xyz' (DUP-XYZ, Dup-Xyz)"
    )
    assert discovery_mod.REJECTED_ENTRY_POINTS["DUP-XYZ"] == (
        "ambiguous: 2 entry points claim adapter name 'dup-xyz' (DUP-XYZ, Dup-Xyz)"
    )


def test_register_discovered_builtin_entry_point_wins_case_collision(monkeypatch):
    """A package own built-in entry point keeps winning its name."""
    _patch_entry_points(
        monkeypatch,
        [
            _FakeEntryPoint("duckdb", DuckDBAdapter),
            _FakeEntryPoint("DuckDB", _GoodPlugin),
        ],
    )
    registry: dict[str, type] = {}
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        discovery_mod.register_discovered_adapters(registry)
    assert registry == {"duckdb": DuckDBAdapter}
    assert "already owns that name" in discovery_mod.REJECTED_ENTRY_POINTS["DuckDB"]


def test_register_discovered_builtin_exact_name_not_ambiguous(monkeypatch):
    """A plugin under a built-in's exact name gets the built-in reason, not ambiguous."""
    _patch_entry_points(
        monkeypatch,
        [
            _FakeEntryPoint("duckdb", DuckDBAdapter),
            _FakeEntryPoint("duckdb", _GoodPlugin),
        ],
    )
    registry: dict[str, type] = {}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        discovery_mod.register_discovered_adapters(registry)
    assert registry == {"duckdb": DuckDBAdapter}
    assert "already owns that name" in discovery_mod.REJECTED_ENTRY_POINTS["duckdb"]
    assert not any("ambiguous" in str(r.message) for r in _ignoring_warnings(caught))


def test_register_discovered_rejects_third_claimant_in_every_ordering(monkeypatch):
    """A third claimant, same name or case variant, never registers, in any order."""
    sets = [
        [("foo", _GoodPlugin), ("foo", _OtherGoodPlugin), ("Foo", _ThirdGoodPlugin)],
        [("foo", _GoodPlugin), ("foo", _OtherGoodPlugin), ("foo", _ThirdGoodPlugin)],
    ]
    for claimants in sets:
        for ordering in permutations(claimants):
            _patch_entry_points(
                monkeypatch,
                [_FakeEntryPoint(name, cls) for name, cls in ordering],
            )
            registry: dict[str, type] = {}
            with warnings.catch_warnings(record=True):
                warnings.simplefilter("always")
                discovery_mod.register_discovered_adapters(registry)
            assert registry == {}, ordering


def test_register_discovered_reserved_key_gets_builtin_reason(monkeypatch):
    """Distinct third-party claimants on a reserved name: reserved, not ambiguous."""
    _patch_entry_points(
        monkeypatch,
        [
            _FakeEntryPoint("duckdb", _GoodPlugin),
            _FakeEntryPoint("DuckDB", _OtherGoodPlugin),
        ],
    )
    registry: dict[str, type] = {}
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        discovery_mod.register_discovered_adapters(registry)
    assert registry == {}
    assert "reserved built-in adapter name" in discovery_mod.REJECTED_ENTRY_POINTS["duckdb"]
    assert "reserved built-in adapter name" in discovery_mod.REJECTED_ENTRY_POINTS["DuckDB"]


def test_register_discovered_rejects_same_name_distinct_classes(monkeypatch):
    """Two distributions, one entry-point name, different classes: neither registers."""
    _patch_entry_points(
        monkeypatch,
        [
            _FakeEntryPoint("dup-xyz", _GoodPlugin),
            _FakeEntryPoint("dup-xyz", _OtherGoodPlugin),
        ],
    )
    registry: dict[str, type] = {}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        discovery_mod.register_discovered_adapters(registry)
    assert registry == {}
    assert len(_ignoring_warnings(caught)) == 2
    assert discovery_mod.REJECTED_ENTRY_POINTS["dup-xyz"] == (
        "ambiguous: 2 entry points claim adapter name 'dup-xyz' (dup-xyz, dup-xyz)"
    )


def test_discover_rejects_system_exit_plugin_and_keeps_keyboard_interrupt(monkeypatch):
    _patch_entry_points(monkeypatch, [_FakeEntryPoint("exiting-xyz", error=SystemExit(0))])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        found = discovery_mod.discover_adapters()
    assert found == []
    assert "exited during import" in discovery_mod.REJECTED_ENTRY_POINTS["exiting-xyz"]
    assert "SystemExit code 0" in discovery_mod.REJECTED_ENTRY_POINTS["exiting-xyz"]
    assert any("exiting-xyz" in str(record.message) for record in _ignoring_warnings(caught))
    _patch_entry_points(monkeypatch, [_FakeEntryPoint("interrupt-xyz", error=KeyboardInterrupt())])
    with pytest.raises(KeyboardInterrupt):
        discovery_mod.discover_adapters()


def test_discover_rejects_system_exit_during_validation(monkeypatch):
    _patch_entry_points(monkeypatch, [_FakeEntryPoint("exiting-validation-xyz", _SystemExitPlugin)])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        found = discovery_mod.discover_adapters()
    assert found == []
    assert "during validation" in (discovery_mod.REJECTED_ENTRY_POINTS["exiting-validation-xyz"])
    assert any(
        "exiting-validation-xyz" in str(record.message) for record in _ignoring_warnings(caught)
    )


def test_discover_rejects_other_base_exceptions(monkeypatch):
    _patch_entry_points(
        monkeypatch,
        [
            _FakeEntryPoint("exploding-import-xyz", error=_PluginError("boom")),
            _FakeEntryPoint("exploding-validation-xyz", _GeneratorExitPlugin),
        ],
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        found = discovery_mod.discover_adapters()
    assert found == []
    assert "PluginError" in discovery_mod.REJECTED_ENTRY_POINTS["exploding-import-xyz"]
    assert (
        "GeneratorExit during validation"
        in discovery_mod.REJECTED_ENTRY_POINTS["exploding-validation-xyz"]
    )
    assert len(_ignoring_warnings(caught)) == 2


def test_discover_propagates_keyboard_interrupt_during_validation(monkeypatch):
    _patch_entry_points(
        monkeypatch,
        [_FakeEntryPoint("interrupt-validation-xyz", _KeyboardInterruptPlugin)],
    )
    with pytest.raises(KeyboardInterrupt):
        discovery_mod.discover_adapters()


# ---------------------------------------------------------------------------
# The same cases, through the CLI
# ---------------------------------------------------------------------------


def _camel_config(tmp_path):
    config_path = tmp_path / "dataprune.yml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "adapter": {"type": "CamelWarehouse"},
                "tables": [{"name": "toy_table"}],
                "circuit_breaker": {"max_prune_fraction": 1.0},
            },
        ),
    )
    return config_path


def test_cli_scan_resolves_mixed_case_adapter_name(tmp_path, monkeypatch):
    _patch_entry_points(monkeypatch, [_FakeEntryPoint("CamelWarehouse", ToyAdapter)])
    try:
        result = StrictCliRunner().invoke(
            cli,
            [
                "scan",
                "--config",
                str(_camel_config(tmp_path)),
                "--no-notify",
                "--adapter-option",
                "stale_after_days=30",
            ],
        )
    finally:
        ADAPTER_REGISTRY.pop("camelwarehouse", None)
        discovery_mod._SEEN_ENTRY_POINTS.discard(("camelwarehouse", id(ToyAdapter)))
    assert result.exit_code == 0, result.output
    assert "toy_table" in result.output


def test_cli_list_adapters_shows_normalized_name(monkeypatch):
    _patch_entry_points(monkeypatch, [_FakeEntryPoint("CamelWarehouse", ToyAdapter)])
    try:
        result = StrictCliRunner().invoke(cli, ["list-adapters"])
    finally:
        ADAPTER_REGISTRY.pop("camelwarehouse", None)
        discovery_mod._SEEN_ENTRY_POINTS.discard(("camelwarehouse", id(ToyAdapter)))
    assert result.exit_code == 0, result.output
    assert "camelwarehouse:" in result.output
    assert "CamelWarehouse" not in result.output


def test_cli_system_exit_plugin_is_rejected_with_warning(monkeypatch):
    # A distinct name from the unit test: the CLI dedupes warnings for
    # entry points already recorded in REJECTED_ENTRY_POINTS.
    _patch_entry_points(monkeypatch, [_FakeEntryPoint("exiting-cli-xyz", error=SystemExit(0))])
    result = StrictCliRunner().invoke(cli, ["list-adapters"])
    assert result.exit_code == 0, result.output
    assert "Ignoring adapter entry point 'exiting-cli-xyz'" in result.output
    assert "exited during import" in result.output
    assert "  - exiting-cli-xyz:" not in result.output


def test_cli_keyboard_interrupt_plugin_is_not_rejected(monkeypatch):
    # Click turns KeyboardInterrupt into "Aborted!" + exit 1; discovery
    # must not swallow it as a rejected plugin.
    _patch_entry_points(
        monkeypatch, [_FakeEntryPoint("interrupt-cli-xyz", error=KeyboardInterrupt())]
    )
    result = StrictCliRunner().invoke(cli, ["list-adapters"])
    assert result.exit_code == 1
    assert "Aborted!" in result.output
    assert "Ignoring adapter entry point 'interrupt-cli-xyz'" not in result.output


def _duckdb_scan_succeeds(monkeypatch, tmp_path):
    """A valid built-in scan still succeeds while a bad plugin is installed."""
    monkeypatch.chdir(tmp_path)
    result = StrictCliRunner().invoke(
        cli,
        ["scan", "--adapter", "duckdb", "--no-notify", "--max-prune-fraction", "0.5"],
    )
    assert result.exit_code == 0, result.output


def test_cli_system_exit_during_validation_rejected(tmp_path, monkeypatch):
    _patch_entry_points(
        monkeypatch,
        [
            _FakeEntryPoint("toy-valid", ToyAdapter),
            _FakeEntryPoint("exiting-validation-cli-xyz", _SystemExitPlugin),
        ],
    )
    try:
        result = StrictCliRunner().invoke(cli, ["list-adapters"])
        assert result.exit_code == 0, result.output
        assert "toy-valid:" in result.output
        assert "Ignoring adapter entry point 'exiting-validation-cli-xyz'" in result.output
        assert "during validation" in result.output
        _duckdb_scan_succeeds(monkeypatch, tmp_path)
    finally:
        ADAPTER_REGISTRY.pop("toy-valid", None)
        discovery_mod._SEEN_ENTRY_POINTS.discard(("toy-valid", id(ToyAdapter)))


def test_cli_other_base_exceptions_rejected(tmp_path, monkeypatch):
    _patch_entry_points(
        monkeypatch,
        [
            _FakeEntryPoint("toy-valid", ToyAdapter),
            _FakeEntryPoint("exploding-import-cli-xyz", error=_PluginError("boom")),
            _FakeEntryPoint("exploding-validation-cli-xyz", _GeneratorExitPlugin),
        ],
    )
    try:
        result = StrictCliRunner().invoke(cli, ["list-adapters"])
        assert result.exit_code == 0, result.output
        assert "toy-valid:" in result.output
        assert "Ignoring adapter entry point 'exploding-import-cli-xyz'" in result.output
        assert "PluginError" in result.output
        assert "Ignoring adapter entry point 'exploding-validation-cli-xyz'" in result.output
        assert "GeneratorExit during validation" in result.output
        _duckdb_scan_succeeds(monkeypatch, tmp_path)
    finally:
        ADAPTER_REGISTRY.pop("toy-valid", None)
        discovery_mod._SEEN_ENTRY_POINTS.discard(("toy-valid", id(ToyAdapter)))


def test_cli_case_collision_rejects_every_claimant(tmp_path, monkeypatch):
    _patch_entry_points(
        monkeypatch,
        [
            _FakeEntryPoint("Foo", _GoodPlugin),
            _FakeEntryPoint("foo", _OtherGoodPlugin),
        ],
    )
    try:
        result = StrictCliRunner().invoke(cli, ["list-adapters"])
        assert result.exit_code == 0, result.output
        assert "  - foo:" not in result.output
        assert "ambiguous" in result.output
        monkeypatch.chdir(tmp_path)
        scan = StrictCliRunner().invoke(cli, ["scan", "--adapter", "foo", "--no-notify"])
        assert scan.exit_code == 2, scan.output
        assert "Unknown adapter" in scan.output
        assert "ambiguous" in scan.output
    finally:
        discovery_mod._SEEN_ENTRY_POINTS.discard(("Foo", id(_GoodPlugin)))
        discovery_mod._SEEN_ENTRY_POINTS.discard(("foo", id(_OtherGoodPlugin)))


def test_cli_keyboard_interrupt_during_validation_is_not_rejected(monkeypatch):
    # Click turns KeyboardInterrupt into "Aborted!" + exit 1; discovery
    # must not swallow it as a rejected plugin.
    _patch_entry_points(
        monkeypatch,
        [_FakeEntryPoint("interrupt-validation-cli-xyz", _KeyboardInterruptPlugin)],
    )
    result = StrictCliRunner().invoke(cli, ["list-adapters"])
    assert result.exit_code == 1
    assert "Aborted!" in result.output
    assert "Ignoring adapter entry point 'interrupt-validation-cli-xyz'" not in result.output


def test_cli_third_claimant_rejected(tmp_path, monkeypatch):
    _patch_entry_points(
        monkeypatch,
        [
            _FakeEntryPoint("foo", _GoodPlugin),
            _FakeEntryPoint("foo", _OtherGoodPlugin),
            _FakeEntryPoint("Foo", _ThirdGoodPlugin),
        ],
    )
    try:
        result = StrictCliRunner().invoke(cli, ["list-adapters"])
        assert result.exit_code == 0, result.output
        assert "  - foo:" not in result.output
        assert "ambiguous" in result.output
        monkeypatch.chdir(tmp_path)
        scan = StrictCliRunner().invoke(cli, ["scan", "--adapter", "foo", "--no-notify"])
        assert scan.exit_code == 2, scan.output
        assert "Unknown adapter" in scan.output
        assert "ambiguous" in scan.output
    finally:
        discovery_mod._SEEN_ENTRY_POINTS.discard(("foo", id(_GoodPlugin)))
        discovery_mod._SEEN_ENTRY_POINTS.discard(("foo", id(_OtherGoodPlugin)))
        discovery_mod._SEEN_ENTRY_POINTS.discard(("Foo", id(_ThirdGoodPlugin)))


def _dummy_method(self, *args, **kwargs):
    return None


def _raising_property():
    def _raise(self):
        raise RuntimeError("boom")

    return property(_raise)


def _catch_all_getattr(self, name):
    return _dummy_method


def _twin_class(protocol, variant, *, unhashable):
    """Hashable/unhashable twin implementing a protocol's member variant."""
    from dataprune.adapters._contract import _protocol_members

    attrs = sorted(_protocol_members(protocol))
    non_callable = frozenset(a for a in attrs if not callable(getattr(protocol, a, None)))
    namespace: dict[str, Any] = {}
    for index, name in enumerate(attrs):
        if variant == "partial" and index == 0:
            continue
        if variant == "none" and index == 0:
            namespace[name] = None
            continue
        if variant == "property" and index == 0:
            namespace[name] = _raising_property()
            continue
        if variant == "getattr":
            continue
        namespace[name] = "dummy" if name in non_callable else _dummy_method
    if variant == "getattr":
        namespace["__getattr__"] = _catch_all_getattr
    if unhashable:
        return _UnhashableMeta("Twin", (object,), namespace)
    return type("Twin", (object,), namespace)


def _is_data_protocol(protocol) -> bool:
    """True when the protocol has any non-callable (data) member."""
    from dataprune.adapters._contract import _protocol_members

    return any(not callable(getattr(protocol, a, None)) for a in _protocol_members(protocol))


def _clear_protocol_caches(protocols: list[type]) -> None:
    """Empty the ABC caches of ``protocols``, on 3.10-3.13.

    The stdlib check populates the caches; clearing them after a
    deliberate comparison leaves no entry behind for later tests.
    The per-class clear is the interpreter's own reset; the module
    helper is the fallback where the method is absent.
    """
    for protocol in protocols:
        clear = getattr(protocol, "_abc_caches_clear", None)
        if clear is not None:
            clear()
            continue
        import _abc

        _abc._reset_caches(protocol)


def test_provides_protocol_matches_stdlib_on_twins():
    """Twin probe: the helper must agree with isinstance on hashable twins, for every protocol shape."""
    from dataprune.adapters import protocols as protocols_mod

    # Enumerate the boundary surface, not the defining module: the
    # protocols now live in the private ``_contract`` module and are
    # re-exported here, so their ``__module__`` names that module.
    protocols = [
        cls
        for name, cls in vars(protocols_mod).items()
        if name in protocols_mod.__all__
        and isinstance(cls, type)
        and getattr(cls, "_is_runtime_protocol", False)
    ]
    assert len(protocols) >= 10
    try:
        for protocol in protocols:
            variants = ("full", "partial", "none", "property", "getattr")
            if sys.version_info < (3, 12) and _is_data_protocol(protocol):
                # Data protocols: below 3.12 the stdlib check never
                # hashes, so the fallback is not reached; skip the
                # property and __getattr__ variants there.
                variants = ("full", "partial", "none")
            for variant in variants:
                hashable = _twin_class(protocol, variant, unhashable=False)()
                unhashable = _twin_class(protocol, variant, unhashable=True)()
                if variant in ("property", "getattr") and sys.version_info < (3, 12):
                    # Method protocols below 3.12: the helper's static
                    # answer is expected, since the stdlib check there
                    # invokes properties and __getattr__.
                    expected = variant == "property"
                else:
                    expected = isinstance(hashable, protocol)
                assert provides_protocol(unhashable, protocol) is expected, (
                    protocol.__name__,
                    variant,
                )
    finally:
        _clear_protocol_caches(protocols)


def test_protocol_member_collection_excludes_class_dunders():
    """The member walk skips class dunders, including the 3.13 entries.

    The walk reads each MRO namespace directly, so names the
    interpreter stores per class (its first line number and its
    static attributes) must not read as protocol members. The
    namespace carries both entries explicitly, so the exclusion
    holds on every version, not only where the interpreter sets
    them.
    """
    from typing import Protocol

    from dataprune.adapters._contract import _collect_protocol_members

    namespace = {
        "__firstlineno__": 1,
        "__static_attributes__": (),
        "get_recency_checkpoint_columns": lambda self, table, min_age: None,
    }
    _Synthetic = type("_Synthetic", (Protocol,), namespace)
    assert _collect_protocol_members(_Synthetic) == {"get_recency_checkpoint_columns"}


def test_provides_protocol_forgets_removed_method():
    """A method removed from a class stops counting as provided.

    The protocol check reads the class members on each call, so after
    the method is gone a later scan must not call it. The subclass is
    local to this test, so no other test sees it.
    """
    from dataprune.adapters.protocols import (
        RecencyCheckpoint,
        RecencyCheckpointProvider,
        Unknown,
    )

    class _CheckpointVariant(DuckDBAdapter):
        def get_recency_checkpoint_columns(self, table, min_age):
            return RecencyCheckpoint(Unknown("no recency checkpoint reported"))

    assert provides_protocol(_CheckpointVariant(), RecencyCheckpointProvider) is True
    delattr(_CheckpointVariant, "get_recency_checkpoint_columns")
    assert provides_protocol(_CheckpointVariant(), RecencyCheckpointProvider) is False


def test_provides_protocol_leaves_class_namespaces_unchanged():
    """Detection must not mutate the checked class or the protocol.

    Reading ``__annotations__`` through ``getattr`` on a class that
    defines none lazily creates an empty dict in its ``__dict__``.
    The check reads the namespaces directly, so a class without
    annotations keeps none after detection, on the adapter side and
    on the protocol side alike.
    """
    from typing import Protocol

    from dataprune.adapters.protocols import (
        OptionsConstructible,
        RecencyCheckpointProvider,
    )

    class _Bare(DuckDBAdapter):
        pass

    class _BareProtocol(Protocol):
        def get_recency_checkpoint_columns(self, table, min_age):
            return None

    before_adapter = dict(vars(_Bare))
    before_protocol = dict(vars(_BareProtocol))
    before_provider = dict(vars(RecencyCheckpointProvider))
    assert provides_protocol(_Bare(table_name="t"), RecencyCheckpointProvider) is False
    assert provides_protocol(_Bare, OptionsConstructible) is False
    assert provides_protocol(_Bare(table_name="t"), _BareProtocol) is False
    assert dict(vars(_Bare)) == before_adapter
    assert dict(vars(_BareProtocol)) == before_protocol
    assert dict(vars(RecencyCheckpointProvider)) == before_provider


def test_provides_protocol_ignores_metaclass_members():
    """A member only on the metaclass does not count as provided.

    A member counts only when present in the instance dict or the
    class MRO. A factory on the metaclass is callable on the class,
    but detection does not consult the metaclass, so neither the
    class nor its instances provide the constructor protocol.
    """
    from dataprune.adapters.protocols import OptionsConstructible

    class _FactoryMeta(type):
        def from_options(cls, options, table_name=""):
            return None

    class _Bare(metaclass=_FactoryMeta):
        pass

    assert provides_protocol(_Bare, OptionsConstructible) is False
    assert provides_protocol(_Bare(), OptionsConstructible) is False


def test_provides_protocol_hostile_lookup_reads_as_absent():
    """A member lookup that raises reads as absent, never as present."""

    class _HostileDictProp:
        @property
        def __dict__(self):
            raise RuntimeError("hostile dict")

    class _RaisingDictMeta(type):
        @property
        def __dict__(cls):
            raise RuntimeError("hostile meta dict")

    class _HostileMeta(metaclass=_RaisingDictMeta):
        pass

    from dataprune.adapters.protocols import (
        OptionsConstructible,
        RecencyCheckpointProvider,
    )

    with pytest.raises(RuntimeError, match="hostile dict"):
        vars(_HostileDictProp())
    assert provides_protocol(_HostileDictProp(), RecencyCheckpointProvider) is False
    with pytest.raises(RuntimeError, match="hostile meta dict"):
        vars(_HostileMeta)
    assert provides_protocol(_HostileMeta, OptionsConstructible) is False


def test_unhashable_duckdb_twin_gets_same_wiring():
    """An unhashable DuckDB twin wires the same providers as the hashable one."""
    from dataprune.adapters import protocols as protocols_mod
    from dataprune.adapters.duckdb_adapter import DuckDBAdapter
    from dataprune.cli.commands.scan import provider_or_none
    from dataprune.core.keep_alive.providers import adapter_keep_alive_provider

    class _UnhashableDuckDB(DuckDBAdapter, metaclass=_UnhashableMeta):
        pass

    class _HashableDuckDB(DuckDBAdapter):
        pass

    unhashable = _UnhashableDuckDB()
    hashable = _HashableDuckDB()
    provided = (
        protocols_mod.LineageProvider,
        protocols_mod.KeepAliveProvider,
        protocols_mod.OwnerProvider,
        protocols_mod.CleanupListProvider,
        protocols_mod.UsageProvider,
        protocols_mod.SchemaProvider,
    )
    for protocol in provided:
        assert provides_protocol(unhashable, protocol) is True
        assert provides_protocol(hashable, protocol) is True
        assert provider_or_none(unhashable, protocol) is unhashable
        assert provider_or_none(hashable, protocol) is hashable
    for protocol in (
        protocols_mod.RecencyCheckpointProvider,
        protocols_mod.OwnerContactProvider,
    ):
        assert provides_protocol(unhashable, protocol) is False
        assert provides_protocol(hashable, protocol) is False
        assert provider_or_none(unhashable, protocol) is None
        assert provider_or_none(hashable, protocol) is None
    assert (adapter_keep_alive_provider(unhashable, "duckdb") is not None) is (
        adapter_keep_alive_provider(hashable, "duckdb") is not None
    )


def test_cli_unhashable_plugin_registers(monkeypatch):
    _patch_entry_points(
        monkeypatch,
        [
            _FakeEntryPoint("unhashable-xyz", _UnhashablePlugin),
            _FakeEntryPoint("toy-valid", ToyAdapter),
        ],
    )
    try:
        result = StrictCliRunner().invoke(cli, ["list-adapters"])
    finally:
        ADAPTER_REGISTRY.pop("unhashable-xyz", None)
        ADAPTER_REGISTRY.pop("toy-valid", None)
        discovery_mod._SEEN_ENTRY_POINTS.discard(("unhashable-xyz", id(_UnhashablePlugin)))
        discovery_mod._SEEN_ENTRY_POINTS.discard(("toy-valid", id(ToyAdapter)))
    assert result.exit_code == 0, result.output
    assert "unhashable-xyz:" in result.output
    assert "toy-valid:" in result.output
    assert "Traceback" not in result.output


def test_cli_scan_with_unhashable_adapter_proceeds(tmp_path, monkeypatch):
    """A scan with an unhashable plugin proceeds, never a traceback.

    Detection reads the members without hashing the class, so the
    unhashable plugin needs no warning about the source-lines check.
    """
    _patch_entry_points(monkeypatch, [_FakeEntryPoint("unhashable-toy", _UnhashableToy)])
    config_path = tmp_path / "dataprune.yml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "adapter": {"type": "unhashable-toy"},
                "tables": [{"name": "toy_table"}],
                "circuit_breaker": {"max_prune_fraction": 1.0},
            },
        ),
    )
    try:
        result = StrictCliRunner().invoke(
            cli,
            [
                "scan",
                "--config",
                str(config_path),
                "--no-notify",
                "--adapter-option",
                "stale_after_days=30",
            ],
        )
    finally:
        ADAPTER_REGISTRY.pop("unhashable-toy", None)
        discovery_mod._SEEN_ENTRY_POINTS.discard(("unhashable-toy", id(_UnhashableToy)))
    assert result.exit_code == 0, result.output
    assert "could not check whether adapter" not in result.output
    assert "Traceback" not in result.output
    assert "toy_table" in result.output


def test_unhashable_adapter_keep_alive_hold_stays_kept(tmp_path, monkeypatch):
    """A held column on an unhashable adapter stays kept: keep-alive wiring is not dropped."""
    from store_harness import SqliteStore

    _patch_entry_points(monkeypatch, [_FakeEntryPoint("unhashable-toy", _UnhashableToy)])
    config_path = tmp_path / "dataprune.yml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "adapter": {"type": "unhashable-toy"},
                "tables": [{"name": "toy_table"}],
                "circuit_breaker": {"max_prune_fraction": 1.0},
            },
        ),
    )
    store_path = tmp_path / "rec.db"
    monkeypatch.chdir(tmp_path)
    try:
        result = StrictCliRunner().invoke(
            cli,
            [
                "scan",
                "--config",
                str(config_path),
                "--no-notify",
                "--adapter-option",
                "stale_after_days=30",
                "--store",
                str(store_path),
            ],
        )
    finally:
        ADAPTER_REGISTRY.pop("unhashable-toy", None)
        discovery_mod._SEEN_ENTRY_POINTS.discard(("unhashable-toy", id(_UnhashableToy)))
    assert result.exit_code == 0, result.output
    store = SqliteStore(store_path, read_only=True)
    try:
        stored = store.latest_run("unhashable-toy", "toy_table")
        assert stored is not None
        assert "old_unused" in stored.record.prunable
        assert "keep_col" not in stored.record.prunable
    finally:
        store.close()


def test_cli_hash_raising_plugin_registers(monkeypatch):
    _patch_entry_points(
        monkeypatch,
        [
            _FakeEntryPoint("exit-on-hash-xyz", _ExitOnHashPlugin),
            _FakeEntryPoint("toy-valid", ToyAdapter),
        ],
    )
    try:
        result = StrictCliRunner().invoke(cli, ["list-adapters"])
    finally:
        ADAPTER_REGISTRY.pop("exit-on-hash-xyz", None)
        ADAPTER_REGISTRY.pop("toy-valid", None)
        discovery_mod._SEEN_ENTRY_POINTS.discard(("exit-on-hash-xyz", id(_ExitOnHashPlugin)))
        discovery_mod._SEEN_ENTRY_POINTS.discard(("toy-valid", id(ToyAdapter)))
    assert result.exit_code == 0, result.output
    assert "exit-on-hash-xyz:" in result.output
    assert "toy-valid:" in result.output


def test_cli_uninspectable_plugin_rejected_with_warning(monkeypatch):
    _patch_entry_points(
        monkeypatch,
        [
            _FakeEntryPoint("uninspectable-xyz", _RaisingClassObj()),
            _FakeEntryPoint("toy-valid", ToyAdapter),
        ],
    )
    try:
        result = StrictCliRunner().invoke(cli, ["list-adapters"])
    finally:
        ADAPTER_REGISTRY.pop("toy-valid", None)
        discovery_mod._SEEN_ENTRY_POINTS.discard(("toy-valid", id(ToyAdapter)))
    assert result.exit_code == 0, result.output
    assert "toy-valid:" in result.output
    assert "Ignoring adapter entry point 'uninspectable-xyz'" in result.output
    assert "cannot be inspected" in result.output
    assert "  - uninspectable-xyz:" not in result.output
