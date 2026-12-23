# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Registry priming is thread-safe, runs once, and deletions stick.

The registry primes itself with the built-ins on its first read.
Concurrent first reads must all see the finished registry, never a
half-filled one, and a built-in deleted after priming must not come
back on the next read.
"""

from __future__ import annotations

import importlib
import sys
import threading
import time

import pytest

import dataprune.adapters as adapters_mod
from dataprune.adapters import ADAPTER_REGISTRY
from dataprune.adapters._contract import AdapterContractError
from dataprune.adapters._registry import lookup_adapter_class

_BUILTIN_MODULES = (
    "dataprune.adapters.duckdb_adapter",
    "dataprune.adapters.dbt_adapter",
    "dataprune.adapters.snowflake",
    "dataprune.adapters.databricks",
)


def _builtin_module_names() -> list[str]:
    """Loaded module names belonging to a built-in adapter package."""
    return [
        name
        for name in sys.modules
        if name in _BUILTIN_MODULES
        or name.startswith("dataprune.adapters.snowflake.")
        or name.startswith("dataprune.adapters.databricks.")
    ]


@pytest.fixture
def _fresh_registry():
    """Empty the registry and reset priming, restoring both afterwards.

    The snapshot fixture in the root conftest restores the registry
    itself; this one also resets the primed flag and evicts the
    built-in modules, so the next lookup performs a real prime.
    """
    saved_modules = {name: sys.modules[name] for name in _builtin_module_names()}
    saved_registry = dict(ADAPTER_REGISTRY)
    saved_primed = ADAPTER_REGISTRY._primed
    saved_failed = set(adapters_mod._BUILTIN_IMPORT_FAILED)
    # The prime re-imports the evicted modules, attaching the new
    # copies to their parent packages; teardown restores those
    # attributes too, so no re-imported copy stays reachable through
    # a parent after the test.
    saved_parents: dict[str, tuple] = {}
    for name in saved_modules:
        parent_name, _, leaf = name.rpartition(".")
        parent = sys.modules.get(parent_name)
        if parent is None:
            continue
        parent_vars = vars(parent)
        saved_parents[name] = (parent, leaf, parent_vars.get(leaf), leaf in parent_vars)
    ADAPTER_REGISTRY.clear()
    for name in saved_modules:
        del sys.modules[name]
    ADAPTER_REGISTRY._primed = False
    adapters_mod._BUILTIN_IMPORT_FAILED.clear()
    yield
    ADAPTER_REGISTRY.clear()
    ADAPTER_REGISTRY.update(saved_registry)
    ADAPTER_REGISTRY._primed = saved_primed
    adapters_mod._BUILTIN_IMPORT_FAILED.clear()
    adapters_mod._BUILTIN_IMPORT_FAILED.update(saved_failed)
    for name in _builtin_module_names():
        del sys.modules[name]
    sys.modules.update(saved_modules)
    for _name, (parent, leaf, value, present) in saved_parents.items():
        if present:
            setattr(parent, leaf, value)
        else:
            vars(parent).pop(leaf, None)


def test_concurrent_first_lookups_all_see_the_builtin(monkeypatch, _fresh_registry):
    """Eight threads racing the first lookup all get the built-in class.

    The prime step is slowed on the first built-in import, so without
    the lock the racing threads would read a half-filled registry and
    miss the built-in. Exactly one registration per built-in must
    happen: with the lock removed the racing threads each prime and
    register the same built-ins several times over, which the final
    registry contents alone would not reveal.
    """
    real_import = importlib.import_module

    def slow_import(name, *args, **kwargs):
        if name == "dataprune.adapters.duckdb_adapter":
            time.sleep(0.3)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(importlib, "import_module", slow_import)
    counts: dict[str, int] = {}
    count_lock = threading.Lock()
    real_register = adapters_mod.register_adapter

    def counting_register(name, cls):
        with count_lock:
            counts[name] = counts.get(name, 0) + 1
        return real_register(name, cls)

    monkeypatch.setattr(adapters_mod, "register_adapter", counting_register)
    barrier = threading.Barrier(8, timeout=30)
    results: list = []
    errors: list = []

    def lookup() -> None:
        try:
            barrier.wait(timeout=30)
            results.append(lookup_adapter_class("duckdb"))
        except BaseException as exc:  # noqa: BLE001 - collected for the assertion
            errors.append(exc)

    threads = [threading.Thread(target=lookup) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    assert not errors, errors
    assert len(results) == 8
    assert all(result is not None and result is results[0] for result in results)
    assert results[0].__name__ == "DuckDBAdapter"
    assert sorted(ADAPTER_REGISTRY) == ["databricks", "dbt", "duckdb", "snowflake"]
    assert counts == {"databricks": 1, "dbt": 1, "duckdb": 1, "snowflake": 1}, counts


def test_discovery_primes_builtins_before_reading_entry_points(monkeypatch, _fresh_registry):
    """Entry-point discovery registers the built-ins before reading plugins.

    With a fresh registry, a plugin claiming a built-in's name is
    rejected as a squatter and the built-in stays registered, exactly
    as when the built-ins were imported eagerly.
    """
    import dataprune.adapters.discovery as discovery
    from dataprune.adapters.duckdb_adapter import DuckDBAdapter

    class _Squatter:
        adapter_api_version = 1

        def get_all_columns(self, table):
            return []

        def get_column_usage(self, table, window_days):
            return []

    class _EntryPoint:
        name = "duckdb"

        def load(self):
            return _Squatter

    monkeypatch.setattr(discovery, "_metadata_entry_points", lambda **kwargs: [_EntryPoint()])
    discovery._SEEN_ENTRY_POINTS.clear()
    with pytest.warns(discovery.AdapterDiscoveryWarning, match="built-in adapter already owns"):
        registry = discovery.register_discovered_adapters()
    assert registry["duckdb"] is DuckDBAdapter
    assert "duckdb" in discovery.REJECTED_ENTRY_POINTS


def test_discovery_skips_malformed_hook_plugin_after_priming(monkeypatch, _fresh_registry):
    """A plugin with a malformed hook is skipped once built-ins are registered.

    Discovery itself primes the built-ins before loading any entry
    point, so the malformed plugin is judged with them present and
    the built-ins stay available afterwards.
    """
    import dataprune.adapters.discovery as discovery

    class _BadHook:
        adapter_api_version = 1
        emit_refusal = "refuse"

        def get_all_columns(self, table):
            return []

        def get_column_usage(self, table, window_days):
            return []

    class _EntryPoint:
        name = "badhook"

        def load(self):
            return _BadHook

    monkeypatch.setattr(discovery, "_metadata_entry_points", lambda **kwargs: [_EntryPoint()])
    discovery._SEEN_ENTRY_POINTS.clear()
    with pytest.warns(discovery.AdapterDiscoveryWarning):
        found = discovery.discover_adapters()
    assert found == []
    assert "badhook" in discovery.REJECTED_ENTRY_POINTS
    assert lookup_adapter_class("duckdb") is not None


def test_builtin_failing_its_contract_stays_absent_after_priming(monkeypatch, _fresh_registry):
    """A built-in whose class fails the contract checks stays absent, and priming completes.

    The name is recorded as failed, so later reads return None
    instead of raising the contract error again, and the other
    built-ins still register.
    """
    import dataprune.adapters.discovery as discovery

    real_check = discovery.check_adapter_contract

    def failing_check(name, cls):
        if name == "duckdb":
            raise AdapterContractError("Adapter 'duckdb': missing a required provider")
        return real_check(name, cls)

    monkeypatch.setattr(discovery, "check_adapter_contract", failing_check)
    assert lookup_adapter_class("duckdb") is None
    assert ADAPTER_REGISTRY._primed is True
    assert "duckdb" in adapters_mod._BUILTIN_IMPORT_FAILED
    assert lookup_adapter_class("duckdb") is None
    assert lookup_adapter_class("snowflake") is not None
    assert sorted(ADAPTER_REGISTRY) == ["databricks", "dbt", "snowflake"]


def test_delete_after_prime_stays_deleted(monkeypatch):
    """A built-in deleted after priming does not come back on the next read."""
    assert lookup_adapter_class("duckdb") is not None
    monkeypatch.delitem(ADAPTER_REGISTRY, "duckdb", raising=False)
    assert lookup_adapter_class("duckdb") is None
    assert adapters_mod.get_adapter("duckdb") is None
    assert "duckdb" not in ADAPTER_REGISTRY
    # The other built-ins stay; a third-party plugin registered in
    # this worker stays too.
    assert {"databricks", "dbt", "snowflake"} <= set(ADAPTER_REGISTRY)


def test_clear_after_prime_stays_empty():
    """Clearing the registry after priming leaves it empty on the next read."""
    assert lookup_adapter_class("duckdb") is not None
    ADAPTER_REGISTRY.clear()
    assert lookup_adapter_class("duckdb") is None
    assert len(ADAPTER_REGISTRY) == 0


def test_lookup_unknown_or_blank_name_returns_none():
    """Unknown and blank adapter names resolve to None, never a default."""
    assert lookup_adapter_class("no-such-adapter") is None
    assert lookup_adapter_class("   ") is None
    assert lookup_adapter_class(None) is None
