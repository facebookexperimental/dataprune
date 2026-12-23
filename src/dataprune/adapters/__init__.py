# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Adapters package — protocol-based integrations.

Importing this package is light: it loads only the protocol and
registry definitions. Concrete adapters register lazily, on the
first registry lookup, and their classes are served through module
``__getattr__``, so ``from dataprune.adapters import DuckDBAdapter``
keeps working without loading every adapter at import time.
"""

from __future__ import annotations

import importlib
from typing import Any

from dataprune.adapters._contract import AdapterApiVersionError
from dataprune.adapters._registry import ADAPTER_REGISTRY, normalize_adapter_key
from dataprune.adapters.protocols import ADAPTER_API_VERSION as ADAPTER_API_VERSION
from dataprune.adapters.protocols import AdapterError

# The stable surface (docs/adapter-protocol.md): the AdapterError
# re-export and the registry. Concrete adapters, provider protocols
# and demo helpers stay importable from their own modules.
__all__ = [
    "AdapterError",
    "ADAPTER_REGISTRY",
    "register_adapter",
    "get_adapter",
]

# Names served lazily through __getattr__: (module, attribute). These
# are the public names this package used to re-export eagerly; the
# modules behind them load drivers and query libraries, so importing
# them here would make every boundary import pay for every adapter.
_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "DuckDBAdapter": ("dataprune.adapters.duckdb_adapter", "DuckDBAdapter"),
    "DbtAdapter": ("dataprune.adapters.dbt_adapter", "DbtAdapter"),
    "DbtArtifactError": ("dataprune.adapters.dbt_adapter", "DbtArtifactError"),
    "SnowflakeAdapter": ("dataprune.adapters.snowflake", "SnowflakeAdapter"),
    "DatabricksAdapter": ("dataprune.adapters.databricks", "DatabricksAdapter"),
    "check_adapter_api_version": (
        "dataprune.adapters.discovery",
        "check_adapter_api_version",
    ),
    "check_adapter_contract": ("dataprune.adapters.discovery", "check_adapter_contract"),
}


def __getattr__(name: str) -> Any:
    """Serve a lazy export: import its module on first access (PEP 562)."""
    try:
        module_name, attr = _LAZY_EXPORTS[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
    module = importlib.import_module(module_name)
    value = getattr(module, attr)
    # Cache on the module so later access skips the lookup, as an
    # eager import would.
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """Module contents, including the lazily served exports."""
    return sorted({*_LAZY_EXPORTS, *__all__, "RESERVED_BUILTIN_ADAPTER_NAMES"})


# Built-in adapters, as (module, attribute) pairs, in registration
# order. This table lives here, not in the boundary module: naming
# the built-ins is the package's job, and the boundary must stay
# free of adapter-name literals. Importing a built-in can fail (a
# broken module, a missing driver import at module level): the name
# stays reserved and absent, and discovery records the load failure,
# instead of a lookup retrying the broken import on every call.
_BUILTIN_ADAPTERS: dict[str, tuple[str, str]] = {
    "duckdb": ("dataprune.adapters.duckdb_adapter", "DuckDBAdapter"),
    "dbt": ("dataprune.adapters.dbt_adapter", "DbtAdapter"),
    "snowflake": ("dataprune.adapters.snowflake", "SnowflakeAdapter"),
    "databricks": ("dataprune.adapters.databricks", "DatabricksAdapter"),
}

_BUILTIN_IMPORT_FAILED: set[str] = set()


def _ensure_builtins_registered() -> None:
    """Import and register the built-ins, once.

    Priming runs at most once per process state: after a successful
    prime, ``ADAPTER_REGISTRY._primed`` is set, and later calls return
    without touching the registry, so a built-in deleted after
    priming stays deleted. The lock serializes concurrent first
    calls, and the thread-local flag marks this thread as priming,
    so registry reads inside the prime step (registration checks
    the registry) bypass priming instead of recursing. A name that
    failed to load — its module failed to import, or its class
    failed the version or contract checks — is recorded and never
    retried within the prime: it stays absent, and priming still
    completes, so a later read does not raise. Registration runs
    through ``register_adapter``, so the version and contract
    checks apply to built-ins exactly as to plugins.
    """
    if ADAPTER_REGISTRY._primed:
        return
    with ADAPTER_REGISTRY._prime_lock:
        if ADAPTER_REGISTRY._primed:
            return
        priming = ADAPTER_REGISTRY._priming_local
        if getattr(priming, "priming", False):
            return
        priming.priming = True
        try:
            for name, (module_name, attr) in _BUILTIN_ADAPTERS.items():
                if name in ADAPTER_REGISTRY or name in _BUILTIN_IMPORT_FAILED:
                    continue
                try:
                    module = importlib.import_module(module_name)
                except Exception:
                    _BUILTIN_IMPORT_FAILED.add(name)
                    continue
                try:
                    register_adapter(name, getattr(module, attr))
                except Exception:
                    # A built-in that fails its contract is a broken
                    # built-in, not a retryable prime: record it like
                    # an import failure, so the name stays absent and
                    # priming still completes instead of raising on
                    # every registry read.
                    _BUILTIN_IMPORT_FAILED.add(name)
                    continue
        finally:
            priming.priming = False
        ADAPTER_REGISTRY._primed = True


# The registry primes itself with the built-ins on its first read, so
# every lookup through any holder registers them without the boundary
# module importing this package.
ADAPTER_REGISTRY._prime = _ensure_builtins_registered


def register_adapter(name: str, cls: type) -> type:
    """Validate the API version and required providers, then register ``cls``.

    Fail-closed: a version mismatch or missing required provider raises
    and the registry is unchanged. Test doubles injected straight into
    ``ADAPTER_REGISTRY`` bypass this; only entry-point plugins and
    builtins go through here.
    """
    if not isinstance(name, str) or not name:
        raise AdapterApiVersionError(f"Adapter name must be a non-empty string, got {name!r}")
    if not isinstance(cls, type):
        raise AdapterApiVersionError(f"Adapter {name!r} must be a class, got {cls!r}")
    key = normalize_adapter_key(name)
    if not key:
        raise AdapterApiVersionError(f"Adapter name must not be blank, got {name!r}")
    existing = ADAPTER_REGISTRY.get(key)
    if existing is not None and existing is not cls:
        raise AdapterApiVersionError(
            f"Adapter name {name!r} collides by case with an already-registered adapter (key {key!r})"
        )
    # Imported lazily: discovery loads the registry checks, and
    # importing it here would load the discovery module on every
    # boundary import for a check that only registration needs.
    from dataprune.adapters.discovery import check_adapter_api_version, check_adapter_contract

    check_adapter_api_version(name, cls)
    check_adapter_contract(name, cls)
    ADAPTER_REGISTRY[key] = cls
    return cls


# In-tree built-in adapter names, reserved even when the built-in fails
# to import: discovery rejects a third-party entry point under one of
# these names, so a plugin can never take over a built-in's records.
RESERVED_BUILTIN_ADAPTER_NAMES = frozenset({"duckdb", "dbt", "snowflake", "databricks"})


def get_adapter(name: str) -> type | None:
    """Adapter class for ``name``, or None when unknown."""
    # Pure lookup: version enforcement happens at registration, so test
    # doubles placed directly in the registry keep working here.
    # The lookup normalizes, like registration and discovery. The
    # first lookup registers the built-ins, so library callers need
    # no setup call.
    if not isinstance(name, str):
        return None
    _ensure_builtins_registered()
    return ADAPTER_REGISTRY.get(normalize_adapter_key(name))
