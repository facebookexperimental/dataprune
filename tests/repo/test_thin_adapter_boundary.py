# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Importing the adapter boundary must not load the built-in adapters.

The registry fills lazily, on the first lookup. Each check runs in a
fresh interpreter: the test process itself has already imported the
adapters, so only a fresh interpreter can prove what an import loads.
"""

from __future__ import annotations

import os
import subprocess
import sys

import layering_table as _table

DATAPRUNE_ROOT = _table.DATAPRUNE_ROOT

_BUILTIN_MODULES = (
    "dataprune.adapters.databricks",
    "dataprune.adapters.dbt_adapter",
    "dataprune.adapters.duckdb_adapter",
    "dataprune.adapters.snowflake",
)
_HEAVY_MODULES = ("duckdb", "sqlglot")


def _run(script: str) -> None:
    """Run ``script`` in a fresh interpreter, failing with its stderr."""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(DATAPRUNE_ROOT.parent)
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def _boundary_assertions() -> str:
    """Assertions shared by the boundary-import checks, as script text."""
    return (
        "builtin = [m for m in sys.modules if m in "
        f"{_BUILTIN_MODULES!r} or m.startswith('dataprune.adapters.snowflake.') "
        "or m.startswith('dataprune.adapters.databricks.')]\n"
        "assert not builtin, builtin\n"
        f"heavy = [m for m in {_HEAVY_MODULES!r} if m in sys.modules]\n"
        "assert not heavy, heavy\n"
    )


def test_importing_protocols_loads_no_builtin_adapter() -> None:
    """``import dataprune.adapters.protocols`` loads no built-in adapter.

    Laziness is pinned by ``sys.modules``, not by the registry being
    empty: any read of the registry registers the built-ins, which is
    the point of the lazy step.
    """
    script = (
        "import sys\nimport dataprune.adapters.protocols as protocols\n" + _boundary_assertions()
    )
    _run(script)


def test_importing_usage_guard_loads_no_builtin_adapter() -> None:
    """``import dataprune.core.guards.usage`` loads no built-in adapter."""
    script = "import sys\nimport dataprune.core.guards.usage\n" + _boundary_assertions()
    _run(script)


def test_first_lookup_registers_the_builtins() -> None:
    """A lookup after a light import registers the built-ins."""
    script = (
        "import sys\n"
        "import dataprune.adapters.protocols as protocols\n"
        "assert 'dataprune.adapters.duckdb_adapter' not in sys.modules\n"
        "from dataprune.adapters import get_adapter, DuckDBAdapter\n"
        "from dataprune.adapters._registry import ADAPTER_REGISTRY, lookup_adapter_class\n"
        "assert get_adapter('duckdb') is DuckDBAdapter\n"
        "assert lookup_adapter_class('duckdb') is DuckDBAdapter\n"
        "assert sorted(ADAPTER_REGISTRY) == "
        "['databricks', 'dbt', 'duckdb', 'snowflake']\n"
        "assert 'dataprune.adapters.duckdb_adapter' in sys.modules\n"
    )
    _run(script)


def test_lazy_exports_serve_the_public_names() -> None:
    """``from dataprune.adapters import X`` keeps working for lazy names."""
    script = (
        "import sys\n"
        "import dataprune.adapters as adapters\n"
        "assert 'dataprune.adapters.duckdb_adapter' not in sys.modules\n"
        "from dataprune.adapters import (\n"
        "    DbtAdapter,\n"
        "    DbtArtifactError,\n"
        "    DatabricksAdapter,\n"
        "    SnowflakeAdapter,\n"
        "    check_adapter_api_version,\n"
        "    check_adapter_contract,\n"
        ")\n"
        "assert DbtAdapter.__name__ == 'DbtAdapter'\n"
        "assert issubclass(DbtArtifactError, Exception)\n"
        "assert DatabricksAdapter.__name__ == 'DatabricksAdapter'\n"
        "assert SnowflakeAdapter.__name__ == 'SnowflakeAdapter'\n"
        "assert callable(check_adapter_api_version)\n"
        "assert callable(check_adapter_contract)\n"
        "assert 'DuckDBAdapter' in dir(adapters)\n"
    )
    _run(script)
