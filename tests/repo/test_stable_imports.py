# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""``__all__`` matches the stable-imports table in docs/adapter-protocol.md.

The table is the compatibility promise: each row names the module and
the names its readers may rely on. Every name the table lists
backticked must be in that module's ``__all__``; the protocols and
options rows name exactly their module's ``__all__``, and the small
modules' ``__all__`` is pinned below — no concrete adapters, demo
helpers, or extra re-exports. The boundary module re-exports its
surface from private modules; its ``__all__`` is pinned by the
snapshot below. Demo helpers and concrete adapters stay importable
from their own modules.
"""

from __future__ import annotations

import ast
import importlib
import inspect
import pickle
import re
import typing
from pathlib import Path

import pytest
from helpers import TESTS_DIR

REPO_ROOT = TESTS_DIR.parent
DOC_PATH = REPO_ROOT / "docs" / "adapter-protocol.md"

# Exact stable surfaces for the small modules. The protocols and
# options rows also name every exported name, so each is checked
# against ``__all__`` directly below.
_EXPECTED_ALL = {
    "dataprune.adapters": {
        "AdapterError",
        "ADAPTER_REGISTRY",
        "register_adapter",
        "get_adapter",
    },
    "dataprune.adapters.options": {
        "OptionSpec",
        "ConnectionProfile",
        "ResolvedOptions",
        "ConnectionReport",
        "ReportEntry",
        "AdapterOptionsError",
        "resolve_options",
    },
    "dataprune.errors": {
        "DataPruneError",
    },
    "dataprune.notifiers.protocol": {
        "BaseNotifier",
        "NotifyError",
        "NotifyNoTeamDestination",
        "NOTIFIER_API_VERSION",
        "PipelineResult",
        "owner_team_by_column",
    },
}


def _table_rows() -> dict[str, str]:
    """Module path -> contents cell, from the stable-imports table."""
    rows: dict[str, str] = {}
    in_table = False
    for line in DOC_PATH.read_text().splitlines():
        if line.startswith("| Who |"):
            in_table = True
            continue
        if not in_table:
            continue
        if not line.startswith("|"):
            break
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if len(cells) < 3 or cells[0] == "---":
            continue
        module = cells[1].strip("`")
        if module.startswith("dataprune."):
            rows[module] = cells[2]
    return rows


def _defined_public_names(module_path: str) -> set[str]:
    """Top-level public names defined in a module's source."""
    parts = module_path.split(".")
    path = REPO_ROOT / "src" / Path(*parts).with_suffix(".py")
    if not path.exists():
        path = REPO_ROOT / "src" / Path(*parts) / "__init__.py"
    tree = ast.parse(path.read_text())
    names: set[str] = set()
    # Re-exported names count as defined here only when the module
    # lists them in __all__: names imported for the module's own
    # use (a model its code reads) are not part of its surface.
    exported: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "__all__" for t in node.targets
        ):
            exported = {
                elt.value
                for elt in node.value.elts
                if isinstance(elt, ast.Constant)  # type: ignore[attr-defined]
            }
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            name = node.name
        elif isinstance(node, ast.Assign):
            targets = [t.id for t in node.targets if isinstance(t, ast.Name)]
            names.update(
                target for target in targets if not target.startswith("_") and target != "logger"
            )
            continue
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            name = node.target.id
        elif isinstance(node, ast.ImportFrom):
            if node.module == "__future__":
                continue
            names.update(
                alias.asname or alias.name
                for alias in node.names
                if (alias.asname or alias.name) in exported
            )
            continue
        else:
            continue
        if not name.startswith("_") and name != "logger":
            names.add(name)
    return names


def test_stable_table_lists_every_surface_module() -> None:
    rows = _table_rows()
    assert set(rows) == set(_EXPECTED_ALL) | {"dataprune.adapters.protocols"}, rows


def test_table_named_names_are_in_all() -> None:
    rows = _table_rows()
    for module, contents in rows.items():
        exported = set(getattr(importlib.import_module(module), "__all__", []))
        for name in re.findall(r"`([^`]+)`", contents):
            assert name in exported, f"{name} missing from {module}.__all__"


@pytest.mark.parametrize(
    "module_path",
    ["dataprune.adapters.protocols", "dataprune.adapters.options"],
)
def test_exact_row_equals_all(module_path: str) -> None:
    """A row that lists its module's exports names exactly ``__all__``."""
    row = _table_rows()[module_path]
    named = re.findall(r"`([^`]+)`", row)
    module = importlib.import_module(module_path)
    assert len(named) == len(set(named)), named
    assert set(named) == set(module.__all__)


def test_describe_connection_types_have_a_stable_import() -> None:
    """The connection-report types are named in the stable-imports table.

    ``describe_connection()`` returns a report whose entries are
    ``ReportEntry`` values, so an adapter author needs a supported
    import for both: a table row naming the type, in that module's
    ``__all__``. Being an attribute of some module is not enough.
    """
    hook_rows = [
        line
        for line in DOC_PATH.read_text().splitlines()
        if line.startswith("| `describe_connection()`")
    ]
    assert len(hook_rows) == 1, hook_rows
    contract = re.split(r"(?<!\\)\|", hook_rows[0])[2]
    documented = re.search(r"`([^`]+)`", contract)
    assert documented is not None, contract
    documented_types = documented.group(1).replace(r"\|", "|")
    return_types = {name.strip() for name in documented_types.split("|")} - {"None"}
    assert return_types, contract
    for name in sorted(return_types | {"ReportEntry"}):
        homes = []
        for module_path, contents in _table_rows().items():
            module = importlib.import_module(module_path)
            if (
                name in re.findall(r"`([^`]+)`", contents)
                and name in module.__all__
                and hasattr(module, name)
            ):
                homes.append(module_path)
        assert homes, f"{name} has no stable import"


def test_small_modules_all_equals_table() -> None:
    for module, expected in _EXPECTED_ALL.items():
        exported = set(getattr(importlib.import_module(module), "__all__", []))
        assert exported == expected, f"{module}.__all__ = {sorted(exported)}"


def test_protocols_all_is_its_defined_names() -> None:
    module = importlib.import_module("dataprune.adapters.protocols")
    assert set(module.__all__) == _defined_public_names("dataprune.adapters.protocols")


# The adapter-author surface, in ``__all__`` order: the source
# values and hook types, the errors an adapter raises, the contract
# version, and the provider and capability protocols.
_PROTOCOLS_ALL = [
    "Known",
    "Unknown",
    "Failed",
    "SourceValue",
    "NOT_REPORTED",
    "known_or_unknown",
    "failed_from",
    "SchemaColumn",
    "ColumnReport",
    "ProvenAge",
    "ColumnAge",
    "RecencyCheckpoint",
    "ScanContext",
    "DdlTarget",
    "KeepAliveTag",
    "JSONScalar",
    "ADAPTER_API_VERSION",
    "EXPERIMENTAL_HOOKS",
    "AdapterError",
    "AmbiguousTableError",
    "ManifestRequiredError",
    "AdapterContractError",
    "AdapterProtocol",
    "UsageProvider",
    "SchemaProvider",
    "LineageProvider",
    "OwnerProvider",
    "KeepAliveCheckProvider",
    "KeepAliveProvider",
    "CleanupListProvider",
    "CleanupListVersionProvider",
    "CleanupListCoverageProvider",
    "RecencyCheckpointProvider",
    "UsageAsOfProvider",
    "OwnerContactProvider",
    "SchemaWarningsProvider",
    "DescribedAdapter",
    "KeepAliveLockState",
    "OwnerWarningsProvider",
    "CliConstructible",
    "OptionsConstructible",
]

# Where each exported name is defined: exactly one module defines
# each name, and the boundary module re-exports it.
_BOUNDARY_DEFINING_MODULES = {
    "dataprune.adapters._values": {
        "Known",
        "Unknown",
        "Failed",
        "SourceValue",
        "NOT_REPORTED",
        "known_or_unknown",
        "failed_from",
    },
    "dataprune.adapters._contract": {
        "SchemaColumn",
        "ColumnReport",
        "ProvenAge",
        "ColumnAge",
        "RecencyCheckpoint",
        "ScanContext",
        "DdlTarget",
        "ADAPTER_API_VERSION",
        "EXPERIMENTAL_HOOKS",
        "AdapterError",
        "AmbiguousTableError",
        "ManifestRequiredError",
        "AdapterContractError",
        "AdapterProtocol",
        "UsageProvider",
        "SchemaProvider",
        "LineageProvider",
        "OwnerProvider",
        "KeepAliveCheckProvider",
        "KeepAliveProvider",
        "CleanupListProvider",
        "CleanupListVersionProvider",
        "CleanupListCoverageProvider",
        "RecencyCheckpointProvider",
        "UsageAsOfProvider",
        "OwnerContactProvider",
        "SchemaWarningsProvider",
        "DescribedAdapter",
        "KeepAliveLockState",
        "OwnerWarningsProvider",
        "CliConstructible",
        "OptionsConstructible",
    },
    "dataprune.core.models": {
        "KeepAliveTag",
        "JSONScalar",
    },
}


# The errors an adapter raises, as exported by the boundary module.
_BOUNDARY_EXCEPTIONS = (
    "AdapterError",
    "AmbiguousTableError",
    "ManifestRequiredError",
    "AdapterContractError",
)


def test_protocols_surface_is_the_adapter_author_surface() -> None:
    """The boundary exports exactly the adapter-author surface."""
    module = importlib.import_module("dataprune.adapters.protocols")
    assert list(module.__all__) == _PROTOCOLS_ALL
    # `annotations` is the `from __future__ import annotations`
    # binding; every other non-dunder name in the module namespace
    # is an exported name, so nothing internal is importable here.
    namespace = [name for name in vars(module) if not name.startswith("__")]
    assert sorted(namespace) == sorted([*_PROTOCOLS_ALL, "annotations"])
    seen = [name for names in _BOUNDARY_DEFINING_MODULES.values() for name in names]
    assert sorted(seen) == sorted(_PROTOCOLS_ALL)
    for defining, names in _BOUNDARY_DEFINING_MODULES.items():
        defining_module = importlib.import_module(defining)
        for name in names:
            assert getattr(module, name) is getattr(defining_module, name), name
    # Exactly one registry object, shared by every holder.
    registry_module = importlib.import_module("dataprune.adapters._registry")
    adapters = importlib.import_module("dataprune.adapters")
    assert registry_module.ADAPTER_REGISTRY is adapters.ADAPTER_REGISTRY


def test_moved_names_stay_importable_from_their_modules() -> None:
    shapes = importlib.import_module("dataprune.adapters.schema_shapes")
    for name in (
        "SchemaShapeConfig",
        "SCHEMA_PRESETS",
        "get_preset",
        "list_presets",
        "create_adapter_for_shape",
        "generate_all_demo_shapes",
    ):
        assert hasattr(shapes, name), name
    for module, name in (
        ("dataprune.adapters.duckdb_adapter", "DuckDBAdapter"),
        ("dataprune.adapters.dbt_adapter", "DbtAdapter"),
        ("dataprune.adapters.snowflake", "SnowflakeAdapter"),
        ("dataprune.adapters.databricks", "DatabricksAdapter"),
    ):
        assert name in _defined_public_names(module), name
    adapters = importlib.import_module("dataprune.adapters")
    for name in ("DuckDBAdapter", "SchemaShapeConfig", "get_preset"):
        assert name not in adapters.__all__, name


def test_boundary_exceptions_pickle_round_trip() -> None:
    """Boundary exceptions survive a pickle round-trip as the same class."""
    module = importlib.import_module("dataprune.adapters.protocols")
    for name in _BOUNDARY_EXCEPTIONS:
        cls = getattr(module, name)
        restored = pickle.loads(pickle.dumps(cls("boom")))
        assert type(restored) is cls
        assert restored.args == ("boom",)
    ambiguous = pickle.loads(pickle.dumps(module.AmbiguousTableError("boom", ("a", "b"))))
    assert ambiguous.candidates == ("a", "b")


def test_boundary_type_hints_resolve_for_every_exported_class_and_function() -> None:
    """Type hints resolve for every exported class and function.

    Annotation resolution reads the globals of the module named by
    ``__module__``, so relabelling an annotated class to the
    boundary module would break it when its annotations name
    private-module names. Every export still resolving pins
    each class and function to its defining module.
    """
    module = importlib.import_module("dataprune.adapters.protocols")
    checked: list[str] = []
    for name in module.__all__:
        obj = getattr(module, name)
        if isinstance(obj, type) or inspect.isfunction(obj):
            typing.get_type_hints(obj)
            checked.append(name)
    assert len(checked) >= 30, checked


def test_boundary_source_resolves_for_every_exported_class() -> None:
    """Source lookup resolves to its own definition for every exported class.

    Source lookup reads the file of ``sys.modules[cls.__module__]``,
    so a class whose ``__module__`` names another module fails to
    resolve, or resolves to the wrong file. The returned source
    includes decorator lines, so those are skipped before checking
    that the definition line starts with ``class <Name>``.
    """
    module = importlib.import_module("dataprune.adapters.protocols")
    checked: list[str] = []
    for name in module.__all__:
        obj = getattr(module, name)
        if not isinstance(obj, type):
            continue
        lines = inspect.getsource(obj).splitlines()
        while lines and lines[0].lstrip().startswith("@"):
            lines.pop(0)
        assert lines and lines[0].startswith(f"class {name}"), (name, lines[:1])
        checked.append(name)
    assert len(checked) >= 20, checked


def test_error_imports_are_experimental() -> None:
    """The shared error base and the contract error are experimental imports.

    Each is named in its stable-imports row as experimental, the
    Experimental section names its import path, and the contract
    error is a ``DataPruneError`` so one ``except`` covers both.
    """
    rows = _table_rows()
    assert "`AdapterContractError` (experimental)" in rows["dataprune.adapters.protocols"]
    assert "`DataPruneError` (experimental)" in rows["dataprune.errors"]
    section = DOC_PATH.read_text().split("\n## Experimental\n", 1)[1].split("\n## ", 1)[0]
    flat = " ".join(section.split())
    assert "`DataPruneError`, from `dataprune.errors`" in flat
    assert "`AdapterContractError`, from `dataprune.adapters.protocols`" in flat
    errors = importlib.import_module("dataprune.errors")
    protocols = importlib.import_module("dataprune.adapters.protocols")
    assert issubclass(protocols.AdapterContractError, errors.DataPruneError)
    assert not issubclass(errors.DataPruneError, ValueError)
