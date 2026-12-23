# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Layering rules for the service layer: services and storage stay backend-free."""

from __future__ import annotations

import ast
from pathlib import Path

import layering_table as _table

from dataprune.storage.contracts import RunLog

DATAPRUNE_ROOT = _table.DATAPRUNE_ROOT
_SERVICES_ROOT = DATAPRUNE_ROOT / _table.SERVICES_DIR

_FORBIDDEN_MODULES = _table.SERVICE_FORBIDDEN_MODULES


def _package_of(filename: str) -> str:
    """Dotted package of a file path, e.g. ``dataprune.services``."""
    return ".".join(Path(filename).parts[:-1])


def _resolve_module(module: str | None, level: int, filename: str) -> str:
    """Absolute module for an import, resolving relative imports."""
    if level == 0:
        return module or ""
    parts = _package_of(filename).split(".") if _package_of(filename) else []
    if level > 1:
        parts = parts[: -(level - 1)] if level - 1 <= len(parts) else []
    base = ".".join(parts)
    if module:
        return f"{base}.{module}" if base else module
    return base


def _is_forbidden_import(module: str | None, name: str | None) -> bool:
    """Whether this import reaches a forbidden backend or CLI module."""
    candidates: list[str] = []
    if module:
        candidates.append(module)
    if name:
        candidates.append(name)
        if module:
            candidates.append(f"{module}.{name}")
    return any(
        candidate == forbidden or candidate.startswith(forbidden + ".")
        for candidate in candidates
        for forbidden in _FORBIDDEN_MODULES
    )


def _find_forbidden_imports_in_source(source: str, filename: str) -> list[str]:
    """Forbidden imports in one source string."""
    violations: list[str] = []
    tree = ast.parse(source, filename=filename)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            module = _resolve_module(node.module, node.level, filename)
            if _is_forbidden_import(module, None):
                violations.append(f"{filename}:{node.lineno} forbidden import from {module}")
            else:
                for alias in node.names:
                    if _is_forbidden_import(module, alias.name):
                        violations.append(
                            f"{filename}:{node.lineno} forbidden import from {module}: {alias.name}"
                        )
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if _is_forbidden_import(None, alias.name):
                    violations.append(f"{filename}:{node.lineno} forbidden import {alias.name}")
    return violations


def _is_system_exit_raise(exc: ast.expr | None, sys_names: set[str]) -> bool:
    """Whether a raise argument is SystemExit, in any spelling."""
    if exc is None:
        return False
    if isinstance(exc, ast.Call):
        return _is_system_exit_raise(exc.func, sys_names)
    if isinstance(exc, ast.Name):
        return exc.id == "SystemExit"
    return (
        isinstance(exc, ast.Attribute)
        and exc.attr == "SystemExit"
        and isinstance(exc.value, ast.Name)
        and (exc.value.id == "sys" or exc.value.id in sys_names)
    )


def _is_print_call(func: ast.expr) -> bool:
    """Whether a callee is print, direct or via builtins."""
    if isinstance(func, ast.Name):
        return func.id == "print"
    return (
        isinstance(func, ast.Attribute)
        and func.attr == "print"
        and isinstance(func.value, ast.Name)
        and func.value.id == "builtins"
    )


def _find_forbidden_exits_in_source(source: str, filename: str) -> list[str]:
    """Process-exit calls in one source string, direct or aliased."""
    violations: list[str] = []
    tree = ast.parse(source, filename=filename)
    sys_names: set[str] = set()
    exit_names: set[str] = set()
    os_names: set[str] = set()
    osexit_names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "sys":
                    sys_names.add(alias.asname or alias.name)
                elif alias.name == "os":
                    os_names.add(alias.asname or alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.module == "sys":
                for alias in node.names:
                    if alias.name == "exit":
                        exit_names.add(alias.asname or alias.name)
            elif node.module == "os":
                for alias in node.names:
                    if alias.name == "_exit":
                        osexit_names.add(alias.asname or alias.name)
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name) and (
                func.id in ("exit", "quit") or func.id in exit_names or func.id in osexit_names
            ):
                violations.append(f"{filename}:{node.lineno} exit call")
            elif isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
                if func.attr == "exit" and (func.value.id == "sys" or func.value.id in sys_names):
                    violations.append(f"{filename}:{node.lineno} sys.exit call")
                elif func.attr == "_exit" and (func.value.id == "os" or func.value.id in os_names):
                    violations.append(f"{filename}:{node.lineno} os._exit call")
        elif isinstance(node, ast.Raise):
            if _is_system_exit_raise(node.exc, sys_names):
                violations.append(f"{filename}:{node.lineno} raise SystemExit")
    return violations


def _find_forbidden_output_in_source(source: str, filename: str) -> list[str]:
    """Writes to stdout in one source string: print, the sys streams, or pprint."""
    violations: list[str] = []
    tree = ast.parse(source, filename=filename)
    stream_names: set[str] = set()
    pprint_names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if node.module == "sys":
                for alias in node.names:
                    if alias.name in ("stdout", "stderr"):
                        stream_names.add(alias.asname or alias.name)
            elif node.module == "pprint":
                for alias in node.names:
                    if alias.name == "pprint":
                        pprint_names.add(alias.asname or alias.name)
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            if _is_print_call(func):
                violations.append(f"{filename}:{node.lineno} print call")
            elif (
                isinstance(func, ast.Name)
                and (func.id == "pprint" or func.id in pprint_names or func.id in stream_names)
            ) or (
                isinstance(func, ast.Attribute)
                and isinstance(func.value, ast.Name)
                and (
                    (func.value.id == "pprint" and func.attr == "pprint")
                    or func.value.id in stream_names
                )
            ):
                violations.append(f"{filename}:{node.lineno} output call")
        elif isinstance(node, ast.Attribute):
            if (
                isinstance(node.value, ast.Name)
                and node.value.id == "sys"
                and node.attr in ("stdout", "stderr")
            ):
                violations.append(f"{filename}:{node.lineno} sys.{node.attr} use")
            elif isinstance(node.value, ast.Name) and node.value.id in stream_names:
                violations.append(f"{filename}:{node.lineno} stream use")
    return violations


_SCOPE_LABEL = "services/, " + " and ".join(_table.STORAGE_FILES)


def _service_layer_files() -> list[Path]:
    """Every module the service-layer rule covers."""
    return [
        *(DATAPRUNE_ROOT / f for f in _table.STORAGE_FILES),
        *sorted(_SERVICES_ROOT.rglob("*.py")),
    ]


def _find_forbidden_imports() -> list[str]:
    """Forbidden imports across the service layer."""
    violations: list[str] = []
    for fp in _service_layer_files():
        violations.extend(
            _find_forbidden_imports_in_source(
                fp.read_text(encoding="utf-8"), str(fp.relative_to(DATAPRUNE_ROOT.parent))
            )
        )
    return violations


def _find_forbidden_exits() -> list[str]:
    """Process-exit calls across the service layer."""
    violations: list[str] = []
    for fp in _service_layer_files():
        violations.extend(
            _find_forbidden_exits_in_source(
                fp.read_text(encoding="utf-8"), str(fp.relative_to(DATAPRUNE_ROOT.parent))
            )
        )
    return violations


def _find_forbidden_output() -> list[str]:
    """Stdout writes across the service layer."""
    violations: list[str] = []
    for fp in _service_layer_files():
        violations.extend(
            _find_forbidden_output_in_source(
                fp.read_text(encoding="utf-8"), str(fp.relative_to(DATAPRUNE_ROOT.parent))
            )
        )
    return violations


def test_service_layer_imports_no_backend_or_cli_framework():
    violations = _find_forbidden_imports()
    assert not violations, (
        f"Layering violation: {_SCOPE_LABEL} must not import "
        "sqlite3, click, rich, dataprune._busy, dataprune.storage.sqlite_backend, "
        "dataprune.commands, or dataprune.cli:\n" + "\n".join(violations)
    )


def test_service_layer_never_exits():
    violations = _find_forbidden_exits()
    assert not violations, (
        f"Layering violation: {_SCOPE_LABEL} must never exit "
        "(sys.exit, exit, quit, os._exit, SystemExit):\n" + "\n".join(violations)
    )


def test_service_layer_writes_no_output():
    violations = _find_forbidden_output()
    assert not violations, (
        f"Layering violation: {_SCOPE_LABEL} must never write to "
        "stdout (print, sys.stdout, sys.stderr, pprint):\n" + "\n".join(violations)
    )


def test_run_log_declares_only_append_writes():
    methods = {
        name
        for name, value in RunLog.__dict__.items()
        if callable(value) and not name.startswith("_")
    }
    assert methods == {
        "append_run",
        "append_evidence",
        "append_step",
        "append_step_standalone",
    }


def test_services_package_imports_nothing():
    tree = ast.parse((_SERVICES_ROOT / "__init__.py").read_text(encoding="utf-8"))
    assert all(
        isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Constant)
        and isinstance(node.value.value, str)
        for node in tree.body
    )


def test_transitions_lives_only_in_recommendations_modules():
    """TRANSITIONS is referenced only in recommendations.py and services/recommendations.py."""
    allowed = {DATAPRUNE_ROOT / f for f in _table.TRANSITIONS_FILES}
    violations = []
    for fp in sorted(DATAPRUNE_ROOT.rglob("*.py")):
        if fp in allowed:
            continue
        tree = ast.parse(fp.read_text(encoding="utf-8"), filename=str(fp))
        for node in ast.walk(tree):
            if (isinstance(node, ast.Name) and node.id == "TRANSITIONS") or (
                isinstance(node, ast.Attribute) and node.attr == "TRANSITIONS"
            ):
                violations.append(f"{fp.relative_to(DATAPRUNE_ROOT.parent)}:{node.lineno}")
            elif isinstance(node, (ast.ImportFrom, ast.Import)):
                for alias in node.names:
                    if alias.name == "TRANSITIONS":
                        violations.append(f"{fp.relative_to(DATAPRUNE_ROOT.parent)}:{node.lineno}")
    assert not violations, (
        "TRANSITIONS must be referenced only in "
        + " and ".join(f"dataprune/{f}" for f in _table.TRANSITIONS_FILES)
        + ":\n"
        + "\n".join(violations)
    )


def test_forbidden_import_checker_flags_each_pattern():
    cases = {
        "import sqlite3": "import sqlite3\n",
        "from sqlite3": "from sqlite3 import connect\n",
        "import click": "import click\n",
        "from click": "from click import UsageError\n",
        "import rich": "import rich\n",
        "from rich submodule": "from rich.console import Console\n",
        "import concrete store": "import dataprune.storage.sqlite_backend\n",
        "from concrete store": "from dataprune.storage.sqlite_backend import SqliteStore\n",
        "from package import concrete store": "from dataprune.storage import sqlite_backend\n",
        "from commands": "from dataprune.cli.commands import decide\n",
        "from package import commands": "from dataprune.cli import commands\n",
        "import commands": "import dataprune.cli.commands\n",
        "from cli": "from dataprune.cli.app import main\n",
        "from package import cli": "from dataprune.cli import app\n",
        "import cli": "import dataprune.cli.app\n",
    }
    service_file = "dataprune/services/errors.py"
    for name, source in cases.items():
        assert _find_forbidden_imports_in_source(source, service_file), f"{name} not flagged"
    # No "relative package store" case: `from .. import X` names one level,
    # which cannot reach the two-level `dataprune.storage.sqlite_backend`.
    relative_cases = {
        "relative store": "from ..storage.sqlite_backend import SqliteStore\n",
        "relative commands": "from ..cli.commands import decide\n",
        "relative cli": "from ..cli.app import main\n",
    }
    for name, source in relative_cases.items():
        assert _find_forbidden_imports_in_source(source, service_file), f"{name} not flagged"
    innocent = (
        "from dataprune.core.recommendations import Recommendation\n",
        "from dataprune.core.runs import StoredRun\n",
        "from dataprune.storage.contracts import RunLog\n",
        "import dataprune.services.errors\n",
        "from collections.abc import Sequence\n",
        "from . import errors\n",
        "from .errors import StorageError\n",
    )
    for source in innocent:
        assert not _find_forbidden_imports_in_source(source, service_file), source


def test_forbidden_exit_checker_flags_each_pattern():
    cases = {
        "sys.exit": "import sys\nsys.exit(1)\n",
        "aliased sys.exit": "import sys as _s\n_s.exit(1)\n",
        "from sys import exit": "from sys import exit\nexit(1)\n",
        "aliased from sys import exit": "from sys import exit as _bye\n_bye(1)\n",
        "bare exit": "exit(1)\n",
        "quit": "quit()\n",
        "os._exit": "import os\nos._exit(1)\n",
        "aliased os._exit": "from os import _exit as _bye\n_bye(1)\n",
        "raise SystemExit": "raise SystemExit(1)\n",
        "raise SystemExit bare": "raise SystemExit\n",
        "raise sys.SystemExit": "import sys\nraise sys.SystemExit(1)\n",
    }
    for name, source in cases.items():
        assert _find_forbidden_exits_in_source(source, "synthetic.py"), f"{name} not flagged"
    innocent = (
        "import sys\nargs = sys.argv\n",
        "exit_status = 1\n",
        "result = quit_when_done\n",
    )
    for source in innocent:
        assert not _find_forbidden_exits_in_source(source, "synthetic.py"), source


def test_forbidden_output_checker_flags_each_pattern():
    cases = {
        "print": 'print("x")\n',
        "builtins.print": 'import builtins\nbuiltins.print("x")\n',
        "sys.stdout": 'import sys\nsys.stdout.write("x")\n',
        "sys.stderr": 'import sys\nsys.stderr.write("x")\n',
        "bare sys.stdout": "import sys\nstream = sys.stdout\n",
        "from sys import stdout": "from sys import stdout\nstdout.write('x')\n",
        "aliased from sys import stdout": "from sys import stdout as out\nout.write('x')\n",
        "from sys import stderr": "from sys import stderr\nstderr.write('x')\n",
        "bare pprint": 'pprint("x")\n',
        "pprint.pprint": 'import pprint\npprint.pprint("x")\n',
        "from pprint import pprint": "from pprint import pprint\npprint('x')\n",
        "aliased pprint": "from pprint import pprint as pp\npp('x')\n",
    }
    for name, source in cases.items():
        assert _find_forbidden_output_in_source(source, "synthetic.py"), f"{name} not flagged"
    innocent = (
        "x = 1\n",
        "message = 'stdout\\n'\n",
    )
    for source in innocent:
        assert not _find_forbidden_output_in_source(source, "synthetic.py"), source
