# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""CLI error boundary ratchet: only boundary.py defines the unexpected-error line.

In ``dataprune.cli``, the ``Error: <Type>: <message>`` line builder, the
``DATAPRUNE_DEBUG`` traceback print, and the debug-env read live only in
``boundary.py``. ``app.py`` reaches that path only through
``report_unexpected_error``. Nothing is allow-listed: a new definition
anywhere else fails this test.
"""

from __future__ import annotations

import ast
from pathlib import Path

from helpers import TESTS_DIR

REPO_ROOT = TESTS_DIR.parent
CLI_ROOT = REPO_ROOT / "src" / "dataprune" / "cli"
BOUNDARY = CLI_ROOT / "boundary.py"
APP = CLI_ROOT / "app.py"

_DEBUG_ENV = "DATAPRUNE_DEBUG"
_ERROR_PREFIX = "Error: "


def _is_debug_env_read(node: ast.AST) -> bool:
    """True for an actual ``DATAPRUNE_DEBUG`` environ read (not a mention)."""
    if isinstance(node, ast.Call):
        func = node.func
        if (
            isinstance(func, ast.Attribute)
            and func.attr in {"get", "getenv"}
            and isinstance(func.value, ast.Attribute)
            and func.value.attr == "environ"
            and isinstance(func.value.value, ast.Name)
            and func.value.value.id == "os"
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and node.args[0].value == _DEBUG_ENV
        ):
            return True
        if (
            isinstance(func, ast.Attribute)
            and func.attr == "getenv"
            and isinstance(func.value, ast.Name)
            and func.value.id == "os"
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and node.args[0].value == _DEBUG_ENV
        ):
            return True
    return (
        isinstance(node, ast.Subscript)
        and isinstance(node.value, ast.Attribute)
        and node.value.attr == "environ"
        and isinstance(node.value.value, ast.Name)
        and node.value.value.id == "os"
        and isinstance(node.slice, ast.Constant)
        and node.slice.value == _DEBUG_ENV
    )


def _is_traceback_print(node: ast.AST) -> bool:
    """True for a ``traceback.print_exception`` call."""
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "print_exception"
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "traceback"
    )


def _is_error_line_format(node: ast.AST) -> bool:
    """True for an f-string joining ``Error: `` with a type name."""
    if not isinstance(node, ast.JoinedStr):
        return False
    has_prefix = any(
        isinstance(part, ast.Constant)
        and isinstance(part.value, str)
        and _ERROR_PREFIX in part.value
        for part in node.values
    )
    if not has_prefix:
        return False
    return any(
        isinstance(part, ast.FormattedValue)
        and any(isinstance(sub, ast.Attribute) and sub.attr == "__name__" for sub in ast.walk(part))
        for part in node.values
    )


def check_file(path: Path) -> list[str]:
    """Boundary definitions in one file, as ``line: kind`` strings."""
    found: list[str] = []
    tree = ast.parse(path.read_text())
    for node in ast.walk(tree):
        if _is_debug_env_read(node):
            found.append(f"{node.lineno}: DATAPRUNE_DEBUG read")
        elif _is_traceback_print(node):
            found.append(f"{node.lineno}: traceback print")
        elif _is_error_line_format(node):
            found.append(f"{node.lineno}: Error: line format")
    return sorted(found)


def _calls_report(path: Path) -> bool:
    """True when the file calls ``report_unexpected_error``."""
    tree = ast.parse(path.read_text())
    return any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "report_unexpected_error"
        for node in ast.walk(tree)
    )


def test_only_boundary_defines_the_unexpected_error_path() -> None:
    offenders: dict[str, list[str]] = {}
    for path in sorted(CLI_ROOT.rglob("*.py")):
        if path == BOUNDARY:
            continue
        found = check_file(path)
        if found:
            offenders[str(path.relative_to(REPO_ROOT))] = found
    assert not offenders, (
        "only boundary.py may define the unexpected-error line or the "
        f"DATAPRUNE_DEBUG traceback print: {offenders}"
    )


def test_app_reaches_the_path_only_through_report() -> None:
    assert check_file(APP) == [], "app.py must not define the Error: line itself"
    assert _calls_report(APP), "app.py must report unexpected errors via report_unexpected_error"


def test_boundary_still_defines_the_path() -> None:
    found = check_file(BOUNDARY)
    kinds = {entry.split(": ", 1)[1] for entry in found}
    assert kinds == {"DATAPRUNE_DEBUG read", "traceback print", "Error: line format"}, found


def test_guard_flags_each_pattern(tmp_path: Path) -> None:
    probe = tmp_path / "probe.py"
    probe.write_text(
        "import os\n"
        "import traceback\n"
        "debug = os.environ.get('DATAPRUNE_DEBUG', '')\n"
        "traceback.print_exception(type(exc), exc, exc.__traceback__)\n"
        'line = f"Error: {type(exc).__name__}: {exc}"\n'
    )
    kinds = {entry.split(": ", 1)[1] for entry in check_file(probe)}
    assert kinds == {"DATAPRUNE_DEBUG read", "traceback print", "Error: line format"}


def test_guard_ignores_mentions_and_other_errors(tmp_path: Path) -> None:
    probe = tmp_path / "probe.py"
    probe.write_text(
        '"""Mentions DATAPRUNE_DEBUG and Error: without defining them."""\n'
        "NOTE = 'set DATAPRUNE_DEBUG for a traceback'\n"
        "line = 'Error: something failed'\n"
        'other = f"Error: {code}"\n'
    )
    assert check_file(probe) == []
