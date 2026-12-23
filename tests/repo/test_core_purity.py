# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Core code must not print or exit.

"Core" is library code that other code calls: the CLI today, but also tests and synthetic test setups. It must not:

- print or write to stdout/stderr (output belongs to the CLI, and a stray print corrupts piped output such as `emit`);
- exit the process (a caller can't recover from sys.exit; raise an exception and let the CLI choose the exit code).

Checked: every module under dataprune/ except cli/app.py and _entry.py (entry points), cli/ (the CLI layer), and adapters/.

Exception: _output_guard.py wraps the streams itself, so it reads sys.stdout.

If this fails, return a value or raise an exception from core, and do the printing or exiting in cli/app.py or cli/commands/.
"""

from __future__ import annotations

import ast
from pathlib import Path

import layering_table as _table

DATAPRUNE_ROOT = _table.DATAPRUNE_ROOT

_PRINT_ALLOWLIST = set(_table.PRINT_ALLOWLIST)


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
    """Whether a callee prints: bare print, builtins.print, or any .print()."""
    if isinstance(func, ast.Name):
        return func.id == "print"
    return isinstance(func, ast.Attribute) and func.attr == "print"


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
    """Writes to stdout in one source string: print or the sys streams.

    Tracks `sys` aliases (`import sys as s`) and imported streams
    (`from sys import stdout as out`), so `s.stdout.write(...)` and
    `out.write(...)` are flagged like the direct forms.
    """
    violations: list[str] = []
    tree = ast.parse(source, filename=filename)
    sys_names: set[str] = set()
    stream_names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "sys":
                    sys_names.add(alias.asname or alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module == "sys":
            for alias in node.names:
                if alias.name in ("stdout", "stderr"):
                    stream_names.add(alias.asname or alias.name)
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if _is_print_call(node.func):
                violations.append(f"{filename}:{node.lineno} print call")
        elif (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and (
                (node.value.id in sys_names and node.attr in ("stdout", "stderr"))
                or node.value.id in stream_names
            )
        ):
            violations.append(f"{filename}:{node.lineno} sys stream use")
    return violations


def _core_files() -> list[Path]:
    """Every module the core-purity rule covers."""
    files: list[Path] = []
    for fp in sorted(DATAPRUNE_ROOT.rglob("*.py")):
        rel = fp.relative_to(DATAPRUNE_ROOT)
        if str(rel) in (_table.CLI_FILE, _table.ENTRY_FILE):
            continue
        if rel.parts[0] in (_table.CLI_DIR, _table.ADAPTERS_DIR):
            continue
        files.append(fp)
    return files


def _find_forbidden_exits() -> list[str]:
    """Process-exit calls across core, with no allowlist."""
    violations: list[str] = []
    for fp in _core_files():
        violations.extend(
            _find_forbidden_exits_in_source(
                fp.read_text(encoding="utf-8"), str(fp.relative_to(DATAPRUNE_ROOT.parent))
            )
        )
    return violations


def _find_forbidden_output() -> list[str]:
    """Stdout writes across core (excluding the established writers)."""
    violations: list[str] = []
    for fp in _core_files():
        if str(fp.relative_to(DATAPRUNE_ROOT)) in _PRINT_ALLOWLIST:
            continue
        violations.extend(
            _find_forbidden_output_in_source(
                fp.read_text(encoding="utf-8"), str(fp.relative_to(DATAPRUNE_ROOT.parent))
            )
        )
    return violations


def test_core_never_prints_or_exits():
    violations = _find_forbidden_exits() + _find_forbidden_output()
    assert not violations, (
        "Layering violation: core must never print or exit "
        "(print, sys.stdout/stderr, sys.exit, exit, quit, os._exit, SystemExit):\n"
        + "\n".join(violations)
    )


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
        "console.print": 'console.print("x")\n',
        "sys.stdout": 'import sys\nsys.stdout.write("x")\n',
        "sys.stderr": 'import sys\nsys.stderr.write("x")\n',
        "bare sys.stdout": "import sys\nstream = sys.stdout\n",
        "aliased sys.stdout": 'import sys as s\ns.stdout.write("x")\n',
        "imported stdout": 'from sys import stdout as out\nout.write("x")\n',
    }
    for name, source in cases.items():
        assert _find_forbidden_output_in_source(source, "synthetic.py"), f"{name} not flagged"
    innocent = (
        'logger.info("x")\n',
        'console.write("x")\n',
        "stream = sys.argv\n",
        "import sys as s\nargs = s.argv\n",
    )
    for source in innocent:
        assert not _find_forbidden_output_in_source(source, "synthetic.py"), source
