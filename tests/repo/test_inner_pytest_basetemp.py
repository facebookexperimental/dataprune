# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""A test that spawns pytest passes its own temporary root.

An inner ``python -m pytest`` without ``--basetemp`` shares the
default root with every other session of the same user, and two
sessions cleaning that root at once fail each other. Each raw
spawn therefore passes a ``--basetemp`` under the outer test's
``tmp_path``. ``pytester`` sets its own root, so its runs stay
exempt.
"""

from __future__ import annotations

import ast
from collections.abc import Iterator

from helpers import TESTS_DIR

REPO_ROOT = TESTS_DIR.parent


def _constants(node: ast.AST) -> Iterator[str]:
    """String constants under a node, in source order."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        yield node.value
    else:
        for child in ast.iter_child_nodes(node):
            yield from _constants(child)


def _call_constants(call: ast.Call) -> list[str]:
    """String constants in a call's arguments, in source order."""
    values: list[str] = []
    for argument in [*call.args, *(keyword.value for keyword in call.keywords)]:
        values.extend(_constants(argument))
    return values


def _is_pytester_call(call: ast.Call) -> bool:
    """True for a pytester run, which sets its own temporary root."""
    func = call.func
    return isinstance(func, ast.Attribute) and func.attr.startswith("runpytest")


def _is_pytest_main(call: ast.Call) -> bool:
    """True for a ``pytest.main(...)`` call."""
    func = call.func
    return (
        isinstance(func, ast.Attribute)
        and func.attr == "main"
        and isinstance(func.value, ast.Name)
        and func.value.id == "pytest"
    )


def _spawns_pytest(values: list[str]) -> bool:
    """True when the constants spell a raw pytest invocation."""
    pairs = [" ".join(pair) for pair in zip(values, values[1:])]
    return "-mpytest" in values or "-m pytest" in pairs


def _has_basetemp(values: list[str]) -> bool:
    """True when the constants carry a ``--basetemp``."""
    return any(value == "--basetemp" or value.startswith("--basetemp=") for value in values)


def _offending_lines(tree: ast.Module) -> list[int]:
    """Lines of raw pytest spawns without a ``--basetemp``."""
    lines: list[int] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or _is_pytester_call(node):
            continue
        values = _call_constants(node)
        if (_spawns_pytest(values) or _is_pytest_main(node)) and not _has_basetemp(values):
            lines.append(node.lineno)
    return sorted(lines)


def test_inner_pytest_runs_pass_basetemp() -> None:
    offenders: list[str] = []
    for path in sorted(TESTS_DIR.rglob("*.py")):
        lines = _offending_lines(ast.parse(path.read_text(encoding="utf-8")))
        offenders.extend(f"{path.relative_to(REPO_ROOT)}:{line}" for line in lines)
    assert not offenders, (
        "a spawned pytest without --basetemp shares the default temporary root with "
        f"every other session; pass one under tmp_path: {offenders}"
    )


_MISSING_BASETEMP = (
    "import subprocess\n"
    "import sys\n"
    "\n"
    "\n"
    "def test_inner(tmp_path):\n"
    "    subprocess.run(\n"
    "        [sys.executable, '-m', 'pytest', '-q', 'test_x.py'],\n"
    "        cwd='.',\n"
    "    )\n"
)

_WITH_BASETEMP = (
    "import subprocess\n"
    "import sys\n"
    "\n"
    "\n"
    "def test_inner(tmp_path):\n"
    "    subprocess.run(\n"
    "        [sys.executable, '-m', 'pytest', '-q', '--basetemp', str(tmp_path / 'inner')],\n"
    "        cwd='.',\n"
    "    )\n"
)

_WITH_BASETEMP_EQUALS = (
    "import subprocess\n"
    "import sys\n"
    "\n"
    "\n"
    "def test_inner(tmp_path):\n"
    "    subprocess.run(\n"
    "        [sys.executable, '-m', 'pytest', '-q', '--basetemp=/tmp/x'],\n"
    "        cwd='.',\n"
    "    )\n"
)

_PYTESTER_RUN = (
    "def test_sample(pytester):\n"
    "    result = pytester.runpytest_subprocess('-q')\n"
    "    assert result.ret == 0\n"
)

_PYTEST_MAIN_MISSING = (
    "import pytest\n\n\ndef test_inner():\n    pytest.main(['-q', 'test_x.py'])\n"
)

_PYTEST_MAIN_WITH = (
    "import pytest\n"
    "\n"
    "\n"
    "def test_inner(tmp_path):\n"
    "    pytest.main(['-q', '--basetemp=' + str(tmp_path)])\n"
)

_OTHER_MODULE = (
    "import subprocess\n"
    "import sys\n"
    "\n"
    "\n"
    "def test_cli(tmp_path):\n"
    "    subprocess.run([sys.executable, '-m', 'dataprune', 'scan'], cwd='.')\n"
)


def test_rule_flags_a_spawn_without_basetemp() -> None:
    assert _offending_lines(ast.parse(_MISSING_BASETEMP)) == [6]


def test_rule_accepts_a_spawn_with_basetemp() -> None:
    assert _offending_lines(ast.parse(_WITH_BASETEMP)) == []
    assert _offending_lines(ast.parse(_WITH_BASETEMP_EQUALS)) == []


def test_rule_exempts_pytester_runs() -> None:
    assert _offending_lines(ast.parse(_PYTESTER_RUN)) == []


def test_rule_flags_pytest_main_without_basetemp() -> None:
    assert _offending_lines(ast.parse(_PYTEST_MAIN_MISSING)) == [5]
    assert _offending_lines(ast.parse(_PYTEST_MAIN_WITH)) == []


def test_rule_ignores_other_modules() -> None:
    assert _offending_lines(ast.parse(_OTHER_MODULE)) == []
