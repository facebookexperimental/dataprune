# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Guard: no exact expectation is read from the clock after a CLI run.

A test that invokes the CLI and then computes a today-relative
expected value fails whenever a day boundary falls between the
product's clock read and the test's: the two sides name different
days. This guard flags that one shape in a test function: an
``assert`` comparing with ``==``, ``!=``, ``in`` or ``not in``,
with a today-relative call (``date.today()``, ``datetime.now()`` or
``utcnow()``, a ``default_*_expiry()``, under the import aliases in
the same file) on a side, where a CLI invocation (``.invoke(`` or a
subprocess helper) appears earlier in the same function, and the
function takes neither ``frozen_clock`` nor ``fixed_clock``.

Pinning is the fix: the fixture pins every product module at one
instant, and the expectation is derived from that instant (or read
through a product binding, as ``default_reject_expiry()`` is), so
both sides share a day. An inline ``# day-boundary: <reason>`` with
a non-empty reason exempts a statement whose comparison cannot
split, for example one against a value the run itself returned.

The check is a tripwire for the exact shape, not a clock audit: a
today-relative value bound to a name before the assertion, an age
seeded from today, or two runs compared with each other are not
visible here and stay with review.
"""

from __future__ import annotations

import ast
import io
import re
import tokenize
from dataclasses import dataclass, field
from pathlib import Path

from helpers import TESTS_DIR

_PINNED = {"frozen_clock", "fixed_clock"}
_EXACT = (ast.Eq, ast.NotEq, ast.In, ast.NotIn)
_DEFAULT_EXPIRY = re.compile(r"default_\w*_expiry")
_EXEMPTION = re.compile(r"#\s*day-boundary:\s*\S")
_SUBPROCESS_CALLS = {"run", "Popen", "check_output", "check_call", "call"}
_ADVICE = (
    "take frozen_clock or fixed_clock and derive the expectation from the pinned "
    "instant, or mark the statement '# day-boundary: <reason>'"
)


@dataclass
class _Names:
    """The clock and invocation spellings one file's imports bind."""

    dates: set[str] = field(default_factory=lambda: {"date"})
    datetimes: set[str] = field(default_factory=lambda: {"datetime"})
    expiries: set[str] = field(default_factory=set)
    subprocesses: set[str] = field(default_factory=lambda: {"subprocess"})
    helpers: set[str] = field(default_factory=lambda: {"run_subprocess", "run_subprocess_pty"})


def _names(tree: ast.Module) -> _Names:
    """Clock and invocation names, following the imports in one file."""
    names = _Names()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "subprocess":
                    names.subprocesses.add(alias.asname or alias.name)
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                bound = alias.asname or alias.name
                if node.module == "datetime" and alias.name == "date":
                    names.dates.add(bound)
                elif node.module == "datetime" and alias.name == "datetime":
                    names.datetimes.add(bound)
                elif (node.module == "subprocess" and alias.name in _SUBPROCESS_CALLS) or (
                    alias.name in ("run_subprocess", "run_subprocess_pty")
                ):
                    names.helpers.add(bound)
                elif _DEFAULT_EXPIRY.fullmatch(alias.name):
                    names.expiries.add(bound)
    return names


def _is_clock_class(node: ast.expr, bound: set[str], attribute: str) -> bool:
    """Whether a call's owner names a clock class, bare or as a module attribute."""
    if isinstance(node, ast.Name):
        return node.id in bound
    return isinstance(node, ast.Attribute) and node.attr == attribute


def _today_relative(node: ast.Call, names: _Names) -> str | None:
    """The today-relative call ``node`` makes, or None when it makes none."""
    func = node.func
    if isinstance(func, ast.Name):
        if func.id in names.expiries or _DEFAULT_EXPIRY.fullmatch(func.id):
            return f"{func.id}()"
        return None
    if not isinstance(func, ast.Attribute):
        return None
    if _DEFAULT_EXPIRY.fullmatch(func.attr):
        return f"{func.attr}()"
    if func.attr == "today" and (
        _is_clock_class(func.value, names.dates, "date")
        or _is_clock_class(func.value, names.datetimes, "datetime")
    ):
        return "date.today()"
    if func.attr in ("now", "utcnow") and _is_clock_class(func.value, names.datetimes, "datetime"):
        return f"datetime.{func.attr}()"
    return None


def _is_invocation(node: ast.Call, names: _Names) -> bool:
    """Whether a call invokes the CLI, in process or in a subprocess."""
    func = node.func
    if isinstance(func, ast.Name):
        return func.id in names.helpers
    if not isinstance(func, ast.Attribute):
        return False
    if func.attr == "invoke":
        return True
    return (
        isinstance(func.value, ast.Name)
        and func.value.id in names.subprocesses
        and func.attr in _SUBPROCESS_CALLS
    )


def _comments(source: str) -> dict[int, str]:
    """Comment text by line, so a string literal cannot exempt a statement."""
    found = {}
    for token in tokenize.tokenize(io.BytesIO(source.encode("utf-8")).readline):
        if token.type == tokenize.COMMENT:
            found[token.start[0]] = token.string
    return found


def _parameters(node: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
    """Every parameter name a function takes."""
    args = node.args
    bound = {arg.arg for arg in (*args.posonlyargs, *args.args, *args.kwonlyargs)}
    if args.vararg is not None:
        bound.add(args.vararg.arg)
    if args.kwarg is not None:
        bound.add(args.kwarg.arg)
    return bound


def _exact_clock_calls(statement: ast.Assert, names: _Names) -> list[tuple[ast.Call, str]]:
    """Today-relative calls on a side of an exact comparison in one assertion."""
    found = []
    for node in ast.walk(statement):
        if not isinstance(node, ast.Compare):
            continue
        operands = [node.left, *node.comparators]
        for operator, left, right in zip(node.ops, operands[:-1], operands[1:], strict=True):
            if not isinstance(operator, _EXACT):
                continue
            for side in (left, right):
                for call in ast.walk(side):
                    if isinstance(call, ast.Call) and (label := _today_relative(call, names)):
                        found.append((call, label))
    return found


def _problems(path: Path, label: str) -> list[str]:
    """Day-boundary sites in one file, labelled as ``label``."""
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    names = _names(tree)
    comments = _comments(source)
    problems = []
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if not node.name.startswith("test_") or _parameters(node) & _PINNED:
            continue
        invocations = [
            (call.lineno, call.col_offset)
            for call in ast.walk(node)
            if isinstance(call, ast.Call) and _is_invocation(call, names)
        ]
        if not invocations:
            continue
        first = min(invocations)
        for statement in ast.walk(node):
            if not isinstance(statement, ast.Assert):
                continue
            lines = range(statement.lineno, (statement.end_lineno or statement.lineno) + 1)
            if any(_EXEMPTION.search(comments.get(line, "")) for line in lines):
                continue
            for call, clock in _exact_clock_calls(statement, names):
                if first < (call.lineno, call.col_offset):
                    problems.append(
                        f"{label}:{call.lineno}: {node.name}: {clock} is read after a CLI "
                        f"invocation, in an exact comparison, with no pinned clock; {_ADVICE}"
                    )
    return problems


def check_file(path: Path) -> list[str]:
    """Day-boundary sites in one file, as ``name:line: detail`` lines."""
    return _problems(path, path.name)


def check_tree(tests_dir: Path) -> list[str]:
    """Day-boundary sites under one tests tree."""
    problems = []
    for path in sorted(tests_dir.rglob("*.py")):
        label = path.relative_to(tests_dir.parent).as_posix()
        problems += _problems(path, label)
    return problems


def test_no_exact_expectation_is_read_from_the_clock_after_a_cli_run() -> None:
    """Every Python file under tests/ must pass the day-boundary guard."""
    assert check_tree(TESTS_DIR) == []


def _write_source(tmp_path: Path, source: str) -> Path:
    sample = tmp_path / "test_sample.py"
    sample.write_text(source, encoding="utf-8")
    return sample


def test_guard_flags_a_clock_read_after_an_invocation(tmp_path: Path) -> None:
    source = _write_source(
        tmp_path,
        "import subprocess\n"
        "from datetime import date as day, datetime as moment\n"
        "\n"
        "from dataprune.core.recommendations import default_reject_expiry as snooze_expiry\n"
        "\n"
        "\n"
        "def test_snooze(runner):\n"
        "    out = runner.invoke(cli, ['reject'])\n"
        "    assert f'expires_at={snooze_expiry()}' in out.output\n"
        "\n"
        "\n"
        "def test_aliases(runner):\n"
        "    out = runner.invoke(cli, ['scan'])\n"
        "    assert out.day == day.today()\n"
        "\n"
        "\n"
        "def test_subprocess():\n"
        "    out = subprocess.run(['dataprune', 'scan'])\n"
        "    assert moment.now().date().isoformat() not in out.stdout\n"
        "\n"
        "\n"
        "def test_helper():\n"
        "    out = run_subprocess(['scan'], cwd)\n"
        "    assert out.day != product.date.today()\n"
        "\n"
        "\n"
        "def test_empty_reason(runner):\n"
        "    out = runner.invoke(cli, ['scan'])\n"
        "    assert out.day == day.today()  # day-boundary:\n",
    )
    problems = check_file(source)
    assert [problem.split(": ")[1] for problem in problems] == [
        "test_snooze",
        "test_aliases",
        "test_subprocess",
        "test_helper",
        "test_empty_reason",
    ]
    assert "snooze_expiry()" in problems[0]
    assert "frozen_clock" in problems[0]


def test_guard_accepts_pinned_ordered_and_exempted_forms(tmp_path: Path) -> None:
    source = _write_source(
        tmp_path,
        "from datetime import date, datetime, timedelta\n"
        "\n"
        "\n"
        "def test_frozen(runner, frozen_clock):\n"
        "    out = runner.invoke(cli, ['reject'])\n"
        "    assert f'expires_at={default_reject_expiry()}' in out.output\n"
        "\n"
        "\n"
        "def test_fixed(runner, fixed_clock):\n"
        "    out = runner.invoke(cli, ['scan'])\n"
        "    assert out.day == date.today()\n"
        "\n"
        "\n"
        "def test_read_before_the_run(runner):\n"
        "    expected = date.today() + timedelta(days=365)\n"
        "    out = runner.invoke(cli, ['hold', 'add', '--expires-at', expected.isoformat()])\n"
        "    assert expected.isoformat() in out.output\n"
        "\n"
        "\n"
        "def test_ordering(runner):\n"
        "    out = runner.invoke(cli, ['scan'])\n"
        "    assert out.day < date.today() + timedelta(days=200)\n"
        "\n"
        "\n"
        "def test_no_invocation():\n"
        "    assert parse(date.today().isoformat()) == date.today()\n"
        "\n"
        "\n"
        "def test_clock_before_the_run(runner):\n"
        "    assert date.today() == date.today()\n"
        "    runner.invoke(cli, ['scan'])\n"
        "\n"
        "\n"
        "def test_exempted(runner):\n"
        "    out = runner.invoke(cli, ['scan'])\n"
        "    assert out.day == date.today()  # day-boundary: the run returns this day\n"
        "\n"
        "\n"
        "def _helper(runner):\n"
        "    out = runner.invoke(cli, ['scan'])\n"
        "    assert out.day == datetime.now().date()\n",
    )
    assert check_file(source) == []
