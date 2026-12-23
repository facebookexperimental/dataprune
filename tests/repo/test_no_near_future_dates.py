# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Guard: a near-future date literal in a test needs a pinned clock.

A hard-coded expiry a few years out passes until the wall clock
passes it, then fails for a reason unrelated to the change under
test. The moved-clock CI job is the primary guard, because it runs
the suite with the clock shifted and catches every spelling,
helpers and module constants included. This check is the fast
half: it catches the common spelling inside a test function,
parametrize decorators included, while the fix is still cheap.

A literal is near-future when it falls after today and its year is
no more than five years past the current year. Past recorded dates
stay allowed, and so do the deliberate far-future sentinels. A
test pins its clock by requesting ``fixed_clock`` or
``frozen_clock``, by passing ``now=`` or ``today=``, or by calling
a same-file helper that passes one of those. A use that only parses,
formats, orders, or does calendar arithmetic on a date, and never
compares it with the wall clock, carries an inline ``# date-literal: parse-only`` marker.

Only ASCII ISO dates count: a string in another digit set is not an
ISO date, and an impossible calendar date cannot lapse. Prose in a
docstring is not a literal.
"""

from __future__ import annotations

import ast
import io
import re
import tokenize
from datetime import date, timedelta
from pathlib import Path

import pytest
from helpers import TESTS_DIR

_WINDOW_YEARS = 5
_MARKER = "date-literal: parse-only"
_CLOCK_FIXTURES = frozenset({"fixed_clock", "frozen_clock"})
_CLOCK_KEYWORDS = frozenset({"now", "today"})
_ISO_DATE = re.compile(r"(?<![0-9])([0-9]{4})-([0-9]{2})-([0-9]{2})(?![0-9])")
_ADVICE = (
    "compute it with _future_expiry/future_iso, pin the clock with "
    "fixed_clock/frozen_clock or now=/today=, or mark a parse-only "
    f"use with # {_MARKER}"
)

_Function = ast.FunctionDef | ast.AsyncFunctionDef


def _marked_lines(source: str) -> set[int]:
    """Lines carrying the marker in a comment, never inside a string."""
    return {
        token.start[0]
        for token in tokenize.generate_tokens(io.StringIO(source).readline)
        if token.type == tokenize.COMMENT and _MARKER in token.string
    }


def _docstring_ids(tree: ast.Module) -> set[int]:
    """Identities of the docstring constants in one module."""
    ids = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Module | _Function | ast.ClassDef) or not node.body:
            continue
        first = node.body[0]
        if (
            isinstance(first, ast.Expr)
            and isinstance(first.value, ast.Constant)
            and isinstance(first.value.value, str)
        ):
            ids.add(id(first.value))
    return ids


def _passes_clock(node: ast.AST) -> bool:
    """True when a call below the node passes ``now=`` or ``today=``."""
    return any(
        keyword.arg in _CLOCK_KEYWORDS
        for child in ast.walk(node)
        if isinstance(child, ast.Call)
        for keyword in child.keywords
    )


def _called_names(node: ast.AST) -> set[str]:
    """Bare names called below the node."""
    return {
        child.func.id
        for child in ast.walk(node)
        if isinstance(child, ast.Call) and isinstance(child.func, ast.Name)
    }


def _pinned_helpers(tree: ast.Module) -> set[str]:
    """Same-file helpers that pin the clock, directly or through a helper.

    Only module-level functions called by bare name count, so a method
    that happens to share a helper's name pins nothing.
    """
    helpers = {
        node.name: node
        for node in tree.body
        if isinstance(node, _Function) and not node.name.startswith("test_")
    }
    pinned = {name for name, node in helpers.items() if _passes_clock(node)}
    while True:
        grown = pinned | {name for name, node in helpers.items() if _called_names(node) & pinned}
        if grown == pinned:
            return pinned
        pinned = grown


def _requests_clock_fixture(test: _Function) -> bool:
    """True when a test takes a clock fixture or names one in usefixtures."""
    arguments = test.args
    names = {arg.arg for arg in arguments.posonlyargs + arguments.args + arguments.kwonlyargs}
    if names & _CLOCK_FIXTURES:
        return True
    for decorator in test.decorator_list:
        for node in ast.walk(decorator):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "usefixtures"
                and any(
                    isinstance(arg, ast.Constant) and arg.value in _CLOCK_FIXTURES
                    for arg in node.args
                )
            ):
                return True
    return False


def _test_functions(node: ast.AST) -> list[_Function]:
    """Test functions at module or class level, outermost only."""
    tests = []
    for child in ast.iter_child_nodes(node):
        if isinstance(child, _Function):
            if child.name.startswith("test_"):
                tests.append(child)
        else:
            tests += _test_functions(child)
    return tests


def _constant_int(node: ast.AST) -> int | None:
    """The integer a constant node holds, or None for anything else."""
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return node.value
    return None


def _call_field(call: ast.Call, index: int, name: str) -> int | None:
    """One constant integer field of a call, positional or by keyword."""
    if len(call.args) > index:
        return _constant_int(call.args[index])
    for keyword in call.keywords:
        if keyword.arg == name:
            return _constant_int(keyword.value)
    return None


def _literals(node: ast.AST) -> list[tuple[date | int, str]]:
    """Date literals one node spells, as a known date or a bare year.

    A ``date()`` or ``datetime()`` call whose month or day is computed
    still spells its year, so the year alone is checked. An impossible
    calendar date spells nothing: it raises, or reads as unparsable,
    on every run date.
    """
    if isinstance(node, ast.Constant) and isinstance(node.value, str | bytes):
        text = node.value.decode("utf-8", "ignore") if isinstance(node.value, bytes) else node.value
        found = []
        for match in _ISO_DATE.finditer(text):
            try:
                found.append((date(*(int(part) for part in match.groups())), match.group(0)))
            except ValueError:
                continue
        return found
    if isinstance(node, ast.Call):
        function = node.func
        name = (
            function.id
            if isinstance(function, ast.Name)
            else function.attr
            if isinstance(function, ast.Attribute)
            else ""
        )
        if name not in ("date", "datetime"):
            return []
        year = _call_field(node, 0, "year")
        if year is None:
            return []
        month = _call_field(node, 1, "month")
        day = _call_field(node, 2, "day")
        if month is None or day is None:
            return [(year, ast.unparse(node))]
        try:
            return [(date(year, month, day), ast.unparse(node))]
        except ValueError:
            return []
    return []


def _near_future(value: date | int, today: date) -> bool:
    """True for a date after today, in a year within the window."""
    year = value.year if isinstance(value, date) else value
    if not today.year <= year <= today.year + _WINDOW_YEARS:
        return False
    return value > today if isinstance(value, date) else True


def _span(node: ast.AST) -> tuple[int, int]:
    """The first and last line a node covers."""
    return node.lineno, node.end_lineno or node.lineno


def _unit_spans(test: _Function) -> list[tuple[int, int]]:
    """Spans a marker can cover: statements, decorators, and defaults.

    The formatter puts a trailing comment on the closing line of a
    statement it wraps, so a marker covers its whole statement, not
    only the line a literal starts on. A decorator is its own span,
    so a marker in the body never covers a parametrize literal.
    """
    spans = []
    for node in ast.walk(test):
        if isinstance(node, ast.stmt):
            spans.append(_span(node))
        if isinstance(node, _Function | ast.ClassDef):
            spans += [_span(decorator) for decorator in node.decorator_list]
        if isinstance(node, _Function):
            defaults = node.args.defaults + [d for d in node.args.kw_defaults if d is not None]
            spans += [_span(default) for default in defaults]
    return spans


def _is_marked(node: ast.AST, spans: list[tuple[int, int]], marked: set[int]) -> bool:
    """True when a marker sits in the smallest span holding the node."""
    first, last = _span(node)
    holding = [span for span in spans if span[0] <= first and last <= span[1]]
    start, end = min(holding, key=lambda span: span[1] - span[0]) if holding else (first, last)
    return bool(marked & set(range(start, end + 1)))


def check_source(source: str, today: date, label: str = "<test>") -> list[str]:
    """Near-future date problems in one module, as ``label:line: detail``."""
    tree = ast.parse(source)
    marked = _marked_lines(source)
    docstrings = _docstring_ids(tree)
    pinned = _pinned_helpers(tree)
    problems: list[tuple[int, str]] = []
    for test in _test_functions(tree):
        if _requests_clock_fixture(test) or _passes_clock(test) or _called_names(test) & pinned:
            continue
        spans = _unit_spans(test)
        for node in ast.walk(test):
            if id(node) in docstrings:
                continue
            for value, spelling in _literals(node):
                if not _near_future(value, today) or _is_marked(node, spans, marked):
                    continue
                problems.append(
                    (
                        node.lineno,
                        f"{label}:{node.lineno}: near-future date literal "
                        f"{spelling!r} in {test.name}; {_ADVICE}",
                    )
                )
    return [problem for _line, problem in sorted(problems)]


def check_tree(tests_dir: Path, today: date) -> list[str]:
    """Near-future date problems under one tests tree."""
    problems = []
    for path in sorted(tests_dir.rglob("*.py")):
        label = path.relative_to(tests_dir.parent).as_posix()
        problems += check_source(path.read_text(encoding="utf-8"), today, label)
    return problems


def test_tree_has_no_unmarked_near_future_dates() -> None:
    """Every test in the tree pins its clock, computes, or marks the date."""
    assert check_tree(TESTS_DIR, date.today()) == []


# A fixed "today" for the synthetic modules below. Their dates are
# built from it, so this file spells no near-future literal itself,
# whatever the wall clock says when it runs.
_TODAY = date(2030, 6, 15)
_NEAR = (_TODAY + timedelta(days=1)).isoformat()


def _synthetic(body: str, arguments: str = "") -> str:
    """One synthetic test function holding the given statement."""
    return f"def test_synthetic({arguments}):\n    {body}\n"


@pytest.mark.parametrize(
    "body",
    [
        f'value = "{_NEAR}"',
        f'value = "expires={_NEAR}T12:00:00Z"',
        f'value = b"{_NEAR}"',
        f"value = date({_TODAY.year + 1}, 1, 1)",
        f"value = datetime({_TODAY.year + 1}, 1, 1, 12, 0)",
        f"value = dt.date(year={_TODAY.year + 1}, month=1, day=1)",
        f"value = date({_TODAY.year + 1}, month, day)",
    ],
)
def test_near_future_literal_without_a_clock_is_flagged(body: str) -> None:
    problems = check_source(_synthetic(body), _TODAY)
    assert len(problems) == 1, problems
    assert "near-future date literal" in problems[0]
    assert "test_synthetic" in problems[0]


def test_parametrize_decorator_literal_is_flagged() -> None:
    source = (
        f'@pytest.mark.parametrize("value", ["{_NEAR}"])\n'
        "def test_synthetic(value):\n"
        "    assert value\n"
    )
    assert len(check_source(source, _TODAY)) == 1


@pytest.mark.parametrize(
    "source",
    [
        _synthetic(f'value = "{_NEAR}"  # {_MARKER}'),
        _synthetic(f'value = "{_NEAR}"', "fixed_clock"),
        _synthetic(f'value = "{_NEAR}"', "frozen_clock"),
        _synthetic(f'run("{_NEAR}", now=instant)'),
        _synthetic(f'run("{_NEAR}", today=day)'),
        '@pytest.mark.usefixtures("fixed_clock")\n' + _synthetic(f'value = "{_NEAR}"'),
        "def _run(value):\n    return run(value, today=DAY)\n\n\n" + _synthetic(f'_run("{_NEAR}")'),
    ],
)
def test_marked_or_clock_pinned_literal_is_accepted(source: str) -> None:
    assert check_source(source, _TODAY) == []


def test_marker_covers_a_wrapped_statement_and_no_other() -> None:
    wrapped = (
        "def test_synthetic():\n"
        f'    assert parse("{_NEAR}") == parse(\n'
        f'        "{_NEAR}"\n'
        f"    )  # {_MARKER}\n"
    )
    assert check_source(wrapped, _TODAY) == []
    other = wrapped + f'    value = "{_NEAR}"\n'
    assert len(check_source(other, _TODAY)) == 1


def test_marker_inside_a_string_marks_nothing() -> None:
    assert len(check_source(_synthetic(f'value = "{_NEAR} # {_MARKER}"'), _TODAY)) == 1


def test_window_covers_after_today_through_the_fifth_year() -> None:
    last = date(_TODAY.year + _WINDOW_YEARS, 12, 31)
    for value in (_TODAY + timedelta(days=1), last):
        assert len(check_source(_synthetic(f'value = "{value.isoformat()}"'), _TODAY)) == 1
    for value in (_TODAY - timedelta(days=1), _TODAY, last + timedelta(days=1)):
        assert check_source(_synthetic(f'value = "{value.isoformat()}"'), _TODAY) == []


def test_docstrings_impossible_and_non_ascii_dates_are_not_literals() -> None:
    source = (
        "def test_synthetic():\n"
        f'    """A hold through {_NEAR}."""\n'
        f'    impossible = "{_TODAY.year + 1}-02-30"\n'
        '    other_digits = "٢٠٣١-١٢-٣١"\n'
        "    assert impossible and other_digits\n"
    )
    assert check_source(source, _TODAY) == []
