# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Strict outcomes: command tests state the code and the reason.

Three rules, each with a baseline of the sites that stand:

1. No ``"Traceback" not in X`` where ``X`` comes from an in-process
   CLI result. The strict runner already fails on a crash, and the
   absence check also passes when the command stops early for
   another reason. Subprocess output, ``capsys``/``capfd`` capture,
   and a replaced stream stay allowed: there a traceback is how a
   crash would really appear.
2. A test that invokes the CLI and checks no outcome at all fails.
   An outcome is an exit-code check, one of the helpers in
   ``tests/outcomes.py``, ``expect_exception=``, an invocation
   expected to raise, ``subprocess`` with ``check=True``, or a local
   helper that checks the result passed to it. A setup helper that
   checks its own invocation does not count for the test's command.
3. No discarded code from ``run_subprocess`` or its pseudo-terminal
   twin: ``_, out, err = ...`` hides an early exit behind clean text.

Names alone misclassify this tree, so the scan follows values through
one file: assignments, tuple unpacking, derived strings, containers,
local wrapper returns, and helper parameters inferred from their call
sites. The shared harness and helpers are known across files; a value
whose origin cannot be proven is not flagged. An invocation is a
runner ``.invoke``, the shared subprocess harness, a child process
that plainly runs this CLI, or a local wrapper around one of those
that checks nothing itself.

Baselines are data files beside this one, keyed by
``path::function`` with a count, never by line number. A new site or
a higher count fails, and so does a stale entry, so each list only
shrinks and a change that clears sites shows one-line removals.
"""

from __future__ import annotations

import ast
from collections import Counter
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

import pytest
from helpers import TESTS_DIR

_CLI_RESULT = "cli-result"
_CLI_TEXT = "cli-text"
_CLI_CODE = "cli-code"
_CHILD_RESULT = "child-result"
_CHILD_TEXT = "child-text"
_CHILD_CODE = "child-code"
_CAPTURED_RESULT = "captured-result"
_CAPTURED_TEXT = "captured-text"
_RESULTS = {_CLI_RESULT, _CHILD_RESULT}
_CODES = {_CLI_CODE, _CHILD_CODE}
_HELPERS = {"outcomes.assert_ok", "outcomes.assert_refused", "outcomes.assert_usage_error"}
_RUNNERS = {
    "output_safety_harness.run_subprocess",
    "output_safety_harness.run_subprocess_pty",
}
_TOKENS = ("invoke", "subprocess", "Traceback")

RULES = {
    "in_process_traceback": (
        "strict_outcomes_in_process_traceback.txt",
        "use assert_ok, assert_refused, or assert_usage_error from outcomes "
        "instead of a Traceback absence check",
    ),
    "missing_outcome": (
        "strict_outcomes_missing_outcome.txt",
        "check the exit code, or use assert_ok, assert_refused, or "
        "assert_usage_error from outcomes",
    ),
    "discarded_code": (
        "strict_outcomes_discarded_code.txt",
        "name the subprocess code and check it, or pass the result to "
        "assert_ok, assert_refused, or assert_usage_error from outcomes",
    ),
}


@dataclass(frozen=True)
class _Value:
    """Where a value came from, plus its tuple parts when they are known."""

    origins: frozenset[str] = frozenset()
    items: tuple[_Value, ...] | None = None


_EMPTY = _Value()


def _value(*origins: str, items: tuple[_Value, ...] | None = None) -> _Value:
    return _Value(frozenset(origins), items)


def _union(values) -> _Value:
    values = list(values)
    if not values:
        return _EMPTY
    return _Value(frozenset().union(*(value.origins for value in values)))


def _merge(one: _Value, other: _Value) -> _Value:
    items = None
    if one.items is not None and other.items is not None and len(one.items) == len(other.items):
        items = tuple(_merge(a, b) for a, b in zip(one.items, other.items, strict=True))
    elif one.items is not None and not other.origins:
        items = one.items
    elif other.items is not None and not one.origins:
        items = other.items
    return _Value(one.origins | other.origins, items)


def _without_params(value: _Value) -> _Value:
    """A value crossing a function boundary, without parameter marks."""
    return _Value(
        frozenset(origin for origin in value.origins if not origin.startswith("param:")),
        tuple(_without_params(item) for item in value.items) if value.items else None,
    )


def _param_marks(value: _Value) -> frozenset[str]:
    return frozenset(origin for origin in value.origins if origin.startswith("param:"))


@dataclass
class _Function:
    qualname: str
    node: ast.FunctionDef | ast.AsyncFunctionDef | None
    owner: str | None = None
    parent: str | None = None
    params: list[str] = field(default_factory=list)
    env: dict[str, _Value] = field(default_factory=dict)
    returned: _Value = _EMPTY
    invokes: bool = False
    unchecked: bool = False
    checks: bool = False
    checked_params: set[str] = field(default_factory=set)
    nodes: list[ast.AST] = field(default_factory=list)
    raises_ids: set[int] = field(default_factory=set)

    @property
    def name(self) -> str:
        return self.qualname.rsplit(".", 1)[-1]


def _own_nodes(body: list[ast.stmt]) -> list[ast.AST]:
    """Nodes in one body, lambda bodies included, nested definitions left out."""
    out: list[ast.AST] = []
    stack: list[ast.AST] = list(body)
    while stack:
        node = stack.pop()
        out.append(node)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        stack.extend(ast.iter_child_nodes(node))
    return out


class _File:
    """Value origins and invocation summaries for one test file."""

    def __init__(self, source: str) -> None:
        self.tree = ast.parse(source)
        self.imports: dict[str, str] = {}
        for node in ast.walk(self.tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.imports[alias.asname or alias.name.split(".")[0]] = (
                        alias.name if alias.asname else alias.name.split(".")[0]
                    )
            elif isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    module = node.module or ""
                    self.imports[alias.asname or alias.name] = (
                        f"{module}.{alias.name}" if module else alias.name
                    )
        self.functions: dict[str, _Function] = {}
        module = _Function("<module>", None)
        module.nodes = _own_nodes(self.tree.body)
        self.functions["<module>"] = module
        self._collect(self.tree, "", None, None)
        self._by_name: dict[str, list[_Function]] = {}
        for function in self.functions.values():
            self._by_name.setdefault(function.name, []).append(function)
            if function.node is not None:
                function.nodes = _own_nodes(function.node.body)
                args = function.node.args
                function.params = [
                    arg.arg for arg in args.posonlyargs + args.args + args.kwonlyargs
                ]
                if args.vararg:
                    function.params.append(args.vararg.arg)
                if args.kwarg:
                    function.params.append(args.kwarg.arg)
                for param in function.params:
                    function.env[param] = _value(f"param:{function.qualname}:{param}")
            function.raises_ids = self._raises_ids(function)
        self._resolved: dict[int, _Function | None] = {}
        self._iterate()

    def _collect(self, node: ast.AST, prefix: str, owner: str | None, parent: str | None) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.ClassDef):
                qualname = prefix + child.name
                self._collect(child, qualname + ".", qualname, parent)
            elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                qualname = prefix + child.name
                self.functions[qualname] = _Function(qualname, child, owner, parent)
                self._collect(child, qualname + ".", None, qualname)
            else:
                self._collect(child, prefix, owner, parent)

    def _raises_ids(self, function: _Function) -> set[int]:
        ids: set[int] = set()
        for node in function.nodes:
            if isinstance(node, ast.With) and any(
                isinstance(item.context_expr, ast.Call)
                and self._canonical(item.context_expr.func) == "pytest.raises"
                for item in node.items
            ):
                ids |= {id(item) for item in _own_nodes(node.body)}
        return ids

    def _canonical(self, node: ast.expr) -> str:
        """A called name through this file's imports, aliases included."""
        if isinstance(node, ast.Name):
            return self.imports.get(node.id, node.id)
        if isinstance(node, ast.Attribute):
            base = self._canonical(node.value)
            return f"{base}.{node.attr}" if base else node.attr
        return ""

    def _resolve(self, function: _Function, call: ast.Call) -> _Function | None:
        """The local function a call names, when one plainly fits."""
        if id(call) in self._resolved:
            return self._resolved[id(call)]
        resolved = self._resolve_uncached(function, call)
        self._resolved[id(call)] = resolved
        return resolved

    def _resolve_uncached(self, function: _Function, call: ast.Call) -> _Function | None:
        func = call.func
        if isinstance(func, ast.Name):
            if func.id in self.imports:
                return None
            candidates = [item for item in self._by_name.get(func.id, []) if item.owner is None]
        elif isinstance(func, ast.Attribute):
            if func.attr == "invoke":
                return None
            candidates = [
                item for item in self._by_name.get(func.attr, []) if item.owner is not None
            ]
            if isinstance(func.value, ast.Name) and func.value.id in ("self", "cls"):
                own = [item for item in candidates if item.owner == function.owner]
                candidates = own or candidates
            elif len(candidates) != 1:
                # store.get and its kin name no one local method.
                return None
        else:
            return None
        if not candidates:
            return None

        def score(item: _Function) -> int:
            if item.parent == function.qualname:
                return 0
            if item.qualname == item.name:
                return 1
            if item.parent is not None and item.parent == function.parent:
                return 2
            return 3

        return sorted(candidates, key=lambda item: (score(item), item.qualname))[0]

    def _lookup(self, function: _Function, name: str) -> _Value:
        current: _Function | None = function
        while current is not None:
            if name in current.env:
                return current.env[name]
            current = self.functions.get(current.parent) if current.parent else None
        return self.functions["<module>"].env.get(name, _EMPTY)

    def _value_of(self, function: _Function, node: ast.expr | None) -> _Value:
        if node is None or isinstance(node, (ast.Constant, ast.Lambda)):
            return _EMPTY
        if isinstance(node, ast.Name):
            return self._lookup(function, node.id)
        if isinstance(node, (ast.Tuple, ast.List)):
            items = tuple(self._value_of(function, item) for item in node.elts)
            return _Value(_union(items).origins, items)
        if isinstance(node, ast.Set):
            return _union(self._value_of(function, item) for item in node.elts)
        if isinstance(node, ast.Dict):
            return _union(
                self._value_of(function, item) for item in node.keys + node.values if item
            )
        if isinstance(node, ast.Attribute):
            return self._attribute(function, node)
        if isinstance(node, ast.Subscript):
            base = self._value_of(function, node.value)
            if (
                base.items
                and isinstance(node.slice, ast.Constant)
                and isinstance(node.slice.value, int)
            ):
                try:
                    item = base.items[node.slice.value]
                except IndexError:
                    pass
                else:
                    return _Value(item.origins | _param_marks(base), item.items)
            return _Value(base.origins)
        if isinstance(node, ast.Call):
            return self._call_value(function, node)
        if isinstance(node, ast.NamedExpr):
            return self._value_of(function, node.value)
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp)):
            return _union(
                [self._value_of(function, node.elt)]
                + [self._value_of(function, item.iter) for item in node.generators]
            )
        if isinstance(node, ast.DictComp):
            return _union(
                [self._value_of(function, node.key), self._value_of(function, node.value)]
                + [self._value_of(function, item.iter) for item in node.generators]
            )
        # Operators, f-strings, compares, await, starred values: a derived
        # value keeps the origins it was derived from.
        return _union(
            self._value_of(function, child)
            for child in ast.iter_child_nodes(node)
            if isinstance(child, ast.expr)
        )

    def _attribute(self, function: _Function, node: ast.Attribute) -> _Value:
        base = self._value_of(function, node.value)
        origins = base.origins
        out: set[str] = set()
        if node.attr == "exit_code" and origins & {_CLI_RESULT, _CLI_CODE}:
            out.add(_CLI_CODE)
        elif node.attr in ("returncode", "code") and origins & {_CHILD_RESULT, _CHILD_CODE}:
            out.add(_CHILD_CODE)
        elif node.attr in ("stdout", "stderr", "output"):
            if origins & {_CLI_RESULT, _CLI_TEXT}:
                out.add(_CLI_TEXT)
            if origins & {_CHILD_RESULT, _CHILD_TEXT}:
                out.add(_CHILD_TEXT)
        elif node.attr in ("out", "err"):
            if origins & {_CHILD_RESULT, _CHILD_TEXT}:
                out.add(_CHILD_TEXT)
            if origins & {_CAPTURED_RESULT, _CAPTURED_TEXT}:
                out.add(_CAPTURED_TEXT)
        else:
            return _EMPTY
        return _Value(frozenset(out) | _param_marks(base)) if out else _EMPTY

    def _call_value(self, function: _Function, node: ast.Call) -> _Value:
        func = node.func
        canonical = self._canonical(func)
        if isinstance(func, ast.Attribute) and func.attr == "invoke":
            return _value(_CLI_RESULT)
        if canonical == "output_safety_harness.run_subprocess":
            return _value(
                _CHILD_RESULT, items=(_value(_CHILD_CODE), _value(_CHILD_TEXT), _value(_CHILD_TEXT))
            )
        if canonical == "output_safety_harness.run_subprocess_pty":
            return _value(_CHILD_RESULT, items=(_value(_CHILD_CODE), _value(_CHILD_TEXT)))
        if canonical == "output_safety_harness.cli_captured" and node.args:
            origins = self._value_of(function, node.args[0]).origins
            if origins & {_CLI_RESULT, _CLI_TEXT}:
                text = _CLI_TEXT
            elif origins & {_CHILD_RESULT, _CHILD_TEXT}:
                text = _CHILD_TEXT
            else:
                return _EMPTY
            return _value(text, items=(_value(text), _value(text)))
        if canonical in ("subprocess.run", "subprocess.Popen"):
            return _value(_CHILD_RESULT)
        if canonical == "subprocess.check_output":
            return _value(_CHILD_TEXT)
        if canonical in ("io.StringIO", "io.BytesIO"):
            return _value(_CAPTURED_TEXT)
        if canonical in _HELPERS:
            return _EMPTY
        if isinstance(func, ast.Attribute):
            base = self._value_of(function, func.value)
            if func.attr == "readouterr":
                return _value(
                    _CAPTURED_RESULT, items=(_value(_CAPTURED_TEXT), _value(_CAPTURED_TEXT))
                )
            if func.attr == "communicate" and _CHILD_RESULT in base.origins:
                return _value(_CHILD_TEXT, items=(_value(_CHILD_TEXT), _value(_CHILD_TEXT)))
            if func.attr in ("wait", "poll") and _CHILD_RESULT in base.origins:
                return _value(_CHILD_CODE)
        local = self._resolve(function, node)
        if local is not None:
            return local.returned
        values = [self._value_of(function, arg) for arg in node.args]
        values += [self._value_of(function, keyword.value) for keyword in node.keywords]
        if isinstance(func, ast.Attribute):
            values.append(self._value_of(function, func.value))
        return _union(values)

    def _bind(self, function: _Function, target: ast.expr, value: _Value) -> None:
        if isinstance(target, ast.Name):
            function.env[target.id] = _merge(function.env.get(target.id, _EMPTY), value)
        elif isinstance(target, ast.Starred):
            self._bind(function, target.value, _Value(value.origins))
        elif isinstance(target, (ast.Tuple, ast.List)):
            starred = [i for i, item in enumerate(target.elts) if isinstance(item, ast.Starred)]
            if value.items is not None and not starred and len(value.items) == len(target.elts):
                for item, part in zip(target.elts, value.items, strict=True):
                    self._bind(
                        function, item, _Value(part.origins | _param_marks(value), part.items)
                    )
            elif value.items is not None and starred:
                index = starred[0]
                tail = len(target.elts) - index - 1
                for item, part in zip(target.elts[:index], value.items[:index], strict=False):
                    self._bind(function, item, part)
                self._bind(
                    function,
                    target.elts[index],
                    _union(value.items[index : len(value.items) - tail or None]),
                )
                if tail:
                    for item, part in zip(
                        target.elts[index + 1 :], value.items[-tail:], strict=False
                    ):
                        self._bind(function, item, part)
            else:
                for item in target.elts:
                    self._bind(function, item, _Value(value.origins))
        elif isinstance(target, (ast.Attribute, ast.Subscript)):
            base: ast.expr = target
            while isinstance(base, (ast.Attribute, ast.Subscript)):
                base = base.value
            if isinstance(base, ast.Name):
                function.env[base.id] = _merge(
                    function.env.get(base.id, _EMPTY), _Value(value.origins)
                )

    def _mapped_args(
        self, function: _Function, call: ast.Call, callee: _Function
    ) -> dict[str, _Value]:
        params = list(callee.params)
        if (
            isinstance(call.func, ast.Attribute)
            and callee.owner
            and params
            and params[0] in ("self", "cls")
        ):
            params = params[1:]
        out = {}
        for param, arg in zip(params, call.args, strict=False):
            if not isinstance(arg, ast.Starred):
                out[param] = self._value_of(function, arg)
        for keyword in call.keywords:
            if keyword.arg in callee.params:
                out[keyword.arg] = self._value_of(function, keyword.value)
        return out

    def _dataflow(self, function: _Function) -> None:
        for node in function.nodes:
            if isinstance(node, ast.Assign):
                value = self._value_of(function, node.value)
                for target in node.targets:
                    self._bind(function, target, value)
            elif isinstance(node, (ast.AnnAssign, ast.AugAssign, ast.NamedExpr)) and node.value:
                self._bind(function, node.target, self._value_of(function, node.value))
            elif isinstance(node, (ast.For, ast.AsyncFor)):
                value = self._value_of(function, node.iter)
                self._bind(
                    function,
                    node.target,
                    _union(value.items) if value.items else _Value(value.origins),
                )
            elif isinstance(node, (ast.With, ast.AsyncWith)):
                for item in node.items:
                    if item.optional_vars:
                        self._bind(
                            function,
                            item.optional_vars,
                            self._value_of(function, item.context_expr),
                        )
            elif isinstance(node, ast.comprehension):
                value = self._value_of(function, node.iter)
                self._bind(
                    function,
                    node.target,
                    _union(value.items) if value.items else _Value(value.origins),
                )
            elif (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr in ("append", "extend", "add", "update", "insert", "put")
            ):
                # A reader thread putting child lines on a queue, a list of
                # exit codes: the container keeps what went into it.
                base: ast.expr = node.func.value
                while isinstance(base, (ast.Attribute, ast.Subscript)):
                    base = base.value
                if isinstance(base, ast.Name):
                    value = _union(
                        [self._value_of(function, arg) for arg in node.args]
                        + [self._value_of(function, item.value) for item in node.keywords]
                    )
                    scope = function
                    while base.id not in scope.env and scope.parent:
                        scope = self.functions[scope.parent]
                    scope.env[base.id] = _merge(scope.env.get(base.id, _EMPTY), value)
        for node in function.nodes:
            if isinstance(node, ast.Call):
                callee = self._resolve(function, node)
                if callee is not None and callee is not function:
                    for param, value in self._mapped_args(function, node, callee).items():
                        callee.env[param] = _merge(
                            callee.env.get(param, _EMPTY), _without_params(value)
                        )
        returned = _EMPTY
        for node in function.nodes:
            if isinstance(node, ast.Return) and node.value:
                returned = _merge(returned, _without_params(self._value_of(function, node.value)))
        function.returned = _merge(function.returned, returned)

    def _invocation(self, node: ast.Call) -> bool:
        """A plain CLI invocation: a runner, the harness, or a child CLI."""
        if isinstance(node.func, ast.Attribute) and node.func.attr == "invoke":
            return True
        canonical = self._canonical(node.func)
        if canonical in _RUNNERS:
            return True
        if canonical in ("subprocess.run", "subprocess.Popen", "subprocess.check_output"):
            if not node.args:
                return False
            words = [
                item.value
                for item in ast.walk(node.args[0])
                if isinstance(item, ast.Constant) and isinstance(item.value, str)
            ]
            return any(
                word == "dataprune" or "dataprune._entry" in word or "-m dataprune" in word
                for word in words
            )
        return False

    def _summary(self, function: _Function) -> None:
        checks = False
        checked: set[str] = set()
        invokes = False
        unchecked = False
        expressions: list[ast.expr] = []
        for node in function.nodes:
            if isinstance(node, ast.Compare):
                expressions.append(node)
            elif isinstance(node, (ast.Assert, ast.If, ast.While, ast.IfExp)):
                expressions.append(node.test)
        for expression in expressions:
            value = self._value_of(function, expression)
            if value.origins & _CODES:
                checks = True
                checked |= {
                    origin.rsplit(":", 1)[1]
                    for origin in value.origins
                    if origin.startswith(f"param:{function.qualname}:")
                }
        for node in function.nodes:
            if not isinstance(node, ast.Call):
                continue
            callee = self._resolve(function, node)
            if self._invocation(node):
                invokes = unchecked = True
                if any(keyword.arg == "expect_exception" for keyword in node.keywords):
                    checks = True
                if self._canonical(node.func) == "subprocess.check_output":
                    checks = True
                if any(
                    keyword.arg == "check"
                    and isinstance(keyword.value, ast.Constant)
                    and keyword.value.value is True
                    for keyword in node.keywords
                ):
                    checks = True
            if callee is not None and callee is not function:
                invokes = invokes or callee.invokes
                unchecked = unchecked or callee.unchecked
            if id(node) in function.raises_ids and (
                self._invocation(node) or (callee is not None and callee.unchecked)
            ):
                checks = True
            if self._canonical(node.func) in _HELPERS and node.args:
                value = self._value_of(function, node.args[0])
                if value.origins & (_RESULTS | _CODES):
                    checks = True
                checked |= {
                    origin.rsplit(":", 1)[1]
                    for origin in value.origins
                    if origin.startswith(f"param:{function.qualname}:")
                }
            if callee is not None and callee is not function:
                for param, value in self._mapped_args(function, node, callee).items():
                    if param in callee.checked_params and value.origins & (_RESULTS | _CODES):
                        checks = True
                        checked |= {
                            origin.rsplit(":", 1)[1]
                            for origin in value.origins
                            if origin.startswith(f"param:{function.qualname}:")
                        }
        function.invokes = function.invokes or invokes
        function.checks = function.checks or checks
        function.checked_params |= checked
        function.unchecked = unchecked and not function.checks

    def _state(self):
        return tuple(
            (
                qualname,
                tuple(sorted(function.env.items())),
                function.returned,
                function.invokes,
                function.unchecked,
                function.checks,
                tuple(sorted(function.checked_params)),
            )
            for qualname, function in sorted(self.functions.items())
        )

    def _iterate(self) -> None:
        # Origins only grow, so this reaches a fixed point; the bound is a
        # backstop, not the stopping rule.
        for _ in range(30):
            old = self._state()
            for function in self.functions.values():
                self._dataflow(function)
            for function in self.functions.values():
                self._summary(function)
            if self._state() == old:
                return
        raise AssertionError("outcome scan did not settle")

    def counts(self) -> dict[str, Counter[str]]:
        out: dict[str, Counter[str]] = {name: Counter() for name in RULES}
        for function in self.functions.values():
            out["in_process_traceback"][function.qualname] += self._traceback_count(function)
            out["discarded_code"][function.qualname] += self._discarded_count(function)
            if function.node is not None and function.name.startswith("test_"):
                out["missing_outcome"][function.qualname] += self._missing_count(function)
        return {
            name: Counter({key: n for key, n in found.items() if n}) for name, found in out.items()
        }

    def _traceback_count(self, function: _Function) -> int:
        count = 0
        for node in function.nodes:
            pairs: list[tuple[ast.expr, ast.expr]] = []
            if isinstance(node, ast.Compare):
                values = [node.left, *node.comparators]
                pairs = [
                    (values[i], values[i + 1])
                    for i, op in enumerate(node.ops)
                    if isinstance(op, ast.NotIn)
                ]
            elif (
                isinstance(node, ast.UnaryOp)
                and isinstance(node.op, ast.Not)
                and isinstance(node.operand, ast.Compare)
            ):
                compare = node.operand
                values = [compare.left, *compare.comparators]
                pairs = [
                    (values[i], values[i + 1])
                    for i, op in enumerate(compare.ops)
                    if isinstance(op, ast.In)
                ]
            for literal, expression in pairs:
                if not (
                    isinstance(literal, ast.Constant) and isinstance(literal.value, (str, bytes))
                ):
                    continue
                word = (
                    literal.value.decode("utf-8", errors="replace")
                    if isinstance(literal.value, bytes)
                    else literal.value
                )
                origins = self._value_of(function, expression).origins
                if word.startswith("Traceback") and origins & {_CLI_TEXT, _CLI_RESULT}:
                    count += 1
        return count

    def _missing_count(self, function: _Function) -> int:
        if function.checks:
            return 0
        count = 0
        for node in function.nodes:
            if not isinstance(node, ast.Call):
                continue
            if self._invocation(node):
                count += 1
            else:
                callee = self._resolve(function, node)
                if callee is not None and callee is not function and callee.unchecked:
                    count += 1
        return count

    def _discarded_count(self, function: _Function) -> int:
        def runner(node: ast.AST) -> bool:
            return isinstance(node, ast.Call) and self._canonical(node.func) in _RUNNERS

        count = 0
        for node in function.nodes:
            if isinstance(node, ast.Assign) and runner(node.value):
                for target in node.targets:
                    if isinstance(target, (ast.Tuple, ast.List)) and target.elts:
                        first = target.elts[0]
                        if (isinstance(first, ast.Name) and first.id == "_") or isinstance(
                            first, ast.Starred
                        ):
                            count += 1
            elif (
                (isinstance(node, ast.Expr) and runner(node.value))
                or (
                    isinstance(node, ast.Attribute)
                    and node.attr in ("out", "err")
                    and runner(node.value)
                )
                or (
                    isinstance(node, ast.Subscript)
                    and runner(node.value)
                    and not (isinstance(node.slice, ast.Constant) and node.slice.value == 0)
                )
            ):
                count += 1
        return count


@cache
def check_tree(tests_dir: Path) -> dict[str, Counter[str]]:
    """Offender counts by rule and ``path::function``, for the tests that ship."""
    root = tests_dir.parent
    out: dict[str, Counter[str]] = {name: Counter() for name in RULES}
    for path in sorted(tests_dir.rglob("*.py")):
        relative = path.relative_to(root).as_posix()
        source = path.read_text(encoding="utf-8")
        if not any(token in source for token in _TOKENS):
            continue
        for name, found in _File(source).counts().items():
            for qualname, count in found.items():
                out[name][f"{relative}::{qualname}"] += count
    return out


def load_baseline(path: Path) -> Counter[str]:
    """A baseline data file: sorted ``path::function count`` lines.

    Raises:
        ValueError: A line is malformed, a key repeats, or the entries
            are not sorted.
    """
    entries: list[tuple[str, int]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        key, separator, count = stripped.rpartition(" ")
        if not separator or "::" not in key or not count.isdigit() or int(count) < 1:
            raise ValueError(f"{path.name}: malformed baseline line {line!r}")
        entries.append((key, int(count)))
    keys = [key for key, _count in entries]
    if keys != sorted(keys):
        raise ValueError(f"{path.name}: baseline entries are not sorted")
    if len(set(keys)) != len(keys):
        raise ValueError(f"{path.name}: baseline key repeats")
    return Counter(dict(entries))


def baseline_problems(rule: str, actual: Counter[str], expected: Counter[str]) -> list[str]:
    """New, grown, and stale sites against one baseline, with the fix named."""
    advice = RULES[rule][1]
    problems = []
    for key in sorted(set(actual) | set(expected)):
        found, listed = actual.get(key, 0), expected.get(key, 0)
        if found > listed and not listed:
            problems.append(f"{key}: {found} site(s), none in the baseline; {advice}")
        elif found > listed:
            problems.append(f"{key}: {found} site(s), baseline lists {listed}; {advice}")
        elif found < listed:
            problems.append(
                f"{key}: {found} site(s), baseline lists {listed}; "
                "lower or remove this entry, so the baseline only shrinks"
            )
    return problems


def test_the_tree_matches_its_baselines() -> None:
    """No new site, no grown count, and no stale entry, rule by rule.

    One test, so the tree scans once however the suite is split.
    """
    found = check_tree(TESTS_DIR)
    for rule in sorted(RULES):
        baseline = load_baseline(Path(__file__).parent / RULES[rule][0])
        assert baseline_problems(rule, found[rule], baseline) == [], rule


def _tree(tmp_path: Path, source: str) -> dict[str, Counter[str]]:
    tests = tmp_path / "tests"
    tests.mkdir()
    (tests / "test_sample.py").write_text(source, encoding="utf-8")
    return check_tree(tests)


def test_traceback_rule_flags_in_process_values(tmp_path: Path) -> None:
    found = _tree(
        tmp_path,
        "from output_safety_harness import cli_captured\n"
        "\n"
        "\n"
        "def _scan(cli_runner):\n"
        "    return cli_runner.invoke(cli, ['scan'])\n"
        "\n"
        "\n"
        "def _assert_clean(result):\n"
        "    assert result.exit_code == 1\n"
        "    assert 'Traceback' not in result.stderr\n"
        "\n"
        "\n"
        "def test_sample(cli_runner):\n"
        "    result = _scan(cli_runner)\n"
        "    _assert_clean(result)\n"
        "    out, err = cli_captured(result)\n"
        "    flat = ' '.join((out + err).split())\n"
        "    assert 'Traceback' not in flat\n"
        "    assert not ('Traceback (most recent call last)' in result.stderr)\n",
    )
    assert found["in_process_traceback"] == {
        "tests/test_sample.py::_assert_clean": 1,
        "tests/test_sample.py::test_sample": 2,
    }


def test_traceback_rule_allows_child_and_captured_output(tmp_path: Path) -> None:
    found = _tree(
        tmp_path,
        "import io\n"
        "import subprocess\n"
        "import sys\n"
        "\n"
        "from output_safety_harness import run_subprocess\n"
        "\n"
        "\n"
        "def test_sample(tmp_path, capsys):\n"
        "    code, out, err = run_subprocess(['scan'], tmp_path)\n"
        "    assert code == 1\n"
        "    assert 'Traceback' not in out + err\n"
        "    proc = subprocess.run([sys.executable, '-m', 'dataprune'], capture_output=True)\n"
        "    assert b'Traceback' not in proc.stderr\n"
        "    assert 'Traceback' not in capsys.readouterr().err\n"
        "    captured = io.StringIO()\n"
        "    assert 'Traceback' not in captured.getvalue()\n"
        "    assert 'Traceback' not in detail\n",
    )
    assert found["in_process_traceback"] == {}


def test_missing_outcome_rule_flags_unchecked_invocations(tmp_path: Path) -> None:
    found = _tree(
        tmp_path,
        "from output_safety_harness import run_subprocess\n"
        "\n"
        "\n"
        "def _scan(cli_runner):\n"
        "    return cli_runner.invoke(cli, ['scan'])\n"
        "\n"
        "\n"
        "def test_direct(cli_runner):\n"
        "    result = cli_runner.invoke(cli, ['emit'])\n"
        "    assert 'clean' in result.stderr\n"
        "\n"
        "\n"
        "def test_wrapper(cli_runner):\n"
        "    assert 'clean' in _scan(cli_runner).stderr\n"
        "\n"
        "\n"
        "def test_child(tmp_path):\n"
        "    code, out, err = run_subprocess(['scan'], tmp_path)\n"
        "    assert 'clean' in out\n",
    )
    assert found["missing_outcome"] == {
        "tests/test_sample.py::test_child": 1,
        "tests/test_sample.py::test_direct": 1,
        "tests/test_sample.py::test_wrapper": 1,
    }


def test_missing_outcome_rule_accepts_checked_invocations(tmp_path: Path) -> None:
    found = _tree(
        tmp_path,
        "import subprocess\n"
        "import sys\n"
        "\n"
        "import pytest\n"
        "from outcomes import assert_ok, assert_refused\n"
        "from output_safety_harness import run_subprocess\n"
        "\n"
        "\n"
        "def _setup(cli_runner):\n"
        "    result = cli_runner.invoke(cli, ['scan'])\n"
        "    assert result.exit_code == 0\n"
        "\n"
        "\n"
        "def _assert_refuses(result):\n"
        "    assert_refused(result, message='busy')\n"
        "\n"
        "\n"
        "def _streams(cli_runner):\n"
        "    result = cli_runner.invoke(cli, ['scan'])\n"
        "    return result.exit_code, result.stdout, result.stderr\n"
        "\n"
        "\n"
        "def test_code(cli_runner):\n"
        "    _setup(cli_runner)\n"
        "    assert cli_runner.invoke(cli, ['emit']).exit_code == 0\n"
        "\n"
        "\n"
        "def test_helper(cli_runner):\n"
        "    assert_ok(cli_runner.invoke(cli, ['emit']))\n"
        "\n"
        "\n"
        "def test_local_helper(cli_runner):\n"
        "    _assert_refuses(cli_runner.invoke(cli, ['emit']))\n"
        "\n"
        "\n"
        "def test_tuple_code(cli_runner):\n"
        "    code, out, err = _streams(cli_runner)\n"
        "    assert code == 1, err\n"
        "\n"
        "\n"
        "def test_expected(cli_runner):\n"
        "    cli_runner.invoke(cli, ['emit'], expect_exception=RuntimeError)\n"
        "\n"
        "\n"
        "def test_raises(cli_runner):\n"
        "    with pytest.raises(RuntimeError):\n"
        "        cli_runner.invoke(cli, ['emit'], catch_exceptions=False)\n"
        "\n"
        "\n"
        "def test_child(tmp_path):\n"
        "    result = run_subprocess(['scan'], tmp_path)\n"
        "    assert result.code == 0\n"
        "    proc = subprocess.run([sys.executable, '-m', 'dataprune'])\n"
        "    assert proc.returncode == 0\n",
    )
    assert found["missing_outcome"] == {}


def test_discarded_code_rule(tmp_path: Path) -> None:
    found = _tree(
        tmp_path,
        "from output_safety_harness import run_subprocess as go\n"
        "from output_safety_harness import run_subprocess_pty\n"
        "\n"
        "\n"
        "def test_sample(tmp_path):\n"
        "    _, out, err = go(['scan'], tmp_path)\n"
        "    *_, text = run_subprocess_pty(['scan'], tmp_path)\n"
        "    more = go(['scan'], tmp_path).out\n"
        "    code, kept, kept_err = go(['scan'], tmp_path)\n"
        "    assert code == 0\n",
    )
    assert found["discarded_code"] == {"tests/test_sample.py::test_sample": 3}


def test_baseline_problems_name_new_grown_and_stale_sites() -> None:
    problems = baseline_problems(
        "missing_outcome",
        Counter({"tests/a.py::test_new": 1, "tests/a.py::test_grown": 3}),
        Counter({"tests/a.py::test_grown": 2, "tests/a.py::test_gone": 1}),
    )
    assert len(problems) == 3
    assert "lower or remove this entry" in problems[0]
    assert "baseline lists 2" in problems[1]
    assert "none in the baseline" in problems[2]


@pytest.mark.parametrize(
    "text,problem",
    [
        ("tests/b.py::test_b 1\ntests/a.py::test_a 1\n", "not sorted"),
        ("tests/a.py::test_a 1\ntests/a.py::test_a 2\n", "repeats"),
        ("tests/a.py::test_a\n", "malformed"),
        ("tests/a.py::test_a 0\n", "malformed"),
    ],
)
def test_baseline_files_stay_reviewable(tmp_path: Path, text: str, problem: str) -> None:
    path = tmp_path / "baseline.txt"
    path.write_text("# a note\n\n" + text, encoding="utf-8")
    with pytest.raises(ValueError, match=problem):
        load_baseline(path)


def test_scan_covers_the_tests_that_ship(tmp_path: Path) -> None:
    tests = tmp_path / "tests"
    dropped = tests / "dropped"
    dropped.mkdir(parents=True)
    source = (
        "def test_sample(cli_runner):\n"
        "    result = cli_runner.invoke(cli, ['emit'])\n"
        "    assert 'clean' in result.stderr\n"
    )
    (tests / "test_sample.py").write_text(source, encoding="utf-8")
    (dropped / "test_sample.py").write_text(source, encoding="utf-8")
    assert check_tree(tests)["missing_outcome"] == {
        "tests/test_sample.py::test_sample": 1,
        "tests/dropped/test_sample.py::test_sample": 1,
    }
