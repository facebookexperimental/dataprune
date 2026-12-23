# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Tests wait on readiness, not on time, and leave shared state alone.

Five rules over the tests and their helpers, each with a baseline of
the sites that stand:

1. No signal to the test process: ``os.kill`` or ``os.killpg`` on the
   own pid or process group, ``signal.raise_signal``,
   ``signal.pthread_kill`` on the main or current thread, or a direct
   ``_thread.interrupt_main``. A signal to a child process is fine,
   and ``interrupt_main_when`` in ``tests/sync.py`` is the one place
   an interrupt is delivered, once an event says the test is ready.
2. No fixed sleep of 0.05 s or more outside a polling loop. A sleep
   in a ``while`` loop, or in a ``for`` loop that can end early, waits
   on the thing itself; any other sleep guesses how long another
   thread needs. A duration that cannot be evaluated counts, and a
   test whose subject is time itself carries
   ``# fixed-sleep: <reason>`` on the call.
3. A wall-clock upper bound under 5 s carries
   ``# time-bound: <reason>`` on the assert. A tight bound is a
   claim about the box as much as the code, so the reason says what
   makes it safe.
4. No trace or profile function set directly, by call or by
   reference. The previous tracer in a test worker is coverage's, so
   clearing it leaves every later test there unrecorded; ``tracing``
   and ``profiling`` in ``tests/helpers.py`` restore it exactly.
5. No process-wide ``os`` patch whose replacement drops the call.
   ``os`` is one module object, so a test that replaces ``os.close``
   or ``os.fsync`` replaces it for every thread in the worker, a
   warehouse connector's threads included. A replacement that records,
   fails, or answers every call itself therefore drops calls that
   belong to other threads: descriptors leak, writes vanish, and the
   assertion sees calls the test never made. The shape that stays
   correct captures the original first, handles only the call under
   test, and passes every other call to the capture; a patch that must
   be global carries ``# os-patch: <reason>`` on the call. A site is a
   callable on ``os`` replaced through ``mock.patch`` in any of its
   forms, a dotted ``<module>.os.<name>`` string included,
   ``monkeypatch.setattr``, the bare ``setattr`` builtin, or an
   assignment, when the replacement provably never calls the original:
   a bare mock, a ``return_value``, an exception or iterable
   ``side_effect``, or a lambda, same-file function, or factory with
   no call to a capture. ``wraps=`` the original, ``os.environ``, a
   non-callable, and a seam that is not ``os`` stay allowed.

The scan is per file and per scope: import aliases, local imports,
simple assignments, and same-file module constants are followed, a
name rebound in scope is not the module it shadows, and a nested
function is its own unit. The ``os`` rule also follows when a name
was bound, against the patch that uses it, so a capture written after
the patch or inside the replacement is not the original, and a
replacement one file cannot prove, an imported helper for example, is
not flagged. A child program held in a string is not test-process
code, and the fixtures below are strings for the same reason, so
this file stays in its own scan. ``tests/sync.py`` stays out of the
scan, and ``tracing`` and ``profiling`` themselves are the one
exemption to the trace rule.

Baselines are data files beside this one, keyed by
``path::function`` with a count, never by line number. A new site or
a higher count fails, and so does a stale entry, so each list only
shrinks and a change that clears sites shows one-line removals.
"""

from __future__ import annotations

import ast
import io
import operator
import os
import re
import textwrap
import tokenize
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

import pytest
from helpers import TESTS_DIR

RULES = {
    "self_signal": (
        "sync_rules_self_signal.txt",
        "wait on an event and use interrupt_main_when from tests/sync.py "
        "instead of signaling the test process",
    ),
    "fixed_sleep": (
        "sync_rules_fixed_sleep.txt",
        "wait on readiness with the helpers in tests/sync.py, poll in a loop, "
        "or add # fixed-sleep: <reason> when time itself is the subject",
    ),
    "time_bound": (
        "sync_rules_time_bound.txt",
        "prove readiness instead, widen the bound to 5 s or more, or add # time-bound: <reason>",
    ),
    "trace_function": (
        "sync_rules_trace_function.txt",
        "use tracing or profiling from tests/helpers.py, which restores "
        "the previous function afterwards",
    ),
    "os_patch": (
        "sync_rules_os_patch.txt",
        "capture the original first, handle only the call under test, and pass "
        "every other call to the capture, or add # os-patch: <reason>",
    ),
}


_SLEEP_SECONDS = 0.05
_BOUND_SECONDS = 5.0
_MODULES = {"_thread", "os", "signal", "sys", "threading", "time"}
_CLOCKS = {"time.monotonic", "time.perf_counter", "time.time"}
_IDENTITIES = {"pid", "pgid", "thread"}
# Both are a signal to this process by reference, not only by call:
# a timer callback delivers the same interrupt as a direct call.
_SELF_SIGNALS = {"_thread.interrupt_main", "signal.raise_signal"}
_TRACE_SETTERS = {
    "sys.settrace",
    "sys.setprofile",
    "threading.settrace",
    "threading.setprofile",
    "threading.settrace_all_threads",
    "threading.setprofile_all_threads",
}
_TRACE_HELPERS = {"profiling", "tracing"}
_BINARY_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_EXEMPTIONS = {
    marker: re.compile(rf"#\s*{marker}:\s*\S")
    for marker in ("fixed-sleep", "time-bound", "os-patch")
}
_DROPS = "drops"
_CALLS = "calls"
_UNKNOWN = "unknown"
_EXCEPTIONS = {
    "BaseException",
    "Exception",
    "GeneratorExit",
    "KeyboardInterrupt",
    "StopAsyncIteration",
    "StopIteration",
    "SystemExit",
}
_MOCK_CLASSES = {
    "AsyncMock",
    "MagicMock",
    "Mock",
    "NonCallableMagicMock",
    "NonCallableMock",
    "PropertyMock",
}
_PATCH_TAIL = ["spec", "create", "spec_set", "autospec", "new_callable"]

_Position = tuple[int, int]
# A cutoff per scope, by identity: a name there resolves to its last
# binding before the cutoff. The patch sets one for its own scope, so a
# capture written after it never counts, and following a binding sets
# one for the binding's scope, so an alias keeps what it was bound to.
# A scope with no cutoff, the module for a patch inside a function,
# uses its last binding: the import finished before any test ran.
_Constraints = dict[int, _Position]


def _position(node: ast.AST) -> _Position:
    return node.lineno, node.col_offset


def _at(constraints: _Constraints, unit: _Unit, position: _Position) -> _Constraints:
    out = dict(constraints)
    out[id(unit)] = min(out.get(id(unit), position), position)
    return out


@dataclass
class _Unit:
    """One scope, with its own nodes and whether each is in a polling loop."""

    qualname: str
    parent: _Unit | None
    imports: dict[str, str]
    bound: set[str]
    nodes: list[tuple[ast.AST, bool]]
    origins: dict[str, set[str]] = field(default_factory=dict)
    node: ast.AST | None = None


@dataclass
class _Binding:
    """One name bound in a scope, at one point in the source."""

    kind: str
    position: _Position
    scope: _Unit
    value: ast.expr | None = None
    value_scope: _Unit | None = None
    dotted: str | None = None
    function: _Unit | None = None

    @property
    def evaluated_in(self) -> _Unit:
        """The scope the bound expression runs in (a default runs outside)."""
        return self.value_scope or self.scope


def _parameters(args: ast.arguments) -> list[tuple[ast.arg, ast.expr | None]]:
    """Parameters with their defaults, in declaration order."""
    positional = [*args.posonlyargs, *args.args]
    defaults: list[ast.expr | None] = [None] * (len(positional) - len(args.defaults))
    entries = list(zip(positional, [*defaults, *args.defaults], strict=True))
    entries += list(zip(args.kwonlyargs, args.kw_defaults, strict=True))
    entries += [(item, None) for item in (args.vararg, args.kwarg) if item is not None]
    return entries


def _ends_early(node: ast.AST, break_counts: bool) -> bool:
    """True when a node can end the loop around it."""
    if isinstance(node, (ast.Return, ast.Raise)):
        return True
    if isinstance(node, ast.Break):
        return break_counts
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
        return False
    if isinstance(node, (ast.While, ast.For, ast.AsyncFor)):
        # A break in a nested loop ends that loop; a break in its
        # else clause belongs to the loop around it.
        return any(_ends_early(child, False) for child in node.body) or any(
            _ends_early(child, break_counts) for child in node.orelse
        )
    return any(_ends_early(child, break_counts) for child in ast.iter_child_nodes(node))


def _walk(node: ast.AST, polling: bool = False) -> Iterator[tuple[ast.AST, bool]]:
    """Nodes in one scope, nested definitions left out, polling marked."""
    yield node, polling
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return
    if isinstance(node, ast.Lambda):
        # Defaults run here; the body runs wherever it is called.
        defaults = node.args.defaults + [item for item in node.args.kw_defaults if item]
        for default in defaults:
            yield from _walk(default, polling)
        yield from _walk(node.body)
        return
    if isinstance(node, ast.While):
        yield from _walk(node.test, True)
        body: list[ast.AST] = list(node.body)
        rest: list[ast.AST] = list(node.orelse)
        inside = True
    elif isinstance(node, (ast.For, ast.AsyncFor)):
        yield from _walk(node.iter, polling)
        yield from _walk(node.target, polling)
        body = list(node.body)
        rest = list(node.orelse)
        inside = polling or any(_ends_early(child, True) for child in node.body)
    else:
        for child in ast.iter_child_nodes(node):
            yield from _walk(child, polling)
        return
    # A loop else clause runs after the loop, so it is not polling.
    for child in body:
        yield from _walk(child, inside)
    for child in rest:
        yield from _walk(child, polling)


def _bound_names(nodes: list[tuple[ast.AST, bool]]) -> set[str]:
    """Names one scope binds, imports left out."""
    bound = set()
    for node, _polling in nodes:
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            bound.add(node.id)
        elif (
            isinstance(
                node,
                (
                    ast.FunctionDef,
                    ast.AsyncFunctionDef,
                    ast.ClassDef,
                    ast.ExceptHandler,
                    ast.MatchAs,
                    ast.MatchStar,
                ),
            )
            and node.name
        ):
            bound.add(node.name)
        elif isinstance(node, ast.MatchMapping) and node.rest:
            bound.add(node.rest)
    return bound


def _own_imports(nodes: list[tuple[ast.AST, bool]]) -> dict[str, str]:
    """Names one scope imports, as the module or attribute they name."""
    imports: dict[str, str] = {}
    conflicting = set()

    def add(name: str, target: str) -> None:
        if imports.setdefault(name, target) != target:
            conflicting.add(name)

    for node, _polling in nodes:
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.asname:
                    add(alias.asname, alias.name)
                else:
                    add(alias.name.split(".")[0], alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name == "*":
                    continue
                # A relative import names a sibling, never the standard library.
                target = f"{node.module}.{alias.name}" if node.module and not node.level else ""
                add(alias.asname or alias.name, target)
    return {name: target for name, target in imports.items() if name not in conflicting}


def _pairs(target: ast.expr, value: ast.expr) -> Iterator[tuple[str, ast.expr]]:
    """Simple name assignments in one target, tuple unpacking included."""
    if isinstance(target, ast.Name):
        yield target.id, value
    elif (
        isinstance(target, (ast.Tuple, ast.List))
        and isinstance(value, (ast.Tuple, ast.List))
        and len(target.elts) == len(value.elts)
    ):
        for item, part in zip(target.elts, value.elts, strict=True):
            yield from _pairs(item, part)


def _assignments(unit: _Unit) -> list[tuple[str, ast.expr]]:
    """Simple assignments in one scope."""
    out: list[tuple[str, ast.expr]] = []
    for node, _polling in unit.nodes:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                out.extend(_pairs(target, node.value))
        elif isinstance(node, (ast.AnnAssign, ast.NamedExpr)) and node.value:
            out.extend(_pairs(node.target, node.value))
    return out


def _definitions(
    nodes: list[ast.AST],
) -> Iterator[ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef]:
    """Definitions in one scope, branches included, nested ones left out."""
    for node in nodes:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            yield node
        else:
            yield from _definitions(list(ast.iter_child_nodes(node)))


class _File:
    """Rule sites in one test file, scope by scope."""

    def __init__(self, source: str, *, shared_helpers: bool = False) -> None:
        self.shared_helpers = shared_helpers
        self.tree = ast.parse(source)
        self.comments: dict[int, list[str]] = {}
        for token in tokenize.generate_tokens(io.StringIO(source).readline):
            if token.type == tokenize.COMMENT:
                self.comments.setdefault(token.start[0], []).append(token.string)
        self.units: list[_Unit] = []
        self.module = self._unit("<module>", list(self.tree.body), None, {}, set(), self.tree)
        self._constants = self._module_constants()
        self._track(self.module)
        self._collect(list(self.tree.body), "", None, self.module.imports)
        self._units_by_node = {id(unit.node): unit for unit in self.units if unit.node is not None}
        self._children: dict[int, list[_Unit]] = {}
        for unit in self.units:
            if unit.parent is not None:
                self._children.setdefault(id(unit.parent), []).append(unit)
        self._patch_binding_cache: dict[int, tuple[_Unit, dict[str, list[_Binding]]]] = {}

    def _unit(
        self,
        qualname: str,
        nodes: list[ast.AST],
        parent: _Unit | None,
        inherited: dict[str, str],
        params: set[str],
        node: ast.AST | None = None,
    ) -> _Unit:
        own = [pair for node in nodes for pair in _walk(node)]
        bound = _bound_names(own) | params
        imports = {name: target for name, target in inherited.items() if name not in bound}
        for name, target in _own_imports(own).items():
            # An import rebinds a parameter; a name also assigned in
            # the scope is neither, statically.
            if name not in bound - params:
                imports[name] = target
        unit = _Unit(qualname, parent, imports, bound, own, node=node)
        self.units.append(unit)
        return unit

    def _collect(
        self, nodes: list[ast.AST], prefix: str, parent: _Unit | None, inherited: dict[str, str]
    ) -> None:
        for node in _definitions(nodes):
            qualname = prefix + node.name
            if isinstance(node, ast.ClassDef):
                head = [*node.decorator_list, *node.bases, *(item.value for item in node.keywords)]
                self._track(
                    self._unit(qualname, [*head, *node.body], parent, inherited, set(), node)
                )
                # A class scope is not an enclosing scope for its methods.
                self._collect(list(node.body), qualname + ".", parent, inherited)
                continue
            args = node.args
            params = {arg.arg for arg in args.posonlyargs + args.args + args.kwonlyargs}
            params |= {arg.arg for arg in (args.vararg, args.kwarg) if arg}
            defaults = args.defaults + [item for item in args.kw_defaults if item]
            unit = self._unit(
                qualname,
                [*node.decorator_list, *defaults, *node.body],
                parent,
                inherited,
                params,
                node,
            )
            self._track(unit)
            self._collect(list(node.body), qualname + ".", unit, unit.imports)

    def _module_constants(self) -> dict[str, ast.expr]:
        """Module names assigned once and bound no other way, by expression."""
        exprs: dict[str, ast.expr] = {}
        for name, expr in _assignments(self.module):
            exprs.setdefault(name, expr)
        stores = Counter(
            node.id
            for node, _polling in self.module.nodes
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)
        )
        others = set(self.module.imports) | {
            node.name
            for node, _polling in self.module.nodes
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        }
        return {
            name: expr for name, expr in exprs.items() if stores[name] == 1 and name not in others
        }

    def _scopes(self, unit: _Unit) -> list[_Unit]:
        scopes = []
        current: _Unit | None = unit
        while current is not None:
            scopes.append(current)
            current = current.parent
        if self.module not in scopes:
            scopes.append(self.module)
        return scopes

    def _canonical(self, unit: _Unit, node: ast.expr) -> str:
        """A called or referenced name through this scope's imports."""
        if isinstance(node, ast.Name):
            if node.id in unit.imports:
                return unit.imports[node.id]
            if node.id in _MODULES and any(node.id in scope.bound for scope in self._scopes(unit)):
                return ""
            return node.id
        if isinstance(node, ast.Attribute):
            base = self._canonical(unit, node.value)
            return f"{base}.{node.attr}" if base else ""
        return ""

    def _origins(self, unit: _Unit, name: str) -> set[str]:
        for scope in self._scopes(unit):
            if name in scope.origins:
                return scope.origins[name]
            if name in scope.bound or name in scope.imports:
                return set()
        return set()

    def _numeric(
        self, unit: _Unit, node: ast.expr, seen: frozenset[str] = frozenset()
    ) -> float | None:
        """A numeric expression, or None when it cannot be evaluated."""
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                return None
            try:
                return float(node.value)
            except OverflowError:
                return None
        if isinstance(node, ast.Name):
            shadowed = any(
                node.id in scope.bound or node.id in scope.imports
                for scope in self._scopes(unit)
                if scope is not self.module
            )
            expr = self._constants.get(node.id)
            if node.id in seen or shadowed or expr is None:
                return None
            return self._numeric(self.module, expr, seen | {node.id})
        if isinstance(node, ast.NamedExpr):
            return self._numeric(unit, node.value, seen)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = self._numeric(unit, node.operand, seen)
            if value is None:
                return None
            return value if isinstance(node.op, ast.UAdd) else -value
        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPS:
            left = self._numeric(unit, node.left, seen)
            right = self._numeric(unit, node.right, seen)
            if left is None or right is None:
                return None
            try:
                return float(_BINARY_OPS[type(node.op)](left, right))
            except (ArithmeticError, OverflowError):
                return None
        return None

    def _identity(self, unit: _Unit, node: ast.expr) -> set[str]:
        """Own pid, process group, or thread ident, when the expression is one."""
        if isinstance(node, ast.Name):
            return self._origins(unit, node.id) & _IDENTITIES
        if isinstance(node, ast.NamedExpr):
            return self._identity(unit, node.value)
        if (
            isinstance(node, ast.Attribute)
            and node.attr == "ident"
            and isinstance(node.value, ast.Call)
            and self._canonical(unit, node.value.func)
            in ("threading.main_thread", "threading.current_thread")
        ):
            return {"thread"}
        if not isinstance(node, ast.Call):
            return set()
        called = self._canonical(unit, node.func)
        if called == "os.getpid":
            return {"pid"}
        if called == "os.getpgrp":
            return {"pgid"}
        if called in ("threading.get_ident", "_thread.get_ident"):
            return {"thread"}
        if (
            called == "os.getpgid"
            and node.args
            and (
                self._numeric(unit, node.args[0]) == 0
                or "pid" in self._identity(unit, node.args[0])
            )
        ):
            return {"pgid"}
        return set()

    def _clock_derived(self, unit: _Unit, node: ast.expr) -> bool:
        """True when a wall-clock call or a clock-derived name is in the expression."""
        for child in ast.walk(node):
            if isinstance(child, ast.Call) and self._canonical(unit, child.func) in _CLOCKS:
                return True
            if (
                isinstance(child, ast.Name)
                and isinstance(child.ctx, ast.Load)
                and "clock" in self._origins(unit, child.id)
            ):
                return True
        return False

    def _track(self, unit: _Unit) -> None:
        """Origins of one scope's simple assignments, to a fixed point."""
        assignments = _assignments(unit)
        augmented = [
            (node.target.id, node.value)
            for node, _polling in unit.nodes
            if isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name)
        ]
        # Origins only grow, so this settles; the bound is a backstop.
        for _ in range(len(assignments) + len(augmented) + 1):
            changed = False
            tagged = [
                (
                    name,
                    self._identity(unit, expr)
                    | ({"clock"} if self._clock_derived(unit, expr) else set()),
                )
                for name, expr in assignments
            ] + [
                (name, {"clock"} if self._clock_derived(unit, expr) else set())
                for name, expr in augmented
            ]
            for name, tags in tagged:
                if tags and not tags <= unit.origins.setdefault(name, set()):
                    unit.origins[name] |= tags
                    changed = True
            if not changed:
                return

    def _exempt(self, node: ast.AST, marker: str) -> bool:
        """True when a comment on the node's lines carries the marker and a reason."""
        lines = range(node.lineno, (node.end_lineno or node.lineno) + 1)
        return any(
            _EXEMPTIONS[marker].search(comment)
            for line in lines
            for comment in self.comments.get(line, [])
        )

    def counts(self) -> dict[str, Counter[str]]:
        out: dict[str, Counter[str]] = {name: Counter() for name in RULES}
        for unit in self.units:
            out["self_signal"][unit.qualname] += self._self_signal_count(unit)
            out["fixed_sleep"][unit.qualname] += self._fixed_sleep_count(unit)
            out["time_bound"][unit.qualname] += self._time_bound_count(unit)
            if not (self.shared_helpers and unit.qualname in _TRACE_HELPERS):
                out["trace_function"][unit.qualname] += self._trace_function_count(unit)
            out["os_patch"][unit.qualname] += len(self._os_patch_sites(unit))
        return {
            name: Counter({key: n for key, n in found.items() if n}) for name, found in out.items()
        }

    def _self_signal_count(self, unit: _Unit) -> int:
        count = 0
        for node, _polling in unit.nodes:
            if (
                isinstance(node, (ast.Name, ast.Attribute))
                and isinstance(node.ctx, ast.Load)
                and self._canonical(unit, node) in _SELF_SIGNALS
            ):
                count += 1
                continue
            if not isinstance(node, ast.Call) or not node.args:
                continue
            called = self._canonical(unit, node.func)
            target = node.args[0]
            if called == "os.kill":
                negative_group = (
                    isinstance(target, ast.UnaryOp)
                    and isinstance(target.op, ast.USub)
                    and "pgid" in self._identity(unit, target.operand)
                )
                count += (
                    "pid" in self._identity(unit, target)
                    or self._numeric(unit, target) == 0
                    or negative_group
                )
            elif called == "os.killpg":
                count += self._numeric(unit, target) == 0 or "pgid" in self._identity(unit, target)
            elif called == "signal.pthread_kill":
                count += "thread" in self._identity(unit, target)
        return count

    def _fixed_sleep_count(self, unit: _Unit) -> int:
        count = 0
        for node, polling in unit.nodes:
            if (
                not isinstance(node, ast.Call)
                or polling
                or self._canonical(unit, node.func) != "time.sleep"
                or self._exempt(node, "fixed-sleep")
            ):
                continue
            duration = self._numeric(unit, node.args[0]) if node.args else None
            count += duration is None or duration >= _SLEEP_SECONDS
        return count

    def _time_bound_count(self, unit: _Unit) -> int:
        count = 0
        for node, _polling in unit.nodes:
            if not isinstance(node, ast.Assert) or self._exempt(node, "time-bound"):
                continue
            for child in ast.walk(node.test):
                if not isinstance(child, ast.Compare):
                    continue
                values = [child.left, *child.comparators]
                for index, op in enumerate(child.ops):
                    if isinstance(op, (ast.Lt, ast.LtE)):
                        derived, constant = values[index], values[index + 1]
                    elif isinstance(op, (ast.Gt, ast.GtE)):
                        derived, constant = values[index + 1], values[index]
                    else:
                        continue
                    bound = self._numeric(unit, constant)
                    count += (
                        bound is not None
                        and bound < _BOUND_SECONDS
                        and self._clock_derived(unit, derived)
                    )
        return count

    def _trace_function_count(self, unit: _Unit) -> int:
        return sum(
            isinstance(node, (ast.Name, ast.Attribute))
            and isinstance(node.ctx, ast.Load)
            and self._canonical(unit, node) in _TRACE_SETTERS
            for node, _polling in unit.nodes
        )

    def _patch_bindings(self, unit: _Unit) -> dict[str, list[_Binding]]:
        """When one scope bound each name, for the ``os`` rule.

        The other rules need only what a name is; a capture also has to
        predate the patch, so this keeps the bindings a scope makes, in
        source order, over the same units, imports, and shadowing.
        """
        cached = self._patch_binding_cache.get(id(unit))
        if cached is not None:
            return cached[1]
        bindings: dict[str, list[_Binding]] = {}

        def add(name: str, kind: str, position: _Position, **parts) -> None:
            bindings.setdefault(name, []).append(_Binding(kind, position, unit, **parts))

        node = unit.node
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            outside = unit.parent or self.module
            for argument, default in _parameters(node.args):
                annotation = argument.annotation
                written = ""
                if isinstance(annotation, ast.Constant) and isinstance(annotation.value, str):
                    written = annotation.value
                elif annotation is not None:
                    written = ast.unparse(annotation)
                kind = (
                    "monkeypatch"
                    if argument.arg == "monkeypatch" or written.rsplit(".", 1)[-1] == "MonkeyPatch"
                    else "parameter"
                )
                add(
                    argument.arg,
                    kind,
                    (node.lineno, 0),
                    value=default,
                    value_scope=outside,
                )
        for item, _polling in unit.nodes:
            if isinstance(item, (ast.Import, ast.ImportFrom)):
                for alias in item.names:
                    if alias.name == "*":
                        continue
                    if isinstance(item, ast.Import):
                        first = alias.name.split(".")[0]
                        name, target = alias.asname or first, alias.name if alias.asname else first
                    else:
                        name = alias.asname or alias.name
                        target = (
                            f"{item.module}.{alias.name}" if item.module and not item.level else ""
                        )
                    # The unit's imports already drop conflicts and
                    # shadowed names; such an import binds something
                    # this check cannot name.
                    kind = "import" if target and unit.imports.get(name) == target else "unknown"
                    add(name, kind, _position(item), dotted=target or None)
            elif isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                kind = "class" if isinstance(item, ast.ClassDef) else "function"
                add(item.name, kind, _position(item), function=self._units_by_node.get(id(item)))
            elif isinstance(item, (ast.With, ast.AsyncWith)):
                for entry in item.items:
                    if entry.optional_vars is not None:
                        for name, expr in _pairs(entry.optional_vars, entry.context_expr):
                            add(name, "value", _position(item), value=expr)
            elif isinstance(item, (ast.For, ast.AsyncFor)):
                for child in ast.walk(item.target):
                    if isinstance(child, ast.Name):
                        add(child.id, "unknown", _position(item))
            elif isinstance(item, ast.AugAssign) and isinstance(item.target, ast.Name):
                add(item.target.id, "unknown", _position(item))
            elif isinstance(item, ast.ExceptHandler) and item.name:
                add(item.name, "unknown", _position(item))
            elif isinstance(item, ast.Delete):
                for target in item.targets:
                    for child in ast.walk(target):
                        if isinstance(child, ast.Name):
                            add(child.id, "unknown", _position(item))
        for name, expr in _assignments(unit):
            add(name, "value", _position(expr), value=expr)
        for bound in bindings.values():
            bound.sort(key=lambda binding: binding.position)
        self._patch_binding_cache[id(unit)] = (unit, bindings)
        return bindings

    def _patch_binding(self, unit: _Unit, name: str, constraints: _Constraints) -> _Binding | None:
        for scope in self._scopes(unit):
            bindings = self._patch_bindings(scope).get(name)
            if not bindings:
                if name in scope.bound:
                    return None
                continue
            cutoff = constraints.get(id(scope))
            candidates = [item for item in bindings if cutoff is None or item.position < cutoff]
            return candidates[-1] if candidates else None
        return None

    @staticmethod
    def _follow(binding: _Binding, constraints: _Constraints) -> _Constraints:
        return _at(constraints, binding.scope, binding.position)

    def _patch_dotted(
        self,
        node: ast.expr,
        unit: _Unit,
        constraints: _Constraints,
        seen: frozenset[int] = frozenset(),
    ) -> str | None:
        """A dotted path through imports and assignment aliases."""
        if isinstance(node, ast.Name):
            binding = self._patch_binding(unit, node.id, constraints)
            if binding is None:
                return self._canonical(unit, node) or None
            if id(binding) in seen:
                return None
            if binding.kind == "import":
                return binding.dotted
            if binding.kind == "value" and binding.value is not None:
                return self._patch_dotted(
                    binding.value,
                    binding.evaluated_in,
                    self._follow(binding, constraints),
                    seen | {id(binding)},
                )
            return None
        if isinstance(node, ast.Attribute):
            base = self._patch_dotted(node.value, unit, constraints, seen)
            return f"{base}.{node.attr}" if base else None
        return None

    def _patch_string(
        self,
        node: ast.expr | None,
        unit: _Unit,
        constraints: _Constraints,
        seen: frozenset[int] = frozenset(),
    ) -> str | None:
        """A string written out in the file: a literal, a join, or a name."""
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            left = self._patch_string(node.left, unit, constraints, seen)
            right = self._patch_string(node.right, unit, constraints, seen)
            return left + right if left is not None and right is not None else None
        if isinstance(node, ast.NamedExpr):
            return self._patch_string(node.value, unit, constraints, seen)
        if isinstance(node, ast.Name):
            binding = self._patch_binding(unit, node.id, constraints)
            if binding is not None and binding.kind == "value" and id(binding) not in seen:
                return self._patch_string(
                    binding.value,
                    binding.evaluated_in,
                    self._follow(binding, constraints),
                    seen | {id(binding)},
                )
        return None

    def _is_os_module(self, node: ast.expr, unit: _Unit, constraints: _Constraints) -> bool:
        # A module's os attribute is the same module object, and one
        # file cannot prove what the base is, so any .os counts.
        if isinstance(node, ast.Attribute) and node.attr == "os":
            return True
        dotted = self._patch_dotted(node, unit, constraints)
        return dotted == "os" or bool(dotted and dotted.endswith(".os"))

    def _is_monkeypatch(
        self,
        node: ast.expr,
        unit: _Unit,
        constraints: _Constraints,
        seen: frozenset[int] = frozenset(),
    ) -> bool:
        if isinstance(node, ast.Attribute):
            return node.attr == "monkeypatch"
        if isinstance(node, ast.Call):
            makers = ("pytest.MonkeyPatch", "_pytest.monkeypatch.MonkeyPatch")
            if self._patch_dotted(node.func, unit, constraints) in makers:
                return True
            return (
                isinstance(node.func, ast.Attribute)
                and node.func.attr == "context"
                and (
                    self._is_monkeypatch(node.func.value, unit, constraints, seen)
                    or self._patch_dotted(node.func.value, unit, constraints) in makers
                )
            )
        if isinstance(node, ast.Name):
            binding = self._patch_binding(unit, node.id, constraints)
            if binding is None:
                return node.id == "monkeypatch"
            if binding.kind == "monkeypatch":
                return True
            if binding.kind == "value" and binding.value is not None and id(binding) not in seen:
                return self._is_monkeypatch(
                    binding.value,
                    binding.evaluated_in,
                    self._follow(binding, constraints),
                    seen | {id(binding)},
                )
        return False

    def _is_original(
        self,
        node: ast.expr,
        unit: _Unit,
        attribute: str,
        constraints: _Constraints,
        installed: frozenset[int] = frozenset(),
        seen: frozenset[int] = frozenset(),
    ) -> bool:
        """True for ``os.<name>`` itself, or a name captured from it in time.

        ``installed`` holds the scopes that run with the patch in place:
        a direct ``os.<name>`` read or an import there gets the
        replacement, so only a name captured outside them is original.
        """
        direct = (
            isinstance(node, ast.Attribute)
            and node.attr == attribute
            and self._is_os_module(node.value, unit, constraints)
        ) or (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "getattr"
            and self._patch_binding(unit, "getattr", constraints) is None
            and len(node.args) >= 2
            and self._is_os_module(node.args[0], unit, constraints)
            and self._patch_string(node.args[1], unit, constraints) == attribute
        )
        if direct:
            return id(unit) not in installed
        if isinstance(node, ast.NamedExpr):
            return self._is_original(node.value, unit, attribute, constraints, installed, seen)
        if not isinstance(node, ast.Name):
            return False
        binding = self._patch_binding(unit, node.id, constraints)
        if binding is None or id(binding) in seen:
            return False
        if binding.kind == "import":
            return binding.dotted == f"os.{attribute}" and id(binding.scope) not in installed
        if binding.kind in ("value", "parameter") and binding.value is not None:
            return self._is_original(
                binding.value,
                binding.evaluated_in,
                attribute,
                self._follow(binding, constraints),
                installed,
                seen | {id(binding)},
            )
        return False

    def _descendants(self, unit: _Unit) -> list[_Unit]:
        out = [unit]
        for child in self._children.get(id(unit), []):
            out += self._descendants(child)
        return out

    @staticmethod
    def _unit_body(unit: _Unit) -> list[ast.AST]:
        if isinstance(unit.node, ast.Lambda):
            return [unit.node.body]
        return (
            list(unit.node.body)
            if isinstance(
                unit.node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
            )
            else []
        )

    def _lambda_unit(self, unit: _Unit, node: ast.Lambda) -> _Unit:
        params = {argument.arg for argument, _default in _parameters(node.args)}
        imports = {name: target for name, target in unit.imports.items() if name not in params}
        return _Unit(unit.qualname, unit, imports, params, list(_walk(node.body)), node=node)

    def _body_calls_original(
        self,
        unit: _Unit,
        roots: list[ast.AST],
        attribute: str,
        constraints: _Constraints,
        installed: frozenset[int],
    ) -> bool:
        for root in roots:
            if isinstance(root, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if isinstance(root, ast.Lambda):
                inner = self._lambda_unit(unit, root)
                if self._body_calls_original(
                    inner, [root.body], attribute, constraints, installed | {id(inner)}
                ):
                    return True
                continue
            if (
                isinstance(root, ast.Call)
                and isinstance(root.func, ast.Name)
                and self._is_original(
                    root.func, unit, attribute, _at(constraints, unit, _position(root)), installed
                )
            ):
                return True
            if self._body_calls_original(
                unit, list(ast.iter_child_nodes(root)), attribute, constraints, installed
            ):
                return True
        return False

    def _function_verdict(self, unit: _Unit, attribute: str, constraints: _Constraints) -> str:
        scopes = self._descendants(unit)
        installed = frozenset(id(scope) for scope in scopes)
        calls = any(
            self._body_calls_original(
                scope, self._unit_body(scope), attribute, constraints, installed
            )
            for scope in scopes
        )
        return _CALLS if calls else _DROPS

    def _factory_verdict(
        self, unit: _Unit, attribute: str, constraints: _Constraints, seen: frozenset[int]
    ) -> str:
        returns: list[ast.Return] = []

        def visit(node: ast.AST) -> None:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
                return
            if isinstance(node, ast.Return):
                returns.append(node)
            for child in ast.iter_child_nodes(node):
                visit(child)

        for root in self._unit_body(unit):
            visit(root)
        if not returns:
            return _DROPS
        verdicts = {
            self._replacement(
                item.value if item.value is not None else ast.Constant(value=None),
                unit,
                attribute,
                _at(constraints, unit, _position(item)),
                seen,
            )
            for item in returns
        }
        return verdicts.pop() if len(verdicts) == 1 else _UNKNOWN

    def _is_exception(self, node: ast.expr, unit: _Unit, constraints: _Constraints) -> bool:
        target = node.func if isinstance(node, ast.Call) else node
        name = target.id if isinstance(target, ast.Name) else getattr(target, "attr", "")
        if name not in _EXCEPTIONS and not name.endswith(("Error", "Exception")):
            return False
        if isinstance(target, ast.Name):
            binding = self._patch_binding(unit, target.id, constraints)
            return binding is None or binding.kind == "import"
        return True

    def _is_mock_class(self, node: ast.expr, unit: _Unit, constraints: _Constraints) -> bool:
        dotted = self._patch_dotted(node, unit, constraints)
        return bool(
            dotted
            and dotted.rsplit(".", 1)[-1] in _MOCK_CLASSES
            and ("." not in dotted or dotted.rsplit(".", 1)[0] in ("mock", "unittest.mock"))
        )

    def _mock_verdict(
        self,
        config: dict[str, ast.expr],
        unit: _Unit,
        attribute: str,
        constraints: _Constraints,
        seen: frozenset[int] = frozenset(),
    ) -> str:
        # A mock runs side_effect first, then return_value, then wraps.
        side_effect = config.get("side_effect")
        if side_effect is not None and not _is_none(side_effect):
            if self._is_exception(side_effect, unit, constraints):
                return _DROPS
            return self._replacement(side_effect, unit, attribute, constraints, seen)
        if "return_value" in config:
            return _DROPS
        wraps = config.get("wraps")
        if wraps is not None and not _is_none(wraps):
            if self._is_original(wraps, unit, attribute, constraints):
                return _CALLS
            return self._replacement(wraps, unit, attribute, constraints, seen)
        return _DROPS

    def _replacement(
        self,
        node: ast.expr,
        unit: _Unit,
        attribute: str,
        constraints: _Constraints,
        seen: frozenset[int] = frozenset(),
    ) -> str:
        """``drops``, ``calls``, or ``unknown`` for one replacement."""
        if isinstance(node, ast.Lambda):
            return self._function_verdict(self._lambda_unit(unit, node), attribute, constraints)
        if isinstance(node, ast.NamedExpr):
            return self._replacement(node.value, unit, attribute, constraints, seen)
        if isinstance(
            node,
            (ast.Constant, ast.List, ast.Tuple, ast.Set, ast.Dict, ast.ListComp, ast.GeneratorExp),
        ):
            return _DROPS
        if isinstance(node, ast.IfExp):
            verdicts = {
                self._replacement(item, unit, attribute, constraints, seen)
                for item in (node.body, node.orelse)
            }
            return verdicts.pop() if len(verdicts) == 1 else _UNKNOWN
        if self._is_original(node, unit, attribute, constraints):
            return _CALLS
        if isinstance(node, ast.Name):
            if self._is_exception(node, unit, constraints):
                return _DROPS
            binding = self._patch_binding(unit, node.id, constraints)
            if binding is None or id(binding) in seen:
                return _UNKNOWN
            if binding.kind == "function" and binding.function is not None:
                return self._function_verdict(binding.function, attribute, constraints)
            if binding.kind == "value" and binding.value is not None:
                return self._replacement(
                    binding.value,
                    binding.evaluated_in,
                    attribute,
                    self._follow(binding, constraints),
                    seen | {id(binding)},
                )
            return _UNKNOWN
        if isinstance(node, ast.Call):
            if self._is_exception(node, unit, constraints):
                return _DROPS
            if isinstance(node.func, ast.Name) and node.func.id == "iter":
                return _DROPS
            if self._is_mock_class(node.func, unit, constraints):
                if any(item.arg is None for item in node.keywords):
                    return _UNKNOWN
                config = {item.arg: item.value for item in node.keywords if item.arg is not None}
                return self._mock_verdict(config, unit, attribute, constraints, seen)
            if isinstance(node.func, ast.Name):
                binding = self._patch_binding(unit, node.func.id, constraints)
                if (
                    binding is not None
                    and binding.kind == "function"
                    and binding.function is not None
                    and id(binding.function) not in seen
                ):
                    return self._factory_verdict(
                        binding.function, attribute, constraints, seen | {id(binding.function)}
                    )
        return _UNKNOWN

    def _patch_kind(self, node: ast.expr, unit: _Unit, constraints: _Constraints) -> str | None:
        dotted = self._patch_dotted(node, unit, constraints)
        for kind in ("patch.object", "patch.multiple", "patch"):
            if dotted in (kind, f"mock.{kind}", f"unittest.mock.{kind}"):
                return kind
        return None

    @staticmethod
    def _os_site(attribute: str | None, verdict: str) -> list[str]:
        if attribute is None or verdict != _DROPS or not _os_callable(attribute):
            return []
        return [attribute]

    def _patch_verdict(
        self,
        call: ast.Call,
        values: dict[str, ast.expr],
        config: dict[str, ast.expr],
        unit: _Unit,
        attribute: str,
        constraints: _Constraints,
    ) -> str:
        new = values.get("new")
        if new is not None and not self._is_default(new, unit, constraints):
            return self._replacement(new, unit, attribute, constraints)
        new_callable = values.get("new_callable")
        if (
            new_callable is not None
            and not _is_none(new_callable)
            and not self._is_mock_class(new_callable, unit, constraints)
        ):
            return _UNKNOWN
        if any(item.arg is None for item in call.keywords) and not config:
            return _UNKNOWN
        return self._mock_verdict(config, unit, attribute, constraints)

    def _is_default(self, node: ast.expr, unit: _Unit, constraints: _Constraints) -> bool:
        return self._patch_dotted(node, unit, constraints) in (
            "DEFAULT",
            "mock.DEFAULT",
            "unittest.mock.DEFAULT",
        )

    def _os_call_sites(self, unit: _Unit, call: ast.Call) -> list[str]:
        if self._exempt(call, "os-patch"):
            return []
        if isinstance(call.func, ast.Attribute) and call.func.attr not in (
            "patch",
            "object",
            "multiple",
            "setattr",
        ):
            return []
        constraints: _Constraints = {id(unit): _position(call)}
        kind = self._patch_kind(call.func, unit, constraints)
        if kind == "patch":
            values, config = _call_arguments(call, ["target", "new", *_PATCH_TAIL])
            attribute = _os_string_attribute(
                self._patch_string(values.get("target"), unit, constraints)
            )
            if attribute is None:
                return []
            return self._os_site(
                attribute, self._patch_verdict(call, values, config, unit, attribute, constraints)
            )
        if kind == "patch.object":
            values, config = _call_arguments(call, ["target", "attribute", "new", *_PATCH_TAIL])
            target = values.get("target")
            attribute = self._patch_string(values.get("attribute"), unit, constraints)
            if (
                target is None
                or attribute is None
                or not self._is_os_module(target, unit, constraints)
            ):
                return []
            return self._os_site(
                attribute, self._patch_verdict(call, values, config, unit, attribute, constraints)
            )
        if kind == "patch.multiple":
            values, config = _call_arguments(call, ["target", *_PATCH_TAIL])
            target = values.get("target")
            written = self._patch_string(target, unit, constraints)
            if target is None or not (
                self._is_os_module(target, unit, constraints)
                or (written is not None and written.split(".")[-1] == "os")
            ):
                return []
            sites: list[str] = []
            for attribute, replacement in sorted(config.items()):
                verdict = (
                    _DROPS
                    if self._is_default(replacement, unit, constraints)
                    else self._replacement(replacement, unit, attribute, constraints)
                )
                sites += self._os_site(attribute, verdict)
            return sites
        return self._os_setattr_sites(unit, call, constraints)

    def _os_setattr_sites(
        self, unit: _Unit, call: ast.Call, constraints: _Constraints
    ) -> list[str]:
        monkeypatch = (
            isinstance(call.func, ast.Attribute)
            and call.func.attr == "setattr"
            and self._is_monkeypatch(call.func.value, unit, constraints)
        )
        builtin = (
            isinstance(call.func, ast.Name)
            and call.func.id == "setattr"
            and self._patch_binding(unit, "setattr", constraints) is None
        )
        if not monkeypatch and not builtin:
            return []
        values, _config = _call_arguments(call, ["target", "name", "value", "raising"])
        target = values.get("target")
        if target is None:
            return []
        written = self._patch_string(target, unit, constraints) if monkeypatch else None
        if written is not None:
            # monkeypatch.setattr("os.close", fake): the name slot is the value.
            attribute = _os_string_attribute(written)
            replacement = values.get("value", values.get("name"))
        elif self._is_os_module(target, unit, constraints):
            attribute = self._patch_string(values.get("name"), unit, constraints)
            replacement = values.get("value")
        else:
            return []
        if attribute is None or replacement is None:
            return []
        return self._os_site(
            attribute, self._replacement(replacement, unit, attribute, constraints)
        )

    def _os_assignment_sites(self, unit: _Unit, node: ast.Assign | ast.AnnAssign) -> list[str]:
        if node.value is None or self._exempt(node, "os-patch"):
            return []
        constraints: _Constraints = {id(unit): _position(node)}
        sites: list[str] = []
        for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
            for item, value in _assignment_pairs(target, node.value):
                if isinstance(item, ast.Attribute) and self._is_os_module(
                    item.value, unit, constraints
                ):
                    sites += self._os_site(
                        item.attr, self._replacement(value, unit, item.attr, constraints)
                    )
        return sites

    def _os_patch_sites(self, unit: _Unit) -> list[str]:
        """Attributes replaced in one scope by a patch that drops the call."""
        sites: list[str] = []
        for node, _polling in unit.nodes:
            if isinstance(node, ast.Call):
                sites += self._os_call_sites(unit, node)
            elif isinstance(node, (ast.Assign, ast.AnnAssign)):
                sites += self._os_assignment_sites(unit, node)
        return sites


def _is_none(node: ast.expr) -> bool:
    return isinstance(node, ast.Constant) and node.value is None


def _os_callable(attribute: str) -> bool:
    # A name this platform lacks still counts: a POSIX function absent
    # on one system is a function where the test runs, and the baseline
    # then reads the same everywhere. A shown value does not.
    return attribute != "environ" and (
        not hasattr(os, attribute) or callable(getattr(os, attribute))
    )


def _os_string_attribute(target: str | None) -> str | None:
    parts = target.split(".") if target else []
    if len(parts) >= 2 and parts[-2] == "os" and parts[-1].isidentifier():
        return parts[-1]
    return None


def _call_arguments(
    call: ast.Call, names: list[str]
) -> tuple[dict[str, ast.expr], dict[str, ast.expr]]:
    values = {
        name: item
        for name, item in zip(names, call.args, strict=False)
        if not isinstance(item, ast.Starred)
    }
    config: dict[str, ast.expr] = {}
    for item in call.keywords:
        if item.arg is not None:
            (values if item.arg in names else config)[item.arg] = item.value
    return values, config


def _assignment_pairs(target: ast.expr, value: ast.expr) -> list[tuple[ast.expr, ast.expr]]:
    if (
        isinstance(target, (ast.Tuple, ast.List))
        and isinstance(value, (ast.Tuple, ast.List))
        and len(target.elts) == len(value.elts)
    ):
        pairs: list[tuple[ast.expr, ast.expr]] = []
        for item, part in zip(target.elts, value.elts, strict=True):
            pairs += _assignment_pairs(item, part)
        return pairs
    return [(target, value)]


@cache
def check_tree(tests_dir: Path) -> dict[str, Counter[str]]:
    """Offender counts by rule and ``path::function``, for the tests that ship."""
    root = tests_dir.parent
    out: dict[str, Counter[str]] = {name: Counter() for name in RULES}
    for path in sorted(tests_dir.rglob("*.py")):
        if path == tests_dir / "sync.py":
            continue
        relative = path.relative_to(root).as_posix()
        scanned = _File(
            path.read_text(encoding="utf-8"), shared_helpers=path == tests_dir / "helpers.py"
        )
        for name, found in scanned.counts().items():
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
    (tests / "test_sample.py").write_text(textwrap.dedent(source), encoding="utf-8")
    return check_tree(tests)


def test_self_signal_rule_flags_the_test_process(tmp_path: Path) -> None:
    found = _tree(
        tmp_path,
        """
        import _thread
        import os
        import signal
        import threading


        def test_kill():
            os.kill(os.getpid(), signal.SIGINT)


        def test_alias():
            pid = os.getpid()
            own = pid
            os.kill(own, signal.SIGINT)


        def test_group():
            os.killpg(os.getpgid(0), signal.SIGINT)
            os.killpg(os.getpgid(os.getpid()), signal.SIGINT)
            os.killpg(os.getpgrp(), signal.SIGINT)
            os.kill(0, signal.SIGINT)
            os.kill(-os.getpgrp(), signal.SIGINT)


        def test_raise():
            signal.raise_signal(signal.SIGINT)


        def test_pthread():
            signal.pthread_kill(threading.main_thread().ident, signal.SIGINT)
            signal.pthread_kill(threading.current_thread().ident, signal.SIGINT)
            signal.pthread_kill(threading.get_ident(), signal.SIGINT)
            ident = _thread.get_ident()
            signal.pthread_kill(ident, signal.SIGINT)


        def test_interrupt():
            _thread.interrupt_main(signal.SIGINT)


        def test_timer():
            threading.Timer(0.1, _thread.interrupt_main)


        def test_import_aliases():
            from os import getpid as own_pid
            from os import kill as send

            import signal as signals

            send(own_pid(), signals.SIGINT)
            signals.raise_signal(signals.SIGINT)


        def test_closure():
            pid = os.getpid()

            def send():
                os.kill(pid, signal.SIGINT)

            send()
        """,
    )
    assert found["self_signal"] == {
        "tests/test_sample.py::test_alias": 1,
        "tests/test_sample.py::test_closure.send": 1,
        "tests/test_sample.py::test_group": 5,
        "tests/test_sample.py::test_import_aliases": 2,
        "tests/test_sample.py::test_interrupt": 1,
        "tests/test_sample.py::test_kill": 1,
        "tests/test_sample.py::test_pthread": 4,
        "tests/test_sample.py::test_raise": 1,
        "tests/test_sample.py::test_timer": 1,
    }


def test_self_signal_rule_allows_children_and_helpers(tmp_path: Path) -> None:
    found = _tree(
        tmp_path,
        """
        import os
        import signal

        from sync import interrupt_main_when


        def test_child(child, worker, ready):
            os.kill(child.pid, signal.SIGKILL)
            os.killpg(os.getpgid(child.pid), signal.SIGKILL)
            os.kill(os.getppid(), 0)
            signal.pthread_kill(worker.ident, signal.SIGINT)
            child.send_signal(signal.SIGINT)
            with interrupt_main_when(ready):
                pass
            program = "os.kill(os.getpid(), signal.SIGINT)"


        def test_fake(os, signal):
            os.kill(os.getpid(), signal.SIGINT)
            signal.raise_signal(signal.SIGINT)
        """,
    )
    assert found["self_signal"] == {}


def test_fixed_sleep_rule_flags_fixed_and_unevaluable_sleeps(tmp_path: Path) -> None:
    found = _tree(
        tmp_path,
        """
        import time

        _SHORT = 0.01
        _LONG = 0.2
        _DERIVED = _LONG * 2
        _TWICE = 0.01
        _TWICE = 0.01


        class _Sleeper:
            time.sleep(1)


        def test_literals():
            time.sleep(0.05)
            time.sleep(0.1)
            time.sleep(3)
            time.sleep(0.01)
            time.sleep(0)
            time.sleep(-1)


        def test_unevaluable(delay, holder):
            time.sleep(delay)
            time.sleep(holder.delay)
            time.sleep(_TWICE)
            time.sleep()


        def test_constants():
            time.sleep(_LONG)
            time.sleep(_DERIVED)
            time.sleep(1 / 10)
            time.sleep(_SHORT)
            time.sleep(0.02 + 0.02)


        def test_import_aliases():
            from time import sleep as nap

            import time as clock

            nap(1)
            clock.sleep(1)


        def test_plain_for(items):
            for item in items:
                time.sleep(0.1)


        def test_nested_break(items, waiting):
            for item in items:
                while waiting:
                    break
                time.sleep(1)


        def test_loop_else(items, waiting, done):
            while waiting:
                break
            else:
                time.sleep(1)
            for item in items:
                if done:
                    break
            else:
                time.sleep(1)


        def test_lambda(waiting):
            while waiting:
                callback = lambda: time.sleep(1)
                break


        def test_nested_in_loop(waiting):
            while waiting:
                def nap():
                    time.sleep(1)

                break


        def test_markers_that_do_not_exempt():
            time.sleep(1)  # fixed-sleep:
            time.sleep(1); label = "# fixed-sleep: not a comment"
            # fixed-sleep: on the line above, not on the call
            time.sleep(1)
        """,
    )
    assert found["fixed_sleep"] == {
        "tests/test_sample.py::_Sleeper": 1,
        "tests/test_sample.py::test_constants": 3,
        "tests/test_sample.py::test_import_aliases": 2,
        "tests/test_sample.py::test_lambda": 1,
        "tests/test_sample.py::test_literals": 3,
        "tests/test_sample.py::test_loop_else": 2,
        "tests/test_sample.py::test_markers_that_do_not_exempt": 3,
        "tests/test_sample.py::test_nested_break": 1,
        "tests/test_sample.py::test_nested_in_loop.nap": 1,
        "tests/test_sample.py::test_plain_for": 1,
        "tests/test_sample.py::test_unevaluable": 4,
    }


def test_fixed_sleep_rule_allows_polling_and_reasons(tmp_path: Path) -> None:
    found = _tree(
        tmp_path,
        """
        import time

        _SHORT = 0.01


        def test_short():
            time.sleep(0.01)
            time.sleep(_SHORT)
            time.sleep(0.1 / 4)


        def test_while(ready, waiting):
            while not ready:
                if waiting:
                    time.sleep(0.5)
            while time.sleep(0.5) or not ready:
                pass


        def test_early_exit_for(ready, items):
            for attempt in range(10):
                if ready:
                    break
                time.sleep(0.5)
            for item in items:
                if ready:
                    return item
                time.sleep(0.5)
            for item in items:
                if ready:
                    raise AssertionError("ready")
                time.sleep(0.5)


        def test_nested_polling(ready, items):
            while not ready:
                for item in items:
                    time.sleep(1)
            for item in items:
                if ready:
                    break
                for other in items:
                    time.sleep(1)
            for item in items:
                while ready:
                    pass
                else:
                    break
                time.sleep(1)


        async def test_async_for(ready, stream):
            async for item in stream:
                if ready:
                    break
                time.sleep(0.5)


        def test_reason():
            time.sleep(2)  # fixed-sleep: the timeout itself is the subject
            time.sleep(
                2  # fixed-sleep: the timeout itself is the subject
            )


        def test_fake(time):
            time.sleep(10)


        def test_child_code():
            program = "time.sleep(30)"
        """,
    )
    assert found["fixed_sleep"] == {}


def test_time_bound_rule_flags_tight_wall_clock_bounds(tmp_path: Path) -> None:
    found = _tree(
        tmp_path,
        """
        import time

        _LIMIT = 2


        def test_elapsed():
            started = time.monotonic()
            elapsed = time.monotonic() - started
            assert elapsed < 1


        def test_inline():
            started = time.perf_counter()
            assert time.perf_counter() - started <= 2


        def test_mirrored():
            started = time.monotonic()
            elapsed = time.monotonic() - started
            assert 1 > elapsed
            assert 2 >= elapsed


        def test_names():
            started = time.monotonic()
            ended = time.monotonic()
            took = ended - started
            assert ended - started < 1
            assert took < 1


        def test_stamp(entries):
            started = time.monotonic()
            assert close_stamp(entries) - started < 1


        def test_constants():
            started = time.monotonic()
            elapsed = time.monotonic() - started
            assert elapsed < _LIMIT
            assert elapsed < 5 - 1


        def test_chained():
            started = time.monotonic()
            elapsed = time.monotonic() - started
            assert 0 <= elapsed < 1


        def test_import_alias():
            from time import monotonic as now

            started = now()
            assert now() - started < 1


        def test_wall_time():
            started = time.time()
            assert time.time() - started < 1


        def test_empty_reason():
            started = time.monotonic()
            elapsed = time.monotonic() - started
            assert elapsed < 1  # time-bound:
        """,
    )
    assert found["time_bound"] == {
        "tests/test_sample.py::test_chained": 1,
        "tests/test_sample.py::test_constants": 2,
        "tests/test_sample.py::test_elapsed": 1,
        "tests/test_sample.py::test_empty_reason": 1,
        "tests/test_sample.py::test_import_alias": 1,
        "tests/test_sample.py::test_inline": 1,
        "tests/test_sample.py::test_mirrored": 2,
        "tests/test_sample.py::test_names": 2,
        "tests/test_sample.py::test_stamp": 1,
        "tests/test_sample.py::test_wall_time": 1,
    }


def test_time_bound_rule_allows_wide_unrelated_and_reasoned_bounds(tmp_path: Path) -> None:
    found = _tree(
        tmp_path,
        """
        import time

        _WIDE = 5


        def test_wide():
            started = time.monotonic()
            elapsed = time.monotonic() - started
            assert elapsed < 5
            assert elapsed < 10
            assert elapsed < _WIDE


        def test_unrelated(limit, entries):
            count = measure()
            started = time.monotonic()
            elapsed = time.monotonic() - started
            assert count < 1
            assert close_stamp(entries) < 1.5
            assert elapsed < limit
            if elapsed < 1:
                pass


        def test_lower():
            started = time.monotonic()
            elapsed = time.monotonic() - started
            assert elapsed > 1
            assert 1 < elapsed
            assert elapsed >= 0


        def test_reason():
            started = time.monotonic()
            elapsed = time.monotonic() - started
            assert elapsed < 1  # time-bound: the deadline under test is 2 s
            assert elapsed <= 2, (  # time-bound: the deadline under test is 3 s
                "the wait kept the full deadline"
            )


        def test_shadowed():
            started = time.monotonic()

            def check(started):
                assert started < 1

            return check


        def test_fake(time):
            started = time.monotonic()
            assert time.monotonic() - started < 1
        """,
    )
    assert found["time_bound"] == {}


def test_trace_function_rule_flags_direct_setters(tmp_path: Path) -> None:
    found = _tree(
        tmp_path,
        """
        import sys
        import threading


        def test_sys(tracer, profiler):
            sys.settrace(tracer)
            sys.setprofile(profiler)


        def test_threading(tracer, profiler):
            threading.settrace(tracer)
            threading.setprofile(profiler)
            threading.settrace_all_threads(tracer)
            threading.setprofile_all_threads(profiler)


        def test_aliases(tracer, profiler):
            from sys import settrace as install
            from threading import setprofile

            import threading as threads

            install(tracer)
            threads.settrace(tracer)
            setprofile(profiler)


        def test_references():
            callback = threading.setprofile
            return sys.settrace, callback
        """,
    )
    assert found["trace_function"] == {
        "tests/test_sample.py::test_aliases": 3,
        "tests/test_sample.py::test_references": 2,
        "tests/test_sample.py::test_sys": 2,
        "tests/test_sample.py::test_threading": 4,
    }


def test_trace_function_rule_allows_helpers_and_other_objects(tmp_path: Path) -> None:
    found = _tree(
        tmp_path,
        """
        import sys
        import threading

        from helpers import profiling, tracing


        def test_helpers(tracer, profiler):
            with tracing(tracer):
                assert sys.gettrace() is tracer
            with profiling(profiler, threads=True):
                assert threading.getprofile() is profiler


        def test_unrelated(recorder, tracer):
            recorder.settrace(tracer)
            recorder.setprofile(tracer)
            settrace(tracer)


        def test_fake(sys, threading, tracer):
            sys.settrace(tracer)
            threading.setprofile(tracer)


        def test_child_code():
            program = "sys.settrace(tracer)"
        """,
    )
    assert found["trace_function"] == {}


def test_trace_function_rule_exempts_only_the_shared_helpers(tmp_path: Path) -> None:
    tests = tmp_path / "tests"
    tests.mkdir()
    (tests / "helpers.py").write_text(
        textwrap.dedent(
            """
            import sys
            import threading


            def tracing(tracer):
                sys.settrace(tracer)
                threading.settrace(tracer)


            def profiling(profiler):
                sys.setprofile(profiler)
                threading.setprofile(profiler)


            def other(tracer):
                sys.settrace(tracer)
            """
        ),
        encoding="utf-8",
    )
    assert check_tree(tests)["trace_function"] == {"tests/helpers.py::other": 1}


def test_os_patch_rule_flags_each_patch_form(tmp_path: Path) -> None:
    found = _tree(
        tmp_path,
        """
        import os
        from unittest import mock
        from unittest.mock import patch

        from dataprune.storage.keep_alive import json_file


        def test_string():
            closed = []
            mock.patch("os.close", side_effect=lambda fd: closed.append(fd))


        def test_dotted_string():
            patch(
                "dataprune.storage.keep_alive.json_file.os.replace",
                side_effect=lambda src, dst: None,
            )


        def test_object():
            mock.patch.object(os, "fsync", lambda fd: None)


        def test_module_object():
            mock.patch.object(json_file.os, "fsync", lambda fd: None)


        def test_setattr_function(monkeypatch):
            def denied(fd, uid, gid):
                raise PermissionError("denied")

            monkeypatch.setattr(os, "fchown", denied)


        def test_setattr_string(monkeypatch):
            monkeypatch.setattr("os.fsync", lambda fd: None)


        def test_setattr_dotted(monkeypatch):
            monkeypatch.setattr(
                "dataprune.storage.keep_alive.json_file.os.replace",
                lambda src, dst: None,
            )


        def test_setattr_module_object(monkeypatch):
            monkeypatch.setattr(json_file.os, "geteuid", lambda: 0)
        """,
    )
    assert found["os_patch"] == {
        f"tests/test_sample.py::{name}": 1
        for name in (
            "test_string",
            "test_dotted_string",
            "test_object",
            "test_module_object",
            "test_setattr_function",
            "test_setattr_string",
            "test_setattr_dotted",
            "test_setattr_module_object",
        )
    }


def test_os_patch_rule_flags_a_replacement_that_drops_the_call(tmp_path: Path) -> None:
    found = _tree(
        tmp_path,
        """
        import os
        from unittest import mock


        def _denied(fd):
            raise OSError("denied")


        def _make_fake():
            def fake(fd):
                raise OSError("denied")

            return fake


        def test_return_value():
            mock.patch("os.geteuid", return_value=0)


        def test_exception():
            mock.patch("os.fsync", side_effect=OSError("full"))


        def test_exception_name():
            cause = OSError("full")
            mock.patch("os.fsync", side_effect=cause)


        def test_exception_class():
            mock.patch("os.fsync", side_effect=OSError)


        def test_iterable():
            mock.patch("os.fsync", side_effect=[OSError("full"), None])


        def test_bare():
            mock.patch("os.close")


        def test_autospec():
            mock.patch("os.close", autospec=True)


        def test_new():
            mock.patch.object(os, "close", new=lambda fd: None)


        def test_mock_value(monkeypatch):
            monkeypatch.setattr(os, "close", mock.MagicMock())


        def test_module_helper(monkeypatch):
            monkeypatch.setattr(os, "fsync", _denied)


        def test_factory(monkeypatch):
            monkeypatch.setattr(os, "fsync", _make_fake())


        def test_side_effect_over_wraps():
            mock.patch("os.close", wraps=os.close, side_effect=lambda fd: None)


        def test_return_value_over_wraps():
            mock.patch("os.geteuid", wraps=os.geteuid, return_value=0)
        """,
    )
    assert found["os_patch"] == {
        f"tests/test_sample.py::{name}": 1
        for name in (
            "test_return_value",
            "test_exception",
            "test_exception_name",
            "test_exception_class",
            "test_iterable",
            "test_bare",
            "test_autospec",
            "test_new",
            "test_mock_value",
            "test_module_helper",
            "test_factory",
            "test_side_effect_over_wraps",
            "test_return_value_over_wraps",
        )
    }


def test_os_patch_rule_rejects_a_capture_that_is_not_the_original(tmp_path: Path) -> None:
    found = _tree(
        tmp_path,
        """
        import os
        from unittest import mock


        def test_capture_after(monkeypatch):
            monkeypatch.setattr(os, "close", lambda fd: real_close(fd))
            real_close = os.close


        def test_capture_inside(monkeypatch):
            def fake(fd):
                real_close = os.close
                real_close(fd)

            monkeypatch.setattr(os, "close", fake)


        def test_recursion(monkeypatch):
            monkeypatch.setattr(os, "close", lambda fd: os.close(fd))


        def test_wrong_function(monkeypatch):
            real_fsync = os.fsync
            monkeypatch.setattr(os, "close", lambda fd: real_fsync(fd))


        def test_rebound_capture(monkeypatch):
            real_close = os.close
            real_close = lambda fd: None
            monkeypatch.setattr(os, "close", lambda fd: real_close(fd))


        def test_empty_reason():
            mock.patch("os.close", side_effect=lambda fd: None)  # os-patch:
        """,
    )
    assert found["os_patch"] == {
        f"tests/test_sample.py::{name}": 1
        for name in (
            "test_capture_after",
            "test_capture_inside",
            "test_recursion",
            "test_wrong_function",
            "test_rebound_capture",
            "test_empty_reason",
        )
    }


def test_os_patch_rule_follows_aliases_and_other_spellings(tmp_path: Path) -> None:
    found = _tree(
        tmp_path,
        """
        import os as o
        from unittest.mock import DEFAULT, patch as p


        def test_alias(monkeypatch):
            p.object(o, "close", lambda fd: None)
            monkeypatch.setattr(o, "fsync", lambda fd: None)


        def test_rebinding_and_strings():
            go = p
            target = "os.close"
            go(target, side_effect=lambda fd: None)
            go("os." + "fsync", side_effect=lambda fd: None)


        def test_context(monkeypatch):
            with monkeypatch.context() as mp:
                mp.setattr(o, "close", lambda fd: None)


        def test_multiple():
            p.multiple(o, close=lambda fd: None, fsync=DEFAULT)


        def test_builtin_and_assignment():
            setattr(o, "close", lambda fd: None)
            o.fsync = lambda fd: None
        """,
    )
    assert found["os_patch"] == {
        "tests/test_sample.py::test_alias": 2,
        "tests/test_sample.py::test_rebinding_and_strings": 2,
        "tests/test_sample.py::test_context": 1,
        "tests/test_sample.py::test_multiple": 2,
        "tests/test_sample.py::test_builtin_and_assignment": 2,
    }


def test_os_patch_rule_names_scopes_and_keeps_helpers_apart(tmp_path: Path) -> None:
    found = _tree(
        tmp_path,
        """
        import os
        from unittest import mock

        mock.patch("os.close", side_effect=lambda fd: None)


        class TestLock:
            def test_close(self, monkeypatch):
                monkeypatch.setattr(os, "close", lambda fd: None)

            @mock.patch("os.fsync")
            def test_decorated(self, fake):
                assert fake


        def test_outer(monkeypatch):
            def install():
                monkeypatch.setattr(os, "close", lambda fd: None)

            install()


        def test_passes(monkeypatch):
            real_write = os.write

            def failing_write(fd, data):
                if fd == 3:
                    raise OSError("full")
                return real_write(fd, data)

            monkeypatch.setattr(os, "write", failing_write)


        def test_drops(monkeypatch):
            def failing_write(fd, data):
                raise OSError("full")

            monkeypatch.setattr(os, "write", failing_write)
        """,
    )
    assert found["os_patch"] == {
        "tests/test_sample.py::<module>": 1,
        "tests/test_sample.py::TestLock.test_close": 1,
        "tests/test_sample.py::TestLock.test_decorated": 1,
        "tests/test_sample.py::test_outer.install": 1,
        "tests/test_sample.py::test_drops": 1,
    }


def test_os_patch_rule_allows_a_pass_through_and_other_seams(tmp_path: Path) -> None:
    found = _tree(
        tmp_path,
        """
        import os
        from os import close as imported_close
        from unittest import mock

        from dataprune.storage.keep_alive import json_file
        from fakes import fake_close


        def _make_fake():
            real_fsync = os.fsync

            def fake(fd):
                if fd == 3:
                    raise OSError("full")
                return real_fsync(fd)

            return fake


        def test_wraps():
            real_fsync = os.fsync
            mock.patch("os.close", wraps=os.close)
            mock.patch("os.fsync", wraps=real_fsync)


        def test_recorder():
            closed = []
            real_close = os.close

            def record(fd):
                if fd == 99:
                    closed.append(fd)
                    return
                real_close(fd)

            mock.patch("os.close", side_effect=record)


        def test_module_capture(monkeypatch):
            def fake(fd):
                if fd != 3:
                    _REAL_FSYNC(fd)

            monkeypatch.setattr(os, "fsync", fake)


        def test_imported_original(monkeypatch):
            def fake(fd):
                if fd != 99:
                    imported_close(fd)

            monkeypatch.setattr(os, "close", fake)


        def test_default_capture(monkeypatch):
            def fake(fd, real=os.fsync):
                if fd != 3:
                    real(fd)

            monkeypatch.setattr(os, "fsync", fake)


        def test_factory(monkeypatch):
            monkeypatch.setattr(os, "fsync", _make_fake())


        def test_original_itself(monkeypatch):
            real_close = os.close
            monkeypatch.setattr(os, "close", real_close)


        def test_not_callable(monkeypatch):
            monkeypatch.setattr(os, "environ", {})
            mock.patch("os.environ", {})
            mock.patch.dict(os.environ, {"X": "1"})
            mock.patch.object(os, "sep", "/")
            monkeypatch.setattr(os, "O_CREAT", 0)


        def test_other_seam(monkeypatch):
            mock.patch.object(json_file, "close", lambda fd: None)
            mock.patch.object(json_file.FileKeepAliveRepo, "_open_lock_file", return_value=99)
            mock.patch("dataprune.storage.keep_alive.json_file.os", mock.MagicMock())
            monkeypatch.setattr(json_file, "close", lambda fd: None)


        def test_shadowed(os, monkeypatch):
            monkeypatch.setattr(os, "close", lambda fd: None)


        def test_reason(monkeypatch):
            monkeypatch.setattr(os, "geteuid", lambda: 0)  # os-patch: the user id is the input


        def test_imported_helper(monkeypatch):
            monkeypatch.setattr(os, "close", fake_close)


        _REAL_FSYNC = os.fsync
        """,
    )
    assert found["os_patch"] == {}


def test_baseline_problems_name_new_grown_and_stale_sites() -> None:
    problems = baseline_problems(
        "fixed_sleep",
        Counter({"tests/a.py::test_new": 1, "tests/a.py::test_grown": 3}),
        Counter({"tests/a.py::test_grown": 2, "tests/a.py::test_gone": 1}),
    )
    assert len(problems) == 3
    assert "lower or remove this entry" in problems[0]
    assert "baseline lists 2" in problems[1]
    assert "none in the baseline" in problems[2]


@pytest.mark.parametrize(
    "rule,needle",
    [
        ("self_signal", "interrupt_main_when"),
        ("fixed_sleep", "# fixed-sleep: <reason>"),
        ("time_bound", "# time-bound: <reason>"),
        ("trace_function", "tracing or profiling from tests/helpers.py"),
        ("os_patch", "# os-patch: <reason>"),
    ],
)
def test_baseline_problems_name_the_helper_or_marker(rule: str, needle: str) -> None:
    problems = baseline_problems(rule, Counter({"tests/a.py::test_new": 1}), Counter())
    assert len(problems) == 1
    assert needle in problems[0]


@pytest.mark.parametrize(
    "text,problem",
    [
        ("tests/b.py::test_b 1\ntests/a.py::test_a 1\n", "not sorted"),
        ("tests/a.py::test_a 1\ntests/a.py::test_a 2\n", "repeats"),
        ("tests/a.py::test_a\n", "malformed"),
        ("tests/a.py::test_a 0\n", "malformed"),
        ("tests/a.py::test_a -1\n", "malformed"),
        ("tests/a.py 1\n", "malformed"),
    ],
)
def test_baseline_files_stay_reviewable(tmp_path: Path, text: str, problem: str) -> None:
    path = tmp_path / "baseline.txt"
    path.write_text("# a note\n\n" + text, encoding="utf-8")
    with pytest.raises(ValueError, match=problem):
        load_baseline(path)


def test_scan_covers_the_tests_that_ship_and_skips_the_helpers(tmp_path: Path) -> None:
    tests = tmp_path / "tests"
    dropped = tests / "dropped"
    dropped.mkdir(parents=True)
    source = "import time\n\n\ndef test_sample():\n    time.sleep(1)\n"
    (tests / "test_sample.py").write_text(source, encoding="utf-8")
    (tests / "sync.py").write_text(source, encoding="utf-8")
    (dropped / "test_sample.py").write_text(source, encoding="utf-8")
    assert check_tree(tests)["fixed_sleep"] == {
        "tests/test_sample.py::test_sample": 1,
        "tests/dropped/test_sample.py::test_sample": 1,
    }
