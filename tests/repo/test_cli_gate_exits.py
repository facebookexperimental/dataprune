# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Emit/checklist gate-exit ratchet: the allow-list only shrinks.

Every non-Click-command function in the emit/checklist helper
modules that exits directly is an offender. Names resolve through
each module's imports (including aliases and attribute chains),
then judge the origin: a call counts when it resolves to a
``NoReturn`` helper in ``dataprune.cli`` or to ``sys.exit``; a
raise counts for ``SystemExit`` and Click exceptions; ``.exit()``,
``.fail()`` and ``.abort()`` count on Click contexts only.
Today's offenders are allow-listed with the gate area that moves
them; each move removes its entries. The test fails when an
offender is missing from the list, and also when a listed function
no longer exits.
"""

from __future__ import annotations

import ast
import functools
from contextlib import suppress

import click
from helpers import TESTS_DIR

REPO_ROOT = TESTS_DIR.parent
CLI_ROOT = REPO_ROOT / "src" / "dataprune" / "cli"
MODULES = (
    CLI_ROOT / "commands" / "_emit_context.py",
    CLI_ROOT / "commands" / "_old_spellings.py",
)

#: Functions allowed to exit directly, by the gate area that moves
#: them out. Each move removes its entries; nothing is ever added.
ALLOW_LIST = {
    # _emit_context.py.
    "refuse_place_mismatch": "place gate",
    "refuse_stale_record": "stale-record gate",
    "_refuse_unfinished_run": "unfinished-run gate",
    "refuse_unfinished_or_unreadable_run": "unfinished-run gate",
    # The renderer for refusals services return: it moves next to
    # the emit and checklist commands that print them.
    "_render_precondition_refusal": "refusal renderer",
    # load_emit_context's helper: its store-read mapping moves with
    # the keep-alive preflight.
    "_check_emit_preconditions": "keep-alive preflight",
    "load_emit_context": "keep-alive preflight",
    # _old_spellings.py: the identity lead's code.
    "refuse_old_spelling_run": "table identity",
    "refuse_ambiguous_table": "table identity",
    "_exit_store_read_error": "table identity",
    "refuse_old_decision_rows": "table identity",
}

OWNERS = frozenset(
    {
        "unfinished-run gate",
        "stale-record gate",
        "place gate",
        "run selection",
        "refusal renderer",
        "keep-alive preflight",
        "publication",
        "table identity",
    }
)

_CLICK_CONTEXT_ORIGINS = frozenset({"click.Context", "click.core.Context"})
_GET_CONTEXT_ORIGINS = frozenset({"click.get_current_context", "click.core.get_current_context"})
_CONTEXT_METHODS = frozenset({"exit", "fail", "abort"})
_CLICK_EXIT_BASES = (click.ClickException, click.Abort, click.exceptions.Exit)


def _module_dotted(path) -> str:
    return ".".join(path.relative_to(REPO_ROOT / "src").with_suffix("").parts)


def _resolve_relative(module: str, level: int, name: str) -> str:
    """Dotted base of a from-import, resolving leading dots."""
    if level == 0:
        return name
    package = module.rpartition(".")[0].split(".")
    up = level - 1
    base = package[: len(package) - up] if up < len(package) else []
    return ".".join([*base, name] if name else base)


def _import_bindings(nodes, module: str) -> dict[str, str]:
    """Bound name -> dotted origin for import statements."""
    bound: dict[str, str] = {}
    for node in nodes:
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.asname:
                    bound[alias.asname] = alias.name
                else:
                    bound[alias.name.split(".")[0]] = alias.name.split(".")[0]
        elif isinstance(node, ast.ImportFrom):
            if any(alias.name == "*" for alias in node.names):
                continue
            base = _resolve_relative(module, node.level, node.module or "")
            for alias in node.names:
                bound[alias.asname or alias.name] = f"{base}.{alias.name}" if base else alias.name
    return bound


def _resolve(
    expr: ast.AST, bound: dict[str, str], locals_: frozenset[str] = frozenset()
) -> str | None:
    """Dotted origin of a name or attribute chain, or None.

    A function-local name shadows every import: a parameter named
    ``sys`` is not the ``sys`` module.
    """
    if isinstance(expr, ast.Name):
        if expr.id in locals_:
            return None
        return bound.get(expr.id)
    if isinstance(expr, ast.Attribute):
        base = _resolve(expr.value, bound, locals_)
        return f"{base}.{expr.attr}" if base is not None else None
    return None


def _is_noreturn(returns: ast.AST | None) -> bool:
    """True for a ``NoReturn`` return annotation, however spelled."""
    if isinstance(returns, ast.Name):
        return returns.id == "NoReturn"
    if isinstance(returns, ast.Constant):
        return returns.value == "NoReturn"
    if isinstance(returns, ast.Attribute):
        return returns.attr == "NoReturn"
    return False


@functools.cache
def _collect_exit_helpers() -> tuple[frozenset[str], frozenset[tuple[str, str]]]:
    """NoReturn functions in ``dataprune.cli``: origins and (module, name)."""
    origins: set[str] = set()
    shorts: set[tuple[str, str]] = set()
    for path in sorted(CLI_ROOT.rglob("*.py")):
        _collect_from_module(path, origins, shorts)
    return frozenset(origins), frozenset(shorts)


def _collect_from_module(path, origins: set[str], shorts: set[tuple[str, str]]) -> None:
    """Add one module's NoReturn functions to the helper inventory."""
    module = _module_dotted(path)
    tree = ast.parse(path.read_text())

    def visit(node: ast.AST, prefix: str) -> None:
        for child in ast.iter_child_nodes(node):
            if not isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            qualified = f"{prefix}.{child.name}" if prefix else child.name
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) and _is_noreturn(
                child.returns
            ):
                origins.add(f"{module}.{qualified}")
                shorts.add((module, child.name))
            visit(child, qualified)

    visit(tree, "")


def _is_click_command(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    """True when the function is a Click command (which may exit).

    Attribute-based on purpose: ``@group.command()`` on a group
    value cannot resolve statically, so any ``.command()`` or
    ``.group()`` decorator counts.
    """
    for decorator in fn.decorator_list:
        target = decorator.func if isinstance(decorator, ast.Call) else decorator
        if isinstance(target, ast.Attribute) and target.attr in {"command", "group"}:
            return True
    return False


def _assigned_names(target: ast.AST, found: set[str]) -> None:
    """Name targets bound by an assignment target, recursively."""
    if isinstance(target, ast.Name):
        found.add(target.id)
    elif isinstance(target, ast.Starred):
        _assigned_names(target.value, found)
    elif isinstance(target, (ast.Tuple, ast.List)):
        for element in target.elts:
            _assigned_names(element, found)


def _function_locals(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
    """Names bound in the function body, excluding nested definitions.

    Walrus targets inside lambdas bind here (lambdas have no scope
    of their own), so lambda bodies contribute those alone.
    """
    found: set[str] = set()
    for arg in (*fn.args.args, *fn.args.kwonlyargs):
        found.add(arg.arg)
    for arg in (fn.args.vararg, fn.args.kwarg):
        if arg is not None:
            found.add(arg.arg)
    stack: list[ast.AST] = list(fn.body)
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node.name:
                found.add(node.name)
            continue
        if isinstance(node, ast.Lambda):
            for sub in ast.walk(node):
                if isinstance(sub, ast.NamedExpr) and isinstance(sub.target, ast.Name):
                    found.add(sub.target.id)
            continue
        if isinstance(node, ast.Assign):
            for target in node.targets:
                _assigned_names(target, found)
        elif isinstance(node, (ast.AnnAssign, ast.For)):
            _assigned_names(node.target, found)
        elif isinstance(node, ast.With):
            for item in node.items:
                if item.optional_vars is not None:
                    _assigned_names(item.optional_vars, found)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            found.add(node.name)
        elif isinstance(node, ast.NamedExpr) and isinstance(node.target, ast.Name):
            found.add(node.target.id)
        stack.extend(ast.iter_child_nodes(node))
    return found


def _is_context_annotation(
    expr: ast.AST, bound: dict[str, str], locals_: frozenset[str] = frozenset()
) -> bool:
    """True when the annotation names ``click.Context``, however spelled."""
    stack: list[ast.AST] = [expr]
    while stack:
        node = stack.pop()
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            with suppress(SyntaxError):
                stack.append(ast.parse(node.value, mode="eval").body)
            continue
        if (
            isinstance(node, (ast.Name, ast.Attribute))
            and _resolve(node, bound, locals_) in _CLICK_CONTEXT_ORIGINS
        ):
            return True
        stack.extend(ast.iter_child_nodes(node))
    return False


def _is_get_context_call(
    expr: ast.AST, bound: dict[str, str], locals_: frozenset[str] = frozenset()
) -> bool:
    """True for a ``click.get_current_context()`` call, however imported."""
    return (
        isinstance(expr, ast.Call) and _resolve(expr.func, bound, locals_) in _GET_CONTEXT_ORIGINS
    )


def _context_names(
    fn: ast.FunctionDef | ast.AsyncFunctionDef,
    bound: dict[str, str],
    extra: frozenset[str] = frozenset(),
) -> set[str]:
    """Names holding a Click context: annotations plus assignment flow.

    Seeds are the conventional ``ctx``, parameters annotated as
    ``click.Context``, and annotations on assignments; a name
    assigned from one of those (or from ``get_current_context()``)
    joins them. Monotonic by design: a reassignment never removes
    a name, so a context stored early stays one. ``extra`` carries
    an enclosing scope's seeds into a nested definition.
    """
    known: set[str] = {"ctx"} | set(extra)
    locals_ = _function_locals(fn)
    frozen = frozenset(locals_)
    for arg in (*fn.args.args, *fn.args.kwonlyargs):
        if arg.annotation is not None and _is_context_annotation(arg.annotation, bound, frozen):
            known.add(arg.arg)
    assigns: list[tuple[list[str], ast.AST | None, ast.AST | None]] = []
    stack: list[ast.AST] = list(fn.body)
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            continue
        if isinstance(node, ast.Assign):
            targets: list[str] = []
            for target in node.targets:
                names: set[str] = set()
                _assigned_names(target, names)
                targets.extend(sorted(names))
            assigns.append((targets, node.value, None))
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            assigns.append(([node.target.id], node.value, node.annotation))
        stack.extend(ast.iter_child_nodes(node))
    for _ in range(len(assigns) + 1):
        grown = False
        for targets, value, annotation in assigns:
            annotated = annotation is not None and _is_context_annotation(annotation, bound, frozen)
            assigned = value is not None and (
                _is_get_context_call(value, bound, frozen)
                or (isinstance(value, ast.Name) and value.id in known)
            )
            if annotated or assigned:
                for target in targets:
                    if target not in known:
                        known.add(target)
                        grown = True
        if not grown:
            break
    return known


def _resolve_call_target(
    func: ast.AST,
    bound: dict[str, str],
    locals_: set[str],
    module: str,
    helper_shorts: frozenset[tuple[str, str]],
) -> str | None:
    """Dotted origin of a call target, or None when it cannot resolve."""
    if isinstance(func, ast.Name):
        if func.id in locals_:
            return None
        if func.id in bound:
            return bound[func.id]
        if (module, func.id) in helper_shorts:
            return f"{module}.{func.id}"
        return None
    return _resolve(func, bound, frozenset(locals_))


def _resolve_raised_class(
    exc: ast.AST,
    bound: dict[str, str],
    locals_: set[str],
    module: str,
    module_defs: frozenset[str],
) -> str | None:
    """Dotted origin of a raised class, or None when it cannot resolve."""
    target = exc.func if isinstance(exc, ast.Call) else exc
    if isinstance(target, ast.Name):
        if target.id in locals_ or target.id in module_defs:
            return None
        if target.id in bound:
            return bound[target.id]
        if target.id == "SystemExit":
            return "builtins.SystemExit"
        return None
    return _resolve(target, bound, frozenset(locals_))


def _is_click_exit_class(origin: str | None) -> bool:
    """True when the origin is a Click exception, abort, or exit."""
    if origin is None or not origin.startswith("click."):
        return False
    current: object = click
    for part in origin.split(".")[1:]:
        current = getattr(current, part, None)
        if current is None:
            return False
    return isinstance(current, type) and issubclass(current, _CLICK_EXIT_BASES)


def _receiver_is_context(
    receiver: ast.AST,
    bound: dict[str, str],
    context_names: set[str],
    locals_: frozenset[str],
) -> bool:
    """True when a method receiver holds a Click context."""
    if isinstance(receiver, ast.Name):
        return receiver.id in context_names
    return _is_get_context_call(receiver, bound, locals_)


def _own_direct_exits(
    fn: ast.FunctionDef | ast.AsyncFunctionDef,
    *,
    module: str,
    bound: dict[str, str],
    helpers: frozenset[str],
    helper_shorts: frozenset[tuple[str, str]],
    module_defs: frozenset[str],
    seeds: frozenset[str] = frozenset(),
) -> list[str]:
    """Direct exits in the function body, excluding nested definitions.

    Lambda bodies count here: a lambda's exits belong to the
    function that encloses it.
    """
    locals_ = _function_locals(fn)
    context_names = _context_names(fn, bound, seeds - locals_)
    kinds: list[str] = []
    stack: list[ast.AST] = list(fn.body)
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            method = node.func.attr
            if method in _CONTEXT_METHODS and _receiver_is_context(
                node.func.value, bound, context_names, frozenset(locals_)
            ):
                kinds.append(f"{node.lineno}: {ast.unparse(node.func.value)}.{method}()")
        if isinstance(node, ast.Call):
            origin = _resolve_call_target(node.func, bound, locals_, module, helper_shorts)
            if origin is not None and (origin in helpers or origin == "sys.exit"):
                kinds.append(f"{node.lineno}: call {origin}")
        elif isinstance(node, ast.Raise) and node.exc is not None:
            origin = _resolve_raised_class(node.exc, bound, locals_, module, module_defs)
            if origin == "builtins.SystemExit" or _is_click_exit_class(origin):
                kinds.append(f"{node.lineno}: raise {origin}")
        stack.extend(ast.iter_child_nodes(node))
    return sorted(kinds)


def _module_defs(tree: ast.AST) -> frozenset[str]:
    """Top-level function and class names in the module."""
    return frozenset(
        node.name
        for node in ast.iter_child_nodes(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    )


def find_offenders(source: str, *, module: str) -> dict[str, list[str]]:
    """Non-command functions with direct exits, by (possibly nested) name."""
    helpers, helper_shorts = _collect_exit_helpers()
    tree = ast.parse(source)
    module_bound = _import_bindings([node for node in ast.iter_child_nodes(tree)], module)
    module_defs = _module_defs(tree)

    def function_imports(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> dict[str, str]:
        found: list[ast.AST] = []
        stack: list[ast.AST] = list(fn.body)
        while stack:
            node = stack.pop()
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                found.append(node)
            stack.extend(ast.iter_child_nodes(node))
        return _import_bindings(found, module)

    def visit(
        node: ast.AST,
        scope: str | None,
        bound: dict[str, str],
        seeds: frozenset[str],
        found: dict[str, list[str]],
    ) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if _is_click_command(child):
                    # Commands may exit, nested helpers included.
                    continue
                name = child.name if scope is None else f"{scope}.{child.name}"
                child_bound = dict(bound)
                child_bound.update(function_imports(child))
                kinds = _own_direct_exits(
                    child,
                    module=module,
                    bound=child_bound,
                    helpers=helpers,
                    helper_shorts=helper_shorts,
                    module_defs=module_defs,
                    seeds=seeds,
                )
                if kinds:
                    found[name] = kinds
                nested_seeds = seeds | _context_names(child, child_bound)
                nested_seeds -= _function_locals(child)
                visit(child, name, child_bound, frozenset(nested_seeds), found)
            else:
                visit(child, scope, bound, seeds, found)

    offenders: dict[str, list[str]] = {}
    visit(tree, None, module_bound, frozenset(), offenders)
    return offenders


def check_allowance(
    offenders_by_file: dict[str, dict[str, list[str]]], allow: dict[str, str]
) -> tuple[dict[str, list[str]], list[str]]:
    """Offenders missing from the allow-list, and stale allow-list entries."""
    missing: dict[str, list[str]] = {}
    for path, offenders in offenders_by_file.items():
        unlisted = {name: kinds for name, kinds in offenders.items() if name not in allow}
        if unlisted:
            missing[path] = [
                f"{name} ({', '.join(kinds)})" for name, kinds in sorted(unlisted.items())
            ]
    current = {name for offenders in offenders_by_file.values() for name in offenders}
    stale = sorted(name for name in allow if name not in current)
    return missing, stale


def _current_offenders() -> dict[str, dict[str, list[str]]]:
    return {
        str(path.relative_to(REPO_ROOT)): find_offenders(
            path.read_text(), module=_module_dotted(path)
        )
        for path in MODULES
    }


def test_gate_exits_are_allow_listed() -> None:
    missing, _stale = check_allowance(_current_offenders(), ALLOW_LIST)
    assert not missing, (
        "non-command functions that exit directly must be on the allow-list "
        f"(or moved to services): {missing}"
    )


def test_allow_list_only_shrinks() -> None:
    _missing, stale = check_allowance(_current_offenders(), ALLOW_LIST)
    assert not stale, (
        f"allow-listed functions that no longer exit must be removed from the list: {stale}"
    )


def test_allow_list_owners_are_known() -> None:
    unknown = {name: owner for name, owner in ALLOW_LIST.items() if owner not in OWNERS}
    assert not unknown, f"allow-list owners must name a known gate area: {unknown}"


def test_self_check_missing_and_stale_fire() -> None:
    source = (
        "from dataprune.cli.output import exit_message\n"
        "\n"
        "\n"
        "def new_gate():\n"
        "    exit_message('no', stderr=True)\n"
        "\n"
        "\n"
        "def moved_away():\n"
        "    return None\n"
    )
    offenders = {"probe.py": find_offenders(source, module="probe")}
    assert offenders == {"probe.py": {"new_gate": ["5: call dataprune.cli.output.exit_message"]}}
    missing, stale = check_allowance(offenders, {"moved_away": "unfinished-run gate"})
    assert missing == {"probe.py": ["new_gate (5: call dataprune.cli.output.exit_message)"]}
    assert stale == ["moved_away"]


def test_self_check_import_forms() -> None:
    source = (
        "import dataprune.cli.output as output\n"
        "from dataprune.cli.store import exit_store_busy as fail\n"
        "\n"
        "\n"
        "def via_attribute():\n"
        '    output.exit_usage("no")\n'
        "\n"
        "\n"
        "def via_alias():\n"
        "    fail()\n"
        "\n"
        "\n"
        "def exit_foo():\n"
        "    return 1\n"
        "\n"
        "\n"
        "def calls_unannotated():\n"
        "    return exit_foo()\n"
    )
    assert find_offenders(source, module="probe") == {
        "via_attribute": ["6: call dataprune.cli.output.exit_usage"],
        "via_alias": ["10: call dataprune.cli.store.exit_store_busy"],
    }
    shadowed = (
        "from dataprune.cli.output import exit_message\n"
        "\n"
        "\n"
        "def shadowed_param(exit_message):\n"
        '    exit_message("no")\n'
    )
    assert find_offenders(shadowed, module="probe") == {}


def test_self_check_sys_exit_forms() -> None:
    source = (
        "import sys\n"
        "import sys as _s\n"
        "from sys import exit\n"
        "\n"
        "\n"
        "def via_module():\n"
        "    sys.exit(1)\n"
        "\n"
        "\n"
        "def via_alias():\n"
        "    _s.exit(1)\n"
        "\n"
        "\n"
        "def via_from_import():\n"
        "    exit(1)\n"
        "\n"
        "\n"
        "def not_an_exit():\n"
        "    return sys.exc_info()\n"
    )
    assert find_offenders(source, module="probe") == {
        "via_module": ["7: call sys.exit"],
        "via_alias": ["11: call sys.exit"],
        "via_from_import": ["15: call sys.exit"],
    }


def test_self_check_click_forms() -> None:
    source = (
        "import click\n"
        "from click import BadParameter, UsageError\n"
        "\n"
        "\n"
        "def qualified():\n"
        '    raise click.exceptions.UsageError("no")\n'
        "\n"
        "\n"
        "def from_import():\n"
        '    raise UsageError("no")\n'
        "\n"
        "\n"
        "def abort():\n"
        "    raise click.Abort()\n"
        "\n"
        "\n"
        "def bad_param():\n"
        '    raise BadParameter("no")\n'
        "\n"
        "\n"
        "def click_exception():\n"
        '    raise click.ClickException("no")\n'
        "\n"
        "\n"
        "def value_error():\n"
        '    raise ValueError("no")\n'
    )
    assert find_offenders(source, module="probe") == {
        "qualified": ["6: raise click.exceptions.UsageError"],
        "from_import": ["10: raise click.UsageError"],
        "abort": ["14: raise click.Abort"],
        "bad_param": ["18: raise click.BadParameter"],
        "click_exception": ["22: raise click.ClickException"],
    }
    local_shadow = (
        "class UsageError(Exception):\n"
        "    pass\n"
        "\n"
        "\n"
        "def local_shadow():\n"
        '    raise UsageError("no")\n'
    )
    assert find_offenders(local_shadow, module="probe") == {}


def test_self_check_system_exit() -> None:
    source = (
        "def dies():\n"
        "    raise SystemExit(1)\n"
        "\n"
        "\n"
        "def handles():\n"
        "    try:\n"
        "        pass\n"
        "    except SystemExit:\n"
        "        pass\n"
    )
    assert find_offenders(source, module="probe") == {"dies": ["2: raise builtins.SystemExit"]}


def test_self_check_context_exits() -> None:
    source = (
        "import click\n"
        "from click import get_current_context\n"
        "\n"
        "\n"
        "def conventional(ctx):\n"
        "    ctx.exit(1)\n"
        "\n"
        "\n"
        "def annotated(c: click.Context):\n"
        '    c.fail("no")\n'
        "\n"
        "\n"
        "def aliased(c: click.Context):\n"
        "    held = c\n"
        "    held.abort()\n"
        "\n"
        "\n"
        "def current():\n"
        "    get_current_context().exit()\n"
        "\n"
        "\n"
        "def stored():\n"
        "    held = click.get_current_context()\n"
        "    held.exit()\n"
        "\n"
        "\n"
        "def string_annotated(c: 'click.Context'):\n"
        "    c.exit()\n"
        "\n"
        "\n"
        "def plain_object(lock):\n"
        "    lock.exit()\n"
        "\n"
        "\n"
        "def plain_fail(pool):\n"
        '    pool.fail("x")\n'
    )
    assert find_offenders(source, module="probe") == {
        "conventional": ["6: ctx.exit()"],
        "annotated": ["10: c.fail()"],
        "aliased": ["15: held.abort()"],
        "current": ["19: get_current_context().exit()"],
        "stored": ["24: held.exit()"],
        "string_annotated": ["28: c.exit()"],
    }


def test_self_check_lambdas_and_nesting() -> None:
    source = (
        "from dataprune.cli.output import exit_message\n"
        "\n"
        "\n"
        "def encloses():\n"
        "    run = lambda: exit_message('no')\n"
        "\n"
        "\n"
        "def pure():\n"
        "    run = lambda value: value + 1\n"
        "\n"
        "\n"
        "def outer():\n"
        "    def inner():\n"
        "        exit_message('no')\n"
        "    inner()\n"
    )
    assert find_offenders(source, module="probe") == {
        "encloses": ["5: call dataprune.cli.output.exit_message"],
        "outer.inner": ["14: call dataprune.cli.output.exit_message"],
    }
