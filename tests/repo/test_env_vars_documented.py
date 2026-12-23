# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Every env var the product reads appears in docs/environment.md, and every var listed there is read.

The collected set comes from registered adapters' option specs and
from ``os.environ``/``getenv`` call sites with literal or
module-constant arguments (including loop bindings and function
parameters called with literals). The documented set comes from the
reference tables' first cells only.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

from helpers import TESTS_DIR

from dataprune.adapters import ADAPTER_REGISTRY
from dataprune.adapters._accessors import adapter_option_specs

ROOT = TESTS_DIR.parent
DOC = ROOT / "docs" / "environment.md"
_NAME = re.compile(r"`([A-Za-z][A-Za-z0-9_]*)`")
_PROXY_VARS = {"HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "http_proxy", "https_proxy", "no_proxy"}


def _string_values(node: ast.AST) -> set[str]:
    """String literals in a constant expression: one string, or a tuple of them."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return {node.value}
    if isinstance(node, ast.Tuple):
        values: set[str] = set()
        for elt in node.elts:
            values.update(_string_values(elt))
        return values
    return set()


def _is_environ_get(func: ast.AST) -> bool:
    """True for os.environ.get / os.environ[...] / os.getenv / getenv."""
    if isinstance(func, ast.Name):
        return func.id == "getenv"
    if not (isinstance(func, ast.Attribute) and func.attr in ("get", "getenv")):
        return False
    value = func.value
    if isinstance(value, ast.Attribute):
        return (
            value.attr == "environ" and isinstance(value.value, ast.Name) and value.value.id == "os"
        )
    return isinstance(value, ast.Name) and value.id == "os"


def _is_environ_subscript(node: ast.AST) -> ast.AST | None:
    if not isinstance(node, ast.Subscript):
        return None
    value = node.value
    if (
        isinstance(value, ast.Attribute)
        and value.attr == "environ"
        and isinstance(value.value, ast.Name)
        and value.value.id == "os"
    ):
        return node.slice
    return None


def _collect_from_file(path: Path) -> tuple[set[str], set[tuple[str, str]]]:
    """Names read in one file, plus its param-read functions.

    Returns (names, param_reads) where param_reads holds (function
    name, parameter name) for parameters a function reads through
    os.environ.get. Loop bindings are scoped to their loop: the same
    name bound by several loops in one file must not leak values
    across them.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names: set[str] = set()
    constants: dict[str, set[str]] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Name):
                constants[target.id] = _string_values(node.value)
    param_reads: set[tuple[str, str]] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            params = [a.arg for a in node.args.args]
            for child in ast.walk(node):
                if isinstance(child, ast.Call) and _is_environ_get(child.func):
                    arg = child.args[0] if child.args else None
                    if isinstance(arg, ast.Name) and arg.id in params:
                        param_reads.add((node.name, arg.id))
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and _is_urllib_proxy_call(node.func):
            # urllib reads the proxy variables (both cases) for
            # getproxies / proxy_bypass, without an os.environ call.
            names.update(_PROXY_VARS)
        if isinstance(node, ast.For) and isinstance(node.target, ast.Name):
            values = _resolve_iter(node.iter, constants)
            if values:
                for child in ast.walk(node):
                    if isinstance(child, ast.Call) and _is_environ_get(child.func):
                        arg = child.args[0] if child.args else None
                        if isinstance(arg, ast.Name) and arg.id == node.target.id:
                            names.update(values)
        if isinstance(node, (ast.GeneratorExp, ast.ListComp, ast.SetComp, ast.DictComp)):
            # The comprehension's element lives in the expression node,
            # not in the comprehension itself.
            for gen in node.generators:
                if not isinstance(gen.target, ast.Name):
                    continue
                values = _resolve_iter(gen.iter, constants)
                if not values:
                    continue
                for child in ast.walk(node):
                    if isinstance(child, ast.Call) and _is_environ_get(child.func):
                        arg = child.args[0] if child.args else None
                        if isinstance(arg, ast.Name) and arg.id == gen.target.id:
                            names.update(values)
        arg: ast.AST | None = None
        if isinstance(node, ast.Call) and _is_environ_get(node.func):
            arg = node.args[0] if node.args else None
        elif isinstance(node, ast.Subscript):
            arg = _is_environ_subscript(node)
        if arg is None:
            continue
        if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
            names.add(arg.value)
        elif isinstance(arg, ast.Name):
            names.update(constants.get(arg.id, set()))
    return names, param_reads


def _is_urllib_proxy_call(func: ast.AST) -> bool:
    """True for urllib.request.getproxies / proxy_bypass / getproxies_environment."""
    return (
        isinstance(func, ast.Attribute)
        and func.attr in ("getproxies", "proxy_bypass", "getproxies_environment")
        and isinstance(func.value, ast.Attribute)
        and func.value.attr == "request"
        and isinstance(func.value.value, ast.Name)
        and func.value.value.id == "urllib"
    )


def _resolve_iter(node: ast.AST, constants: dict[str, set[str]]) -> set[str]:
    """String values of a for-loop iterable: a literal tuple, or a constant."""
    values = _string_values(node)
    if values:
        return values
    if isinstance(node, ast.Name):
        return set(constants.get(node.id, set()))
    return set()


def _read_vars() -> set[str]:
    """Every env var name the product reads."""
    names: set[str] = set()
    for adapter in sorted(ADAPTER_REGISTRY):
        for spec in adapter_option_specs(adapter):
            names.update(spec.env)
    files = sorted((ROOT / "src" / "dataprune").rglob("*.py"))
    parsed = {path: _collect_from_file(path) for path in files}
    for names_in_file, _ in parsed.values():
        names.update(names_in_file)
    # Function parameters read through os.environ.get: resolve them
    # from literal arguments at the call sites.
    for path, (_, param_reads) in parsed.items():
        if not param_reads:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        funcs = {
            node.name: [a.arg for a in node.args.args]
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef)
        }
        for func_name, param in param_reads:
            params = funcs.get(func_name, [])
            if param not in params:
                continue
            position = params.index(param)
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call):
                    continue
                callee = node.func
                if not (isinstance(callee, ast.Name) and callee.id == func_name):
                    continue
                arg: ast.AST | None = None
                if position < len(node.args):
                    arg = node.args[position]
                else:
                    for kw in node.keywords:
                        if kw.arg == param:
                            arg = kw.value
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                    names.add(arg.value)
    return names


def _documented_vars() -> set[str]:
    """Env var names in the reference tables' first cells."""
    names: set[str] = set()
    for line in DOC.read_text(encoding="utf-8").splitlines():
        if not line.startswith("| "):
            continue
        first = line.split("|")[1]
        for part in first.split(","):
            names.update(_NAME.findall(part))
    return names


def test_every_read_var_is_documented() -> None:
    missing = _read_vars() - _documented_vars()
    assert not missing, f"env vars read but not in docs/environment.md: {sorted(missing)}"


def test_every_documented_var_is_read() -> None:
    stale = _documented_vars() - _read_vars()
    assert not stale, f"env vars in docs/environment.md but not read: {sorted(stale)}"
