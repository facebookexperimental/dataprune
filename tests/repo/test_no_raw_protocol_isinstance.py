# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
#

"""No raw ``isinstance``/``issubclass`` against a runtime-checkable protocol.

The stdlib protocol check caches per class and reads ``__annotations__``
through ``getattr`` across the candidate's MRO, which mutates a class
that defines none and keeps a class marked as a provider after its
method is gone. Capability detection goes through ``provides_protocol``,
which reads the members directly. A raw check in the product sources
or a plugin's sources, under any spelling of the protocol name, is a
regression. That includes a protocol reached through
``getattr`` on the protocols module and a protocol passed in as a
function parameter, the shape of a helper that forwards its protocol
argument to the check.
"""

from __future__ import annotations

import ast
from pathlib import Path

from helpers import TESTS_DIR

from dataprune.adapters import protocols as protocols_mod

REPO_ROOT = TESTS_DIR.parent
SRC_DIR = REPO_ROOT / "src"


def _protocol_names() -> set[str]:
    names = {
        name
        for name, obj in vars(protocols_mod).items()
        if name in protocols_mod.__all__
        and isinstance(obj, type)
        and getattr(obj, "_is_runtime_protocol", False)
    }
    assert names, "no runtime-checkable protocols found"
    return names


_DYNAMIC_PROTOCOL = "<protocol resolved at runtime>"


def _module_bindings(tree: ast.Module) -> dict[str, str]:
    """Local name -> dotted module path, from imports and rebindings."""
    bindings: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for item in node.names:
                bindings[item.asname or item.name.split(".")[0]] = item.name
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            for item in node.names:
                if item.name == "protocols":
                    bindings[item.asname or item.name] = (
                        f"{module}.protocols" if module else "protocols"
                    )
    for _ in range(3):
        changed = False
        for node in ast.walk(tree):
            targets: list[ast.expr] = []
            value: ast.expr | None = None
            if isinstance(node, ast.Assign):
                targets = list(node.targets)
                value = node.value
            elif isinstance(node, ast.AnnAssign) and node.value is not None:
                targets = [node.target]
                value = node.value
            else:
                continue
            resolved = _resolve_module(value, bindings)
            if resolved is None:
                continue
            for target in targets:
                if isinstance(target, ast.Name) and bindings.get(target.id) != resolved:
                    bindings[target.id] = resolved
                    changed = True
        if not changed:
            break
    return bindings


def _resolve_module(node: ast.expr, bindings: dict[str, str]) -> str | None:
    """Dotted module path ``node`` refers to, through local names."""
    if isinstance(node, ast.Name):
        return bindings.get(node.id)
    if isinstance(node, ast.Attribute):
        base = _resolve_module(node.value, bindings)
        return f"{base}.{node.attr}" if base is not None else None
    return None


def _is_protocols_module(node: ast.expr, module_bindings: dict[str, str]) -> bool:
    """True when ``node`` is the protocols module, under any import spelling."""
    if isinstance(node, ast.Name):
        resolved = module_bindings.get(node.id)
        if resolved is not None:
            return resolved == "dataprune.adapters.protocols"
        return node.id in ("protocols", "protocols_mod")
    if isinstance(node, ast.Attribute):
        return node.attr == "protocols"
    return False


def _getattr_protocol(
    node: ast.expr, module_bindings: dict[str, str], protocols: set[str]
) -> str | None:
    """Protocol name a ``getattr`` on the protocols module resolves to, or None.

    A constant attribute name that names a protocol resolves to it; any
    other attribute on the protocols module resolves to the runtime
    marker, since the check still tests a protocol, only one chosen at
    runtime.
    """
    if not isinstance(node, ast.Call):
        return None
    func = node.func
    is_getattr = isinstance(func, ast.Name) and func.id == "getattr"
    is_getattr = is_getattr or (isinstance(func, ast.Attribute) and func.attr == "getattr")
    if not is_getattr or len(node.args) < 2:
        return None
    if not _is_protocols_module(node.args[0], module_bindings):
        return None
    name = node.args[1]
    if isinstance(name, ast.Constant) and isinstance(name.value, str):
        return name.value if name.value in protocols else None
    return _DYNAMIC_PROTOCOL


def _resolve_to_protocol(
    node: ast.expr,
    bindings: dict[str, str],
    protocols: set[str],
    module_bindings: dict[str, str] | None = None,
) -> str | None:
    """Protocol name ``node`` refers to, or None when it is not one."""
    if isinstance(node, ast.Name):
        name = bindings.get(node.id, node.id)
        return name if name in protocols or name == _DYNAMIC_PROTOCOL else None
    if isinstance(node, ast.Attribute):
        return node.attr if node.attr in protocols else None
    if isinstance(node, ast.Subscript):
        return _resolve_to_protocol(node.slice, bindings, protocols, module_bindings)
    if isinstance(node, ast.Call):
        return _getattr_protocol(node, module_bindings or {}, protocols)
    return None


def _bindings(tree: ast.Module, protocols: set[str]) -> dict[str, str]:
    """Local name -> protocol name, from imports and rebindings in one file.

    A function parameter named ``protocol`` (or ending in
    ``_protocol``) carries a protocol into the function, so it seeds
    the runtime marker; a parameter annotated with a protocol (or
    ``type`` of one) seeds that protocol. Both propagate through
    rebindings like any other binding.
    """
    bindings: dict[str, str] = {}
    module_bindings = _module_bindings(tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            for item in node.names:
                if item.name in protocols:
                    bindings[item.asname or item.name] = item.name
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            args = list(node.args.posonlyargs) + list(node.args.args) + list(node.args.kwonlyargs)
            if node.args.vararg is not None:
                args.append(node.args.vararg)
            if node.args.kwarg is not None:
                args.append(node.args.kwarg)
            for arg in args:
                if arg.arg == "protocol" or arg.arg.endswith("_protocol"):
                    bindings[arg.arg] = _DYNAMIC_PROTOCOL
                elif arg.annotation is not None:
                    resolved = _resolve_to_protocol(
                        arg.annotation, bindings, protocols, module_bindings
                    )
                    if resolved is not None:
                        bindings[arg.arg] = resolved
    for _ in range(3):
        changed = False
        for node in ast.walk(tree):
            targets: list[ast.expr] = []
            value: ast.expr | None = None
            if isinstance(node, ast.Assign):
                targets = node.targets
                value = node.value
            elif isinstance(node, ast.AnnAssign) and node.value is not None:
                targets = [node.target]
                value = node.value
            else:
                continue
            if value is None:
                continue
            resolved = _resolve_to_protocol(value, bindings, protocols, module_bindings)
            if resolved is None:
                continue
            for target in targets:
                if isinstance(target, ast.Name) and bindings.get(target.id) != resolved:
                    bindings[target.id] = resolved
                    changed = True
        if not changed:
            break
    return bindings


def _checked_names(
    node: ast.expr,
    bindings: dict[str, str],
    protocols: set[str],
    module_bindings: dict[str, str],
) -> list[str]:
    """Type names a check tests against, with aliases resolved."""
    if isinstance(node, ast.Name):
        return [bindings.get(node.id, node.id)]
    if isinstance(node, ast.Attribute):
        return [node.attr]
    if isinstance(node, ast.Tuple):
        names: list[str] = []
        for element in node.elts:
            names.extend(_checked_names(element, bindings, protocols, module_bindings))
        return names
    if isinstance(node, ast.Subscript):
        return _checked_names(node.slice, bindings, protocols, module_bindings)
    if isinstance(node, ast.Call):
        resolved = _getattr_protocol(node, module_bindings, protocols)
        return [resolved] if resolved is not None else []
    return []


def _check_name(func: ast.expr) -> str | None:
    """``isinstance``/``issubclass`` for a check call, under any spelling."""
    if isinstance(func, ast.Name) and func.id in ("isinstance", "issubclass"):
        return func.id
    if isinstance(func, ast.Attribute) and func.attr in ("isinstance", "issubclass"):
        return func.attr
    return None


def _scan_roots() -> list[Path]:
    """Product sources plus the documented example plugin."""
    roots: list[Path] = [SRC_DIR]
    example = REPO_ROOT / "examples" / "plugin"
    if example.is_dir():
        roots.append(example)
    return roots


def _find_violations(root: Path, protocols: set[str]) -> list[str]:
    """Raw protocol checks under ``root``."""
    violations: list[str] = []
    for path in sorted(root.rglob("*.py")):
        tree = ast.parse(path.read_text())
        bindings = _bindings(tree, protocols)
        module_bindings = _module_bindings(tree)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            name = _check_name(node.func)
            if name is None or len(node.args) < 2:
                continue
            for checked in _checked_names(node.args[1], bindings, protocols, module_bindings):
                if checked == _DYNAMIC_PROTOCOL:
                    violations.append(
                        f"{path}:{node.lineno}: raw {name} against a protocol "
                        "resolved at runtime; use provides_protocol"
                    )
                elif checked in protocols:
                    violations.append(
                        f"{path}:{node.lineno}: raw {name} against protocol "
                        f"{checked}; use provides_protocol"
                    )
    return violations


def test_no_raw_protocol_isinstance() -> None:
    protocols = _protocol_names()
    violations: list[str] = []
    for root in _scan_roots():
        violations.extend(_find_violations(root, protocols))
    assert not violations, "raw protocol checks:\n" + "\n".join(violations)


def test_guard_catches_getattr_and_parameter_protocols(tmp_path: Path) -> None:
    """``getattr`` lookups and parameter-passed protocols are both caught."""
    protocols = _protocol_names()
    assert "UsageProvider" in protocols
    (tmp_path / "sample_getattr.py").write_text(
        "from dataprune.adapters import protocols\n"
        "isinstance(obj, getattr(protocols, 'UsageProvider'))\n"
        "proto = getattr(protocols, 'UsageProvider')\n"
        "isinstance(obj, proto)\n"
        "isinstance(obj, getattr(protocols, name))\n",
        encoding="utf-8",
    )
    (tmp_path / "sample_parameter.py").write_text(
        "def _wire(obj, protocol):\n"
        "    return isinstance(obj, protocol)\n"
        "\n"
        "\n"
        "def _typed(obj, cls: type[UsageProvider]):\n"
        "    return isinstance(obj, cls)\n",
        encoding="utf-8",
    )
    violations = _find_violations(tmp_path, protocols)
    assert len(violations) == 5, violations
    assert sum("UsageProvider" in violation for violation in violations) == 3, violations
    assert sum("resolved at runtime" in violation for violation in violations) == 2, violations


def test_guard_allows_plain_checks_and_other_getattr(tmp_path: Path) -> None:
    """Plain type checks and ``getattr`` on other modules stay allowed."""
    protocols = _protocol_names()
    (tmp_path / "sample_clean.py").write_text(
        "isinstance(obj, int)\n"
        "isinstance(obj, getattr(other, 'UsageProvider'))\n"
        "def _wire(obj, protocol):\n"
        "    return isinstance(obj, str)\n",
        encoding="utf-8",
    )
    assert not _find_violations(tmp_path, protocols)
