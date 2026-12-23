# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
#

"""No test adds or removes a protocol method on a shared adapter class.

Adding a protocol method to a shared adapter class changes what the
class provides for every test that runs after it in the same worker,
and removing one does the same in reverse. The variant a test needs
belongs on a throwaway subclass registered under the adapter name
for that test. Replacing a method the class already defines keeps
what it provides, so it stays allowed.

The check covers every spelling of the class: a bare name, an import
alias, a module attribute, a dotted string, a local rebinding, and
the bare ``setattr``/``delattr`` builtins, plus ``del`` of a method
and assigning a method onto the class (``Cls.meth = ...``).
It also covers the dotted-string form where the class is the
second-to-last component (``"...DuckDBAdapter.describe"``) and
``mock.patch``/``mock.patch.object``/``mock.patch.multiple`` with
``create=True``, which add a missing attribute instead of replacing
one, under any spelling of the mock import: ``patch`` imported
directly, through ``unittest.mock``, or aliased (``patch as p``),
and rebound to a local name. A patch whose class is computed at runtime cannot be resolved
here; the ``__dict__`` snapshot fixture in the root conftest is the
backstop for those, failing any test that leaves an adapter class
changed.
"""

from __future__ import annotations

import ast
from pathlib import Path

from helpers import TESTS_DIR

import dataprune.adapters as adapters_mod
from dataprune.adapters import protocols as protocols_mod
from dataprune.adapters._contract import _protocol_members as _contract_protocol_members


def _protocol_members() -> set[str]:
    members: set[str] = set()
    for name, obj in vars(protocols_mod).items():
        if (
            name in protocols_mod.__all__
            and isinstance(obj, type)
            and getattr(obj, "_is_protocol", False)
        ):
            attrs = _contract_protocol_members(obj)
            if attrs is not None:
                members.update(attrs)
    return members


def _shared_adapter_classes() -> dict[str, type]:
    return {cls.__name__: cls for cls in adapters_mod.ADAPTER_REGISTRY.values()}


def _defines_natively(cls: type, attr: str) -> bool:
    return any(attr in base.__dict__ for base in cls.__mro__)


def _resolve_class(node: ast.expr, aliases: dict[str, str], classes: dict[str, type]) -> str | None:
    """Adapter class name ``node`` refers to, or None when it is not one."""
    if isinstance(node, ast.Name):
        name = aliases.get(node.id, node.id)
        return name if name in classes else None
    if isinstance(node, ast.Attribute):
        return node.attr if node.attr in classes else None
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        name = node.value.rsplit(".", 1)[-1]
        return name if name in classes else None
    return None


def _dotted_target(value: str, classes: dict[str, type]) -> tuple[str, str] | None:
    """(class, attr) for a dotted path ending in ``<Class>.<attr>``, or None."""
    parts = value.split(".")
    if len(parts) >= 2 and parts[-2] in classes:
        return parts[-2], parts[-1]
    return None


def _mock_bindings(tree: ast.Module) -> dict[str, str]:
    """Local name -> dotted mock path, from imports and rebindings in one file.

    ``from unittest.mock import patch as p`` binds ``p`` to
    ``unittest.mock.patch``; ``import unittest.mock as m`` binds ``m`` to
    ``unittest.mock``; a rebinding (``p = patch``) follows the same
    resolution to a fixed point. Names bound to anything else are
    absent, so a local helper named ``patch`` keeps its own meaning.
    """
    bindings: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for item in node.names:
                bindings[item.asname or item.name.split(".")[0]] = item.name
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            for item in node.names:
                bindings[item.asname or item.name] = (
                    f"{module}.{item.name}" if module else item.name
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
            resolved = _resolve_dotted(value, bindings) if value is not None else None
            if resolved is None:
                continue
            for target in targets:
                if isinstance(target, ast.Name) and bindings.get(target.id) != resolved:
                    bindings[target.id] = resolved
                    changed = True
        if not changed:
            break
    return bindings


def _resolve_dotted(node: ast.expr, bindings: dict[str, str]) -> str | None:
    """Dotted path ``node`` refers to, through local import/rebinding names."""
    if isinstance(node, ast.Name):
        return bindings.get(node.id, node.id)
    if isinstance(node, ast.Attribute):
        base = _resolve_dotted(node.value, bindings)
        return f"{base}.{node.attr}" if base is not None else None
    return None


def _mock_kind(func: ast.expr, bindings: dict[str, str]) -> str | None:
    """``patch``, ``patch.object`` or ``patch.multiple`` for a mock call, or None.

    The resolved dotted path decides: ``patch.object`` spells as
    ``...mock.patch.object`` whether ``patch`` came from a direct import, a
    module attribute, or an alias. A name bound to something that is not
    a mock patch keeps its own meaning. When the root name is unbound,
    the older component check still applies, so a patch through a
    computed helper is not silently missed.
    """
    dotted = _resolve_dotted(func, bindings)
    if dotted is None:
        return None
    for kind, suffix in (
        ("patch.object", "patch.object"),
        ("patch.multiple", "patch.multiple"),
        ("patch", "patch"),
    ):
        if dotted == suffix or dotted.endswith("mock." + suffix):
            return kind
    cur: ast.expr = func
    while isinstance(cur, ast.Attribute):
        cur = cur.value
    if isinstance(cur, ast.Name) and cur.id in bindings:
        return None
    parts: list[str] = []
    cur = func
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if not isinstance(cur, ast.Name):
        return None
    parts.append(cur.id)
    parts.reverse()
    if "patch" not in parts:
        return None
    if parts[-1] == "object":
        return "patch.object"
    if parts[-1] == "multiple":
        return "patch.multiple"
    if parts[-1] == "patch":
        return "patch"
    return None


def _creates(node: ast.Call, kind: str) -> bool:
    """True when a mock patch call passes a literal ``create=True``."""
    for keyword in node.keywords:
        if keyword.arg == "create" and isinstance(keyword.value, ast.Constant):
            return bool(keyword.value.value)
    index = {"patch.object": 4, "patch": 3}.get(kind)
    if index is not None and len(node.args) > index and isinstance(node.args[index], ast.Constant):
        return bool(node.args[index].value)
    return False


def _aliases(tree: ast.Module, classes: dict[str, type]) -> dict[str, str]:
    """Local name -> adapter class name, from imports and rebindings."""
    aliases: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            for item in node.names:
                if item.name in classes:
                    aliases[item.asname or item.name] = item.name
    for _ in range(2):
        for node in ast.walk(tree):
            if not isinstance(node, ast.Assign) or len(node.targets) != 1:
                continue
            target = node.targets[0]
            if not isinstance(target, ast.Name):
                continue
            resolved = _resolve_class(node.value, aliases, classes)
            if resolved is not None:
                aliases[target.id] = resolved
    return aliases


def _attribute_targets(target: ast.expr) -> list[ast.Attribute]:
    """Attribute targets of an assignment target, flattening tuples."""
    if isinstance(target, ast.Attribute):
        return [target]
    if isinstance(target, (ast.Tuple, ast.List)):
        found: list[ast.Attribute] = []
        for element in target.elts:
            found.extend(_attribute_targets(element))
        return found
    return []


def _find_violations(root: Path, classes: dict[str, type], protocol_members: set[str]) -> list[str]:
    """Violations of the shared-adapter-class rule under ``root``."""
    violations: list[str] = []
    for path in sorted(root.rglob("*.py")):
        tree = ast.parse(path.read_text())
        aliases = _aliases(tree, classes)
        mock_bindings = _mock_bindings(tree)
        for node in ast.walk(tree):
            if isinstance(node, ast.Delete):
                for target in node.targets:
                    if not isinstance(target, ast.Attribute):
                        continue
                    cls_name = _resolve_class(target.value, aliases, classes)
                    if cls_name is not None and target.attr in protocol_members:
                        violations.append(
                            f"{path}:{node.lineno}: del removes protocol method "
                            f"{cls_name}.{target.attr}; put the removal on a "
                            "throwaway subclass"
                        )
                continue
            if isinstance(node, (ast.Assign, ast.AnnAssign)):
                if isinstance(node, ast.AnnAssign) and node.value is None:
                    continue
                targets = list(node.targets) if isinstance(node, ast.Assign) else [node.target]
                for target in targets:
                    for attribute in _attribute_targets(target):
                        cls_name = _resolve_class(attribute.value, aliases, classes)
                        if (
                            cls_name is not None
                            and attribute.attr in protocol_members
                            and not _defines_natively(classes[cls_name], attribute.attr)
                        ):
                            violations.append(
                                f"{path}:{node.lineno}: assignment adds protocol method "
                                f"{cls_name}.{attribute.attr}; put the addition on a "
                                "throwaway subclass"
                            )
                continue
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            is_patch = isinstance(func, ast.Attribute) and func.attr in ("setattr", "delattr")
            is_bare = isinstance(func, ast.Name) and func.id in ("setattr", "delattr")
            if (is_patch or is_bare) and node.args:
                verb = func.attr if isinstance(func, ast.Attribute) else func.id  # type: ignore[union-attr]
                dotted = (
                    _dotted_target(node.args[0].value, classes)
                    if isinstance(node.args[0], ast.Constant)
                    and isinstance(node.args[0].value, str)
                    else None
                )
                if dotted is not None:
                    cls_name, attr = dotted
                    if verb == "delattr":
                        if attr in protocol_members:
                            violations.append(
                                f"{path}:{node.lineno}: delattr removes protocol method "
                                f"{cls_name}.{attr}; put the removal on a "
                                "throwaway subclass"
                            )
                    elif attr in protocol_members and not _defines_natively(
                        classes[cls_name], attr
                    ):
                        violations.append(
                            f"{path}:{node.lineno}: setattr adds protocol method "
                            f"{cls_name}.{attr}; put the addition on a "
                            "throwaway subclass"
                        )
                    continue
                cls_name = _resolve_class(node.args[0], aliases, classes)
                if cls_name is None:
                    continue
                cls = classes[cls_name]
                if verb == "delattr":
                    if len(node.args) < 2 or not isinstance(node.args[1], ast.Constant):
                        violations.append(
                            f"{path}:{node.lineno}: delattr on {cls_name} with a dynamic name"
                        )
                        continue
                    attr = node.args[1].value
                    if attr in protocol_members:
                        violations.append(
                            f"{path}:{node.lineno}: delattr removes protocol method "
                            f"{cls_name}.{attr}; put the removal on a throwaway subclass"
                        )
                    continue
                if len(node.args) < 2 or not isinstance(node.args[1], ast.Constant):
                    violations.append(
                        f"{path}:{node.lineno}: setattr on {cls_name} with a dynamic name"
                    )
                    continue
                attr = node.args[1].value
                if attr in protocol_members and not _defines_natively(cls, attr):
                    violations.append(
                        f"{path}:{node.lineno}: setattr adds protocol method "
                        f"{cls_name}.{attr}; put the addition on a throwaway subclass"
                    )
                continue
            kind = _mock_kind(func, mock_bindings)
            if kind is not None and _creates(node, kind) and node.args:
                if kind == "patch":
                    target = node.args[0]
                    if isinstance(target, ast.Constant) and isinstance(target.value, str):
                        dotted = _dotted_target(target.value, classes)
                        if dotted is not None:
                            cls_name, attr = dotted
                            if attr in protocol_members and not _defines_natively(
                                classes[cls_name], attr
                            ):
                                violations.append(
                                    f"{path}:{node.lineno}: mock.patch adds protocol method "
                                    f"{cls_name}.{attr} with create=True; put the addition "
                                    "on a throwaway subclass"
                                )
                    continue
                if kind == "patch.multiple":
                    cls_name = _resolve_class(node.args[0], aliases, classes)
                    if cls_name is not None:
                        for keyword in node.keywords:
                            if keyword.arg in protocol_members and not _defines_natively(
                                classes[cls_name], keyword.arg
                            ):
                                violations.append(
                                    f"{path}:{node.lineno}: mock.patch.multiple adds protocol "
                                    f"method {cls_name}.{keyword.arg} with create=True; put "
                                    "the addition on a throwaway subclass"
                                )
                    continue
                cls_name = _resolve_class(node.args[0], aliases, classes)
                if cls_name is None:
                    continue
                attr_node = None
                if len(node.args) >= 2:
                    attr_node = node.args[1]
                else:
                    for keyword in node.keywords:
                        if keyword.arg == "attribute":
                            attr_node = keyword.value
                if attr_node is None or not isinstance(attr_node, ast.Constant):
                    violations.append(
                        f"{path}:{node.lineno}: mock.patch.object on {cls_name} with "
                        "create=True and a dynamic name"
                    )
                    continue
                attr = attr_node.value
                if attr in protocol_members and not _defines_natively(classes[cls_name], attr):
                    violations.append(
                        f"{path}:{node.lineno}: mock.patch.object adds protocol method "
                        f"{cls_name}.{attr} with create=True; put the addition on a "
                        "throwaway subclass"
                    )
    return violations


def test_no_protocol_method_added_or_removed_on_shared_adapter_classes() -> None:
    protocol_members = _protocol_members()
    assert protocol_members, "no protocol members found"
    classes = _shared_adapter_classes()
    assert classes, "no adapter classes found"
    violations = _find_violations(TESTS_DIR, classes, protocol_members)
    assert not violations, "protocol methods patched onto shared adapter classes:\n" + "\n".join(
        violations
    )


def _sample_members() -> tuple[str, str]:
    """(missing, native) protocol member names for the shared DuckDB class."""
    protocol_members = _protocol_members()
    classes = _shared_adapter_classes()
    cls = classes["DuckDBAdapter"]
    missing = next(attr for attr in sorted(protocol_members) if not _defines_natively(cls, attr))
    native = next(attr for attr in sorted(protocol_members) if _defines_natively(cls, attr))
    return missing, native


def test_guard_catches_aliased_patch_and_class_assignment(tmp_path: Path) -> None:
    """An aliased ``patch`` and a direct class assignment are both caught."""
    missing, _native = _sample_members()
    classes = _shared_adapter_classes()
    protocol_members = _protocol_members()
    (tmp_path / "sample_patch.py").write_text(
        "from unittest.mock import patch as p\n"
        f'p.object(DuckDBAdapter, "{missing}", create=True)\n'
        f'p("dataprune.adapters.DuckDBAdapter.{missing}", create=True)\n'
        "from unittest.mock import patch\n"
        f"p2 = patch\n"
        f'p2.object(DuckDBAdapter, "{missing}", create=True)\n',
        encoding="utf-8",
    )
    (tmp_path / "sample_assign.py").write_text(
        f"DuckDBAdapter.{missing} = lambda self: None\n"
        f"DuckDBAdapter.{missing}: object = lambda self: None\n",
        encoding="utf-8",
    )
    violations = _find_violations(tmp_path, classes, protocol_members)
    assert len(violations) == 5, violations
    assert sum("mock.patch" in violation for violation in violations) == 3, violations
    assert sum("assignment adds" in violation for violation in violations) == 2, violations


def test_guard_allows_assignment_replacing_a_native_method(tmp_path: Path) -> None:
    """Replacing a method the class already defines, by assignment or patch, stays allowed."""
    _missing, native = _sample_members()
    classes = _shared_adapter_classes()
    protocol_members = _protocol_members()
    (tmp_path / "sample_native.py").write_text(
        f"DuckDBAdapter.{native} = lambda self, *args: None\n"
        "from unittest.mock import patch as p\n"
        f'p.object(DuckDBAdapter, "{native}", create=True)\n',
        encoding="utf-8",
    )
    assert not _find_violations(tmp_path, classes, protocol_members)
