# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Layering guardrail: adapters must not import guards, core may only depend on adapters via protocols.

Static AST check (not import-time) so an import tucked inside a function or method body is caught.
cli/app.py is the composition root and is exempt.

Every path and module name comes from ``layering_table``; see that module.
"""

from __future__ import annotations

import ast
import os
import pathlib
import subprocess
import sys

import layering_table as _table

DATAPRUNE_ROOT = _table.DATAPRUNE_ROOT


def _module_file(dotted: str) -> pathlib.Path:
    """dataprune-relative file for a dotted module (``dataprune.cli`` -> ``cli/app.py``)."""
    parts = dotted.split(".")
    assert parts[0] == _table.PACKAGE_NAME, dotted
    return pathlib.Path(*parts[1:]).with_suffix(".py")


def _module_exists(dotted: str) -> bool:
    """True when a dotted module exists as a file or a package."""
    parts = dotted.split(".")
    assert parts[0] == _table.PACKAGE_NAME, dotted
    if len(parts) == 1:
        return DATAPRUNE_ROOT.is_dir()
    rel = pathlib.Path(*parts[1:])
    return (DATAPRUNE_ROOT / rel.with_suffix(".py")).is_file() or (
        DATAPRUNE_ROOT / rel / "__init__.py"
    ).is_file()


def _module_of_file(path: pathlib.Path, root: pathlib.Path) -> str:
    """Dotted module for a file under ``root`` (``__init__.py`` -> its package)."""
    rel = path.relative_to(root).with_suffix("")
    parts = list(rel.parts)
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join([_table.PACKAGE_NAME, *parts])


def _collect_py_files(
    base: pathlib.Path,
    exclude_dirs: set[str] | None = None,
) -> list[pathlib.Path]:
    exclude_dirs = exclude_dirs or set()
    files: list[pathlib.Path] = []
    for p in base.rglob("*.py"):
        # Skip if any parent dir name is in exclude set, or if path contains excluded dir
        if any(part in exclude_dirs for part in p.relative_to(base).parts):
            continue
        files.append(p)
    return sorted(files)


def _is_guards_import(module: str | None, name: str | None = None) -> bool:
    """Return True if import references the guards package."""
    target = module or ""
    if name:
        target = f"{module}.{name}" if module else name
    # Direct absolute
    if _table.GUARDS_MODULE in target:
        return True
    # Bare guards package (e.g. `from guards import`, `import guards.keep_alive`):
    # defensive only, there is no top-level `guards` package. Not a table
    # entry because it names no real module.
    return target == "guards" or target.startswith("guards.")


def _is_adapter_concrete_import(module: str | None, name: str | None = None) -> bool:
    """Return True iff import is from dataprune.adapters but NOT via the boundary."""
    # Build effective string
    mod = module or ""
    effective = f"{mod}.{name}" if name and mod else (mod or name or "")
    adapters = _table.ADAPTERS_MODULE
    # Only care about adapters package
    # Also handle `from dataprune.adapters import DuckDBAdapter` where module="dataprune.adapters"
    # and name="DuckDBAdapter": effective is "dataprune.adapters.DuckDBAdapter" -> contains
    # adapters, so the first condition covers it. Check the module alone too, including the
    # relative form where mod itself is "adapters".
    if (
        adapters not in effective
        and not effective.startswith("adapters")
        and not (mod == adapters or mod.startswith(adapters + "."))
        and not (mod == "adapters" or mod.startswith("adapters."))
    ):
        return False
    # The boundary modules are allowed.
    if any(b in effective or b in mod for b in _table.ADAPTER_BOUNDARY_MODULES):
        return False
    # Anything else that touches adapters package is concrete -> violation for core
    # e.g. dataprune.adapters.duckdb_adapter, dataprune.adapters.snowflake, dataprune.adapters
    return (
        adapters in effective
        or effective.startswith("adapters")
        or mod == adapters
        or mod.startswith(adapters + ".")
    )


def _find_adapter_guard_violations() -> list[str]:
    violations: list[str] = []
    adapter_root = DATAPRUNE_ROOT / _table.ADAPTERS_DIR
    if not adapter_root.exists():
        # A missing scanned folder must fail, not pass vacuously.
        return [f"{adapter_root.relative_to(DATAPRUNE_ROOT.parent)}: missing folder"]
    if not adapter_root.is_dir():
        return [f"{adapter_root.relative_to(DATAPRUNE_ROOT.parent)}: not a folder"]
    for fp in adapter_root.rglob("*.py"):
        try:
            src = fp.read_text(encoding="utf-8")
            tree = ast.parse(src, filename=str(fp))
        except Exception as exc:
            violations.append(f"{fp.relative_to(DATAPRUNE_ROOT.parent)}: failed to parse ({exc})")
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                # Check each imported name as well as module
                for alias in node.names:
                    if _is_guards_import(mod, alias.name):
                        violations.append(
                            f"{fp.relative_to(DATAPRUNE_ROOT.parent)}:{node.lineno} ADAPTER->GUARD: from {mod} import {alias.name}",
                        )
                # Also flag `from dataprune.guards import X` where module itself is guards.
                # Each alias is flagged above, so only the bare-module case is left to catch
                # here; node.names being empty shouldn't happen, but capture it if it does.
                if _is_guards_import(mod) and not node.names:
                    violations.append(
                        f"{fp.relative_to(DATAPRUNE_ROOT.parent)}:{node.lineno} ADAPTER->GUARD: from {mod} import ...",
                    )
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if _is_guards_import(None, alias.name):
                        violations.append(
                            f"{fp.relative_to(DATAPRUNE_ROOT.parent)}:{node.lineno} ADAPTER->GUARD: import {alias.name}",
                        )
    return violations


def _find_core_adapter_violations(root: pathlib.Path = DATAPRUNE_ROOT) -> list[str]:
    violations: list[str] = []
    # Core = all py files under dataprune excluding adapters/ and cli/app.py
    for fp in root.rglob("*.py"):
        # Exclude adapters subtree
        if _table.ADAPTERS_DIR in fp.relative_to(root).parts:
            continue
        # Exempt the composition root, by exact path: any other file
        # named app.py (e.g. under cli/commands/) is not exempt.
        if fp == root / _table.CLI_FILE:
            continue
        # (dataprune/__init__.py is empty, but still check)
        try:
            src = fp.read_text(encoding="utf-8")
            tree = ast.parse(src, filename=str(fp))
        except Exception as exc:
            violations.append(f"{fp.relative_to(root.parent)}: failed to parse ({exc})")
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                # Any import from adapters that is not protocols
                if _is_adapter_concrete_import(mod):
                    # Flag the whole from-import
                    names = ", ".join(a.name for a in node.names)
                    violations.append(
                        f"{fp.relative_to(root.parent)}:{node.lineno} CORE->ADAPTER concrete: from {mod} import {names}",
                    )
                else:
                    # Also check per-name in case `from dataprune.adapters import X` where mod is adapters and name is concrete
                    for alias in node.names:
                        # Re-check with the name included, but skip the double-report:
                        # mod="dataprune.adapters" / "adapters" was already flagged above.
                        if _is_adapter_concrete_import(mod, alias.name) and mod not in (
                            "dataprune.adapters",
                            "adapters",
                        ):
                            violations.append(
                                f"{fp.relative_to(root.parent)}:{node.lineno} CORE->ADAPTER concrete: from {mod} import {alias.name}",
                            )
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if _is_adapter_concrete_import(None, alias.name):
                        violations.append(
                            f"{fp.relative_to(root.parent)}:{node.lineno} CORE->ADAPTER concrete: import {alias.name}",
                        )
    return violations


def test_adapters_do_not_import_guards():
    violations = _find_adapter_guard_violations()
    assert not violations, "Layering violation: adapters must not import guards:\n" + "\n".join(
        violations,
    )


def test_core_imports_adapters_only_via_protocols():
    violations = _find_core_adapter_violations()
    assert not violations, (
        "Layering violation: core may only reach adapters via the adapter boundary (cli/app.py exempt):\n"
        + "\n".join(violations)
    )


# ------------------------------------------------------------------
# Extra enforcement that previously lived as string-match tests in
# test_dbt_adapter.py (deleted — string matching is
# brittle, AST parsing is the established pattern in this file).
# ------------------------------------------------------------------


def _find_sqlglot_imports_in_dbt_adapter() -> list[str]:
    violations: list[str] = []
    dbt_adapter = DATAPRUNE_ROOT / _table.DBT_ADAPTER_FILE
    if not dbt_adapter.exists():
        # A missing checked module must fail, not pass vacuously.
        return [f"{dbt_adapter.relative_to(DATAPRUNE_ROOT.parent)}: missing module"]

    try:
        tree = ast.parse(dbt_adapter.read_text(encoding="utf-8"), filename=str(dbt_adapter))
    except Exception as exc:
        return [f"{dbt_adapter.relative_to(DATAPRUNE_ROOT.parent)}: failed to parse ({exc})"]

    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".")[0]
            if mod == "sqlglot":
                violations.append(
                    f"{dbt_adapter.relative_to(DATAPRUNE_ROOT.parent)}:{node.lineno} "
                    f"sqlglot import forbidden in dbt_adapter (from {node.module} ...)",
                )
        elif isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root == "sqlglot":
                    violations.append(
                        f"{dbt_adapter.relative_to(DATAPRUNE_ROOT.parent)}:{node.lineno} "
                        f"sqlglot import forbidden in dbt_adapter (import {alias.name})",
                    )
    return violations


def _is_concrete_store_import(module: str | None, name: str | None = None) -> bool:
    """Return True iff this import reaches the concrete store implementation.

    Exact module match: the store module is ``dataprune.storage.sqlite_backend``.
    (A leaf-substring match would also catch ``sqlite3``.)
    """
    store = _table.SQLITE_STORE_MODULE
    candidates: list[str] = []
    if module:
        candidates.append(module)
    if name:
        candidates.append(name)
        if module:
            candidates.append(f"{module}.{name}")
    return any(cand == store or cand.startswith(store + ".") for cand in candidates)


def _find_concrete_store_violations(root: pathlib.Path = DATAPRUNE_ROOT) -> list[str]:
    """Core must reach the approval store only via the Protocol.

    Same discipline as the adapters: pipeline.py, guards, emit and friends
    import dataprune.recommendations (Protocol + models); only cli/app.py (the
    composition root) and the implementation itself may import the store.
    """
    violations: list[str] = []
    for fp in root.rglob("*.py"):
        if fp in {root / _table.CLI_FILE, root / _table.SQLITE_STORE_FILE}:
            continue
        try:
            tree = ast.parse(fp.read_text(encoding="utf-8"), filename=str(fp))
        except Exception as exc:
            violations.append(f"{fp.relative_to(root.parent)}: failed to parse ({exc})")
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if _is_concrete_store_import(mod):
                    violations.append(
                        f"{fp.relative_to(root.parent)}:{node.lineno} "
                        f"CORE->STORE concrete: from {mod} import ...",
                    )
                else:
                    for alias in node.names:
                        if _is_concrete_store_import(mod, alias.name):
                            violations.append(
                                f"{fp.relative_to(root.parent)}:{node.lineno} "
                                f"CORE->STORE concrete: from {mod} import {alias.name}",
                            )
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if _is_concrete_store_import(None, alias.name):
                        violations.append(
                            f"{fp.relative_to(root.parent)}:{node.lineno} "
                            f"CORE->STORE concrete: import {alias.name}",
                        )
    return violations


def test_core_imports_stores_only_via_protocols():
    violations = _find_concrete_store_violations()
    assert not violations, (
        "Layering violation: core may only reach the approval store via "
        "dataprune.recommendations (cli/app.py exempt):\n" + "\n".join(violations)
    )


def test_dbt_adapter_does_not_import_sqlglot():
    violations = _find_sqlglot_imports_in_dbt_adapter()
    assert not violations, "dbt_adapter must not import sqlglot (out of scope):\n" + "\n".join(
        violations,
    )


# ------------------------------------------------------------------
# Adapter-agnostic core: no adapter-name string literal may appear in
# core (dataprune/ outside dataprune/adapters/, cli/app.py included, plus
# the boundary modules) in a branching/dispatch position. The composition root
# may resolve adapters through the registry but may not branch on their
# names; adapter-specific behavior lives in the adapter class's declared
# hooks (protocols) and is looked up by name through the registry. Names
# come from the registry or entry points, never from a literal in core.
#
# This is a tripwire, not a proof: it catches the cheap evasions
# (f-strings, concatenations, module-level constants used in comparisons,
# dict(name=...) keys, __name__ comparisons, startswith/split on adapter
# names, conditional expressions, isinstance on concrete adapter classes),
# not a determined one. Indirection is still enforced by review.
# ------------------------------------------------------------------

ADAPTER_NAME_LITERALS = {"duckdb", "dbt", "snowflake", "databricks"}

# Allowlist, keyed (relative path, literal) -> reason. Empty: the
# goal is zero entries. A product default expressed as a module-level
# ALL_CAPS constant (e.g. DEFAULT_ADAPTER_NAME in _accessors.py) is not an
# entry: the definition is not a branching position, but comparing against
# the bound name is flagged like comparing against the literal.
ADAPTER_NAME_LITERAL_ALLOWLIST: dict[tuple[str, str], str] = {}

# String methods whose receiver/argument being an adapter name is branching.
_NAME_STRING_METHODS = {
    "startswith",
    "endswith",
    "split",
    "rsplit",
    "partition",
    "rpartition",
    "removeprefix",
    "removesuffix",
}

# Protocol names isinstance may legitimately target in core (they end in
# Adapter or Provider but are generic, not concrete adapters).
_ISINSTANCE_ALLOWED = {"DescribedAdapter"}


def _is_adapter_name_literal(node: ast.AST) -> str | None:
    """The adapter name when ``node`` is exactly that literal, else None."""
    if (
        isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and node.value.strip().lower() in ADAPTER_NAME_LITERALS
    ):
        return node.value
    return None


def _eval_str_const(node: ast.AST) -> str | None:
    """Statically evaluate a string built from constant parts, else None.

    Catches concatenations and f-strings that assemble an adapter name
    from pieces (``"snow" + "flake"``, ``f"{'snow'}flake"``). Anything
    involving a name or call is unknown and returns None.
    """
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left = _eval_str_const(node.left)
        right = _eval_str_const(node.right)
        if left is not None and right is not None:
            return left + right
        return None
    if isinstance(node, ast.JoinedStr):
        parts: list[str] = []
        for part in node.values:
            if isinstance(part, ast.Constant) and isinstance(part.value, str):
                parts.append(part.value)
            elif isinstance(part, ast.FormattedValue):
                value = _eval_str_const(part.value)
                if value is None:
                    return None
                parts.append(value)
            else:
                return None
        return "".join(parts)
    return None


def _find_adapter_name_literals(source: str, filename: str) -> list[str]:
    """Adapter-name literals in branching/dispatch positions in ``source``."""
    try:
        tree = ast.parse(source, filename=filename)
    except SyntaxError as exc:
        return [f"{filename}: failed to parse ({exc})"]
    violations: list[str] = []

    # Names bound to an adapter-name literal anywhere in this file
    # (``NAME = "snowflake"``): comparing against the bound name is the
    # same branch as comparing against the literal.
    bound: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            value = node.value
            if _is_adapter_name_literal(value) is not None:
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        bound.add(target.id)
        elif isinstance(node, (ast.AnnAssign, ast.NamedExpr)) and node.value is not None:
            if _is_adapter_name_literal(node.value) is not None and isinstance(
                node.target,
                ast.Name,
            ):
                bound.add(node.target.id)

    # Constants inside a click.Choice(...) call are an enumeration for the
    # CLI, not branching: exempt them (the old false positive).
    choice_exempt: set[int] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, (ast.Attribute, ast.Name)):
            continue
        is_choice = (isinstance(node.func, ast.Attribute) and node.func.attr == "Choice") or (
            isinstance(node.func, ast.Name) and node.func.id == "Choice"
        )
        if is_choice:
            for sub in ast.walk(node):
                if isinstance(sub, ast.Constant):
                    choice_exempt.add(id(sub))

    def source_of(node: ast.AST) -> str | None:
        """Adapter name a node stands for: a literal, or a bound name."""
        if isinstance(node, ast.Constant) and id(node) in choice_exempt:
            return None
        literal = _is_adapter_name_literal(node)
        if literal is not None:
            return literal
        if isinstance(node, ast.Name) and node.id in bound:
            return node.id
        return None

    def flag(node: ast.AST, kind: str, literal: str) -> None:
        key = (filename, literal.strip().lower())
        if key in ADAPTER_NAME_LITERAL_ALLOWLIST:
            return
        violations.append(f"{filename}:{node.lineno} adapter-name {kind}: {literal!r}")

    # Module-level Assign/AnnAssign nodes, for the ALL_CAPS product-default
    # exemption on definitions (comparisons against the name still flag).
    module_level = {id(n) for n in tree.body}

    def _isinstance_target(node: ast.AST) -> bool:
        """True when ``node`` names a concrete *Adapter class for isinstance."""
        if isinstance(node, ast.Name):
            return (
                node.id.endswith("Adapter")
                and node.id not in _ISINSTANCE_ALLOWED
                and not node.id.endswith("Provider")
            )
        if isinstance(node, ast.Tuple):
            return any(_isinstance_target(elt) for elt in node.elts)
        return False

    def _split_call_adapter_name(node: ast.AST) -> str | None:
        """Adapter name when ``node`` is ``"a b".split(...)`` with an adapter token."""
        if not (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "split"
        ):
            return None
        receiver = node.func.value
        if not (isinstance(receiver, ast.Constant) and isinstance(receiver.value, str)):
            return None
        sep: str | None = None
        if (
            node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
        ):
            sep = node.args[0].value
        try:
            tokens = receiver.value.split(sep)
        except ValueError:
            return None
        for tok in tokens:
            if tok.strip().lower() in ADAPTER_NAME_LITERALS:
                return tok
        return None

    for node in ast.walk(tree):
        if isinstance(node, ast.Compare):
            operands = [node.left, *node.comparators]
            for operand in operands:
                literal = source_of(operand)
                if literal is not None:
                    flag(node, "comparison", literal)
                if isinstance(operand, ast.Attribute) and operand.attr == "__name__":
                    others = [o for o in operands if o is not operand]
                    if any(
                        isinstance(o, ast.Constant)
                        and isinstance(o.value, str)
                        or source_of(o) is not None
                        for o in others
                    ):
                        flag(node, "__name__ comparison", "__name__")
            # Membership in a split literal ("duckdb dbt".split()): the
            # container is built from adapter names, not a literal member.
            for op, operand in zip(node.ops, node.comparators):
                if isinstance(op, (ast.In, ast.NotIn)):
                    split_name = _split_call_adapter_name(operand)
                    if split_name is not None:
                        flag(node, "split() membership", split_name)
        elif isinstance(node, ast.Dict):
            for key_node in node.keys:
                if key_node is not None:
                    literal = source_of(key_node)
                    if literal is not None:
                        flag(node, "dict key", literal)
        elif isinstance(node, (ast.Set, ast.List, ast.Tuple)):
            for elt in node.elts:
                literal = source_of(elt)
                if literal is not None:
                    flag(node, "collection member", literal)
        elif isinstance(node, ast.Call):
            # Log arguments are diagnostics, not dispatch: a name used as
            # a log argument is not a branch (the old false positive).
            is_log_call = isinstance(node.func, ast.Attribute) and node.func.attr in {
                "debug",
                "info",
                "warning",
                "warn",
                "error",
                "exception",
                "critical",
                "log",
            }
            if not is_log_call:
                for arg in node.args:
                    literal = source_of(arg)
                    if literal is not None:
                        flag(node, "call argument", literal)
                for keyword in node.keywords:
                    if keyword.arg in ADAPTER_NAME_LITERALS:
                        flag(node, "dict(name=...) key", keyword.arg)
                    literal = source_of(keyword.value)
                    if literal is not None:
                        flag(node, "call argument", literal)
            func = node.func
            if isinstance(func, ast.Attribute):
                receiver = source_of(func.value)
                if receiver is not None and func.attr in _NAME_STRING_METHODS:
                    flag(node, "name string method", receiver)
                # startswith/endswith against a fragment of an adapter name
                # (adapter.startswith("snow")) is the same branch, written
                # to dodge the literal check.
                if func.attr in {"startswith", "endswith"}:
                    for arg in node.args:
                        if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                            frag = arg.value.strip().lower()
                            if len(frag) >= 3 and any(
                                (
                                    name.startswith(frag)
                                    if func.attr == "startswith"
                                    else name.endswith(frag)
                                )
                                for name in ADAPTER_NAME_LITERALS
                            ):
                                flag(node, "name prefix/suffix", arg.value)
            if (
                isinstance(func, ast.Name)
                and func.id == "isinstance"
                and len(node.args) >= 2
                and _isinstance_target(node.args[1])
            ):
                flag(node, "isinstance on concrete adapter", ast.unparse(node.args[1]))
        elif isinstance(node, ast.Return) and node.value is not None:
            literal = source_of(node.value)
            if literal is not None:
                flag(node, "return", literal)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            for default in [
                *node.args.defaults,
                *[d for d in node.args.kw_defaults if d is not None],
            ]:
                literal = source_of(default)
                if literal is not None:
                    flag(node, "default value", literal)
            if isinstance(node, ast.Lambda):
                literal = source_of(node.body)
                if literal is not None:
                    flag(node, "lambda body", literal)
        elif isinstance(node, ast.MatchValue):
            literal = source_of(node.value)
            if literal is not None:
                flag(node, "match", literal)
        elif isinstance(node, ast.Subscript):
            literal = source_of(node.slice)
            if literal is not None:
                flag(node, "subscript", literal)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
            # A module-level ALL_CAPS constant is a named product default
            # (e.g. DEFAULT_ADAPTER_NAME in _accessors.py): the definition
            # itself is not a branch. Everything else is.
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            exempt = id(node) in module_level and all(
                isinstance(t, ast.Name) and t.id.isupper()
                for t in targets
                if isinstance(t, ast.Name)
            )
            if not exempt:
                literal = source_of(node.value)
                if literal is not None:
                    flag(node, "assignment", literal)
        elif isinstance(node, ast.IfExp):
            for branch in (node.body, node.orelse):
                literal = source_of(branch)
                if literal is not None:
                    flag(node, "conditional expression", literal)
        elif isinstance(node, ast.NamedExpr):
            literal = source_of(node.value)
            if literal is not None:
                flag(node, "named expression", literal)
        elif isinstance(node, ast.AugAssign):
            literal = source_of(node.value)
            if literal is not None:
                flag(node, "augmented assignment", literal)
        elif isinstance(node, (ast.JoinedStr, ast.BinOp)):
            built = _eval_str_const(node)
            if built is not None and built.strip().lower() in ADAPTER_NAME_LITERALS:
                flag(node, "built adapter name", built)
    return violations


def _find_core_adapter_name_literals() -> list[str]:
    violations: list[str] = []
    # Core plus the boundary modules (they hold the product defaults,
    # so their literal use is checked too). The other adapter modules are
    # allowed to name adapters: they ARE the adapters.
    core_files = [
        fp
        for fp in DATAPRUNE_ROOT.rglob("*.py")
        if _table.ADAPTERS_DIR not in fp.relative_to(DATAPRUNE_ROOT).parts
    ]
    # The boundary modules are checked too: they hold the product defaults,
    # so their literal use is checked like core's.
    for boundary in _table.ADAPTER_BOUNDARY_MODULES:
        protocols = DATAPRUNE_ROOT / _module_file(boundary)
        if protocols.exists():
            core_files.append(protocols)
    for fp in sorted(core_files):
        rel = str(fp.relative_to(DATAPRUNE_ROOT.parent))
        try:
            source = fp.read_text(encoding="utf-8")
        except Exception as exc:
            violations.append(f"{rel}: failed to read ({exc})")
            continue
        violations.extend(_find_adapter_name_literals(source, rel))
    return violations


def test_core_has_no_adapter_name_literals():
    violations = _find_core_adapter_name_literals()
    assert not violations, (
        "Core branches on adapter names: add an adapter-declared hook in "
        "the adapter boundary and look it up through the registry "
        "instead of naming an adapter in core:\n" + "\n".join(violations)
    )


def test_adapter_name_literal_checker_flags_each_pattern():
    cases = {
        "comparison": 'if name == "snowflake":\n    pass\n',
        "dict key": 'MAPPING = {"snowflake": 1}\n',
        "set member": 'NAMES = {"dbt", "other"}\n',
        "call argument": 'lookup("duckdb")\n',
        "call kwarg": 'Field(default="duckdb")\n',
        "return": 'def f():\n    return "snowflake"\n',
        "default": 'def f(dialect="duckdb"):\n    pass\n',
        "subscript": 'MAPPING["snowflake"]\n',
        "assignment": 'adapter = "dbt"\n',
        "match": 'match name:\n    case "snowflake":\n        pass\n',
        "f-string": "name = f\"{'snow'}flake\"\n",
        "concatenation": 'name = "snow" + "flake"\n',
        "bound constant comparison": 'NAME = "snowflake"\nif x == NAME:\n    pass\n',
        "dict(name=...) key": "dict(snowflake=1)\n",
        "__name__ comparison": 'if cls.__name__ == "SnowflakeAdapter":\n    pass\n',
        "startswith": 'if adapter.startswith("snow"):\n    pass\n',
        "receiver literal": 'if "snowflake".startswith(adapter):\n    pass\n',
        "conditional": 'x = "snowflake" if ok else "other"\n',
        "named expression": 'if (x := "snowflake"):\n    pass\n',
        "augmented assignment": 'x = ""\nx += "snowflake"\n',
        "isinstance": "if isinstance(a, SnowflakeAdapter):\n    pass\n",
        "isinstance tuple": "if isinstance(a, (DuckDBAdapter, SnowflakeAdapter)):\n    pass\n",
        "split membership": 'if name in "duckdb dbt".split():\n    pass\n',
        "split membership comma": 'if name in "duckdb,dbt".split(","):\n    pass\n',
        "lambda default": 'f = lambda dialect="duckdb": dialect\n',
        "lambda body": 'f = lambda: "snowflake"\n',
    }
    for name, source in cases.items():
        assert _find_adapter_name_literals(source, "synthetic.py"), f"{name} not flagged"
    innocent = (
        'help = "Adapter name (duckdb, dbt, snowflake)"\n'
        'note = "DuckDB-tuned demo"\n'
        'x = "duckdb_demo"\n'
        "lookup(adapter_name)\n"
        'MAPPING = {"database": 1}\n'
        "import click\nCHOICE = click.Choice(['duckdb', 'dbt'])\n"
        'DEFAULT_ADAPTER_NAME = "duckdb"\n'
        "if isinstance(a, DescribedAdapter):\n    pass\n"
        "if isinstance(a, LineageProvider):\n    pass\n"
        'logger.info("adapter %s", "snowflake")\n'
        'logger.debug("x", name="snowflake")\n'
        'if name in "apple banana".split():\n    pass\n'
    )
    assert _find_adapter_name_literals(innocent, "synthetic.py") == []


# ------------------------------------------------------------------
# Command layer (CLI split): cli/app.py -> cli/commands/ -> core.
# ------------------------------------------------------------------


def _parse_file(fp: pathlib.Path, root: pathlib.Path) -> ast.Module | None:
    try:
        return ast.parse(fp.read_text(encoding="utf-8"), filename=str(fp))
    except Exception:
        return None


def _resolve_from_module(node: ast.ImportFrom, fp: pathlib.Path, root: pathlib.Path) -> str:
    """Absolute module for a from-import, resolving relative imports.

    A relative import resolves against the file's own package, so
    ``from ...cli.app import main`` in dataprune/core/guards/keep_alive.py
    counts as importing dataprune.cli.app.
    """
    if node.level == 0:
        return node.module or ""
    package = list(fp.relative_to(root.parent).parts[:-1])
    if node.level > 1:
        package = package[: -(node.level - 1)] if node.level - 1 <= len(package) else []
    base = ".".join(package)
    if node.module:
        return f"{base}.{node.module}" if base else node.module
    return base


def _find_cli_imports(root: pathlib.Path = DATAPRUNE_ROOT) -> list[str]:
    """Only _entry.py may import the CLI app module (the composition root).

    Prevents import cycles and a second copy of the app loading under
    `python -m dataprune`.
    """
    violations: list[str] = []
    for fp in sorted(root.rglob("*.py")):
        if fp == root / _table.ENTRY_FILE:
            continue
        tree = _parse_file(fp, root)
        if tree is None:
            violations.append(f"{fp.relative_to(root.parent)}: failed to parse")
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == _table.CLI_APP_MODULE or alias.name.startswith(
                        _table.CLI_APP_MODULE + "."
                    ):
                        violations.append(
                            f"{fp.relative_to(root.parent)}:{node.lineno} imports {_table.CLI_APP_MODULE}",
                        )
            elif isinstance(node, ast.ImportFrom):
                module = _resolve_from_module(node, fp, root)
                if module == _table.CLI_APP_MODULE or (
                    module == _table.CLI_MODULE
                    and any(
                        f"{module}.{alias.name}" == _table.CLI_APP_MODULE for alias in node.names
                    )
                ):
                    violations.append(
                        f"{fp.relative_to(root.parent)}:{node.lineno} imports {_table.CLI_APP_MODULE}",
                    )
    return violations


def _find_cli_package_imports_outside_cli(root: pathlib.Path = DATAPRUNE_ROOT) -> list[str]:
    """Modules outside cli/ (and _entry.py) importing the cli package."""
    violations: list[str] = []
    for fp in sorted(root.rglob("*.py")):
        if fp.is_relative_to(root / _table.CLI_DIR):
            continue
        if fp == root / _table.ENTRY_FILE:
            continue
        tree = _parse_file(fp, root)
        if tree is None:
            violations.append(f"{fp.relative_to(root.parent)}: failed to parse")
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == _table.CLI_MODULE or alias.name.startswith(
                        _table.CLI_MODULE + "."
                    ):
                        violations.append(
                            f"{fp.relative_to(root.parent)}:{node.lineno} imports {_table.CLI_MODULE}",
                        )
            elif isinstance(node, ast.ImportFrom):
                mod = _resolve_from_module(node, fp, root)
                if (
                    mod == _table.CLI_MODULE
                    or mod.startswith(_table.CLI_MODULE + ".")
                    or (
                        mod == _table.PACKAGE_NAME
                        and any(
                            f"{mod}.{alias.name}" == _table.CLI_MODULE
                            or f"{mod}.{alias.name}".startswith(_table.CLI_MODULE + ".")
                            for alias in node.names
                        )
                    )
                ):
                    violations.append(
                        f"{fp.relative_to(root.parent)}:{node.lineno} imports {_table.CLI_MODULE}",
                    )
    return violations


_CLICK_WIRING_ATTRS = {
    "command",
    "group",
    "option",
    "argument",
    "pass_context",
    "pass_obj",
    "get_current_context",
    "Context",
    "Group",
    "Command",
    "Choice",
    "Parameter",
}


def _find_click_wiring_in_source(source: str, filename: str) -> list[str]:
    """Click wiring in one source: `click.<wiring>` or `from click import <wiring>`.

    `click.UsageError` and `click.echo` are allowed; everything else that
    wires Click (commands, groups, options, arguments, context, choices)
    belongs in cli/.
    """
    try:
        tree = ast.parse(source, filename=filename)
    except SyntaxError as exc:
        return [f"{filename}: failed to parse ({exc})"]
    violations: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "click":
            for alias in node.names:
                if alias.name in _CLICK_WIRING_ATTRS:
                    violations.append(
                        f"{filename}:{node.lineno} click wiring: from click import {alias.name}",
                    )
        elif (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id == "click"
            and node.attr in _CLICK_WIRING_ATTRS
        ):
            violations.append(
                f"{filename}:{node.lineno} click wiring: click.{node.attr}",
            )
    return violations


def _find_click_wiring(root: pathlib.Path = DATAPRUNE_ROOT) -> list[str]:
    """Click wiring outside cli/ (the CLI layer owns it)."""
    violations: list[str] = []
    for fp in sorted(root.rglob("*.py")):
        if fp.is_relative_to(root / _table.CLI_DIR):
            continue
        try:
            source = fp.read_text(encoding="utf-8")
        except Exception as exc:
            violations.append(f"{fp.relative_to(root.parent)}: failed to read ({exc})")
            continue
        violations.extend(_find_click_wiring_in_source(source, str(fp.relative_to(root.parent))))
    return violations


def _find_click_imports_outside_cli_layer(root: pathlib.Path = DATAPRUNE_ROOT) -> list[str]:
    """`click` imported anywhere outside cli/."""
    violations: list[str] = []
    for fp in sorted(root.rglob("*.py")):
        if fp.is_relative_to(root / _table.CLI_DIR):
            continue
        tree = _parse_file(fp, root)
        if tree is None:
            violations.append(f"{fp.relative_to(root.parent)}: failed to parse")
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "click" or alias.name.startswith("click."):
                        violations.append(
                            f"{fp.relative_to(root.parent)}:{node.lineno} click import",
                        )
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if mod == "click" or mod.startswith("click."):
                    violations.append(
                        f"{fp.relative_to(root.parent)}:{node.lineno} click import",
                    )
    return violations


def _find_console_calls_in_source(source: str, filename: str) -> list[str]:
    """`Console(...)` calls in one source (the shared console lives in _output)."""
    try:
        tree = ast.parse(source, filename=filename)
    except SyntaxError as exc:
        return [f"{filename}: failed to parse ({exc})"]
    violations: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if (isinstance(func, ast.Name) and func.id == "Console") or (
            isinstance(func, ast.Attribute) and func.attr == "Console"
        ):
            violations.append(f"{filename}:{node.lineno} Console() call")
    return violations


def _find_console_calls(root: pathlib.Path = DATAPRUNE_ROOT) -> list[str]:
    violations: list[str] = []
    cli_dir = root / _table.CLI_DIR
    if not cli_dir.exists():
        # A missing scanned folder must fail, not pass vacuously.
        return [f"{cli_dir.relative_to(root.parent)}: missing folder"]
    for fp in sorted(cli_dir.rglob("*.py")):
        if fp == root / _table.CONSOLE_FILE:
            continue
        try:
            source = fp.read_text(encoding="utf-8")
        except Exception as exc:
            violations.append(f"{fp.relative_to(root.parent)}: failed to read ({exc})")
            continue
        violations.extend(_find_console_calls_in_source(source, str(fp.relative_to(root.parent))))
    return violations


def _find_logger_imports_in_source(source: str, filename: str) -> list[str]:
    """`from <module> import <forbidden name>` in one source: every module defines its own logger."""
    try:
        tree = ast.parse(source, filename=filename)
    except SyntaxError as exc:
        return [f"{filename}: failed to parse ({exc})"]
    violations: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.ImportFrom):
            continue
        module = node.module or ""
        if node.level > 0 or module == "dataprune" or module.startswith("dataprune."):
            for alias in node.names:
                if alias.name in _table.FORBIDDEN_IMPORTED_NAMES:
                    violations.append(f"{filename}:{node.lineno} cross-module {alias.name} import")
    return violations


def _find_logger_imports(root: pathlib.Path = DATAPRUNE_ROOT) -> list[str]:
    violations: list[str] = []
    if not root.exists():
        # A missing scanned folder must fail, not pass vacuously.
        return [f"{root.relative_to(root.parent)}: missing folder"]
    for fp in sorted(root.rglob("*.py")):
        try:
            source = fp.read_text(encoding="utf-8")
        except Exception as exc:
            violations.append(f"{fp.relative_to(root.parent)}: failed to read ({exc})")
            continue
        violations.extend(_find_logger_imports_in_source(source, str(fp.relative_to(root.parent))))
    return violations


# ------------------------------------------------------------------
# Import graph: cycle check and table freshness, over module-level imports
# (TYPE_CHECKING excluded: they cannot create a runtime cycle).
# ------------------------------------------------------------------


def _is_type_checking_block(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.If)
        and isinstance(node.test, ast.Name)
        and node.test.id == "TYPE_CHECKING"
    )


def _module_exists_in(root: pathlib.Path, dotted: str) -> bool:
    """True when a dotted module exists under ``root`` as a file or package."""
    parts = dotted.split(".")
    if not parts or parts[0] != _table.PACKAGE_NAME:
        return False
    rel = pathlib.Path(*parts[1:])
    return (root / rel.with_suffix(".py")).is_file() or (root / rel / "__init__.py").is_file()


def _import_graph(
    root: pathlib.Path = DATAPRUNE_ROOT,
) -> tuple[dict[str, set[str]], list[str]]:
    """Module -> imported dataprune modules, module-level imports only."""
    graph: dict[str, set[str]] = {}
    failures: list[str] = []
    for fp in sorted(root.rglob("*.py")):
        module = _module_of_file(fp, root)
        edges: set[str] = set()
        try:
            tree = ast.parse(fp.read_text(encoding="utf-8"), filename=str(fp))
        except SyntaxError as exc:
            failures.append(f"{fp.relative_to(root.parent)}: failed to parse ({exc})")
            graph[module] = edges
            continue
        for stmt in tree.body:
            if _is_type_checking_block(stmt):
                continue
            if isinstance(stmt, ast.Import):
                for alias in stmt.names:
                    if alias.name == _table.PACKAGE_NAME or alias.name.startswith(
                        _table.PACKAGE_NAME + "."
                    ):
                        edges.add(alias.name)
            elif isinstance(stmt, ast.ImportFrom):
                base = _resolve_from_module(stmt, fp, root)
                if base == _table.PACKAGE_NAME or base.startswith(_table.PACKAGE_NAME + "."):
                    edges.add(base)
                    for alias in stmt.names:
                        candidate = f"{base}.{alias.name}" if base else alias.name
                        if _module_exists_in(root, candidate):
                            edges.add(candidate)
        graph[module] = edges
    return graph, failures


def _find_import_cycles(root: pathlib.Path = DATAPRUNE_ROOT) -> list[str]:
    """Import cycles among dataprune modules (module-level imports only)."""
    graph, failures = _import_graph(root)
    violations = list(failures)
    state: dict[str, int] = {}
    stack: list[str] = []
    seen: set[tuple[str, ...]] = set()

    def visit(node: str) -> None:
        state[node] = 1
        stack.append(node)
        for dep in sorted(graph.get(node, ())):
            if dep not in graph:
                continue
            if state.get(dep, 0) == 1:
                cycle = tuple(stack[stack.index(dep) :] + [dep])
                if cycle not in seen:
                    seen.add(cycle)
                    violations.append("import cycle: " + " -> ".join(cycle))
            elif state.get(dep, 0) == 0:
                visit(dep)
        stack.pop()
        state[node] = 2

    for node in sorted(graph):
        if state.get(node, 0) == 0:
            visit(node)
    return violations


def _find_stale_table_entries() -> list[str]:
    """Table entries that no longer exist: folders, files, modules, exemptions.

    A stale entry must fail, not pass vacuously: a forbidden name nothing
    imports any more, a scanned folder that moved, or an exemption whose
    edge is gone.
    """
    missing: list[str] = []
    for folder in (
        _table.ADAPTERS_DIR,
        _table.CLI_DIR,
        _table.SERVICES_DIR,
    ):
        if not (DATAPRUNE_ROOT / folder).is_dir():
            missing.append(f"folder {folder} does not exist")
    for filename in (
        _table.CLI_FILE,
        _table.ENTRY_FILE,
        *_table.STORAGE_FILES,
        _table.SQLITE_STORE_FILE,
        _table.DBT_ADAPTER_FILE,
        _table.CONSOLE_FILE,
        *_table.TRANSITIONS_FILES,
    ):
        if not (DATAPRUNE_ROOT / filename).is_file():
            missing.append(f"file {filename} does not exist")
    for allow in _table.PRINT_ALLOWLIST:
        if not (DATAPRUNE_ROOT / allow).is_file():
            missing.append(f"print-allowlisted file {allow} does not exist")
    for module in {
        _table.GUARDS_MODULE,
        _table.ADAPTERS_MODULE,
        *_table.ADAPTER_BOUNDARY_MODULES,
        _table.COMMANDS_MODULE,
        _table.CLI_MODULE,
        _table.CLI_APP_MODULE,
        _table.SQLITE_STORE_MODULE,
    }:
        if not _module_exists(module):
            missing.append(f"module {module} does not exist")
    for forbidden in _table.SERVICE_FORBIDDEN_MODULES:
        if (
            forbidden == _table.PACKAGE_NAME or forbidden.startswith(_table.PACKAGE_NAME + ".")
        ) and not _module_exists(forbidden):
            missing.append(f"forbidden name {forbidden} does not exist (stale table entry)")
    # Every module and folder named in the import-rule rows and the
    # exemptions must exist: a misspelled rule entry would silently
    # stop matching (e.g. a typo'd boundary module would let a concrete
    # adapter import through).
    for scope, allows, denies in _table.IMPORT_RULES:
        for entry in (scope, *allows, *denies):
            if entry.endswith("."):
                folder = entry[: -len(".")]
                if folder == _table.PACKAGE_NAME:
                    continue  # the package root itself: always exists
                folder = folder.removeprefix(_table.PACKAGE_NAME + ".")
                if not (DATAPRUNE_ROOT / folder.replace(".", "/")).is_dir():
                    missing.append(f"import-rule folder {entry} does not exist")
            elif not _module_exists(entry):
                missing.append(f"import-rule module {entry} does not exist")
    for importer, imported in _table.EXEMPTIONS:
        for module in (importer, imported):
            if not _module_exists(module):
                missing.append(f"exemption module {module} does not exist")
    graph, failures = _import_graph(DATAPRUNE_ROOT)
    missing.extend(failures)
    for importer, imported in _table.EXEMPTIONS:
        if imported not in graph.get(importer, set()):
            missing.append(f"exemption {importer} -> {imported} no longer holds")
    return missing


def test_only_the_entry_point_imports_cli():
    violations = _find_cli_imports()
    assert not violations, "Only _entry.py may import dataprune.cli.app:\n" + "\n".join(violations)


def test_core_does_not_import_the_command_layer():
    violations = _find_cli_package_imports_outside_cli()
    assert not violations, "Nothing outside cli/ may import dataprune.cli:\n" + "\n".join(
        violations
    )


def test_core_declares_no_click_wiring():
    violations = _find_click_wiring()
    assert not violations, "Core must not declare Click wiring (cli/ owns it):\n" + "\n".join(
        violations
    )


def test_click_only_in_the_cli_layer():
    violations = _find_click_imports_outside_cli_layer()
    assert not violations, "click is imported only by cli/:\n" + "\n".join(violations)


def test_one_console():
    violations = _find_console_calls()
    assert not violations, "One Console in cli/ (in output.py):\n" + "\n".join(violations)


def test_no_cross_module_logger_imports():
    violations = _find_logger_imports()
    assert not violations, (
        "Every module defines its own logging.getLogger(__name__):\n" + "\n".join(violations)
    )


def test_logger_import_checker_flags_each_pattern():
    assert _find_logger_imports_in_source(
        "from dataprune.cli.output import logger\n", "synthetic.py"
    )
    assert _find_logger_imports_in_source(
        "from dataprune.cli.output import logger as log\n", "synthetic.py"
    )
    assert _find_logger_imports_in_source("from .output import logger\n", "synthetic.py")
    assert _find_logger_imports_in_source("from dataprune import logger\n", "synthetic.py")
    assert (
        _find_logger_imports_in_source(
            "import logging\nlogger = logging.getLogger(__name__)\n", "synthetic.py"
        )
        == []
    )
    assert (
        _find_logger_imports_in_source("from dataprune.cli.output import console\n", "synthetic.py")
        == []
    )
    assert _find_logger_imports_in_source("from logging import getLogger\n", "synthetic.py") == []


def test_exact_path_exemptions(tmp_path: pathlib.Path):
    """Exemptions are by exact path: a same-named file elsewhere is not exempt."""
    root = tmp_path / "dataprune"
    (root / "cli" / "commands").mkdir(parents=True)
    (root / "cli" / "commands" / "app.py").write_text(
        "from dataprune.adapters.duckdb_adapter import DuckDBAdapter\n"
    )
    (root / "cli" / "app.py").write_text(
        "from dataprune.adapters.duckdb_adapter import DuckDBAdapter\n"
    )
    (root / "cli" / "commands" / "foo.py").write_text(
        "from dataprune.storage.sqlite_backend import SqliteStore\n"
    )
    (root / "storage").mkdir(parents=True, exist_ok=True)
    (root / "storage" / "sqlite_backend.py").write_text(
        "from dataprune.storage.sqlite_backend import SqliteStore\n"
    )
    assert any("commands/app.py" in v for v in _find_core_adapter_violations(root))
    assert not any(
        v.split(":")[0].endswith("dataprune/cli/app.py")
        for v in _find_core_adapter_violations(root)
    )
    assert any("commands/foo.py" in v for v in _find_concrete_store_violations(root))
    assert not any(
        v.split(":")[0].endswith("dataprune/storage/sqlite_backend.py")
        for v in _find_concrete_store_violations(root)
    )


def test_cli_import_checker_flags_each_form(tmp_path: pathlib.Path):
    # Only _entry.py may import dataprune.cli.app: importing the bare
    # package is not this checker's business.
    root = tmp_path / "dataprune"
    (root / "_entry.py").parent.mkdir(parents=True, exist_ok=True)
    (root / "_entry.py").write_text("import dataprune.cli.app\n")
    (root / "foo.py").write_text("import dataprune.cli.app\n")
    (root / "bar.py").write_text("from dataprune.cli.app import cli\n")
    (root / "baz.py").write_text("from dataprune.cli import app\n")
    (root / "rel.py").write_text("from .cli.app import cli\n")
    (root / "sub").mkdir(parents=True, exist_ok=True)
    (root / "sub" / "mod.py").write_text("from ..cli.app import cli\n")
    (root / "sub" / "pkg.py").write_text("from ..cli import app\n")
    (root / "sub" / "ok.py").write_text("from . import sibling\n")
    (root / "ok.py").write_text("import dataprune.cli\n")
    found = _find_cli_imports(root)
    assert any("foo.py" in v for v in found)
    assert any("bar.py" in v for v in found)
    assert any("baz.py" in v for v in found)
    assert any("rel.py" in v for v in found)
    assert any("sub/mod.py" in v for v in found)
    assert any("sub/pkg.py" in v for v in found)
    assert not any("_entry.py" in v for v in found)
    assert not any("sub/ok.py" in v for v in found)
    assert not any("ok.py" in v for v in found)


def test_command_layer_import_checker_flags_core(tmp_path: pathlib.Path):
    # Nothing outside cli/ (or _entry.py) may import the cli package.
    # The name stays for node-id stability.
    root = tmp_path / "dataprune"
    (root / "cli" / "commands").mkdir(parents=True)
    (root / "core.py").write_text("import dataprune.cli\n")
    (root / "pkg.py").write_text("from dataprune.cli import app\n")
    (root / "rel.py").write_text("from .cli import app\n")
    (root / "sub").mkdir(parents=True, exist_ok=True)
    (root / "sub" / "mod.py").write_text("from ..cli.commands import scan\n")
    (root / "sub" / "pkg.py").write_text("from .. import cli\n")
    (root / "sub" / "ok.py").write_text("from . import sibling\n")
    (root / "cli" / "commands" / "mod.py").write_text("import dataprune.cli\n")
    (root / "cli" / "app.py").write_text("import dataprune.cli.commands\n")
    (root / "_entry.py").write_text("import dataprune.cli.app\n")
    found = _find_cli_package_imports_outside_cli(root)
    assert any("core.py" in v for v in found)
    assert any("pkg.py" in v for v in found)
    assert any("rel.py" in v for v in found)
    assert any("sub/mod.py" in v for v in found)
    assert any("sub/pkg.py" in v for v in found)
    assert not any("commands/mod.py" in v for v in found)
    assert not any("cli/app.py" in v for v in found)
    assert not any("_entry.py" in v for v in found)
    assert not any("sub/ok.py" in v for v in found)


def test_click_wiring_checker_flags_each_pattern():
    cases = {
        "command": "@click.command()\ndef f():\n    pass\n",
        "group": "@click.group()\ndef f():\n    pass\n",
        "option": '@click.option("--x")\ndef f(x):\n    pass\n',
        "argument": '@click.argument("x")\ndef f(x):\n    pass\n',
        "pass_context": "@click.pass_context\ndef f(ctx):\n    pass\n",
        "pass_obj": "@click.pass_obj\ndef f(obj):\n    pass\n",
        "get_current_context": "ctx = click.get_current_context()\n",
        "Context": "def f(ctx: click.Context):\n    pass\n",
        "Group": "g = click.Group()\n",
        "Command": "c = click.Command()\n",
        "Choice": 'c = click.Choice(["a"])\n',
        "Parameter": "p = click.Parameter()\n",
        "from-import option": "from click import option\n",
        "from-import Choice": "from click import Choice\n",
        "from-import Context": "from click import Context\n",
    }
    for name, source in cases.items():
        assert _find_click_wiring_in_source(source, "synthetic.py"), f"{name} not flagged"
    innocent = (
        'raise click.UsageError("bad")\n'
        'click.echo("hi", err=True)\n'
        "from click import UsageError, echo\n"
        "import click\n"
    )
    assert _find_click_wiring_in_source(innocent, "synthetic.py") == []


def test_click_only_in_cli_layer_checker(tmp_path: pathlib.Path):
    root = tmp_path / "dataprune"
    (root / "cli" / "commands").mkdir(parents=True)
    (root / "core.py").write_text("import click\n")
    (root / "adapters").mkdir(parents=True)
    (root / "adapters" / "a.py").write_text("from click import echo\n")
    (root / "cli" / "commands" / "mod.py").write_text("import click\n")
    (root / "cli" / "app.py").write_text("import click\n")
    found = _find_click_imports_outside_cli_layer(root)
    assert any("core.py" in v for v in found)
    assert any("adapters/a.py" in v for v in found)
    assert not any("commands/mod.py" in v for v in found)
    assert not any("cli/app.py" in v for v in found)


def test_one_console_checker(tmp_path: pathlib.Path):
    root = tmp_path / "dataprune"
    (root / "cli").mkdir(parents=True)
    (root / "cli" / "output.py").write_text("console = Console(emoji=False)\n")
    (root / "cli" / "foo.py").write_text("c = Console()\n")
    (root / "cli" / "bar.py").write_text("c = Console(emoji=False)\n")
    (root / "cli" / "ok.py").write_text("console.print('x')\n")
    found = _find_console_calls(root)
    assert any("foo.py" in v for v in found)
    assert any("bar.py" in v for v in found)
    assert not any("output.py" in v for v in found)
    assert not any("ok.py" in v for v in found)
    assert _find_console_calls_in_source("c = Console()\n", "synthetic.py")
    assert _find_console_calls_in_source("c = rich.console.Console()\n", "synthetic.py")
    assert _find_console_calls_in_source("console.print('x')\n", "synthetic.py") == []


# ------------------------------------------------------------------
# Import matrix per folder: every dataprune.* import must be
# allowed by the importer's row, or be a listed exemption. Covers
# module-level, TYPE_CHECKING, and function-body imports alike.
# ------------------------------------------------------------------


def _rule_for(importer: str) -> tuple[tuple[str, ...], tuple[str, ...]] | None:
    """(allows, denies) for an importer module; most specific scope wins."""
    for scope, allows, denies in _table.IMPORT_RULES:
        if not scope.endswith(".") and scope == importer:
            return allows, denies
    best: tuple[str, tuple[str, ...], tuple[str, ...]] | None = None
    for scope, allows, denies in _table.IMPORT_RULES:
        if scope.endswith("."):
            folder = scope[:-1]
            if (importer == folder or importer.startswith(scope)) and (
                best is None or len(scope) > len(best[0])
            ):
                best = (scope, allows, denies)
    if best is None:
        return None
    return best[1], best[2]


def _entry_matches(entry: str, imported: str) -> bool:
    """True when an allow/deny entry covers an imported module."""
    if entry.endswith("."):
        return imported == entry[:-1] or imported.startswith(entry)
    return imported == entry


def _import_allowed(importer: str, imported: str) -> bool:
    """True when the matrix allows `importer` to import `imported`."""
    # The bare package means a name from the root __init__ (today only
    # __version__): not a module dependency, allowed everywhere.
    if imported == _table.PACKAGE_NAME:
        return True
    found = _rule_for(importer)
    if found is None:
        return False
    allows, denies = found
    if any(_entry_matches(d, imported) for d in denies):
        return False
    return any(_entry_matches(a, imported) for a in allows)


def _iter_import_edges(
    root: pathlib.Path,
) -> list[tuple[str, str, str, int, bool]]:
    """Every dataprune.* import: (importer, imported, file, line, in_main).

    `in_main` tracks whether the import sits inside `def main` (only
    _entry.py cares). TYPE_CHECKING and function-body imports are
    included, unlike the cycle check.
    """
    edges: list[tuple[str, str, str, int, bool]] = []
    for fp in sorted(root.rglob("*.py")):
        importer = _module_of_file(fp, root)
        try:
            tree = ast.parse(fp.read_text(encoding="utf-8"), filename=str(fp))
        except SyntaxError:
            continue
        stack: list[tuple[ast.AST, bool]] = [(tree, False)]
        while stack:
            node, in_main = stack.pop()
            if isinstance(node, ast.FunctionDef):
                in_main = in_main or node.name == "main"
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == _table.PACKAGE_NAME or alias.name.startswith(
                        _table.PACKAGE_NAME + "."
                    ):
                        edges.append(
                            (
                                importer,
                                alias.name,
                                str(fp.relative_to(root.parent)),
                                node.lineno,
                                in_main,
                            )
                        )
            elif isinstance(node, ast.ImportFrom):
                base = _resolve_from_module(node, fp, root)
                for alias in node.names:
                    candidate = f"{base}.{alias.name}" if base else alias.name
                    imported = candidate if _module_exists_in(root, candidate) else base
                    if imported == _table.PACKAGE_NAME or imported.startswith(
                        _table.PACKAGE_NAME + "."
                    ):
                        edges.append(
                            (
                                importer,
                                imported,
                                str(fp.relative_to(root.parent)),
                                node.lineno,
                                in_main,
                            )
                        )
            for child in ast.iter_child_nodes(node):
                stack.append((child, in_main))
    return edges


def _find_import_matrix_violations(root: pathlib.Path = DATAPRUNE_ROOT) -> list[str]:
    """Imports the importer's row does not allow (exemptions aside)."""
    violations: list[str] = []
    for importer, imported, filename, lineno, in_main in _iter_import_edges(root):
        if (importer, imported) in _table.EXEMPTIONS:
            continue
        if importer == "dataprune._entry":
            if imported == _table.CLI_APP_MODULE and in_main:
                continue
            violations.append(
                f"{filename}:{lineno} _entry.py may import only cli/app.py inside main(): "
                f"imports {imported}"
            )
            continue
        if not _import_allowed(importer, imported):
            violations.append(f"{filename}:{lineno} {importer} may not import {imported}")
    return violations


def _find_inexact_exemptions(root: pathlib.Path = DATAPRUNE_ROOT) -> list[str]:
    """Exemptions that no longer hold, or are no longer needed."""
    edges = {(importer, imported) for importer, imported, _, _, _ in _iter_import_edges(root)}
    violations: list[str] = []
    for importer, imported in _table.EXEMPTIONS:
        if (importer, imported) not in edges:
            violations.append(f"exemption {importer} -> {imported} no longer holds")
        elif _import_allowed(importer, imported):
            violations.append(f"exemption {importer} -> {imported} is no longer needed")
    return violations


def test_no_import_cycles():
    violations = _find_import_cycles()
    assert not violations, (
        "Import cycles among dataprune modules (module-level imports only):\n"
        + "\n".join(violations)
    )


def test_layering_table_entries_exist():
    missing = _find_stale_table_entries()
    assert not missing, (
        "Layering table entries that no longer exist (a stale entry must fail, "
        "not pass vacuously):\n" + "\n".join(missing)
    )


def test_import_cycle_checker_flags_each_pattern(tmp_path: pathlib.Path):
    root = tmp_path / "dataprune"
    (root).mkdir(parents=True)
    (root / "a.py").write_text("from dataprune import b\n")
    (root / "b.py").write_text("from dataprune import a\n")
    cycles = _find_import_cycles(root)
    assert any("dataprune.a" in v and "dataprune.b" in v for v in cycles)
    # TYPE_CHECKING imports cannot form a runtime cycle: only one edge.
    (root / "a.py").write_text(
        "from __future__ import annotations\n"
        "from typing import TYPE_CHECKING\n"
        "if TYPE_CHECKING:\n"
        "    from dataprune import b\n"
    )
    assert _find_import_cycles(root) == []
    # A DAG passes, and a relative import resolves to the same edge.
    (root / "a.py").write_text("from dataprune import b\n")
    (root / "b.py").write_text("x = 1\n")
    assert _find_import_cycles(root) == []
    (root / "sub").mkdir(exist_ok=True)
    (root / "sub" / "c.py").write_text("from .. import b\n")
    (root / "b.py").write_text("from dataprune.sub import c\n")
    cycles = _find_import_cycles(root)
    assert any("dataprune.sub.c" in v and "dataprune.b" in v for v in cycles)


def test_table_freshness_checker_flags_missing(monkeypatch):
    assert _find_stale_table_entries() == []
    monkeypatch.setattr(_table, "ADAPTERS_DIR", "no-such-dir")
    assert any("no-such-dir" in v for v in _find_stale_table_entries())
    monkeypatch.setattr(_table, "ADAPTERS_DIR", "adapters")
    monkeypatch.setattr(_table, "CLI_FILE", "no-such-file.py")
    assert any("no-such-file.py" in v for v in _find_stale_table_entries())
    monkeypatch.setattr(_table, "CLI_FILE", "cli/app.py")
    monkeypatch.setattr(_table, "CLI_MODULE", "dataprune.no_such_module")
    assert any("dataprune.no_such_module" in v for v in _find_stale_table_entries())
    monkeypatch.setattr(_table, "CLI_MODULE", "dataprune.cli")
    monkeypatch.setattr(
        _table,
        "SERVICE_FORBIDDEN_MODULES",
        ("dataprune.no_such_module",),
    )
    assert any("dataprune.no_such_module" in v for v in _find_stale_table_entries())
    monkeypatch.setattr(
        _table,
        "SERVICE_FORBIDDEN_MODULES",
        (
            "sqlite3",
            "click",
            "rich",
            "dataprune.storage.sqlite_backend",
            "dataprune.commands",
            "dataprune.cli",
        ),
    )
    monkeypatch.setattr(_table, "EXEMPTIONS", (("dataprune.adapters.protocols", "dataprune.cli"),))
    assert any("exemption" in v for v in _find_stale_table_entries())
    monkeypatch.setattr(_table, "EXEMPTIONS", ())
    # A misspelled module in a rule row must fail: the rule would
    # silently stop matching (here the boundary would stop exempting
    # protocols.py, and a concrete adapter import would sail through).
    broken = tuple(
        (
            scope,
            tuple(
                "dataprune.adapters.protocls" if a == "dataprune.adapters.protocols" else a
                for a in allows
            ),
            denies,
        )
        for scope, allows, denies in _table.IMPORT_RULES
    )
    monkeypatch.setattr(_table, "IMPORT_RULES", broken)
    assert any("protocls" in v for v in _find_stale_table_entries())
    # A misspelled folder in a rule row must fail too.
    broken = tuple(
        (
            "dataprune.clix." if scope == "dataprune.cli." else scope,
            allows,
            denies,
        )
        for scope, allows, denies in _table.IMPORT_RULES
    )
    monkeypatch.setattr(_table, "IMPORT_RULES", broken)
    assert any("clix" in v for v in _find_stale_table_entries())


def test_import_matrix_per_folder():
    violations = _find_import_matrix_violations()
    assert not violations, "Imports outside the importer's row, exemptions aside:\n" + "\n".join(
        violations
    )


def test_exemptions_are_exact():
    violations = _find_inexact_exemptions()
    assert not violations, "Exemptions that no longer hold, or are no longer needed:\n" + "\n".join(
        violations
    )


def test_import_matrix_checker_flags_each_pattern(tmp_path: pathlib.Path):
    root = tmp_path / "dataprune"
    (root / "core").mkdir(parents=True)
    (root / "services").mkdir(parents=True)
    (root / "notifiers").mkdir(parents=True)
    (root / "cli" / "commands").mkdir(parents=True)
    (root / "core" / "ok.py").write_text("from dataprune.core import runs\n")
    (root / "core" / "bad.py").write_text("from dataprune.services import runs\n")
    (root / "services" / "ok.py").write_text("from dataprune.core import runs\n")
    (root / "services" / "bad.py").write_text("import dataprune.cli.app\n")
    (root / "notifiers" / "ok.py").write_text("from dataprune.core.config import X\n")
    (root / "notifiers" / "bad.py").write_text("from dataprune.core.runs import X\n")
    (root / "cli" / "commands" / "ok.py").write_text("from dataprune.services import runs\n")
    (root / "cli" / "commands" / "bad.py").write_text("from dataprune.cli.app import cli\n")
    (root / "cli" / "ok.py").write_text("from dataprune.services import runs\n")
    (root / "cli" / "bad.py").write_text("from dataprune.cli.commands import scan\n")
    (root / "_entry.py").write_text("def main():\n    from dataprune.cli.app import main\n")
    (root / "bad_entry.py").write_text("from dataprune.cli.app import main\n")
    found = _find_import_matrix_violations(root)
    assert any("core/bad.py" in v for v in found)
    assert any("services/bad.py" in v for v in found)
    assert any("notifiers/bad.py" in v for v in found)
    assert any("commands/bad.py" in v for v in found)
    assert any("cli/bad.py" in v for v in found)
    assert any("bad_entry.py" in v for v in found)
    assert not any("core/ok.py" in v for v in found)
    assert not any("services/ok.py" in v for v in found)
    assert not any("notifiers/ok.py" in v for v in found)
    assert not any("commands/ok.py" in v for v in found)
    assert not any("cli/ok.py" in v for v in found)
    assert not any(v.split(":")[0].endswith("dataprune/_entry.py") for v in found)
    # The same import at module level in _entry.py is flagged: the
    # cli.app import must live inside main().
    (root / "_entry.py").write_text("from dataprune.cli.app import main\n")
    assert any("_entry.py" in v for v in _find_import_matrix_violations(root))
    (root / "_entry.py").write_text("def main():\n    from dataprune.cli.app import main\n")
    # An import at function-body level counts too.
    (root / "core" / "fn.py").write_text("def f():\n    from dataprune.services import runs\n")
    assert any("core/fn.py" in v for v in _find_import_matrix_violations(root))
    # A TYPE_CHECKING import counts too.
    (root / "core" / "tc.py").write_text(
        "from typing import TYPE_CHECKING\n"
        "if TYPE_CHECKING:\n"
        "    from dataprune.services import runs\n"
    )
    assert any("core/tc.py" in v for v in _find_import_matrix_violations(root))


def test_exemptions_exactness_checker_flags_each_pattern(tmp_path: pathlib.Path, monkeypatch):
    root = tmp_path / "dataprune"
    (root / "core").mkdir(parents=True)
    (root / "core" / "a.py").write_text("from dataprune.services import runs\n")
    (root / "core" / "b.py").write_text("from dataprune.core import runs\n")
    # An exemption for a real but disallowed edge is exact.
    monkeypatch.setattr(
        _table,
        "EXEMPTIONS",
        (("dataprune.core.a", "dataprune.services"),),
    )
    assert _find_inexact_exemptions(root) == []
    assert _find_import_matrix_violations(root) == []
    # An exemption whose edge does not exist is stale.
    monkeypatch.setattr(
        _table,
        "EXEMPTIONS",
        (("dataprune.core.a", "dataprune.notifiers"),),
    )
    assert any("no longer holds" in v for v in _find_inexact_exemptions(root))
    # An exemption for an already-allowed edge is not needed.
    monkeypatch.setattr(
        _table,
        "EXEMPTIONS",
        (("dataprune.core.b", "dataprune.core"),),
    )
    assert any("no longer needed" in v for v in _find_inexact_exemptions(root))


def test_config_validation_imports_no_notifiers():
    """Validating a config must not import notifiers or any plugin code.

    Parsing keeps notification settings raw; validation happens when
    the notifier is built. A fresh interpreter proves it: pytest's
    own imports would hide them.
    """
    script = (
        "import sys\n"
        "from dataprune.core.config import DataPruneConfig\n"
        "DataPruneConfig.model_validate({})\n"
        "bad = [m for m in sys.modules if m.startswith('dataprune.notifiers')]\n"
        "assert not bad, bad\n"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(DATAPRUNE_ROOT.parent)
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
