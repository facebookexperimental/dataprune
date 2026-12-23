# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""One write-transaction helper owns every BEGIN IMMEDIATE and rollback."""

from __future__ import annotations

import ast

from helpers import TESTS_DIR

BACKEND = TESTS_DIR.parent / "src" / "dataprune" / "storage" / "sqlite_backend.py"


def _immediate_begins(tree: ast.AST) -> list[ast.Call]:
    """``execute("BEGIN IMMEDIATE")`` calls, docstrings excluded."""
    found = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if not (isinstance(func, ast.Attribute) and func.attr == "execute"):
            continue
        if not node.args:
            continue
        first = node.args[0]
        if (
            isinstance(first, ast.Constant)
            and isinstance(first.value, str)
            and "BEGIN IMMEDIATE" in first.value
        ):
            found.append(node)
    return found


def test_single_write_txn_owns_all_immediate_begins() -> None:
    tree = ast.parse(BACKEND.read_text(encoding="utf-8"))
    begins = _immediate_begins(tree)
    assert len(begins) == 1
    helper = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "_write_txn"
    )
    inside = {id(x) for x in ast.walk(helper)}
    assert id(begins[0]) in inside


def test_no_except_exception_guards_a_rollback() -> None:
    tree = ast.parse(BACKEND.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if not isinstance(node, ast.ExceptHandler):
            continue
        if node.type is not None and not (
            isinstance(node.type, ast.Name) and node.type.id == "Exception"
        ):
            continue
        for sub in ast.walk(node):
            if not isinstance(sub, ast.Call):
                continue
            func = sub.func
            if isinstance(func, ast.Attribute) and func.attr == "rollback":
                raise AssertionError(f"rollback under except Exception at line {sub.lineno}")
            if (
                isinstance(func, ast.Attribute)
                and func.attr == "execute"
                and sub.args
                and isinstance(sub.args[0], ast.Constant)
                and isinstance(sub.args[0].value, str)
                and "ROLLBACK" in sub.args[0].value
            ):
                raise AssertionError(f"ROLLBACK under except Exception at line {sub.lineno}")
