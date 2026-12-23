# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""No branch on a keep-alive repo type name.

Callers ask the capabilities declared on the registry entry instead of
comparing the configured type against the built-in type name. A
comparison of a type expression against ``"file"`` anywhere in the
product sources — through ``keep_alive_type``, through the config
block's ``type``, or through a local holding the normalized type — is
a regression. Recording and display uses of the type name, and the
registration itself, are not comparisons and stay.
"""

from __future__ import annotations

import ast

from helpers import TESTS_DIR

REPO_ROOT = TESTS_DIR.parent
SRC_DIR = REPO_ROOT / "src" / "dataprune"

_TYPE_NAMES = {"repo_type", "type_name"}


def _is_type_expression(node: ast.AST) -> bool:
    """True when an operand names a keep-alive repo type."""
    if isinstance(node, ast.Call):
        func = node.func
        return isinstance(func, ast.Name) and func.id == "keep_alive_type"
    if isinstance(node, ast.Attribute):
        if node.attr == "type":
            value = node.value
            return isinstance(value, ast.Attribute) and value.attr == "keep_alive"
        return False
    return isinstance(node, ast.Name) and node.id in _TYPE_NAMES


def _is_file_literal(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and node.value == "file"


def _branching_comparisons(tree: ast.AST) -> list[int]:
    """Line numbers of type-name comparisons against ``"file"``."""
    lines: list[int] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Compare):
            continue
        if not any(isinstance(op, (ast.Eq, ast.NotEq)) for op in node.ops):
            continue
        operands = [node.left, *node.comparators]
        if any(_is_file_literal(operand) for operand in operands) and any(
            _is_type_expression(operand) for operand in operands
        ):
            lines.append(node.lineno)
    return lines


def test_no_keep_alive_type_name_comparison() -> None:
    offenders: list[str] = []
    for path in sorted(SRC_DIR.rglob("*.py")):
        lines = _branching_comparisons(ast.parse(path.read_text()))
        offenders.extend(f"{path.relative_to(REPO_ROOT)}:{line}" for line in lines)
    assert not offenders, (
        "keep-alive type-name comparisons remain (ask the registry entry's "
        f"capabilities instead): {offenders}"
    )
