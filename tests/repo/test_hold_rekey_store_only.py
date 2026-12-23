# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""`hold rekey` stays store-only: deleting the tag rekey cannot break it.

`hold_rekey.py`, `_rekey_common.py` and `core/rekey.py` import
nothing from the tag rekey or the tag repos, and never reference
its entry points, so deleting the tag half removes no code `hold
rekey` needs. Every allow-listed module below must still resolve.
"""

from __future__ import annotations

import ast
import importlib
from pathlib import Path

STORE_ONLY_MODULES = (
    "dataprune.cli.commands.hold_rekey",
    "dataprune.cli.commands._rekey_common",
    "dataprune.core.rekey",
)

FORBIDDEN_MODULES = (
    "dataprune.cli.commands.keep_alive_rekey",
    "dataprune.storage.keep_alive.reads",
    "dataprune.storage.keep_alive.registry",
    "dataprune.storage.keep_alive.json_file",
)

FORBIDDEN_NAMES = (
    "plan_rekey",
    "apply_rekey_to_tags",
    "_plan_rekey_tag_items",
    "open_keep_alive_repo",
)

# Modules the store-only path is built from; each must import.
ALLOW_LISTED_MODULES = (
    *STORE_ONLY_MODULES,
    "dataprune.core.keep_alive.holds",
    "dataprune.core.table_identity",
    "dataprune.core.decision_policy",
    "dataprune.core.recommendations",
    "dataprune.services.recommendations",
    "dataprune.services.errors",
    "dataprune.cli.store",
)


def _module_path(module: str) -> Path:
    return Path(importlib.import_module(module).__file__)


def _imported_modules(tree: ast.AST) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
    return names


def _referenced_names(tree: ast.AST) -> set[str]:
    names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    return names | {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}


def test_store_only_modules_avoid_the_tag_path() -> None:
    """No tag-rekey import or entry point in the store-only modules."""
    for module in STORE_ONLY_MODULES:
        tree = ast.parse(_module_path(module).read_text(encoding="utf-8"))
        imported = _imported_modules(tree)
        assert not any(
            name == forbidden or name.startswith(forbidden + ".")
            for name in imported
            for forbidden in FORBIDDEN_MODULES
        ), f"{module} imports a tag path: {sorted(imported)}"
        referenced = _referenced_names(tree)
        assert not set(FORBIDDEN_NAMES) & referenced, (
            f"{module} references a tag entry point: {sorted(set(FORBIDDEN_NAMES) & referenced)}"
        )


def test_allow_listed_modules_exist() -> None:
    """Every allow-listed module resolves, so the ratchet cannot pass vacuously."""
    for module in ALLOW_LISTED_MODULES:
        assert _module_path(module).exists()
