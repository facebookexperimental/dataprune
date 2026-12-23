# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Every ``path::symbol`` the adapter inventory names must exist.

The inventory names callers as ``path::symbol`` (methods as
``Class.method``). Symbols survive refactors; when a caller moves,
the inventory must move with it, so this test pins every named
symbol to a real module attribute.
"""

from __future__ import annotations

import importlib
import re

from helpers import TESTS_DIR

REPO_ROOT = TESTS_DIR.parent
INVENTORY = REPO_ROOT / "docs" / "adapter-inventory.md"
REF = re.compile(r"`(src/dataprune/[\w/]+\.py)::([^`\s(]+)`")


def test_inventory_symbols_exist() -> None:
    assert INVENTORY.is_file(), f"inventory {INVENTORY} does not exist"
    refs = sorted(set(REF.findall(INVENTORY.read_text())))
    # A regex that silently matches nothing must fail, not pass vacuously.
    assert len(refs) > 20, f"only {len(refs)} inventory references found"
    missing: list[str] = []
    for path, symbol in refs:
        module_name = path.removeprefix("src/").removesuffix(".py").replace("/", ".")
        try:
            obj: object = importlib.import_module(module_name)
            for part in symbol.split("."):
                obj = getattr(obj, part)
        except (ImportError, AttributeError) as exc:
            missing.append(f"{path}::{symbol} ({exc})")
    assert not missing, "inventory names symbols that do not exist:\n" + "\n".join(missing)
