# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Test basenames stay unique across tests/ (no __init__.py)."""

from __future__ import annotations

from collections import Counter

from helpers import TESTS_DIR


def test_no_duplicate_test_basenames():
    names = Counter(p.name for p in TESTS_DIR.rglob("test_*.py") if "__pycache__" not in p.parts)
    dupes = sorted(name for name, count in names.items() if count > 1)
    assert not dupes, f"duplicate test basenames: {dupes}"
