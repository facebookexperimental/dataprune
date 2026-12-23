# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Canonical layout: the public layout files exist. Existence only, no content assertions."""

from __future__ import annotations

import pytest
from helpers import TESTS_DIR

REPO_ROOT = TESTS_DIR.parent

CANONICAL_FILES = [
    ".github/CODEOWNERS",
]


@pytest.mark.parametrize("rel_path", CANONICAL_FILES)
def test_canonical_layout_present(rel_path):
    assert (REPO_ROOT / rel_path).exists(), f"{rel_path} must exist (canonical layout)"
