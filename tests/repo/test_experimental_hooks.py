# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""The experimental hook set names real hooks and matches its docs table.

A name that is neither a registered hook nor an exported Protocol
would mark nothing, and a table that drifts from the set would
promise a different contract from the one the code declares.
"""

from __future__ import annotations

import re
from typing import Protocol

from helpers import TESTS_DIR

from dataprune.adapters import protocols
from dataprune.adapters._contract import HOOK_SPECS
from dataprune.adapters.protocols import EXPERIMENTAL_HOOKS

DOC = TESTS_DIR.parent / "docs" / "adapter-protocol.md"


def _exported_protocols() -> set[str]:
    return {
        name
        for name in protocols.__all__
        if isinstance(getattr(protocols, name), type)
        and Protocol in getattr(protocols, name).__mro__
    }


def _experimental_table_names() -> list[str]:
    section = DOC.read_text(encoding="utf-8").split("\n## Experimental\n", 1)[1]
    section = section.split("\n## ", 1)[0]
    return re.findall(r"^\| `([A-Za-z_]+)` \|", section, re.MULTILINE)


def test_experimental_hooks_are_registered_hooks_or_exported_protocols() -> None:
    assert isinstance(EXPERIMENTAL_HOOKS, frozenset)
    assert EXPERIMENTAL_HOOKS.issubset(set(HOOK_SPECS) | _exported_protocols())


def test_experimental_table_lists_exactly_the_experimental_hooks() -> None:
    documented = _experimental_table_names()
    assert len(documented) == len(set(documented)), documented
    assert set(documented) == EXPERIMENTAL_HOOKS
