# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""The registry-state fixture restores all three pieces of discovery state."""

from __future__ import annotations

import subprocess
import sys
import textwrap
from pathlib import Path

from helpers import TESTS_DIR

REPO = TESTS_DIR.parent

_PAIR = textwrap.dedent(
    """
    from dataprune.adapters import ADAPTER_REGISTRY
    from dataprune.adapters.discovery import REJECTED_ENTRY_POINTS, _SEEN_ENTRY_POINTS

    BASE = {}

    def test_a_leaks_into_all_three():
        BASE["registry"] = dict(ADAPTER_REGISTRY)
        BASE["seen"] = set(_SEEN_ENTRY_POINTS)
        BASE["rejected"] = dict(REJECTED_ENTRY_POINTS)
        ADAPTER_REGISTRY["leak-probe"] = object
        _SEEN_ENTRY_POINTS.add("leak-probe")
        REJECTED_ENTRY_POINTS["leak-probe"] = "probe"

    def test_b_all_three_restored():
        assert dict(ADAPTER_REGISTRY) == BASE["registry"]
        assert set(_SEEN_ENTRY_POINTS) == BASE["seen"]
        assert dict(REJECTED_ENTRY_POINTS) == BASE["rejected"]
    """
)


def test_registry_state_fixture_restores_all_three_pieces(tmp_path: Path) -> None:
    # Single process, fixed order, conftest loaded as a plugin: the second
    # inner test fails if any of the three restores is removed.
    pair = tmp_path / "test_registry_state_pair.py"
    pair.write_text(_PAIR, encoding="utf-8")
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:randomly",
            "-p",
            "no:xdist",
            "-p",
            "no:cacheprovider",
            "-p",
            "tests.conftest",
            "--rootdir",
            str(tmp_path),
            "--basetemp",
            str(tmp_path / "inner"),
            "-c",
            "/dev/null",
            str(pair),
        ],
        cwd=REPO,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    assert "2 passed" in proc.stdout, proc.stdout[-2000:]
