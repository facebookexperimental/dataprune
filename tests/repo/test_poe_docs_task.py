# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""`poe docs` regenerates the configuration reference."""

from __future__ import annotations

from helpers import TESTS_DIR


def _tasks() -> dict:
    import tomllib

    repo = TESTS_DIR.parent
    with (repo / "pyproject.toml").open("rb") as handle:
        return tomllib.load(handle)["tool"]["poe"]["tasks"]


def test_poe_docs_task_regenerates_reference():
    assert "generate_config_reference.py" in str(_tasks().get("docs"))
