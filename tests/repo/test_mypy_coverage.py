# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""The public mypy coverage checks src/dataprune and scripts, everywhere.

The pre-commit hook, the CI typecheck job, and the poe tasks must all
run the same widened command: a narrower scope in any one of them
would let an untyped scripts/ file pass locally and fail (or never
run) in CI.
"""

from __future__ import annotations

import re
import tomllib

import yaml
from helpers import TESTS_DIR

REPO = TESTS_DIR.parent
_PUBLIC_MYPY_PATHS = ("src/dataprune", "scripts")


def _ci_typecheck_command() -> str:
    path = REPO / ".github" / "workflows" / "ci.yml"
    doc = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    job = doc["jobs"]["typecheck"]
    commands = [step.get("run", "") for step in job["steps"]]
    mypy = [cmd.strip() for cmd in commands if cmd.strip().startswith("mypy ")]
    assert len(mypy) == 1, mypy
    return mypy[0]


def _poe_tasks() -> dict:
    with (REPO / "pyproject.toml").open("rb") as handle:
        return tomllib.load(handle)["tool"]["poe"]["tasks"]


def _poe_commands(value) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        commands = []
        for item in value:
            commands.extend(_poe_commands(item["cmd"] if isinstance(item, dict) else item))
        return commands
    return []


def test_public_mypy_covers_scripts() -> None:
    """CI, poe, and the pre-commit hook all type-check scripts/ too."""
    command = _ci_typecheck_command()
    parts = command.split()
    for path in _PUBLIC_MYPY_PATHS:
        assert path in parts, (command, path)
    tasks = _poe_tasks()
    for name in ("typecheck", "check"):
        commands = [cmd for cmd in _poe_commands(tasks[name]) if cmd.startswith("mypy ")]
        assert commands == [command], (name, commands)
    pre_commit = (REPO / ".pre-commit-config.yaml").read_text(encoding="utf-8")
    hook = re.search(r"entry:\s*(mypy [^\n]+)", pre_commit)
    assert hook is not None, pre_commit
    for path in _PUBLIC_MYPY_PATHS:
        assert path in hook.group(1), hook.group(1)
