# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""The README quickstart, run verbatim, must emit DDL."""

from __future__ import annotations

import shlex
import shutil
from pathlib import Path

from helpers import TESTS_DIR
from strict_cli_runner import StrictCliRunner

from dataprune.cli.app import cli

ROOT = TESTS_DIR.parent


def _quickstart_emit_block() -> list[str]:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    section = readme.split("## Quick Start", 1)[1].split("## Development", 1)[0]
    blocks: list[list[str]] = []
    group: list[str] = []
    for line in section.splitlines():
        if line.startswith("dataprune "):
            group.append(line)
        elif not line.strip() or line.startswith("#"):
            continue
        else:
            if group:
                blocks.append(group)
            group = []
    if group:
        blocks.append(group)
    for block in blocks:
        for index, line in enumerate(block):
            if "emit --format ddl" in line:
                return block[: index + 1]
    raise AssertionError("README quick start has no emit block")


def test_readme_quickstart_emits_ddl(tmp_path: Path, monkeypatch):
    shutil.copy(ROOT / "dataprune.yml.example", tmp_path / "dataprune.yml.example")
    monkeypatch.chdir(tmp_path)
    runner = StrictCliRunner()
    outputs = []
    for command in _quickstart_emit_block():
        result = runner.invoke(cli, shlex.split(command)[1:])
        assert result.exit_code == 0, f"{command}\n{result.output}"
        outputs.append(result.output)
    emit_output = outputs[-1]
    assert 'DROP COLUMN "attr_blrjljt_old_443"' in emit_output
