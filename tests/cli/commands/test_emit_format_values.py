# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Emit refuses an unknown --format value."""

from __future__ import annotations

import pytest

from dataprune.cli.app import cli


@pytest.mark.parametrize("value", ["markdown", "examplewh"])
def test_emit_unknown_format_value_is_refused(tmp_path, monkeypatch, cli_runner, value):
    monkeypatch.chdir(tmp_path)
    out = cli_runner.invoke(cli, ["emit", "--format", value])
    assert out.exit_code == 2
    assert "Invalid value" in out.stdout + out.stderr
    assert "not one of" in out.stdout + out.stderr
