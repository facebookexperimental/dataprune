# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""A config document whose root is not a mapping is an error, never silent defaults.

``yaml.load(...) or {}`` turned ``false``, ``0`` and ``[]`` into the
default configuration. An empty or null document still loads as empty
config; anything else that is not a mapping is rejected before the
adapter or store is built, with a clean CLI error.
"""

from __future__ import annotations

import pytest
from strict_cli_runner import StrictCliRunner

from dataprune.cli.app import cli
from dataprune.core.config import DataPruneConfig


def _write(path, text):
    path.write_text(text, encoding="utf-8")
    return path


@pytest.mark.parametrize(
    ("text", "typename"),
    [
        ("false\n", "bool"),
        ("0\n", "int"),
        ("[]\n", "list"),
    ],
)
def test_non_mapping_root_rejected_naming_type(tmp_path, text, typename):
    cfg = _write(tmp_path / "bad.yml", text)
    with pytest.raises(ValueError) as excinfo:
        DataPruneConfig.from_yaml(cfg)
    assert "must contain a mapping" in str(excinfo.value)
    assert f"got {typename}" in str(excinfo.value)


@pytest.mark.parametrize("text", ["", "\n", "null\n", "# only a comment\n"])
def test_empty_or_null_document_loads_as_empty(tmp_path, text):
    cfg = _write(tmp_path / "empty.yml", text)
    loaded = DataPruneConfig.from_yaml(cfg)
    assert loaded.table is None
    assert loaded.tables == []


@pytest.mark.parametrize(
    ("text", "typename"),
    [
        ("false\n", "bool"),
        ("0\n", "int"),
        ("[]\n", "list"),
    ],
)
def test_non_mapping_root_is_a_clean_cli_error(tmp_path, text, typename):
    cfg = _write(tmp_path / "bad.yml", text)
    result = StrictCliRunner().invoke(cli, ["scan", "--config", str(cfg), "--no-notify"])
    assert result.exit_code == 2
    assert "Traceback" not in result.output
    assert "could not be parsed" in result.output
    assert "must contain a mapping" in result.output
    assert f"got {typename}" in result.output


def test_autoloaded_non_mapping_root_is_a_clean_cli_error(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _write(tmp_path / "dataprune.yml", "false\n")
    result = StrictCliRunner().invoke(cli, ["scan", "--no-notify"])
    assert result.exit_code == 2
    assert "Traceback" not in result.output
    assert "could not be parsed" in result.output
    assert "must contain a mapping" in result.output
    assert "got bool" in result.output
