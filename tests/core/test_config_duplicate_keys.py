# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""A duplicated YAML key must fail loudly, never silently replace a section.

A second ``critical_guard`` block replacing the first would drop
protections without a word; the same holds for a duplicated key
nested inside any section. Malformed auto-loaded configs must get
the same clean error as an explicitly passed ``--config`` file.
"""

from __future__ import annotations

import pytest
import yaml
from strict_cli_runner import StrictCliRunner

from dataprune.cli.app import cli
from dataprune.core.config import DataPruneConfig, _NoDuplicateKeysLoader


def _write(path, text):
    path.write_text(text, encoding="utf-8")
    return path


def test_duplicate_top_level_key_rejected_naming_key_and_line(tmp_path):
    cfg = _write(
        tmp_path / "dup.yml",
        "adapter: {type: duckdb}\n"
        "table: t\n"
        "critical_guard:\n"
        "  protected_columns: [a]\n"
        "critical_guard:\n"
        "  protected_patterns: ['.*secret.*']\n",
    )
    with pytest.raises(Exception) as excinfo:
        DataPruneConfig.from_yaml(cfg)
    message = str(excinfo.value)
    assert "duplicate key 'critical_guard' at line 5" in message


def test_duplicate_nested_key_rejected_naming_key_and_line(tmp_path):
    cfg = _write(
        tmp_path / "dup.yml",
        "usage_guard:\n  max_queries: 2\n  max_queries: 3\n",
    )
    with pytest.raises(Exception) as excinfo:
        DataPruneConfig.from_yaml(cfg)
    message = str(excinfo.value)
    assert "duplicate key 'max_queries' at line 3" in message


def test_duplicate_key_inside_list_item_rejected(tmp_path):
    cfg = _write(
        tmp_path / "dup.yml",
        "tables:\n  - name: t\n    name: u\n",
    )
    with pytest.raises(Exception) as excinfo:
        DataPruneConfig.from_yaml(cfg)
    assert "duplicate key 'name' at line 3" in str(excinfo.value)


def test_merge_key_with_overrides_loads_like_safe_load():
    text = "base: &base\n  x: 1\n  y: 2\nmerged:\n  <<: *base\n  y: 3\n"
    assert yaml.load(text, Loader=_NoDuplicateKeysLoader) == yaml.safe_load(text)
    assert yaml.load(text, Loader=_NoDuplicateKeysLoader)["merged"] == {"x": 1, "y": 3}


def test_merge_key_override_in_config_is_not_flagged_as_duplicate(tmp_path):
    cfg = _write(
        tmp_path / "merge.yml",
        "tables:\n  - &t\n    name: t1\n    owner_team: team-a\n  - <<: *t\n    name: t2\n",
    )
    loaded = DataPruneConfig.from_yaml(cfg)
    assert [(t.name, t.owner_team) for t in loaded.tables] == [
        ("t1", "team-a"),
        ("t2", "team-a"),
    ]


def test_duplicate_explicit_key_beside_a_merge_key_is_still_rejected(tmp_path):
    cfg = _write(
        tmp_path / "dup.yml",
        "tables:\n  - &t\n    name: t1\n    owner_team: team-a\n"
        "  - <<: *t\n    name: t2\n    name: t3\n",
    )
    with pytest.raises(Exception) as excinfo:
        DataPruneConfig.from_yaml(cfg)
    assert "duplicate key 'name' at line 7" in str(excinfo.value)


def test_valid_config_still_loads_and_yaml_11_booleans_kept(tmp_path):
    cfg = _write(
        tmp_path / "ok.yml",
        "adapter: {type: duckdb}\ntable: t\ncircuit_breaker:\n  enabled: yes\n",
    )
    loaded = DataPruneConfig.from_yaml(cfg)
    assert loaded.circuit_breaker.enabled is True


def test_explicit_config_duplicate_key_is_a_clean_cli_error(tmp_path):
    cfg = _write(
        tmp_path / "dup.yml",
        "adapter: {type: duckdb}\ncritical_guard:\n  protected_columns: [a]\ncritical_guard:\n  protected_patterns: [b]\n",
    )
    result = StrictCliRunner().invoke(cli, ["scan", "--config", str(cfg), "--no-notify"])
    assert result.exit_code == 2
    assert "Traceback" not in result.output
    assert "could not be parsed" in result.output
    assert "critical_guard" in result.output


def test_autoloaded_config_duplicate_key_is_a_clean_cli_error(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _write(
        tmp_path / "dataprune.yml",
        "adapter: {type: duckdb}\ncritical_guard:\n  protected_columns: [a]\ncritical_guard:\n  protected_patterns: [b]\n",
    )
    result = StrictCliRunner().invoke(cli, ["scan", "--no-notify"])
    assert result.exit_code == 2
    assert "Traceback" not in result.output
    assert "could not be parsed" in result.output
    assert "critical_guard" in result.output


def test_autoloaded_malformed_config_is_a_clean_cli_error(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _write(tmp_path / "dataprune.yml", "usage_guard:\n  max_querys: 2\n")
    result = StrictCliRunner().invoke(cli, ["scan", "--no-notify"])
    assert result.exit_code == 2
    assert "Traceback" not in result.output
    assert "could not be parsed" in result.output


def test_autoloaded_example_malformed_config_is_a_clean_cli_error(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _write(tmp_path / "dataprune.yml.example", "usage_guard:\n  max_querys: 2\n")
    result = StrictCliRunner().invoke(cli, ["scan", "--no-notify"])
    assert result.exit_code == 2
    assert "Traceback" not in result.output
    assert "could not be parsed" in result.output


def test_autoloaded_config_with_bad_yaml_syntax_is_a_clean_cli_error(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _write(tmp_path / "dataprune.yml", "adapter: [unclosed\n")
    result = StrictCliRunner().invoke(cli, ["scan", "--no-notify"])
    assert result.exit_code == 2
    assert "Traceback" not in result.output
    assert "could not be parsed" in result.output
