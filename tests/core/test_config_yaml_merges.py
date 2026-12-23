# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Config YAML merges go one level deep, and no deeper.

A simple ``<<`` keeps the usual merge semantics, with an explicit
key winning. A ``<<`` whose source mapping carries a ``<<`` of its
own refuses with the inner merge's location: expanding it in
stages can load a value the author never wrote, or refuse a valid
file as a duplicate key, depending on flattening order. Sources
of one merge sequence that share a key refuse too: which source
wins depends on the YAML loader version. A real duplicate key
refuses wherever it is written, a merge source and a second
``<<`` included.
"""

from __future__ import annotations

import pytest
import yaml

from dataprune.cli.app import cli
from dataprune.core.config import DataPruneConfig, _NoDuplicateKeysLoader


def _write(path, text):
    path.write_text(text, encoding="utf-8")
    return path


def _assert_nested_merge_error(message, line, column):
    assert f"nested YAML merge ('<<') at line {line}, column {column}" in message
    assert "write the values out" in message
    assert "merge a mapping that has no '<<' of its own" in message
    assert "duplicate key" not in message


def _assert_shared_key_error(message, key, line, column):
    assert f"YAML merge sequence at line {line}, column {column}" in message
    assert f"share the key {key!r}" in message
    assert "remove it from all but one source" in message
    assert "write it out explicitly in the merging mapping" in message


def test_nested_merge_through_an_alias_is_a_clean_cli_error(tmp_path, monkeypatch, cli_runner):
    monkeypatch.chdir(tmp_path)
    cfg = _write(
        tmp_path / "config.yml",
        "adapter: {type: duckdb}\n"
        "store: {path: store.db}\n"
        "tables:\n"
        "  - &shared\n"
        "    <<: {name: t1, owner_team: team-a}\n"
        "    owner_team: team-b\n"
        "  - <<: *shared\n"
        "    name: t2\n",
    )
    result = cli_runner.invoke(cli, ["config", "show", "--config", str(cfg)])
    assert result.exit_code == 2
    _assert_nested_merge_error(result.stderr, line=5, column=5)
    assert "Traceback" not in result.stderr
    assert not (tmp_path / "store.db").exists()


def test_deeper_merge_source_is_not_refused_as_a_duplicate_key(tmp_path):
    # The anchored table sits deeper than the adapter block that
    # merges it, so flattening the adapter block first must not
    # turn the table's override into a duplicate key.
    cfg = _write(
        tmp_path / "config.yml",
        "tables:\n"
        "  - &base {name: t0, owner_team: team-a}\n"
        "  - &shared\n"
        "    <<: *base\n"
        "    name: t1\n"
        "adapter:\n"
        "  <<: *shared\n"
        "  type: duckdb\n",
    )
    with pytest.raises(yaml.YAMLError) as excinfo:
        DataPruneConfig.from_yaml(cfg)
    _assert_nested_merge_error(str(excinfo.value), line=4, column=5)


def test_directly_nested_inline_merge_is_refused(tmp_path):
    cfg = _write(
        tmp_path / "config.yml",
        "usage_guard:\n  <<: {<<: {max_queries: 1}, max_queries: 2}\n",
    )
    with pytest.raises(yaml.YAMLError) as excinfo:
        DataPruneConfig.from_yaml(cfg)
    _assert_nested_merge_error(str(excinfo.value), line=2, column=8)


def test_nested_merge_inside_a_merge_sequence_is_refused(tmp_path):
    cfg = _write(
        tmp_path / "config.yml",
        "tables:\n"
        "  - &shared\n"
        "    <<: {name: t1, owner_team: team-a}\n"
        "    owner_team: team-b\n"
        "  - &other {name: t0}\n"
        "  - <<: [*other, *shared]\n"
        "    name: t2\n",
    )
    with pytest.raises(yaml.YAMLError) as excinfo:
        DataPruneConfig.from_yaml(cfg)
    _assert_nested_merge_error(str(excinfo.value), line=3, column=5)


def test_a_mapping_merging_itself_is_refused(tmp_path):
    cfg = _write(tmp_path / "config.yml", "tables:\n  - &shared {<<: *shared, name: t1}\n")
    with pytest.raises(yaml.YAMLError) as excinfo:
        DataPruneConfig.from_yaml(cfg)
    _assert_nested_merge_error(str(excinfo.value), line=2, column=14)


@pytest.mark.parametrize(
    "source",
    ["{max_queries: 7, max_queries: 9}", "[{max_queries: 7, max_queries: 9}]"],
    ids=["inline-mapping", "merge-sequence"],
)
def test_duplicate_key_inside_a_merge_source_is_refused(tmp_path, source):
    # Flattening inlines a merge source's pairs, so a duplicate
    # written there is checked on the source itself, first.
    cfg = _write(tmp_path / "config.yml", f"usage_guard:\n  <<: {source}\n")
    with pytest.raises(yaml.YAMLError) as excinfo:
        DataPruneConfig.from_yaml(cfg)
    assert "duplicate key 'max_queries' at line 2" in str(excinfo.value)


def test_merge_sequence_aliases_that_share_a_key_are_refused(tmp_path):
    cfg = _write(
        tmp_path / "config.yml",
        "lineage_guard: &base {enabled: true}\n"
        "keep_alive_guard: &other {enabled: false}\n"
        "column_kind_guard: {<<: [*base, *other]}\n",
    )
    with pytest.raises(yaml.YAMLError) as excinfo:
        DataPruneConfig.from_yaml(cfg)
    _assert_shared_key_error(str(excinfo.value), "enabled", line=3, column=21)


def test_merge_sequence_inline_sources_that_share_a_key_are_refused(tmp_path):
    cfg = _write(
        tmp_path / "config.yml",
        "usage_guard:\n  <<: [{max_queries: 7}, {max_queries: 9, window_days: 30}]\n",
    )
    with pytest.raises(yaml.YAMLError) as excinfo:
        DataPruneConfig.from_yaml(cfg)
    _assert_shared_key_error(str(excinfo.value), "max_queries", line=2, column=3)


def test_an_explicit_key_does_not_settle_sources_that_share_it(tmp_path):
    cfg = _write(
        tmp_path / "config.yml",
        "lineage_guard: &base {enabled: true}\n"
        "keep_alive_guard: &other {enabled: false}\n"
        "column_kind_guard: {<<: [*base, *other], enabled: true}\n",
    )
    with pytest.raises(yaml.YAMLError) as excinfo:
        DataPruneConfig.from_yaml(cfg)
    _assert_shared_key_error(str(excinfo.value), "enabled", line=3, column=21)


def test_two_merge_keys_with_overlapping_keys_are_refused():
    text = "a: &A {x: 1, y: 1}\nb: &B {y: 2}\nn:\n  <<: *A\n  <<: *B\n"
    with pytest.raises(yaml.YAMLError) as excinfo:
        yaml.load(text, Loader=_NoDuplicateKeysLoader)
    message = str(excinfo.value)
    assert "duplicate key '<<' at line 5, column 3" in message
    assert "use one '<<' with a sequence, '<<: [*A, *B]'" in message


def test_two_merge_keys_with_distinct_keys_are_refused(tmp_path):
    cfg = _write(
        tmp_path / "config.yml",
        "usage_guard:\n  <<: {max_queries: 7}\n  <<: {window_days: 30}\n",
    )
    with pytest.raises(yaml.YAMLError) as excinfo:
        DataPruneConfig.from_yaml(cfg)
    message = str(excinfo.value)
    assert "duplicate key '<<' at line 3, column 3" in message
    assert "use one '<<' with a sequence, '<<: [*A, *B]'" in message


def test_merge_sequence_of_simple_sources_loads_with_the_explicit_key_winning():
    text = "base: &base {x: 1, y: 2}\nother: &other {z: 3}\nmerged: {<<: [*base, *other], y: 9}\n"
    assert yaml.load(text, Loader=_NoDuplicateKeysLoader)["merged"] == {"x": 1, "y": 9, "z": 3}


def test_recursive_alias_beside_a_simple_merge_still_loads():
    loaded = yaml.load("m: &m {<<: {a: 1}, self: *m}\n", Loader=_NoDuplicateKeysLoader)
    assert loaded["m"]["a"] == 1
    assert loaded["m"]["self"] is loaded["m"]


def test_quoted_merge_key_is_an_ordinary_key():
    assert yaml.load("n: {'<<': 1}\n", Loader=_NoDuplicateKeysLoader) == {"n": {"<<": 1}}


def test_a_merge_source_that_is_not_a_mapping_keeps_the_stock_error(tmp_path):
    cfg = _write(tmp_path / "config.yml", "usage_guard: {<<: 5}\n")
    with pytest.raises(yaml.YAMLError) as excinfo:
        DataPruneConfig.from_yaml(cfg)
    assert "expected a mapping or list of mappings for merging" in str(excinfo.value)
