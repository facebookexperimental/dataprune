# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""list-adapters honors its -a filter; unknown names fail."""

from strict_cli_runner import StrictCliRunner

from dataprune.cli.app import cli


def test_list_adapters_without_filter_lists_all():
    result = StrictCliRunner().invoke(cli, ["list-adapters"])
    assert result.exit_code == 0, result.output
    assert "Available adapters (core API v1):" in result.output
    assert "- duckdb:" in result.output
    assert "- dbt:" in result.output


def test_list_adapters_filter_shows_only_match():
    result = StrictCliRunner().invoke(cli, ["list-adapters", "-a", "dbt"])
    assert result.exit_code == 0, result.output
    assert "(core API v1)" in result.output
    assert "- dbt:" in result.output
    assert "- duckdb:" not in result.output


def test_version_reports_installed_metadata():
    from importlib.metadata import version as metadata_version

    result = StrictCliRunner().invoke(cli, ["--version"])
    assert result.exit_code == 0, result.output
    assert metadata_version("dataprune") in result.output


def test_list_adapters_unknown_name_exits_2():
    result = StrictCliRunner().invoke(cli, ["list-adapters", "-a", "nosuch"])
    assert result.exit_code == 2
    assert "Unknown adapter 'nosuch'" in result.output
    assert "Known adapters:" in result.output
