# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Docs fixes: sample configs validate, README points at them, and the
docs say where ColumnReport lives, how AdapterError fails, which
adapter names are reserved, and that schema changes reset approvals.
"""

from __future__ import annotations

import re

from helpers import TESTS_DIR

from dataprune.cli.app import cli
from dataprune.core.config import DataPruneConfig

ROOT = TESTS_DIR.parent


def test_sample_configs_validate() -> None:
    # Every shipped example config loads under the strict model, so a
    # stale key (like a removed notification key) fails here, not at scan time.
    # Each example file is named for its adapter.
    cfg = DataPruneConfig.from_yaml(ROOT / "dataprune.yml.example")
    assert cfg.adapter.type == "duckdb"
    for path in sorted((ROOT / "examples").glob("*.yml")):
        cfg = DataPruneConfig.from_yaml(path)
        assert cfg.adapter.type == path.stem, path


def test_config_show_exits_zero_for_every_sample_config(tmp_path, monkeypatch, cli_runner) -> None:
    # `config show` resolves and prints the config without connecting:
    # every example must render, not just load.
    monkeypatch.chdir(tmp_path)
    names = ["dataprune.yml.example"] + sorted(
        path.name for path in (ROOT / "examples").glob("*.yml")
    )
    for name in names:
        path = ROOT / name if name == "dataprune.yml.example" else ROOT / "examples" / name
        result = cli_runner.invoke(cli, ["config", "show", "--config", str(path)])
        assert result.exit_code == 0, (name, result.output)


def test_readme_points_adapters_at_sample_configs() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "--config examples/dbt.yml" in readme
    assert "--config examples/snowflake.yml" in readme
    assert "--config examples/databricks.yml" in readme


def test_readme_scan_your_own_table_section() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    section = readme.split("## Scan your own table", 1)[1].split("## Architecture", 1)[0]
    assert "synthetic demo data only" in section
    assert "from dataprune.adapters.protocols import ColumnReport" in section
    assert "dataprune.adapters" in section
    # The plugin example must at least be valid Python.
    block = re.search(r"```python\n(.*?)```", section, re.DOTALL)
    assert block is not None
    compile(block.group(1), "readme-plugin-example", "exec")


def test_readme_lists_snowflake_as_supported_adapter() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    section = readme.split("## Protocol Interfaces", 1)[1].split("## Adding", 1)[0]
    rows = [line for line in section.splitlines() if line.startswith("| `")]
    assert any("snowflake" in row and "yes" in row for row in rows), rows


def test_adapter_protocol_documents_authoring() -> None:
    doc = (ROOT / "docs" / "adapter-protocol.md").read_text(encoding="utf-8")
    assert "from dataprune.adapters.protocols import ColumnReport" in doc
    assert "AdapterError" in doc
    assert "no traceback" in doc
    assert "Reserved names:\n`duckdb`, `dbt`, `snowflake`, `databricks`." in doc


def test_review_workflow_documents_approval_reset() -> None:
    doc = (ROOT / "docs" / "review-workflow.md").read_text(encoding="utf-8")
    assert "Schema changes reset approvals" in doc
    assert "re-approve after the change" in doc


def _user_guide_output_section() -> str:
    guide = (ROOT / "docs" / "user-guide.md").read_text(encoding="utf-8")
    return guide.split("### Choose Where to Save Results", 1)[1].split("### See All Settings", 1)[0]


def _user_guide_output_sample() -> str:
    block = re.search(r"```yaml\n(.*?)```", _user_guide_output_section(), re.DOTALL)
    assert block is not None
    return block.group(1)


def _assert_demo_scans(cli_runner) -> None:
    # The demo needs the wider halt threshold the README scan uses;
    # the built-in 0.2 halts it whatever the sample config says.
    result = cli_runner.invoke(
        cli,
        [
            "scan",
            "--adapter",
            "duckdb",
            "--config",
            "dataprune.yml",
            "--no-notify",
            "--max-prune-fraction",
            "0.5",
        ],
    )
    assert result.exit_code == 0, result.stdout + result.stderr


def test_user_guide_output_sample_scans_as_written(tmp_path, cli_runner) -> None:
    """The sample config never requires a file nobody created."""
    (tmp_path / "dataprune.yml").write_text(_user_guide_output_sample(), encoding="utf-8")
    _assert_demo_scans(cli_runner)
