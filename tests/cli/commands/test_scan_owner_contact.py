# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""The owner-contact capability: display only, called as (table, column)."""

from __future__ import annotations

import yaml
from toy_adapter import ToyAdapter

from dataprune.adapters import ADAPTER_REGISTRY
from dataprune.adapters.protocols import SourceValue, known_or_unknown
from dataprune.cli.app import cli


class _ContactAdapter(ToyAdapter):
    """Toy adapter that records its owner-contact calls."""

    calls: list[tuple[str, str]] = []

    def resolve_owner_contact(self, table: str, column: str) -> SourceValue[str]:
        type(self).calls.append((table, column))
        return known_or_unknown(
            "contact-x" if (table, column) == ("toy_table", "old_unused") else None,
            "no contact recorded for the column",
        )


def test_scan_resolves_the_owner_contact_by_table_and_column(tmp_path, monkeypatch, cli_runner):
    """The scan passes (table, column) and shows the contact with the team."""
    _ContactAdapter.calls = []
    monkeypatch.setitem(ADAPTER_REGISTRY, "contacttoy", _ContactAdapter)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("COLUMNS", "200")
    config_path = tmp_path / "dataprune.yml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "adapter": {"type": "contacttoy"},
                "tables": [{"name": "toy_table"}],
                "circuit_breaker": {"max_prune_fraction": 1.0},
            }
        ),
        encoding="utf-8",
    )
    result = cli_runner.invoke(cli, ["scan", "--config", str(config_path), "--no-notify"])
    assert result.exit_code == 0, result.stderr
    assert _ContactAdapter.calls == [("toy_table", "old_unused")]
    assert "team-toy (oncall now: contact-x)" in result.stdout
