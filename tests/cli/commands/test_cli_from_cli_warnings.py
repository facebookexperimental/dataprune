# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""from_cli() degradation must stay visible on the CLI.

Moving an adapter's client wiring out of the public CLI into
its from_cli() factory changed how partial client failure is reported: the CLI
used to console.print() a yellow warning, and the factory now raises a
RuntimeWarning so the adapter package stays usable as a library.

That swap is a visibility downgrade unless the CLI catches it. Python's default
filter writes RuntimeWarning to stderr and shows it once per location, and
PYTHONWARNINGS=ignore suppresses it outright — which is exactly the environment
a scheduled scan runs in. The message matters: "cleanup config client init
failed" means the run is fail-closed, and "owner config client init failed"
means every removal notice renders an unknown owner.
"""

from __future__ import annotations

import warnings

import yaml
from strict_cli_runner import StrictCliRunner

import dataprune.cli.commands.scan as scan_mod
from dataprune.cli import app as cli_mod
from dataprune.cli.app import cli
from dataprune.core.models import FunnelStage, PipelineResult


class _DegradedAdapter:
    """Stand-in for an adapter: builds, but reports two degraded clients."""

    def __init__(self, table_name="t1"):
        self.table_name = table_name

    @classmethod
    def from_cli(cls, table_name="t1"):
        warnings.warn(
            "cleanup config client init failed: boom; scans will fail closed",
            RuntimeWarning,
            stacklevel=2,
        )
        warnings.warn(
            "owner config client init failed: boom; owner will be unknown",
            RuntimeWarning,
            stacklevel=2,
        )
        return cls(table_name=table_name)


def _config(tmp_path):
    p = tmp_path / "dataprune.yml"
    p.write_text(yaml.safe_dump({"adapter": {"type": "degraded"}, "tables": [{"name": "t1"}]}))
    return str(p)


def _run(tmp_path, monkeypatch):
    monkeypatch.setitem(cli_mod.ADAPTER_REGISTRY, "degraded", _DegradedAdapter)
    monkeypatch.setattr(
        scan_mod.DataPrunePipeline,
        "run",
        lambda self, table, clock=None: PipelineResult(
            table=table,
            total_columns=1,
            funnel=[FunnelStage(name="discovered", count=1, columns=["a"])],
            evidence_cards=[],
            prunable=[],
            kept=["a"],
            halted=False,
        ),
    )
    return StrictCliRunner().invoke(cli, ["scan", "--config", _config(tmp_path), "--no-notify"])


def test_from_cli_warnings_survive_a_global_ignore_filter(tmp_path, monkeypatch):
    """PYTHONWARNINGS=ignore must not silence a fail-closed scan.

    This is the case the plain warnings.warn() cannot cover: with the
    interpreter filter set to ignore, an uncaptured RuntimeWarning produces no
    output at all and the operator sees a clean scan of a degraded run.
    """

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = _run(tmp_path, monkeypatch)

    assert result.exit_code == 0, result.output
    assert "cleanup config client init failed" in result.output
    assert "owner config client init failed" in result.output
