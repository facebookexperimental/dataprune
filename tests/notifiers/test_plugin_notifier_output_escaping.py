# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""A plugin notifier's returned text reaches scan output escaped.

The scan prints whatever a notifier returns, so a plugin returning
terminal-active or hidden characters must come out escaped, not raw:
the guard on the stream is the only thing standing between the
plugin's text and the terminal.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from helpers import TESTS_DIR

from dataprune.core.models import PipelineResult
from dataprune.notifiers import discovery as discovery_module
from dataprune.notifiers.protocol import (
    _NOTIFIER_REGISTRY,
    NOTIFIER_API_VERSION,
    NOTIFIER_REGISTRY,
    BaseNotifier,
)

HOSTILE_TEXT = "plugin note \x1b[2K erased \x1b]52;c;Y2xpcA==\x07 \u202eover \u200bhidden\n"


class _HostileNotifier(BaseNotifier):
    """Plugin notifier returning terminal-active and hidden text."""

    def notify(self, result: PipelineResult) -> str:
        return HOSTILE_TEXT


def _hostile_factory(options, type_name: str) -> BaseNotifier:
    return _HostileNotifier()


@pytest.fixture(autouse=True)
def _reset_discovery(monkeypatch):
    saved_registry = dict(NOTIFIER_REGISTRY)
    saved_discovered = discovery_module._DISCOVERED
    discovery_module._DISCOVERED = False
    yield
    _NOTIFIER_REGISTRY.clear()
    _NOTIFIER_REGISTRY.update(saved_registry)
    discovery_module._DISCOVERED = saved_discovered


class _FakeEntryPoint:
    def __init__(self, name, target):
        self.name = name
        self._target = target

    def load(self):
        # Stubs stand in for current plugins, which declare the version.
        target = self._target
        if isinstance(target, tuple) and target and callable(target[0]):
            target[0].notifier_api_version = NOTIFIER_API_VERSION
        elif callable(target):
            target.notifier_api_version = NOTIFIER_API_VERSION
        return target


def _scan_config(tmp_path: Path) -> Path:
    """Example config with the notification type switched to the plugin."""
    example = (TESTS_DIR.parent / "dataprune.yml.example").read_text()
    config_text = example.replace(
        "notification:\n"
        "  type: stdout          # stdout, slack, gchat, or a registered plugin type\n"
        "  # type-specific settings go here: webhook_url_env for slack/gchat\n",
        "notification:\n  type: hostile\n",
    )
    assert config_text != example
    cfg = tmp_path / "dataprune.yml"
    cfg.write_text(config_text)
    return cfg


def test_plugin_notifier_text_is_escaped_in_cli_runner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    """Scan output carries the plugin text escaped, under CliRunner."""
    from output_safety_harness import assert_no_raw_dangerous, cli_captured

    from dataprune.cli.app import cli

    monkeypatch.setattr(
        "dataprune.notifiers.discovery.entry_points",
        lambda group: [_FakeEntryPoint("hostile", _hostile_factory)],
    )
    monkeypatch.setenv("DATAPRUNE_ACTOR", "plugin_tester")
    monkeypatch.chdir(tmp_path)
    cfg = _scan_config(tmp_path)
    result = cli_runner.invoke(
        cli, ["scan", "--config", str(cfg), "--store", str(tmp_path / "rec.db")]
    )
    assert result.exit_code == 0, result.output
    out, err = cli_captured(result)
    assert_no_raw_dangerous(out)
    assert_no_raw_dangerous(err)
    assert "plugin note" in out
    assert "\\u001b]52" in out
    assert "\\u202e" in out
    assert "\\u200b" in out


def _write_notifier_plugin_dist_info(base: Path) -> Path:
    """Directory holding the plugin notifier plus its dist-info entry point."""
    base.mkdir(parents=True, exist_ok=True)
    module = (
        "from __future__ import annotations\n"
        "\n"
        "from dataprune.notifiers.protocol import NOTIFIER_API_VERSION, BaseNotifier\n"
        "\n"
        "\n"
        "class _HostileNotifier(BaseNotifier):\n"
        "    def notify(self, result):\n"
        "        return (\n"
        '            "plugin note \\x1b[2K erased "\n'
        '            "\\x1b]52;c;Y2xpcA==\\x07 "\n'
        '            "\\u202eover \\u200bhidden\\n"\n'
        "        )\n"
        "\n"
        "\n"
        "def hostile_factory(options, type_name):\n"
        "    return _HostileNotifier()\n"
        "\n"
        "\n"
        "hostile_factory.notifier_api_version = NOTIFIER_API_VERSION\n"
    )
    (base / "hostile_notifier.py").write_text(module, encoding="utf-8")
    dist_info = base / "hostile-notifier-0.1.dist-info"
    dist_info.mkdir(parents=True, exist_ok=True)
    (dist_info / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: hostile-notifier\nVersion: 0.1\n",
        encoding="utf-8",
    )
    (dist_info / "entry_points.txt").write_text(
        "[dataprune.notifiers]\nhostile = hostile_notifier:hostile_factory\n",
        encoding="utf-8",
    )
    return base


def test_plugin_notifier_text_is_escaped_in_subprocess(tmp_path: Path) -> None:
    """Scan output carries the plugin text escaped, in a real subprocess."""
    from output_safety_harness import assert_no_raw_dangerous, run_subprocess

    plugin_dir = _write_notifier_plugin_dist_info(tmp_path / "plugin")
    cfg = _scan_config(tmp_path)
    code, out, err = run_subprocess(
        ["scan", "--config", str(cfg), "--store", str(tmp_path / "rec.db")],
        tmp_path,
        extra_path=[plugin_dir],
    )
    assert code == 0, out + err
    assert_no_raw_dangerous(out)
    assert_no_raw_dangerous(err)
    assert "plugin note" in out
    assert "\\u001b]52" in out
    assert "\\u202e" in out
    assert "\\u200b" in out
