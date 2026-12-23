# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""A bad notification block fails every command that loads config, before doing anything."""

from __future__ import annotations

import pytest

from dataprune.cli.app import cli


@pytest.mark.parametrize(
    ("block", "match"),
    [
        (
            "type: slack\n  bogus_key: x",
            "Unknown notification setting 'bogus_key' for type 'slack'",
        ),
        (
            "typ: slack",
            "Unknown notification setting 'typ' for type 'stdout'. Did you mean 'type'?",
        ),
        (
            "type: slack\n  webhook_url_env: 123",
            "Invalid notification settings for type 'slack': webhook_url_env:",
        ),
        (
            "type: slack\n  webhook_url_env: https://hooks.slack.com/x",
            "takes the name of an environment variable, not the URL itself",
        ),
    ],
)
@pytest.mark.parametrize(
    "args",
    [
        ["config", "show"],
        ["scan", "--no-notify", "--store", "rec.db"],
        ["approve", "--table", "t", "--column", "c", "--reason", "r", "--store", "rec.db"],
        ["emit", "--format", "ddl", "--store", "rec.db"],
    ],
)
def test_bad_notification_block_rejected(tmp_path, monkeypatch, cli_runner, block, match, args):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "dataprune.yml").write_text(
        f"adapter: {{type: duckdb}}\ntable: t\nnotification:\n  {block}\n",
        encoding="utf-8",
    )
    result = cli_runner.invoke(cli, args)
    assert result.exit_code == 2, result.stdout + result.stderr
    assert "could not be parsed" in result.stdout + result.stderr
    assert match in result.stdout + result.stderr


def test_unknown_notification_key_is_rejected_at_scan(tmp_path, monkeypatch, cli_runner) -> None:
    """An unknown notification key fails the scan, never a silent default.

    Parsing keeps notification settings raw; the CLI load path
    refuses the key before the scan runs.
    """
    monkeypatch.chdir(tmp_path)
    cfg = tmp_path / "dataprune.yml"
    cfg.write_text(
        "adapter: {type: duckdb}\ntable: t\n"
        "notification: {google_chat_webhook_url: https://example.invalid/hook}\n"
    )
    result = cli_runner.invoke(cli, ["scan", "--config", str(cfg)])
    assert result.exit_code == 2, result.stdout + result.stderr
    assert "could not be parsed" in result.stdout + result.stderr
    assert "Unknown notification setting 'google_chat_webhook_url'" in result.stdout + result.stderr
    assert "for type 'stdout'" in result.stdout + result.stderr
