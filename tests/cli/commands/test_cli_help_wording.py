# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Help text is present-tense product copy: no history wording."""

from __future__ import annotations

import click

from dataprune.cli.app import cli

_HISTORY_PHRASES = (
    "as before",
    "used to",
    "no longer",
    "previously",
    "before it moved",
    "written before",
)


def _walk(command: click.Command):
    """Every command and group in the tree, root first."""
    yield command
    if isinstance(command, click.Group):
        for subcommand in command.commands.values():
            yield from _walk(subcommand)


def test_help_text_has_no_history_wording(cli_runner) -> None:
    failures: list[str] = []
    for command in _walk(cli):
        result = cli_runner.invoke(command, ["--help"])
        assert result.exit_code == 0, f"{command.name}: --help failed"
        text = (result.stdout + result.stderr).lower()
        for phrase in _HISTORY_PHRASES:
            if phrase in text:
                failures.append(f"{command.name}: {phrase!r}")
    assert not failures, "; ".join(failures)


def test_every_option_has_help_text() -> None:
    """No option prints bare in --help: every flag carries its help text."""
    failures: list[str] = []
    for command in _walk(cli):
        for param in command.params:
            if not isinstance(param, click.Option):
                continue
            if param.name in {"help"}:
                continue
            if not param.help:
                failures.append(f"{command.name}: {param.opts}")
    assert not failures, "; ".join(failures)


_PATH_PARAMS = {"store_path", "config_path", "output"}


def test_path_options_are_typed_paths_without_existence_check() -> None:
    """Path flags are click.Path: typed, never existence-checked.

    The command's own checks still run and name the fix for a
    missing or unreadable path; Click must not refuse first.
    """
    failures: list[str] = []
    for command in _walk(cli):
        for param in command.params:
            if not isinstance(param, click.Option) or param.name not in _PATH_PARAMS:
                continue
            if not isinstance(param.type, click.Path):
                failures.append(f"{command.name}: {param.opts} is not a path type")
            elif param.type.exists:
                failures.append(f"{command.name}: {param.opts} checks existence")
    assert not failures, "; ".join(failures)
