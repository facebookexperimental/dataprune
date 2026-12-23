# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Documented ``dataprune`` examples name real commands and options.

Every ``dataprune`` invocation in the fenced shell examples of the
README, the contributing guide, and the docs must resolve through
the Click command tree, and every option it passes (long or short)
must exist for that command. Placeholder values such as ``<table>``
are allowed. An example that passes an option the command does not
accept fails here instead of failing for a reader who copies it.
"""

from __future__ import annotations

import re
import shlex
from pathlib import Path

import click
from helpers import TESTS_DIR

from dataprune.cli.app import cli

REPO = TESTS_DIR.parent
_SHELL_LANGS = {"bash", "sh", "shell", "console", "zsh", ""}
_OPERATORS = {"&&", "||", ";", "|", ">", ">>", "2>", "&"}
_ALWAYS_ALLOWED = {"--help", "-h"}


def _fenced_blocks(text: str) -> list[tuple[str, int, list[str]]]:
    blocks: list[tuple[str, int, list[str]]] = []
    lines = text.splitlines()
    index = 0
    while index < len(lines):
        opener = re.match(r"^```(\S*)\s*$", lines[index])
        if opener is None:
            index += 1
            continue
        body: list[str] = []
        start = index + 2
        index += 1
        while index < len(lines) and not lines[index].startswith("```"):
            body.append(lines[index])
            index += 1
        blocks.append((opener.group(1), start, body))
        index += 1
    return blocks


def _logical_lines(body: list[str]) -> list[tuple[int, str]]:
    joined: list[tuple[int, str]] = []
    buffer = ""
    buffer_start = 0
    for offset, line in enumerate(body):
        stripped = line.rstrip()
        if not buffer:
            buffer_start = offset
        if stripped.endswith("\\"):
            buffer += stripped[:-1] + " "
            continue
        joined.append((buffer_start, buffer + stripped))
        buffer = ""
    if buffer:
        joined.append((buffer_start, buffer))
    return joined


def _option_params(command: click.Command) -> dict[str, click.Option]:
    params: dict[str, click.Option] = {}
    for param in command.params:
        if isinstance(param, click.Option):
            for opt in (*param.opts, *param.secondary_opts):
                params[opt] = param
    return params


def _check_invocation(tokens: list[str]) -> list[str]:
    problems: list[str] = []
    command: click.Command = cli
    inherited: dict[str, click.Option] = {}
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if isinstance(command, click.Group) and token in command.commands:
            inherited.update(_option_params(command))
            command = command.commands[token]
            index += 1
            continue
        allowed = {**inherited, **_option_params(command)}
        if token == "--":
            break
        if token.startswith("--"):
            name = token.split("=", 1)[0]
            if name not in allowed and name not in _ALWAYS_ALLOWED:
                problems.append(f"unknown option {name} for {command.name}")
                index += 1
                continue
            param = allowed.get(name)
            index += 1
            if param is not None and not param.is_flag and "=" not in token:
                index += 1
            continue
        if re.match(r"^-[A-Za-z]", token):
            consumed_value = False
            for char in token[1:]:
                short = f"-{char}"
                if short not in allowed and short not in _ALWAYS_ALLOWED:
                    problems.append(f"unknown option {short} for {command.name}")
                    continue
                param = allowed.get(short)
                if param is not None and not param.is_flag:
                    consumed_value = token.index(char) == len(token) - 1
                    break
            index += 2 if consumed_value else 1
            continue
        if isinstance(command, click.Group):
            problems.append(f"unknown subcommand {token!r} for {command.name}")
        index += 1
    return problems


def _invocations_in_line(line: str) -> list[list[str]]:
    tokens = shlex.split(line, comments=True, posix=True)
    invocations: list[list[str]] = []
    for position, token in enumerate(tokens):
        if token != "dataprune" and not token.endswith("/bin/dataprune"):
            continue
        segment: list[str] = []
        for following in tokens[position + 1 :]:
            if following in _OPERATORS:
                break
            segment.append(following)
        invocations.append(segment)
    return invocations


def _documented_invocations() -> list[tuple[Path, int, list[str]]]:
    files = [REPO / "README.md", REPO / "CONTRIBUTING.md", *sorted((REPO / "docs").glob("*.md"))]
    found: list[tuple[Path, int, list[str]]] = []
    for path in files:
        for lang, start, body in _fenced_blocks(path.read_text(encoding="utf-8")):
            if lang not in _SHELL_LANGS:
                continue
            for offset, line in _logical_lines(body):
                for segment in _invocations_in_line(line):
                    found.append((path, start + offset, segment))
    return found


def test_documented_examples_use_real_commands_and_options() -> None:
    """Every documented invocation resolves with only real options."""
    invocations = _documented_invocations()
    assert len(invocations) >= 50, len(invocations)
    problems: list[str] = []
    for path, line_number, segment in invocations:
        for problem in _check_invocation(segment):
            rendered = " ".join(segment)
            problems.append(
                f"{path.relative_to(REPO)}:{line_number}: dataprune {rendered} -> {problem}"
            )
    assert not problems, problems


def test_a_misspelled_option_is_rejected() -> None:
    """An option the command does not accept is reported by name."""
    problems = _check_invocation(["scan", "--adapter", "duckdb", "--max-prune-fractoin", "0.5"])
    assert problems == ["unknown option --max-prune-fractoin for scan"]
    problems = _check_invocation(["hold", "add", "--table", "t", "--bogus-flag", "x"])
    assert problems == ["unknown option --bogus-flag for add"]


def test_an_unknown_subcommand_is_rejected() -> None:
    """A subcommand the group does not define is reported."""
    assert _check_invocation(["frobnicate"]) == ["unknown subcommand 'frobnicate' for cli"]


def test_short_options_and_placeholders_are_checked() -> None:
    """Real short options and placeholder values pass; bad shorts fail."""
    assert _check_invocation(["scan", "-t", "<table>", "-a", "duckdb"]) == []
    assert _check_invocation(["scan", "-Z"]) == ["unknown option -Z for scan"]
    assert _check_invocation(["--help"]) == []
    assert _check_invocation(["scan", "--help"]) == []
