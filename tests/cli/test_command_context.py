# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""The command context survives nested groups that set their own ``ctx.obj``.

A nested group may set ``ctx.obj`` to its own options dict; a
subcommand must still find the root ``CommandContext``. Callbacks fetch
it with ``pass_command_context`` (``click.Context.find_object``), never
a bare ``ctx.obj``.
"""

from __future__ import annotations

import dataclasses

import click
import pytest
from strict_cli_runner import StrictCliRunner

from dataprune.cli.context import CommandContext, pass_command_context


def _sentinel_context() -> CommandContext:
    return CommandContext(
        open_services=object(),  # type: ignore[arg-type]
        build_adapter=object,  # type: ignore[arg-type]
        adapter_registry={},
        rejected_entry_points={},
    )


def test_context_survives_shadowing_group() -> None:
    @click.group()
    @click.pass_context
    def root(ctx: click.Context) -> None:
        ctx.obj = _sentinel_context()

    @root.group()
    @click.pass_context
    def middle(ctx: click.Context) -> None:
        ctx.obj = {"own": "options"}

    @middle.command()
    @pass_command_context
    def leaf(command_ctx: CommandContext) -> None:
        click.echo(f"open_services={command_ctx.open_services!r}")

    result = StrictCliRunner().invoke(root, ["middle", "leaf"])
    assert result.exit_code == 0, result.output
    assert "open_services=<object object at" in result.output


def test_context_is_frozen() -> None:
    ctx = _sentinel_context()
    assert dataclasses.is_dataclass(ctx)
    with pytest.raises(dataclasses.FrozenInstanceError):
        ctx.open_services = None  # type: ignore[misc]


@dataclasses.dataclass(frozen=True)
class _GroupOptions:
    """Stand-in for a nested group's own options."""

    label: str | None


def test_subcommand_finds_both_root_context_and_group_options() -> None:
    """A subcommand sees the root context AND its group's options.

    The middle group sets ``ctx.obj`` to its own options, and the
    leaf still finds the root context via ``find_object`` instead
    of the shadowed ``ctx.obj``.
    """
    root_ctx = _sentinel_context()

    @click.group()
    @click.pass_context
    def root(ctx: click.Context) -> None:
        ctx.obj = root_ctx

    @root.group()
    @click.pass_context
    def middle(ctx: click.Context) -> None:
        ctx.obj = _GroupOptions(label="ctx-value")

    @middle.command()
    @click.pass_context
    def leaf(ctx: click.Context) -> None:
        command_ctx = ctx.find_object(CommandContext)
        group_opts = ctx.find_object(_GroupOptions)
        click.echo(f"root={command_ctx is root_ctx} file={group_opts.label}")

    result = StrictCliRunner().invoke(root, ["middle", "leaf"])
    assert result.exit_code == 0, result.output
    assert "root=True file=ctx-value" in result.output
