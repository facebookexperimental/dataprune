# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""list-adapters command: show the registered adapters."""

from __future__ import annotations

import click
from rich.text import Text

from dataprune.adapters._accessors import adapter_driver_available, adapter_driver_extra
from dataprune.adapters._contract import normalized_adapter_api_version
from dataprune.adapters.protocols import ADAPTER_API_VERSION
from dataprune.cli.context import CommandContext, pass_command_context
from dataprune.cli.options import HELP_CONTEXT_SETTINGS, adapter_name_option
from dataprune.cli.output import console, exit_usage, rejection_suffix
from dataprune.core.text import escape_comment_text, install_command, is_dataprune_requirement


def _adapter_list_row(name: str, cls: type) -> Text:
    """One list-adapters row; the version renders the normalized int."""
    version = normalized_adapter_api_version(cls)
    label = version if version is not None else "?"
    shown = escape_comment_text(name)
    suffix = ""
    available = adapter_driver_available(cls)
    extra = adapter_driver_extra(cls)
    if available is False and extra:
        command = install_command(extra)
        checkout = " from your DataPrune checkout" if is_dataprune_requirement(extra) else ""
        suffix = f" (driver not installed: {command}{checkout})"
    return Text(f"  - {shown}: {cls.__module__}.{cls.__name__} (api v{label}){suffix}")


@click.command(name="list-adapters", context_settings=HELP_CONTEXT_SETTINGS)
@adapter_name_option(help="Show only this adapter")
@pass_command_context
def list_adapters(command_ctx: CommandContext, adapter: str | None):
    """List available adapters."""
    registry = command_ctx.adapter_registry
    header = Text(f"Available adapters (core API v{ADAPTER_API_VERSION}):", style="bold")
    if adapter is not None:
        name = adapter.strip().lower()
        cls = registry.get(name)
        if cls is None:
            known = ", ".join(escape_comment_text(k) for k in sorted(registry))
            exit_usage(
                f"Unknown adapter '{escape_comment_text(adapter)}'. "
                f"Known adapters: [{known}]."
                f"{rejection_suffix(name, command_ctx.rejected_entry_points)}"
            )
        console.print(header)
        console.print(_adapter_list_row(name, cls))
        return
    console.print(header)
    for name, cls in registry.items():
        console.print(_adapter_list_row(name, cls))
    if not registry:
        console.print("  (none registered)")
