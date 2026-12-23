# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Command context: the dependencies the composition root hands to commands.

The root builds one `CommandContext` per invocation without I/O; commands
invoke the builders it carries instead of constructing stores or adapters
themselves. `pass_command_context` finds it via
``click.Context.find_object``, so a nested group that sets its own
``ctx.obj`` cannot shadow it.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import click

from dataprune.services.bundle import ServicesFactory


@dataclass(frozen=True)
class CommandContext:
    """Dependencies for one CLI invocation, chosen by the composition root.

    Args:
        open_services: Opener for the services bundle.
        build_adapter: Builder for the scan adapter.
        adapter_registry: Registered adapters by name.
        rejected_entry_points: Rejected plugin entry points by name, with the rejection reason.
    """

    open_services: ServicesFactory
    build_adapter: Callable[..., Any]
    adapter_registry: dict[str, type]
    rejected_entry_points: dict[str, str]


pass_command_context = click.make_pass_decorator(CommandContext)
