# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Click CLI for DataPrune."""

from __future__ import annotations

import inspect
import logging
import signal
import sys
import warnings
from pathlib import Path
from typing import Any

import click

from dataprune import __version__
from dataprune.adapters import ADAPTER_REGISTRY, get_adapter
from dataprune.adapters._accessors import adapter_has_close, register_exit_close
from dataprune.adapters._contract import AdapterContractError, provides_protocol
from dataprune.adapters.discovery import (
    REJECTED_ENTRY_POINTS,
    AdapterDiscoveryWarning,
    register_discovered_adapters,
)
from dataprune.adapters.options import ResolvedOptions
from dataprune.adapters.protocols import CliConstructible, OptionsConstructible
from dataprune.cli.boundary import map_escaped_error, report_unexpected_error
from dataprune.cli.commands.checklist import checklist
from dataprune.cli.commands.config_show import config_group
from dataprune.cli.commands.decide import approve, reject, reopen
from dataprune.cli.commands.emit import emit
from dataprune.cli.commands.evidence import evidence
from dataprune.cli.commands.history import history
from dataprune.cli.commands.hold import hold_group
from dataprune.cli.commands.list_adapters import list_adapters
from dataprune.cli.commands.removal_report import removal_report_command
from dataprune.cli.commands.runs import runs_group
from dataprune.cli.commands.scan import scan
from dataprune.cli.config import (
    apply_overrides,
    parse_adapter_options,
    resolve_adapter_options,
)
from dataprune.cli.context import CommandContext
from dataprune.cli.options import HELP_CONTEXT_SETTINGS
from dataprune.cli.output import (
    PRINTED_REJECTION_WARNINGS,
    exit_adapter_instantiation_error,
    exit_usage,
    install_output_guard,
    print_adapter_warnings,
    rejection_suffix,
    reset_stdout_cut,
    stderr_status,
)
from dataprune.core.config import DataPruneConfig, TableConfig
from dataprune.core.text import escape_comment_text
from dataprune.notifiers.discovery import register_discovered_notifiers
from dataprune.notifiers.protocol import NotifierDiscoveryWarning
from dataprune.services.bundle import Services
from dataprune.services.recommendation_resolvers import RecommendationResolver
from dataprune.services.recommendations import RecommendationService
from dataprune.services.runs import RunService
from dataprune.storage.sqlite_backend import SqliteBackend

logger = logging.getLogger(__name__)


def _register_discovered_adapters() -> None:
    """Register discovered adapters, warning once per rejection to stderr.

    Warnings go to stderr, never stdout, so a warning never lands ahead
    of a payload.
    """
    already_rejected = set(REJECTED_ENTRY_POINTS)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        register_discovered_adapters()
    for entry in caught:
        message = str(entry.message)
        if issubclass(entry.category, AdapterDiscoveryWarning):
            rejected_name = message.split("'", 2)[1] if message.count("'") >= 2 else None
            if rejected_name in already_rejected:
                continue
            stderr_status(f"Warning: {message}")
            if rejected_name is not None:
                PRINTED_REJECTION_WARNINGS.add(rejected_name)
        else:
            warnings.warn_explicit(
                entry.message,
                entry.category,
                entry.filename,
                entry.lineno,
            )


def _register_discovered_notifiers() -> None:
    """Register discovered notifiers, warning once per rejection to stderr.

    Warnings go to stderr, never stdout, so a warning never lands ahead
    of a payload.
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        register_discovered_notifiers()
    for entry in caught:
        message = str(entry.message)
        if issubclass(entry.category, NotifierDiscoveryWarning):
            stderr_status(f"Warning: {message}")
        else:
            warnings.warn_explicit(
                entry.message,
                entry.category,
                entry.filename,
                entry.lineno,
            )


def _call_adapter_factory(cli_factory, **kwargs):
    """Call an adapter factory, capturing its warnings explicitly.

    The interpreter filter may drop warnings entirely, so capture them
    explicitly rather than relying on filter state.
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        adapter_instance = cli_factory(**kwargs)
    print_adapter_warnings(caught)
    return adapter_instance


def _accepts_table_name(target: Any) -> bool:
    """True when ``target`` accepts a ``table_name=`` argument."""
    try:
        parameters = inspect.signature(target).parameters
    except (TypeError, ValueError):
        # Un-introspectable: let the call decide, and a failure
        # there is the construction error, never a silent retry.
        return True
    return "table_name" in parameters or any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in parameters.values()
    )


class _BoundaryGroup(click.Group):
    """Turn an escaped mapped error into a clean exit 1 instead of a traceback.

    A failed write was rolled back by the store connection closing on
    the way out, so nothing was recorded. Unmapped errors propagate
    to the caller: the process entry point reports them, and an
    in-process caller sees the raw exception.
    """

    def main(self, *args: Any, **kwargs: Any) -> Any:
        """Run one whole Click invocation under a scoped output guard.

        Click's standalone mode prints ``ClickException.show()`` and
        "Aborted!" after the group context closes, so the guard wraps
        the whole run: installed first, restored last, on success,
        errors and ``SystemExit`` alike. In-process callers (CliRunner,
        a direct ``cli.main``) get the real CLI's escaping, and their
        streams come back as they were. The entry points install the
        guard permanently first, so this token is then a no-op.
        """
        token = install_output_guard()
        try:
            return super().main(*args, **kwargs)
        finally:
            token.restore()

    def invoke(self, ctx: click.Context):
        """Implement ``click.Group.invoke``, mapping escaped errors to a clean exit 1."""
        try:
            return super().invoke(ctx)
        except Exception as exc:
            code = map_escaped_error(exc, subcommand=ctx.invoked_subcommand)
            if code is None:
                raise
            ctx.exit(code)


@click.group(cls=_BoundaryGroup, context_settings=HELP_CONTEXT_SETTINGS)
@click.version_option(version=__version__)
@click.pass_context
def cli(ctx: click.Context):
    """DataPrune — Automated column lifecycle management."""
    # The output guard is already installed: _BoundaryGroup.main
    # wraps the whole Click run (CliRunner and direct cli.main calls
    # included), and the entry points install it permanently before
    # that, so plugin discovery below is guarded.
    # A cut stdout never leaks into the next invocation in this process.
    reset_stdout_cut()
    # Discover entry-point plugins so every command sees them.
    PRINTED_REJECTION_WARNINGS.clear()
    _register_discovered_adapters()
    _register_discovered_notifiers()
    ctx.obj = CommandContext(
        open_services=open_sqlite_services,
        build_adapter=build_adapter,
        adapter_registry=ADAPTER_REGISTRY,
        rejected_entry_points=REJECTED_ENTRY_POINTS,
    )


def open_sqlite_services(
    path: str | Path,
    *,
    read_only: bool = False,
    busy_timeout_seconds: float | None = None,
    resolver: RecommendationResolver | None = None,
) -> Services:
    """Open the services bundle for a SQLite store path.

    Storage errors propagate to the caller.

    Args:
        path: SQLite store file to open.
        read_only: Open without writing.
        busy_timeout_seconds: Seconds to wait on a busy store, or None for the default.
        resolver: Recommendation resolver, or None for the default.

    Returns:
        Open services bundle.
    """
    backend = SqliteBackend(path, read_only=read_only, busy_timeout_seconds=busy_timeout_seconds)
    return Services(
        runs=RunService(backend, backend),
        recommendations=RecommendationService(backend, resolver=resolver),
        check_writable=backend.check_writable,
        close=backend.close,
    )


cli.add_command(scan)
cli.add_command(list_adapters)
cli.add_command(approve)
cli.add_command(reject)
cli.add_command(reopen)
cli.add_command(hold_group)
cli.add_command(history)
cli.add_command(removal_report_command)
cli.add_command(runs_group)
cli.add_command(emit)
cli.add_command(checklist)
cli.add_command(evidence)
cli.add_command(config_group)


def _adapter_default_tables(adapter_cls: type, adapter_name: str) -> tuple[str, ...]:
    """Default scan tables the adapter class declares, or () when none.

    Registration already validated the hook; a value injected straight
    into the registry bypasses it, so a malformed value still fails
    closed here instead of scanning a garbage table name.
    """
    raw = getattr(adapter_cls, "default_tables", None)
    if raw is None:
        return ()
    if not isinstance(raw, tuple) or any(
        not isinstance(name, str) or not name.strip() for name in raw
    ):
        exit_adapter_instantiation_error(
            adapter_name,
            AdapterContractError(
                f"Adapter {adapter_name!r}: hook 'default_tables' must be "
                "a tuple of non-empty table names",
            ),
        )
    return raw


def build_adapter(
    cfg: DataPruneConfig,
    adapter_name: str,
    adapter_options: tuple[str, ...],
    *,
    config_label: str | None = None,
    resolved_options: ResolvedOptions | dict[str, str] | None = None,
    hook_options: dict[str, str | None] | None = None,
    remedy_options: list[str] | None = None,
) -> tuple[Any, str, dict[str, str], DataPruneConfig]:
    """Construct the scan adapter.

    Exits with status 2 on an unknown adapter, status 1 on an
    instantiation failure.

    Args:
        cfg: Loaded configuration.
        adapter_name: Name to look up in the adapter registry.
        adapter_options: Repeatable `--adapter-option` key=value pairs.
        config_label: Config file label for option resolution, or None when no file loaded.
        resolved_options: Already-resolved options, or None to resolve from flags and config.
        hook_options: Dict filled in place with offline hook options, or None.
        remedy_options: List filled with flag/env remedy options, or None.

    Returns:
        Tuple of the adapter instance, the first table, the fingerprint options,
        and the config carrying any default tables.

    Raises:
        click.UsageError: The adapter takes no options but flags or the config block gave some.
    """
    # Discovery already ran in the group callback.
    adapter_cls = get_adapter(adapter_name)

    if adapter_cls is None:
        known = ", ".join(escape_comment_text(k) for k in ADAPTER_REGISTRY)
        # Fail closed: never present synthetic output as a real run labeled with a typo'd name.
        exit_usage(
            f"Unknown adapter '{escape_comment_text(adapter_name)}'. "
            f"Known adapters: [{known}]."
            f"{rejection_suffix(adapter_name, REJECTED_ENTRY_POINTS)}"
        )

    # Parse options here, after the lookup, so an unknown adapter errors before any option warning.
    flag_options = parse_adapter_options(adapter_options)
    if remedy_options is not None:
        from dataprune.core.keep_alive.holds import remedy_adapter_options

        remedy_options.extend(remedy_adapter_options(adapter_name, flag_options))
    block_options = cfg.adapter.option_values()
    if not provides_protocol(adapter_cls, OptionsConstructible):
        if flag_options:
            raise click.UsageError(
                f"adapter '{escape_comment_text(adapter_name)}' does not accept "
                f"--adapter-option (got: {', '.join(sorted(escape_comment_text(k) for k in flag_options))})"
            )
        if block_options:
            raise click.UsageError(
                f"adapter '{escape_comment_text(adapter_name)}' does not accept "
                "adapter options in the adapter block "
                f"(got: {', '.join(sorted(escape_comment_text(k) for k in block_options))})"
            )
    # No table named anywhere: the adapter's declared defaults fill the
    # gap (the DuckDB demo), or the scan refuses instead of guessing a
    # target for a real warehouse.
    tables = cfg.resolved_tables()
    if not tables:
        defaults = _adapter_default_tables(adapter_cls, adapter_name)
        if defaults:
            cfg = apply_overrides(cfg, tables=[TableConfig(name=name) for name in defaults])
            tables = list(defaults)
        else:
            raise click.UsageError(
                "name a table with --table or tables: in config "
                f"(adapter '{escape_comment_text(adapter_name)}' declares no default tables)"
            )
    fingerprint_options: dict[str, str] = {}
    try:
        first_table = tables[0]
        # Construction falls back to a bare call only when the
        # target's signature cannot take table_name. A TypeError
        # raised inside a construction that can take it is a
        # construction failure, handled by the except below.
        if provides_protocol(adapter_cls, OptionsConstructible):
            # Resolve under the same warning capture as the factory call,
            # so a caller-passed resolution is used as given and the profile is read once.
            if resolved_options is not None:
                resolved = resolved_options
            else:
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    resolved = resolve_adapter_options(
                        adapter_name, flags=flag_options, cfg=cfg, config_label=config_label
                    )
                print_adapter_warnings(caught)
            fingerprint_options = (
                resolved.fingerprint_values()
                if isinstance(resolved, ResolvedOptions)
                else dict(resolved)
            )
            if hook_options is not None:
                hook_options.update(
                    resolved.offline_values()
                    if isinstance(resolved, ResolvedOptions)
                    else dict(resolved)
                )
            adapter_instance = _call_adapter_factory(
                adapter_cls.from_options, options=resolved, table_name=first_table
            )
        elif provides_protocol(adapter_cls, CliConstructible):
            if _accepts_table_name(adapter_cls.from_cli):
                adapter_instance = _call_adapter_factory(
                    adapter_cls.from_cli, table_name=first_table
                )
            else:
                adapter_instance = _call_adapter_factory(adapter_cls.from_cli)
        else:
            if _accepts_table_name(adapter_cls):
                adapter_instance = adapter_cls(table_name=first_table)
            else:
                adapter_instance = adapter_cls()
    except Exception as e:
        exit_adapter_instantiation_error(adapter_name, e)

    # Owned connections close at scan end; one process-wide hook is
    # the backstop for mid-scan exits. It drains every pending
    # adapter and retries every close that raised, each once: a
    # close that returned is a no-op while it stays tracked, and a
    # failed close is dropped after its retry. Close retention is
    # bounded, so a long-running process keeps no close table
    # without end. The backstop holds adapters weakly, so
    # registration cannot keep one alive; a __slots__ adapter
    # without __weakref__ is held strongly up to a bound, past
    # which it leaves the backstop unclosed.
    if adapter_has_close(adapter_instance):
        register_exit_close(adapter_instance)

    return adapter_instance, first_table, fingerprint_options, cfg


def main():
    """Run the CLI, translating Ctrl-C into exit 130.

    Click raises Abort for Ctrl-C in non-standalone mode. The handler
    restores the default SIGINT handler, so a further Ctrl-C can still
    end an exit-time wait. An exception no command mapped prints one
    ``Error:`` line and exits 1; ``DATAPRUNE_DEBUG`` adds the
    traceback. ``SystemExit`` is never caught.
    """
    # The guard installs before Click parses; _entry.main
    # installs it even earlier, before importing this module.
    # The token is ignored: the process entry points keep a
    # permanent install, and the group callback's token is then
    # a no-op.
    install_output_guard()
    try:
        result = cli(standalone_mode=False)
    except click.ClickException as exc:
        exc.show()
        sys.exit(exc.exit_code)
    except (click.Abort, KeyboardInterrupt):
        # A further Ctrl-C must end the process at once instead of raising into exit handlers.
        signal.signal(signal.SIGINT, signal.SIG_DFL)
        sys.exit(130)
    except Exception as exc:
        sys.exit(report_unexpected_error(exc))
    if isinstance(result, int):
        sys.exit(result)


if __name__ == "__main__":
    main()
