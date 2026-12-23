# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Shared Click wiring for commands: callbacks and option decorators.

Repeated flags stay declared once here; a shared decorator must produce
exactly the option the inline declaration did, so help output stays
byte-identical apart from the path metavar: path options are typed
``click.Path`` and show ``PATH`` where an untyped option showed
``TEXT``.
"""

from __future__ import annotations

import json
from typing import Any

import click
from pydantic import TypeAdapter, ValidationError

from dataprune.core.text import has_lone_surrogate
from dataprune.core.types import UnitFraction

# Every command accepts -h as well as --help.
HELP_CONTEXT_SETTINGS = {"help_option_names": ["-h", "--help"]}

# Path options are typed, never existence-checked: the command's own
# checks (missing store, missing config, unreadable paths) still run
# and name the fix. A shared instance is fine: the type holds no state.
# readable=False and exists=False: an existing but unreadable path
# must reach the command's own check (its own message and exit
# code), never Click's generic "not readable" refusal at parse time.
_PATH_TYPE = click.Path(path_type=str, readable=False, exists=False)


def config_option(f):
    """Add the --config option: path to dataprune.yml (its store.path is the store)."""
    return click.option(
        "--config",
        "config_path",
        default=None,
        type=_PATH_TYPE,
        help="Path to dataprune.yml config (its store.path is the store)",
    )(f)


def validate_identifier(
    ctx: click.Context, param: click.Parameter, value: str | None
) -> str | None:
    """Refuse a lone surrogate in an identifier option value.

    Only identifier options refuse surrogates: paths keep working
    through surrogateescape, and they never pass through here.
    The value is shown JSON-escaped, never raw.
    """
    if value is not None and has_lone_surrogate(value):
        flag = param.opts[0] if param.opts else param.name
        raise click.UsageError(
            f"{flag} must not contain a lone surrogate: {json.dumps(value, ensure_ascii=True)}"
        )
    return value


def validate_stored_text(
    ctx: click.Context, param: click.Parameter, value: str | None
) -> str | None:
    """Refuse a lone surrogate in stored free text, such as a reason.

    Free text is stored verbatim (audit log, store), and a
    lone surrogate cannot encode into the store: without this check
    the command fails mid-write with a raw codec error. The value
    is shown JSON-escaped, never raw, and nothing records.
    """
    if value is not None and has_lone_surrogate(value):
        flag = param.opts[0] if param.opts else param.name
        raise click.UsageError(
            f"{flag} must not contain a lone surrogate: {json.dumps(value, ensure_ascii=True)}"
        )
    return value


def table_option(f):
    """Add the required --table option: the table name."""
    return click.option(
        "--table", "-t", required=True, callback=validate_identifier, help="Table name"
    )(f)


def column_option(f):
    """Add the required --column option: the column name."""
    return click.option(
        "--column",
        "-c",
        "column",
        required=True,
        callback=validate_identifier,
        help="Column name",
    )(f)


def adapter_name_option(f=None, *, help=None):
    """Add the --adapter option.

    Bare, the help is the auto-resolve wording; pass ``help`` for a
    command whose default differs (history, scan).
    """

    def decorator(fn):
        return click.option(
            "--adapter",
            "-a",
            default=None,
            help=help or "Adapter name (default: auto-resolve from store)",
        )(fn)

    return decorator(f) if f is not None else decorator


def store_option(f=None, *, help=None):
    """Add the --store option.

    Bare, the help is the default wording; pass ``help`` for a
    command whose store plays a narrower role (remove's refusal
    check, rekey's decision rows, scan's record wording).
    """

    def decorator(fn):
        return click.option(
            "--store",
            "store_path",
            default=None,
            type=_PATH_TYPE,
            help=help or "SQLite store (default: dataprune.db)",
        )(fn)

    return decorator(f) if f is not None else decorator


def validate_actor(ctx: click.Context, param: click.Parameter, value: str | None) -> str | None:
    """Refuse a blank --actor: it must name someone, never fall back."""
    if value is not None and not value.strip():
        raise click.UsageError("--actor must not be blank")
    return value


def actor_option(f):
    """Add the --actor option (default: DATAPRUNE_ACTOR, else OS login, else unknown)."""
    return click.option(
        "--actor",
        "actor",
        callback=validate_actor,
        default=None,
        help="Who is deciding (default: DATAPRUNE_ACTOR, else the OS login, else unknown)",
    )(f)


def adapter_option(f):
    """Add the --adapter-option option: adapter database/schema default (repeatable)."""
    return click.option(
        "--adapter-option",
        "adapter_options",
        multiple=True,
        default=(),
        help="Adapter database/schema default, e.g. --adapter-option database=DB (repeatable)",
    )(f)


def table_filter_option(f=None, *, help=None):
    """Add the optional --table option: filter to one table.

    Bare, the help is the run-filter wording; pass ``help`` for a
    command whose filter means something narrower.
    """

    def decorator(fn):
        return click.option(
            "--table",
            "-t",
            default=None,
            callback=validate_identifier,
            help=help or "Only runs for this table",
        )(fn)

    return decorator(f) if f is not None else decorator


def column_filter_option(f=None, *, help=None):
    """Add the optional --column option: filter to one column."""

    def decorator(fn):
        return click.option(
            "--column",
            "-c",
            "column",
            default=None,
            callback=validate_identifier,
            help=help or "Only this column",
        )(fn)

    return decorator(f) if f is not None else decorator


def reason_option(help, *, required=True):
    """Add the --reason option: why, recorded in the audit log or the tag.

    ``required`` stays True for the decision verbs; `keep-alive
    add` passes False and refuses a missing reason itself, with
    its own message.
    """
    return click.option(
        "--reason",
        "-r",
        "reason",
        required=required,
        callback=validate_stored_text,
        help=help,
    )


def expires_at_option(help):
    """Add the --expires-at option: the hold's expiry, in the command's words."""
    return click.option(
        "--expires-at",
        "-e",
        "expires_at",
        default=None,
        help=help,
    )


def run_id_option(help):
    """Add the --run-id option: pick one stored run, in the command's words."""
    return click.option(
        "--run-id",
        "run_id",
        default=None,
        callback=validate_identifier,
        help=help,
    )


class _UnitFractionParamType(click.FloatRange):
    """A fraction flag validated by the config type it feeds.

    Click parses the text and checks the range, which keeps the
    help range and the out-of-range message; the config type then
    decides the rest, so a nan the range check cannot see refuses
    here exactly as the config file refuses it.
    """

    def __init__(self) -> None:
        super().__init__(0, 1)
        self._adapter = TypeAdapter(UnitFraction)

    def convert(
        self, value: Any, param: click.Parameter | None, ctx: click.Context | None
    ) -> float:
        """Parse the flag text, then validate it through the config type."""
        parsed = super().convert(value, param, ctx)
        try:
            return self._adapter.validate_python(parsed)
        except ValidationError as exc:
            self.fail(f"{parsed}: {exc.errors()[0]['msg']}.", param, ctx)


_UNIT_FRACTION_PARAM = _UnitFractionParamType()


def max_prune_fraction_option(help):
    """Add the --max-prune-fraction option: the circuit-breaker threshold.

    The help stays per command: scan's names its config override
    and demo default, evidence's points at the scan.
    """
    return click.option(
        "--max-prune-fraction",
        "max_prune_fraction",
        type=_UNIT_FRACTION_PARAM,
        default=None,
        help=help,
    )
