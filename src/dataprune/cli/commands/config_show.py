# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Read-only effective-configuration resolution plus the `dataprune config show` command."""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Mapping
from dataclasses import dataclass, fields, is_dataclass
from difflib import get_close_matches
from typing import Any, Literal, get_args, get_origin, get_type_hints

import click
from pydantic import BaseModel, Secret, SecretBytes, SecretStr
from pydantic.fields import FieldInfo
from rich.text import Text

from dataprune.adapters._accessors import adapter_option_specs
from dataprune.adapters._contract import AdapterContractError, provides_protocol
from dataprune.adapters.options import AdapterOptionsError, OptionSpec, ResolvedOptions
from dataprune.adapters.protocols import AdapterError, OptionsConstructible
from dataprune.cli.config import (
    apply_lineage_guard_default,
    apply_overrides,
    load_config_auto,
    parse_adapter_options,
    refuse_adapter_block_mismatch,
    resolve_adapter_options,
)
from dataprune.cli.context import CommandContext, pass_command_context
from dataprune.cli.options import (
    HELP_CONTEXT_SETTINGS,
    adapter_name_option,
    adapter_option,
    config_option,
)
from dataprune.cli.output import console, exit_usage, rejection_suffix, stderr_status
from dataprune.cli.store import resolve_store
from dataprune.core.busy import busy_timeout_seconds
from dataprune.core.config import (
    GUARD_SECTION_NAMES,
    DataPruneConfig,
    NotificationDefaultRoute,
    NotificationRoute,
)
from dataprune.core.recommendations import normalize_adapter_name
from dataprune.core.text import display_path, escape_comment_text
from dataprune.errors import DataPruneError
from dataprune.notifiers.builtins import (
    registered_notification_types,
    resolve_notification_options,
    resolve_route_options,
)

SourceKind = Literal["flag", "env", "config", "profile", "default", "unset"]

_MASKED = "****"
_SECRET_TYPES = (Secret, SecretStr, SecretBytes)


@dataclass(frozen=True)
class SourcedValue:
    """One effective setting with its source."""

    key: str
    value: Any
    source: SourceKind
    source_detail: str | None = None
    secret: bool = False


@dataclass(frozen=True)
class ConfigSection:
    """One config section: its settings in key order."""

    name: str
    values: tuple[SourcedValue, ...]


@dataclass(frozen=True)
class ConfigShow:
    """Resolved effective configuration with sources."""

    adapter: str
    config_source: str | None
    sections: tuple[ConfigSection, ...]


class ConfigShowError(DataPruneError):
    """Resolution error with a user-facing message, already escaped."""

    pass


def _field_source(
    model: BaseModel,
    field_name: str,
    key: str,
    config_source: str | None,
    switched: frozenset[str],
) -> tuple[SourceKind, str | None]:
    """Source for one model field: config when the file set it, else default."""
    if key in switched:
        return "default", None
    if field_name in model.model_fields_set:
        if config_source is not None:
            return "config", f"{config_source}:{key}"
        return "config", key
    return "default", None


def _structured_field_annotations(candidate: type) -> tuple[Any, ...] | None:
    """Field annotations of a structured type, or None for any other type.

    Models, dataclasses, TypedDicts and NamedTuples declare typed
    fields a config mapping can fill. A TypedDict is its documented
    required and optional keys, which also covers one from a typing
    backport; the other kinds keep their resolved hints to their
    declared fields, so a class variable never counts.
    """
    if issubclass(candidate, BaseModel):
        return tuple(field.annotation for field in candidate.model_fields.values())
    if is_dataclass(candidate):
        # Only the class's own validated fields count: a stdlib
        # subclass of a pydantic dataclass inherits its parent's,
        # and those do not describe the subclass's fields.
        validated = candidate.__dict__.get("__pydantic_fields__")
        if validated is not None:
            return tuple(field.annotation for field in validated.values())
        names = tuple(field.name for field in fields(candidate))
    elif hasattr(candidate, "__required_keys__") and hasattr(candidate, "__optional_keys__"):
        hints = get_type_hints(candidate)
        keys = getattr(candidate, "__required_keys__", frozenset()) | getattr(
            candidate, "__optional_keys__", frozenset()
        )
        return tuple(annotation for name, annotation in hints.items() if name in keys)
    elif issubclass(candidate, tuple) and hasattr(candidate, "_fields"):
        names = getattr(candidate, "_fields", ())
    else:
        return None
    hints = get_type_hints(candidate)
    return tuple(hints[name] for name in names if name in hints)


def _annotation_holds_secret(annotation: Any, seen: frozenset[type] = frozenset()) -> bool:
    """True when an annotation can hold a pydantic secret, at any depth.

    Every secret type and subclass counts, inside a model, a
    dataclass, a TypedDict, a NamedTuple or a container (list,
    tuple, dict, set, optional or union) included. A structured
    type already on the path is not walked again, so a type that
    refers to itself ends. A type whose field types cannot resolve
    reads as holding a secret: masking fails closed, never crashes.
    """
    origin = get_origin(annotation)
    candidate = origin if origin is not None else annotation
    if isinstance(candidate, type):
        if issubclass(candidate, _SECRET_TYPES):
            return True
        if candidate not in seen:
            try:
                structured = _structured_field_annotations(candidate)
            except Exception:  # noqa: BLE001 - a plugin type that cannot resolve masks
                return True
            if structured is not None:
                seen = seen | {candidate}
                if any(_annotation_holds_secret(field, seen) for field in structured):
                    return True
    return any(_annotation_holds_secret(arg, seen) for arg in get_args(annotation))


def _value_holds_secret(value: Any, seen: frozenset[int] = frozenset()) -> bool:
    """True when a value holds a pydantic secret, at any depth.

    The value half of the annotation rule, for a secret an annotation
    cannot see: one a validator builds, or one held in a model's
    extras. A TypedDict value is a dict and a NamedTuple value a
    tuple, so both walk as containers. A value already on the path
    is not walked again.
    """
    if isinstance(value, _SECRET_TYPES):
        return True
    dataclass_value = is_dataclass(value) and not isinstance(value, type)
    if not dataclass_value and not isinstance(
        value, (BaseModel, dict, list, tuple, set, frozenset)
    ):
        return False
    if id(value) in seen:
        return False
    seen = seen | {id(value)}
    if isinstance(value, BaseModel):
        held = [getattr(value, name) for name in type(value).model_fields]
        held += list((value.model_extra or {}).values())
    elif dataclass_value:
        # A field with no value set holds nothing.
        held = [getattr(value, field.name, None) for field in fields(value)]
    elif isinstance(value, dict):
        held = [*value, *value.values()]
    else:
        held = list(value)
    return any(_value_holds_secret(item, seen) for item in held)


def _field_showable(field: FieldInfo) -> bool:
    """True when a settings field is explicitly marked showable and is not a secret.

    The marker is ``json_schema_extra={"showable": True}`` on the
    field; a secret annotation never shows, even if marked.
    """
    extra = field.json_schema_extra
    if not (isinstance(extra, dict) and extra.get("showable") is True):
        return False
    return not _annotation_holds_secret(field.annotation)


def _masked_unless_showable(
    key: str,
    value: Any,
    source: SourceKind,
    detail: str | None,
    *,
    showable: bool,
    secret: bool = False,
) -> SourcedValue:
    """A plugin- or repo-defined setting, shown only when marked showable.

    The one render policy for adapter options, notifier settings
    and undeclared extras: None stays
    unset, a showable value prints as set, and everything else
    prints as ****, never the value. A secret value never shows,
    even if marked.
    """
    if value is None or (showable and not _value_holds_secret(value)):
        return SourcedValue(
            key=key, value=value, source=source, source_detail=detail, secret=secret
        )
    return SourcedValue(key=key, value=_MASKED, source=source, source_detail=detail, secret=True)


def _showable_values(options: BaseModel | None) -> dict[str, Any]:
    """Validated fields marked showable and holding no secret, in JSON form.

    The parsed result decides and prints, never the raw config value:
    a key the model dropped cannot print, and a path, date, set or
    nested model reads the same in text and JSON. Each field dumps
    alone, so a field that masks cannot break the report.
    """
    if options is None:
        return {}
    shown: dict[str, Any] = {}
    for name, field in type(options).model_fields.items():
        if not _field_showable(field) or _value_holds_secret(getattr(options, name)):
            continue
        try:
            dumped = options.model_dump(mode="json", include={name}, by_alias=False)
        except Exception:  # noqa: BLE001, S112 - a raising dump masks the field
            continue
        if name not in dumped:
            continue
        shown[name] = dumped[name]
    return shown


def _model_values(
    model: BaseModel,
    *,
    config_source: str | None,
    prefix: str,
    switched: frozenset[str] = frozenset(),
    showable_extras: Mapping[str, Any] | None = None,
) -> list[SourcedValue]:
    """Sourced values for a model, recursing into nested models by dotted key.

    Declared fields print as set. An extra prints only when the
    caller supplies its validated showable value, and otherwise as
    **** whole, never recursed into: the values apply to this
    model's extras only, so a nested model's extras always mask.
    """
    values: list[SourcedValue] = []
    for field_name in type(model).model_fields:
        value = getattr(model, field_name)
        key = f"{prefix}.{field_name}" if prefix else field_name
        if isinstance(value, BaseModel):
            values.extend(
                _model_values(
                    value,
                    config_source=config_source,
                    prefix=key,
                    switched=switched,
                )
            )
            continue
        source, detail = _field_source(model, field_name, key, config_source, switched)
        values.append(SourcedValue(key=key, value=value, source=source, source_detail=detail))
    shown = showable_extras or {}
    for extra_key, extra_value in (model.model_extra or {}).items():
        key = f"{prefix}.{extra_key}" if prefix else extra_key
        source, detail = _field_source(model, extra_key, key, config_source, switched)
        values.append(
            _masked_unless_showable(
                key,
                shown.get(extra_key, extra_value),
                source,
                detail,
                showable=extra_key in shown,
            )
        )
    return values


def _busy_timeout(
    cfg: DataPruneConfig, config_source: str | None
) -> tuple[float, SourceKind, str | None]:
    """Effective store busy timeout: value from the shared parser, source attributed here."""
    config_value = (
        cfg.store.busy_timeout_seconds
        if "busy_timeout_seconds" in cfg.store.model_fields_set
        and cfg.store.busy_timeout_seconds is not None
        else None
    )
    try:
        value = busy_timeout_seconds(config_value)
    except ValueError as exc:
        raise ConfigShowError(str(exc)) from exc
    if os.environ.get("DATAPRUNE_STORE_BUSY_TIMEOUT", "").strip():
        return value, "env", "DATAPRUNE_STORE_BUSY_TIMEOUT"
    if config_value is not None:
        detail = (
            f"{config_source}:store.busy_timeout_seconds"
            if config_source is not None
            else "store.busy_timeout_seconds"
        )
        return value, "config", detail
    return value, "default", None


def _store_path_source(
    store_source: str, config_source: str | None
) -> tuple[SourceKind, str | None]:
    """Source for a store path resolved by ``resolve_store``."""
    if store_source == "environment":
        return "env", "DATAPRUNE_STORE"
    if store_source.startswith("config"):
        file = store_source[len("config:") :].strip() or config_source
        detail = f"{file}:store.path" if file else "store.path"
        return "config", detail
    return "default", None


def _store_section(cfg: DataPruneConfig, config_source: str | None) -> ConfigSection:
    """Store settings: type and path from the config, timeout with its env override.

    The path prints home-relative: a home path carries the user name.
    """
    values: list[SourcedValue] = []
    type_source, type_detail = _field_source(
        cfg.store, "type", "store.type", config_source, frozenset()
    )
    values.append(
        SourcedValue(
            key="store.type", value=cfg.store.type, source=type_source, source_detail=type_detail
        )
    )
    path, path_source = resolve_store(None, config=cfg, config_source=config_source, default=None)
    source, detail = _store_path_source(path_source, config_source)
    # Raw here: text rendering shortens it, JSON keeps the usable path.
    values.append(
        SourcedValue(
            key="store.path",
            value=path,
            source=source,
            source_detail=detail,
        )
    )
    try:
        timeout, timeout_source, timeout_detail = _busy_timeout(cfg, config_source)
    except ConfigShowError as exc:
        if path is None:
            # No store in play: scan never reads the timeout, so the
            # setting shows as invalid instead of failing the command.
            values.append(
                SourcedValue(
                    key="store.busy_timeout_seconds",
                    value=str(exc),
                    source="env",
                    source_detail="DATAPRUNE_STORE_BUSY_TIMEOUT",
                )
            )
        else:
            raise
    else:
        values.append(
            SourcedValue(
                key="store.busy_timeout_seconds",
                value=timeout,
                source=timeout_source,
                source_detail=timeout_detail,
            )
        )
    return ConfigSection(name="store", values=tuple(values))


def _notifier_setting_values(
    block: BaseModel,
    resolved: tuple[Any, BaseModel] | None,
    prefix: str,
    config_source: str | None,
) -> list[SourcedValue]:
    """A notifier block's type settings, masked unless showable.

    With validated settings, every field of the type's model prints, set values masked unless
    the field is marked showable and is not a secret. Without them (unknown type or invalid
    block), every raw extra prints as ****.
    """
    values: list[SourcedValue] = []
    if resolved is not None:
        _, options = resolved
        shown = _showable_values(options)
        for field_name in type(options).model_fields:
            key = f"{prefix}.{field_name}"
            value = shown[field_name] if field_name in shown else getattr(options, field_name)
            source, detail = _field_source(options, field_name, key, config_source, frozenset())
            values.append(
                _masked_unless_showable(key, value, source, detail, showable=field_name in shown)
            )
        return values
    for extra_key, extra_value in (block.model_extra or {}).items():
        key = f"{prefix}.{extra_key}"
        source, detail = _field_source(block, extra_key, key, config_source, frozenset())
        values.append(_masked_unless_showable(key, extra_value, source, detail, showable=False))
    return values


def _notification_section(cfg: DataPruneConfig, config_source: str | None) -> ConfigSection:
    """Notification settings from the validated options model, masked unless showable.

    Values come from the type's validated model (defaults filled),
    never raw extras: a set value prints only when its field is
    marked showable and neither the field nor the value is a
    secret; every other set value prints as ****. Every extra of
    an unknown type or an invalid block prints as ****, so the
    output stays safe to paste into an issue.
    """
    notification = cfg.notification
    type_source, type_detail = _field_source(
        notification, "type", "notification.type", config_source, frozenset()
    )
    values = [
        SourcedValue(
            key="notification.type",
            value=notification.type,
            source=type_source,
            source_detail=type_detail,
        )
    ]
    try:
        resolved = resolve_notification_options(notification)
    except ValueError:
        resolved = None
    values += _notifier_setting_values(notification, resolved, "notification", config_source)
    source, detail = _field_source(
        notification, "notify_on", "notification.notify_on", config_source, frozenset()
    )
    values.append(
        SourcedValue(
            key="notification.notify_on",
            value=notification.notify_on,
            source=source,
            source_detail=detail,
        )
    )
    for index, route in enumerate(notification.routes):
        values += _route_values(
            route, f"notification.routes[{index}]", ("owner_team", "type"), config_source
        )
    if notification.default_route is not None:
        values += _route_values(
            notification.default_route, "notification.default_route", ("type",), config_source
        )
    return ConfigSection(name="notification", values=tuple(values))


def _route_values(
    route: NotificationRoute | NotificationDefaultRoute,
    prefix: str,
    names: tuple[str, ...],
    config_source: str | None,
) -> list[SourcedValue]:
    """One route's declared fields, then its type settings, masked like the top-level block."""
    values: list[SourcedValue] = []
    for name in names:
        source, detail = _field_source(route, name, f"{prefix}.{name}", config_source, frozenset())
        values.append(
            SourcedValue(
                key=f"{prefix}.{name}",
                value=getattr(route, name),
                source=source,
                source_detail=detail,
            )
        )
    try:
        resolved = resolve_route_options(route)
    except ValueError:
        resolved = None
    return values + _notifier_setting_values(route, resolved, prefix, config_source)


def _spec_value(
    spec: OptionSpec,
    resolved: ResolvedOptions,
    config_source: str | None,
) -> SourcedValue:
    """One resolved option: value with its layer, masked unless its spec shows it.

    ``config show`` prints a value only when the spec marks it
    ``show_value=True``; every other option, marked or unmarked, prints
    its origin alone, like the scan's ``Connection:`` line.
    """
    key = f"adapter.{spec.key}"
    if spec.key not in resolved:
        return SourcedValue(key=key, value=None, source="unset", secret=spec.secret)
    source = resolved.source(spec.key)
    origin = resolved.origin(spec.key)
    if source == "flag":
        detail: str | None = "--adapter-option"
    elif source == "env":
        detail = origin
    elif source == "config":
        detail = f"{origin}:adapter.{spec.key}" if origin else f"adapter.{spec.key}"
    elif source == "profile":
        profile = resolved.profile
        detail = f"{profile.name} ({profile.location})" if profile is not None else "profile"
    else:
        detail = origin
    return _masked_unless_showable(
        key,
        resolved[spec.key],
        source or "unset",
        detail,
        showable=spec.show_value is True,
        secret=spec.secret,
    )


def _adapter_section(
    cfg: DataPruneConfig,
    config_source: str | None,
    *,
    adapter_name: str,
    adapter_source: SourceKind,
    adapter_detail: str | None,
    adapter_options: Mapping[str, str],
) -> ConfigSection:
    """Adapter settings: type plus every declared option spec, masked unless shown."""
    values: list[SourcedValue] = [
        SourcedValue(
            key="adapter.type",
            value=adapter_name,
            source=adapter_source,
            source_detail=adapter_detail,
        )
    ]
    resolved = resolve_adapter_options(
        adapter_name, flags=adapter_options, cfg=cfg, config_label=config_source
    )
    if isinstance(resolved, ResolvedOptions):
        for spec in adapter_option_specs(adapter_name):
            values.append(_spec_value(spec, resolved, config_source))
        return ConfigSection(name="adapter", values=tuple(values))
    for key in sorted(resolved):
        if key in adapter_options:
            source: SourceKind = "flag"
            detail: str | None = "--adapter-option"
        else:
            source = "config"
            detail = f"{config_source}:adapter.{key}" if config_source else f"adapter.{key}"
        # Fail-safe: without a spec, every value masks — including
        # ``connection``, which a spec-less adapter may use for a DSN.
        values.append(
            _masked_unless_showable(f"adapter.{key}", resolved[key], source, detail, showable=False)
        )
    return ConfigSection(name="adapter", values=tuple(values))


def resolve_config_show(
    *,
    cfg: DataPruneConfig,
    config_source: str | None,
    adapter: str | None,
    adapter_options: Mapping[str, str],
    adapter_registry: Mapping[str, type],
    rejected_entry_points: dict[str, str],
) -> ConfigShow:
    """Resolve every effective setting and its source.

    Reuses scan's resolution: the adapter-flag mismatch refusal,
    the lineage-guard adapter default, the adapter option
    resolution, and the store path resolution. Raises
    :class:`ConfigShowError` for a load-bearing failure with a
    user-facing message, ``UsageError`` for a flag conflict,
    and the resolution errors (``AdapterOptionsError``,
    ``AdapterContractError``, ``AdapterError``) unchanged.
    Never prints, never opens a store, never constructs an
    adapter. The adapter type takes the flag, and the lineage-guard
    default applies, the way scan resolves them.

    Args:
        cfg: Loaded configuration.
        config_source: Config file used, or None for built-in defaults.
        adapter: ``--adapter`` flag value, or None.
        adapter_options: Parsed ``--adapter-option`` pairs.
        adapter_registry: Registered adapters by name, from the composition root.
        rejected_entry_points: Rejected plugin entry points by name, with the reason.

    Returns:
        Resolved effective configuration with sources.

    Raises:
        ConfigShowError: Unknown adapter or a bad busy-timeout env value.
        click.UsageError: Adapter-flag mismatch or options for an adapter that takes none.
    """
    if adapter is not None:
        refuse_adapter_block_mismatch(adapter_flag=adapter, cfg=cfg)
        cfg = apply_overrides(cfg, adapter_type=adapter)
        adapter_source: SourceKind = "flag"
        adapter_detail: str | None = "--adapter"
    elif "type" in cfg.adapter.model_fields_set:
        adapter_source = "config"
        adapter_detail = f"{config_source}:adapter.type" if config_source else "adapter.type"
    else:
        adapter_source = "default"
        adapter_detail = None
    adapter_name = normalize_adapter_name(cfg.adapter.type)
    adapter_cls = adapter_registry.get(adapter_name)
    if adapter_cls is None:
        known = ", ".join(escape_comment_text(k) for k in adapter_registry)
        raise ConfigShowError(
            f"Unknown adapter '{escape_comment_text(adapter_name)}'. "
            f"Known adapters: [{known}]."
            f"{rejection_suffix(adapter_name, rejected_entry_points)}"
        )
    if not provides_protocol(adapter_cls, OptionsConstructible):
        block_options = cfg.adapter.option_values()
        if adapter_options:
            raise click.UsageError(
                f"adapter '{escape_comment_text(adapter_name)}' does not accept "
                "--adapter-option (got: "
                f"{', '.join(sorted(escape_comment_text(k) for k in adapter_options))})"
            )
        if block_options:
            raise click.UsageError(
                f"adapter '{escape_comment_text(adapter_name)}' does not accept "
                "adapter options in the adapter block "
                f"(got: {', '.join(sorted(escape_comment_text(k) for k in block_options))})"
            )
    cfg, _, _, lineage_switched = apply_lineage_guard_default(cfg, adapter_name)
    switched = frozenset({"lineage_guard.enabled"}) if lineage_switched else frozenset()
    guards: list[SourcedValue] = []
    for guard_name in sorted(GUARD_SECTION_NAMES):
        guards.extend(
            _model_values(
                getattr(cfg, guard_name),
                config_source=config_source,
                prefix=guard_name,
                switched=switched,
            )
        )
    sections = (
        ConfigSection(name="guards", values=tuple(guards)),
        _store_section(cfg, config_source),
        _notification_section(cfg, config_source),
        _adapter_section(
            cfg,
            config_source,
            adapter_name=adapter_name,
            adapter_source=adapter_source,
            adapter_detail=adapter_detail,
            adapter_options=adapter_options,
        ),
    )
    return ConfigShow(adapter=adapter_name, config_source=config_source, sections=sections)


_PATH_KEYS = frozenset({"store.path"})


def _format_value(setting: SourcedValue) -> str:
    """Text value: strings as-is, None as unset, the rest as JSON.

    Path values print home-relative: ``~`` is for human text only;
    JSON keeps the raw path.
    """
    value = setting.value
    if isinstance(value, str) and setting.key in _PATH_KEYS:
        value = display_path(value)
    if value is None:
        return "unset"
    if isinstance(value, str):
        return escape_comment_text(value)
    return escape_comment_text(json.dumps(value))


def _format_source(setting: SourcedValue) -> str:
    """Text source: kind plus detail, e.g. `env DATAPRUNE_STORE`."""
    if setting.source_detail is None:
        return escape_comment_text(setting.source)
    return escape_comment_text(f"{setting.source} {setting.source_detail}")


def _render_text(show: ConfigShow) -> None:
    """Print the resolved configuration as `key = value (source)` lines."""
    config_label = show.config_source or "built-in defaults"
    lines = [
        f"Config: {escape_comment_text(config_label)}",
        f"Adapter: {escape_comment_text(show.adapter)}",
    ]
    for section in show.sections:
        lines.append("")
        lines.append(f"[{section.name}]")
        for setting in section.values:
            lines.append(f"{setting.key} = {_format_value(setting)} ({_format_source(setting)})")
    for line in lines:
        console.print(Text(line))


def _config_show_dict(show: ConfigShow) -> dict[str, Any]:
    """JSON shape: adapter, config source, and sections with sourced settings."""
    return {
        "adapter": show.adapter,
        "config_source": show.config_source,
        "sections": [
            {
                "name": section.name,
                "settings": [
                    {
                        "key": setting.key,
                        "value": setting.value,
                        "source": setting.source,
                        "source_detail": setting.source_detail,
                        "secret": setting.secret,
                    }
                    for setting in section.values
                ],
            }
            for section in show.sections
        ],
    }


@click.group(name="config", context_settings=HELP_CONTEXT_SETTINGS)
def config_group() -> None:
    """Show effective configuration and where each value came from."""


@config_group.command(name="show", context_settings=HELP_CONTEXT_SETTINGS)
@config_option
@adapter_name_option
@adapter_option
@click.option(
    "--format",
    "output_format",
    type=click.Choice(["text", "json"]),
    default="text",
    help="Output format: text or json",
)
@pass_command_context
def show_config(
    ctx: CommandContext,
    config_path: str | None,
    adapter: str | None,
    adapter_options: tuple[str, ...],
    output_format: str,
) -> None:
    """Show the effective configuration with each value's source.

    Prints every effective setting and where it came from: flag,
    environment variable, config file, connection profile, or
    default. An adapter option prints its value only when its spec
    marks it showable; every other option prints its origin alone,
    with the value as ****, so the output is safe to paste into an
    issue. Read-only: opens no store and connects to no adapter.
    """
    cfg, config_source = load_config_auto(config_path)
    flags = parse_adapter_options(adapter_options)
    try:
        show = resolve_config_show(
            cfg=cfg,
            config_source=config_source,
            adapter=adapter,
            adapter_options=flags,
            adapter_registry=ctx.adapter_registry,
            rejected_entry_points=ctx.rejected_entry_points,
        )
    except AdapterError as exc:
        # The adapter error here comes from reading a connection
        # profile: config input the user must fix, so it exits 2,
        # as the same profile does in the offline commands.
        exit_usage("\n".join(escape_comment_text(line) for line in str(exc).split("\n")))
    except (AdapterOptionsError, AdapterContractError) as exc:
        for line in str(exc).split("\n"):
            stderr_status(escape_comment_text(line))
        sys.exit(1)
    except ConfigShowError as exc:
        stderr_status(str(exc))
        sys.exit(1)
    _warn_unknown_notification_type(cfg)
    if output_format == "json":
        click.echo(json.dumps(_config_show_dict(show), indent=2))
    else:
        _render_text(show)


def _warn_unknown_notification_type(cfg: DataPruneConfig) -> None:
    """Warn on stderr when the notification type names no registered notifier.

    The type stays masked in the section; the warning names the
    type and suggests the closest registered one, if any. A
    warning never fails the command.
    """
    try:
        resolved = resolve_notification_options(cfg.notification)
    except ValueError:
        return
    if resolved is not None:
        return
    key = cfg.notification.type.lower().strip()
    suggestion = get_close_matches(key, registered_notification_types(), n=1, cutoff=0.8)
    message = f"Warning: Unknown notification type {cfg.notification.type!r}."
    if suggestion:
        message += f" Did you mean {suggestion[0]!r}?"
    stderr_status(message)
