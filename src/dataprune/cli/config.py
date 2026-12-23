# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""CLI config loading and overrides, adapter-option parsing, and probe paths."""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, NoReturn, TypeVar, get_args, get_origin

import click
import yaml
from pydantic import BaseModel, ValidationError

from dataprune.adapters._accessors import (
    adapter_display_name,
    adapter_lineage_guard_default,
    adapter_option_specs,
    adapter_read_connection_profile,
)
from dataprune.adapters._contract import AdapterContractError
from dataprune.adapters._seconds_options import resolve_typed_options
from dataprune.adapters.options import AdapterOptionsError, ConnectionProfile, ResolvedOptions
from dataprune.adapters.protocols import AdapterError
from dataprune.cli.output import (
    closest_name,
    exit_contract_error,
    exit_usage,
    stderr_status,
)
from dataprune.core.config import (
    GUARD_SECTION_NAMES,
    DataPruneConfig,
    TableConfig,
)
from dataprune.core.keep_alive.holds import can_adapter_accept_options
from dataprune.core.paths import probe_path
from dataprune.core.recommendations import normalize_adapter_name
from dataprune.core.text import escape_comment_text
from dataprune.notifiers.builtins import resolve_notification_options, resolve_route_options


def offline_adapter_options(
    command: str, pairs: tuple[str, ...], *, adapter_name: str | None = None
) -> dict[str, str]:
    """Options for offline commands (decisions, keep-alive).

    ``database=``/``schema=``/``connection=`` apply, plus the
    adapter's declared matcher inputs (either spelling), so an
    offline read can reproduce the scan's matcher context.
    Anything else is refused instead of silently ignored.
    Without a named adapter, only the base three apply: the
    command cannot know which inputs the adapter declares.
    """
    options = parse_adapter_options(pairs)
    allowed = {"database", "schema", "connection"}
    for spec in adapter_option_specs(adapter_name):
        if spec.matcher_input or (spec.offline_key is not None and not spec.secret):
            allowed.add(spec.key)
            if spec.offline_key is not None:
                allowed.add(spec.offline_key)
    unknown = sorted(set(options) - allowed)
    if unknown:
        allowed_text = "database=, schema= and connection="
        if adapter_name is not None:
            allowed_text += f", plus {adapter_name}'s offline options"
        raise click.UsageError(
            f"only {allowed_text} apply to {command} (got: "
            f"{', '.join(escape_comment_text(k) for k in unknown)})"
        )
    return options


def parse_adapter_options(pairs: tuple[str, ...]) -> dict[str, str]:
    """Parse repeatable --adapter-option key=value pairs. Exits 2 when malformed."""
    options: dict[str, str] = {}
    for pair in pairs:
        key, sep, value = pair.partition("=")
        if not sep or not key.strip():
            # Never echo user-typed option text: a bare token could
            # be a secret typed without "=" (e.g. "password
            # hunter2"), and a "=value" token carries a value.
            # Mask the whole bare token; show only the key shape
            # with the value redacted for "=value".
            shown = "=****" if sep else "'****'"
            exit_usage(f"Bad --adapter-option {shown}: expected key=value.")
        options[key.strip()] = value
    guard_keys = sorted(k for k in options if k.split(".")[0] in GUARD_SECTION_NAMES)
    if guard_keys:
        # Guard settings ride the config file, never adapter options — an
        # adapter would silently ignore them. Say so loudly, listing each.
        listed = ", ".join(escape_comment_text(k) for k in guard_keys)
        noun = "looks like a guard setting" if len(guard_keys) == 1 else "look like guard settings"
        stderr_status(
            f"Warning: --adapter-option {listed} {noun} — "
            "guard settings belong in the config file (dataprune.yml), not in "
            "adapter options; ignoring them."
        )
        for key in guard_keys:
            del options[key]
    return options


def _profile_reader(adapter_name: str) -> Callable[[str], ConnectionProfile]:
    """The adapter's profile reader, raising when it has none."""

    def _read_profile(name: str) -> ConnectionProfile:
        profile = adapter_read_connection_profile(adapter_name, name)
        if profile is None:
            raise AdapterOptionsError(
                "a connection profile was named but no profile reader is available",
            )
        return profile

    return _read_profile


def resolve_adapter_options(
    adapter_name: str, *, flags: Mapping[str, str], cfg: DataPruneConfig, config_label: str | None
) -> ResolvedOptions | dict[str, str]:
    """Resolve one command's adapter options: flag, env, config block, profile.

    Adapters that declare option specs resolve through the internal
    resolver with the block's values as the config layer, so origins
    say which layer each value came from and a missing value names
    every way to set it.
    Adapters without specs get the block under the flags, as flags are
    today. Raises :class:`AdapterOptionsError`; the caller maps it to the
    command's exit code. ``config_label=None`` turns the config layer off.
    """
    specs = adapter_option_specs(adapter_name)
    if specs:
        return resolve_typed_options(
            specs,
            adapter=adapter_display_name(adapter_name),
            adapter_name=adapter_name,
            flags=flags,
            config=cfg.adapter.option_values(),
            environ=os.environ,
            read_profile=_profile_reader(adapter_name),
            config_label=config_label,
        )
    return {**cfg.adapter.option_values(), **flags}


def offline_options_for(
    adapter: str | None,
    *,
    flags: Mapping[str, str],
    cfg: DataPruneConfig,
    config_label: str | None,
    explicit_adapter: bool,
    read_profiles: bool = True,
) -> dict[str, str | None]:
    """Hook options for an offline command: ``{offline_key: value or None}``.

    Resolves flag → env → config block → profile, the same way the
    scan does (``read_profiles=False`` skips the profile layer: a
    named connection contributes nothing). The config layer applies
    when the block's type matches the adapter; an untyped block
    applies only when the adapter was explicitly named
    (``--adapter``) — without that, its keys belong to no definite
    adapter. Adapters without option specs get the matching block's
    values under the flags: the hooks read only the keys they know.
    ``adapter=None`` means no definite adapter yet: the flags pass
    through unresolved. Offline flag keys (``database=``,
    ``schema=``) translate to the spec keys through ``offline_key``
    before resolving, so a Databricks ``database=`` flag lands on
    the ``catalog`` spec.
    """
    if adapter is None:
        return dict(flags)
    name = normalize_adapter_name(adapter)
    block = cfg.adapter
    typed = "type" in block.model_fields_set
    if (typed and normalize_adapter_name(block.type) != name) or (
        not typed and not explicit_adapter
    ):
        config: Mapping[str, str] = {}
        label = None
    else:
        config = block.option_values()
        label = config_label
    specs = adapter_option_specs(name)
    if specs:
        by_offline = {spec.offline_key: spec.key for spec in specs if spec.offline_key is not None}
        for spec in specs:
            names = [k for k in (spec.key, spec.offline_key) if k is not None and k in flags]
            if len(set(names)) > 1:
                raise AdapterOptionsError(
                    f"--adapter-option {names[0]}= and {names[1]}= name the same option; pass one"
                )
        translated = {by_offline.get(key, key): value for key, value in flags.items()}
        spec_keys = {spec.key for spec in specs}
        # Only flag keys the adapter declares resolve here: an
        # undeclared flag (a generic offline slot the adapter does
        # not fill, like database= for dbt) passes through to the
        # resolver, which refuses it for adapters that do not accept
        # offline options — instead of erroring here with the
        # scan-only option list. An adapter that does accept offline
        # options validates every flag: an undeclared one is an
        # unknown option, never a value handed raw to its hook.
        if can_adapter_accept_options(name):
            resolvable = translated
            passthrough = {}
        else:
            resolvable = {key: value for key, value in translated.items() if key in spec_keys}
            passthrough = {
                key: value
                for key, value in flags.items()
                if by_offline.get(key, key) not in spec_keys
            }
        # With read_profiles=False, a named connection contributes
        # nothing: emit and checklist never read profiles, so a
        # stale profile name cannot break them.
        reader = (
            _profile_reader(name)
            if read_profiles
            else lambda profile_name: ConnectionProfile(name=profile_name, location="", values={})
        )
        resolved = resolve_typed_options(
            specs,
            adapter=adapter_display_name(name),
            adapter_name=name,
            flags=resolvable,
            config=config,
            environ=os.environ,
            read_profile=reader,
            config_label=label,
        )
        return {**resolved.offline_values(), **passthrough}
    return {**config, **flags}


def resolve_offline_hook_options(
    adapter: str | None,
    *,
    flags: Mapping[str, str],
    cfg: DataPruneConfig,
    config_label: str | None,
    explicit_adapter: bool,
    read_profiles: bool = True,
) -> dict[str, str | None]:
    """Offline hook options for one adapter, or exit 2 on a resolution error.

    A contract error exits like any other contract error; a resolution
    or profile-reader error prints one escaped line each and exits 2,
    never as a traceback. ``read_profiles=False`` resolves with an
    empty profile, for commands that must never touch profiles.
    """
    try:
        return offline_options_for(
            adapter,
            flags=flags,
            cfg=cfg,
            config_label=config_label,
            explicit_adapter=explicit_adapter,
            read_profiles=read_profiles,
        )
    except AdapterContractError as exc:
        exit_contract_error(exc)
    except (AdapterOptionsError, AdapterError) as exc:
        exit_usage(str(exc))


def refuse_adapter_block_mismatch(*, adapter_flag: str | None, cfg: DataPruneConfig) -> None:
    """Refuse ``--adapter X`` against a block typed for another adapter with settings.

    A block that only sets ``type`` is just overridden by the flag. A
    block that also sets ``connection`` or option keys belongs to its own
    adapter: applying it to another would misdirect credentials, so the
    command fails as a usage error naming those keys.
    """
    if adapter_flag is None:
        return
    block = cfg.adapter
    if "type" not in block.model_fields_set:
        return
    if normalize_adapter_name(adapter_flag) == normalize_adapter_name(block.type):
        return
    keys = sorted(block.option_values())
    if not keys:
        return
    shown_flag = escape_comment_text(adapter_flag)
    shown_type = escape_comment_text(block.type)
    shown_keys = ", ".join(escape_comment_text(key) for key in keys)
    raise click.UsageError(
        f"--adapter '{shown_flag}' names adapter '{shown_flag}', but the adapter block "
        f"is for '{shown_type}' and also sets {shown_keys}; "
        "a block's settings never apply to another adapter",
    )


_Section = TypeVar("_Section", bound=BaseModel)


def _revalidated(section: _Section, **overrides: Any) -> _Section:
    """One config section with overrides, validated through its own model."""
    # Set fields only: a full dump would mark every default as
    # config-set, and config show reads sources from that distinction.
    return type(section).model_validate({**section.model_dump(exclude_unset=True), **overrides})


def apply_overrides(
    cfg: DataPruneConfig,
    *,
    adapter_type: str | None = None,
    max_prune_fraction: float | None = None,
    table: str | None = None,
    tables: list[TableConfig] | None = None,
    store_path: str | None = None,
    lineage_enabled: bool | None = None,
) -> DataPruneConfig:
    """Return the config with resolved values applied, each validated by its model.

    Flags and values a command resolves enter here rather than by
    assignment, so they meet the checks a config-file value meets:
    every changed section revalidates through its own model, extras
    and set fields kept. The top level does not revalidate, because
    its cleanup rule describes the config as written and resolved
    scan tables keep listed cleanup spellings (see
    ``DataPruneConfig``). The loaded config is unchanged.

    Args:
        cfg: Loaded configuration.
        adapter_type: Adapter name from the flag, or None.
        max_prune_fraction: Circuit-breaker threshold from the flag, or None.
        table: The one table the flag names, replacing the shorthand, or None.
        tables: Tables a scan resolved (defaults, dedupe, canonical names), or None.
        store_path: Resolved store path, or None.
        lineage_enabled: Lineage-guard setting an adapter default resolved, or None.

    Returns:
        A config carrying every override that was given.

    Raises:
        ValidationError: An override its config model refuses.
    """
    updates: dict[str, Any] = {}
    if adapter_type is not None:
        updates["adapter"] = _revalidated(cfg.adapter, type=adapter_type)
    if max_prune_fraction is not None:
        updates["circuit_breaker"] = _revalidated(
            cfg.circuit_breaker, max_prune_fraction=max_prune_fraction
        )
    if table is not None:
        updates["tables"] = [TableConfig(name=table)]
        updates["table"] = None
    elif tables is not None:
        updates["tables"] = [_revalidated(entry) for entry in tables]
    if store_path is not None:
        updates["store"] = _revalidated(cfg.store, path=store_path)
    if lineage_enabled is not None:
        updates["lineage_guard"] = _revalidated(cfg.lineage_guard, enabled=lineage_enabled)
    return cfg.model_copy(update=updates) if updates else cfg


def apply_lineage_guard_default(
    cfg: DataPruneConfig, adapter_name: str
) -> tuple[DataPruneConfig, bool, str | None, bool]:
    """Apply the adapter's lineage-guard default to cfg.

    Returns (config, default_enabled, reason, switched_on). Scan and evidence
    share this so both hash the same resolved config: the scan hashes
    after the default is applied, so evidence must apply it before
    hashing too, or configs that leave ``lineage_guard`` unset never
    match. Class-level hook only; no adapter construction.
    """
    default_enabled, reason = adapter_lineage_guard_default(adapter_name)
    switched = False
    if default_enabled and "enabled" not in cfg.lineage_guard.model_fields_set:
        cfg = apply_overrides(cfg, lineage_enabled=True)
        switched = True
    return cfg, default_enabled, reason, switched


def _config_model_from_annotation(annotation: Any) -> Any | None:
    """Config model class behind an annotation, unwrapping lists and unions."""
    if annotation is None:
        return None
    origin = get_origin(annotation)
    if origin is not None:
        for arg in get_args(annotation):
            if arg is type(None):
                continue
            nested = _config_model_from_annotation(arg)
            if nested is not None:
                return nested
        return None
    if isinstance(annotation, type) and hasattr(annotation, "model_fields"):
        return annotation
    return None


def _parent_config_model(loc: Any) -> Any | None:
    """Config model owning the last location part (None when not a model path)."""
    model: Any = DataPruneConfig
    for part in list(loc)[:-1]:
        if isinstance(part, int):
            # List index: the model is already the item type from the field step.
            continue
        field = getattr(model, "model_fields", {}).get(part)
        if field is None:
            return None
        model = _config_model_from_annotation(field.annotation)
        if model is None:
            return None
    return model


def _suggest_config_key(loc: Any, unknown: str) -> str | None:
    """Closest valid key at ``loc``'s parent, for an unknown-key error."""
    parent = _parent_config_model(loc)
    if parent is None:
        return None
    return closest_name(unknown, list(getattr(parent, "model_fields", {})))


def _format_error_dicts(errors: list[dict[str, Any]]) -> list[str]:
    """One readable line per error record: location and message, no internals.

    The records already carry the clean location and message, so render
    those instead of pydantic's own rendering, which embeds literal
    newline escapes, ``[type=..., input_value=...]`` internals, and a
    docs URL. Unknown keys get a "did you mean" hint.
    """
    lines = []
    for err in errors:
        loc = ".".join(str(part) for part in err.get("loc", ()))
        line = f"{loc}: {err.get('msg', '')}" if loc else str(err.get("msg", ""))
        if err.get("type") == "extra_forbidden" and err.get("loc"):
            suggestion = _suggest_config_key(err["loc"], str(err["loc"][-1]))
            if suggestion:
                if not line.endswith("."):
                    line += "."
                line += f" Did you mean '{suggestion}'?"
        lines.append(line)
    return lines


def _format_config_error(exc: Exception) -> list[str]:
    """Readable config error lines: one per validation error, no internals.

    Pydantic's own rendering embeds literal newline escapes, the
    ``[type=..., input_value=...]`` internals, and a docs URL. Its
    per-error records already carry the clean location and message, so
    render those instead, with a "did you mean" hint on unknown keys.
    YAML and duplicate-key errors render as their own lines.
    """
    if isinstance(exc, ValidationError):
        return _format_error_dicts([dict(err) for err in exc.errors()])
    if isinstance(exc, yaml.YAMLError):
        # An undefined alias names the alias in the problem text; the
        # output carries only the position and the problem class.
        problem = getattr(exc, "problem", "") or ""
        if "undefined alias" in problem:
            mark = getattr(exc, "problem_mark", None)
            line = "YAML error: found undefined alias"
            if mark is not None:
                line += f" at line {mark.line + 1}"
            return [line + "."]
    return [line.strip() for line in str(exc).splitlines() if line.strip()]


def _validate_notification_block(cfg: DataPruneConfig) -> None:
    """Reject a bad notification block before any command runs.

    Unknown types stay deferred to ``get_notifier`` (scan preflight
    reports them once the adapter is built); invalid settings for a
    known type raise here, so every command that loads config
    rejects them the same way as any other config-load failure.
    Routes and the default route follow the same rule, each against its own type's model.
    """
    resolve_notification_options(cfg.notification)
    for route in cfg.notification.routes:
        resolve_route_options(route)
    if cfg.notification.default_route is not None:
        resolve_route_options(cfg.notification.default_route)


def _load_config_file(config_path: str | Path) -> DataPruneConfig:
    """Load a config file, exiting 2 with a clean error on any failure.

    Every load path — an explicitly passed file and the auto-loaded
    files from the working directory — goes through this one handler,
    so a malformed auto-loaded file never surfaces as a traceback.
    """
    try:
        cfg = DataPruneConfig.from_yaml(config_path)
        _validate_notification_block(cfg)
    except FileNotFoundError as e:
        # The wrapped text already names the config file; no prefix.
        exit_usage(f"{e}.")
    except OSError as e:
        # A file that exists but cannot be read is not a parse
        # failure: name it with the shared unreadable-config
        # shape, without the raw errno text.
        exit_usage(
            f"Config file {escape_comment_text(str(config_path))} "
            f"could not be opened: {escape_comment_text(e.strerror or str(e))}"
        )
    except Exception as e:
        _print_parse_failure(config_path, _format_config_error(e))
    return cfg


def _print_parse_failure(config_path: str | Path, lines: list[str]) -> NoReturn:
    """Print a parse failure (header plus one line per error) on stderr and exit 2."""
    exit_usage(
        "\n".join(
            [
                f"Config file {escape_comment_text(str(config_path))} could not be parsed:",
                *(escape_comment_text(line) for line in lines),
            ]
        )
    )


def _refuse_unreadable_config(candidate: Path, err: OSError | None) -> None:
    """Fail closed when a config file cannot be checked.

    Running on defaults instead would silently drop protections the
    config sets.
    """
    if err is not None:
        exit_usage(
            f"Config file {escape_comment_text(str(candidate))} "
            f"could not be opened: {escape_comment_text(str(err))}"
        )


def load_config_auto(config_path: str | None) -> tuple[DataPruneConfig, str | None]:
    """Load a config the way scan does: explicit --config, else auto-loaded.

    Returns ``(config, source)`` where ``source`` is the file used, or
    None for built-in defaults. A malformed file exits 2 through
    ``_load_config_file``, never silently falls back to defaults.
    """
    if config_path:
        cfg = _load_config_file(config_path)
        return cfg, config_path
    default_cfg_path = Path("dataprune.yml")
    default_present, default_err = probe_path(default_cfg_path)
    _refuse_unreadable_config(default_cfg_path, default_err)
    if default_present:
        return _load_config_file(default_cfg_path), str(default_cfg_path)
    # The example only matters when the real config is absent.
    example_cfg_path = Path("dataprune.yml.example")
    example_present, example_err = probe_path(example_cfg_path)
    _refuse_unreadable_config(example_cfg_path, example_err)
    if example_present:
        return _load_config_file(example_cfg_path), str(example_cfg_path)
    return DataPruneConfig(), None


def pinned_adapter_name(cfg: DataPruneConfig, config_label: str | None) -> str:
    """Adapter name the resolved config types, or "" when unpinned.

    A config types an adapter only when its ``adapter:`` block sets
    ``type`` explicitly. The example fallback config is not a pin:
    its type is a shipped default, not a choice the user made, so a
    command run from a checkout without a real config resolves no
    pin from it.
    """
    if config_label == "dataprune.yml.example":
        return ""
    if "type" not in cfg.adapter.model_fields_set:
        return ""
    return (cfg.adapter.type or "").strip().lower()


def configured_store(cfg: DataPruneConfig) -> str | None:
    """``store.path`` from the config, or None when unset."""
    return cfg.store.path or None
