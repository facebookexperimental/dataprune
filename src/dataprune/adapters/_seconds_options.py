# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Private bounded-seconds options for the built-in adapters.

A built-in adapter declares ``_seconds_options`` beside its public
option specs. Internal resolution parses each set value once and
keeps the integer in private state on the resolved options, while
the public mapping keeps the original string. The adapter's
constructor checks the timeouts it is handed against the same
declaration, so the command line and the library share one rule.
Other adapters are not read for this attribute and validate their
own options.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

from dataprune.adapters._registry import lookup_adapter_class
from dataprune.adapters.options import (
    AdapterOptionsError,
    ConnectionProfile,
    OptionSpec,
    ResolvedOptions,
    resolve_options,
)
from dataprune.core.types import Seconds


def _checked_seconds_options(
    specs: Sequence[OptionSpec], seconds_options: Any
) -> dict[str, Seconds]:
    """Declared seconds by key, with every key a usable public spec."""
    if not isinstance(seconds_options, Mapping):
        raise AdapterOptionsError(
            f"seconds options must be a mapping, got {type(seconds_options).__name__}",
        )
    by_key = {spec.key: spec for spec in specs}
    checked: dict[str, Seconds] = {}
    for key, value in seconds_options.items():
        spec = by_key.get(key) if isinstance(key, str) else None
        if spec is None or key == "connection" or spec.secret or not isinstance(value, Seconds):
            raise AdapterOptionsError(
                f"option {key!r} must not declare seconds: seconds need a "
                "declared non-secret option other than connection",
            )
        checked[key] = value
    return checked


def _builtin_seconds_options(adapter_name: str | None) -> Any:
    """A built-in adapter's private seconds declaration, or no declaration."""
    cls = lookup_adapter_class(adapter_name)
    if cls is None or not cls.__module__.startswith("dataprune.adapters."):
        return {}
    return vars(cls).get("_seconds_options", {})


def _origin_label(resolved: ResolvedOptions, key: str) -> str | None:
    """An origin for a message, with a profile named by name and location."""
    origin = resolved.origin(key)
    if origin == "profile" and resolved.profile is not None:
        return f"profile {resolved.profile.name} ({resolved.profile.location})"
    return origin


def _invalid_seconds(
    key: str, shown: str, origin: str | None, reason: ValueError
) -> AdapterOptionsError:
    """The one refusal shape for a seconds value, naming its source."""
    suffix = f" (from {origin})" if origin else ""
    return AdapterOptionsError(f"Invalid {key}={shown}{suffix}: {reason}.")


def _shown_constructor_value(value: object) -> str:
    """A constructor value for a message, even an integer too large to spell."""
    try:
        return repr(value)
    except ValueError:
        return "an integer with too many digits"


def ensure_seconds(
    resolved: ResolvedOptions,
    specs: Sequence[OptionSpec],
    seconds_options: Mapping[str, Seconds],
) -> ResolvedOptions:
    """Parse and keep a built-in adapter's seconds options, once.

    Internal resolution calls this as soon as the public options
    resolve. A built-in adapter also calls it for resolved options
    handed to it directly, so that path meets the same bounds; an
    unchanged declaration already parsed is not parsed again.

    Args:
        resolved: Resolved public option strings.
        specs: The adapter's public option specs.
        seconds_options: Private bounded seconds by option key.

    Returns:
        The same resolved options, with private parsed seconds.

    Raises:
        AdapterOptionsError: A declaration is malformed, or a set
            value has a bad spelling or is out of bounds.
    """
    checked = _checked_seconds_options(specs, seconds_options)
    state = getattr(resolved, "_dataprune_seconds", None)
    if (
        isinstance(state, tuple)
        and len(state) == 2
        and state[0] == checked
        and isinstance(state[1], dict)
    ):
        return resolved
    parsed: dict[str, int] = {}
    for spec in specs:
        seconds = checked.get(spec.key)
        if seconds is None or spec.key not in resolved:
            continue
        origin = _origin_label(resolved, spec.key)
        try:
            parsed[spec.key] = seconds.parse(resolved[spec.key])
        except ValueError as exc:
            raise _invalid_seconds(spec.key, repr(resolved[spec.key]), origin, exc) from exc
    resolved.__dict__["_dataprune_seconds"] = (checked, parsed)
    return resolved


def resolve_typed_options(
    specs: Sequence[OptionSpec],
    *,
    adapter: str,
    adapter_name: str | None = None,
    seconds_options: Mapping[str, Seconds] | None = None,
    flags: Mapping[str, Any] | None = None,
    config: Mapping[str, Any] | None = None,
    environ: Mapping[str, Any] | None = None,
    read_profile: Callable[[str], ConnectionProfile] | None = None,
    config_label: str | None,
) -> ResolvedOptions:
    """Resolve public options, then a built-in adapter's seconds.

    Args:
        specs: The adapter's public option specs.
        adapter: Display name refusal messages carry.
        adapter_name: Registry name whose built-in declaration applies
            when no declaration is given.
        seconds_options: Private bounded seconds by option key.
        flags: Flag-layer values.
        config: Config-layer values.
        environ: Environment-layer values.
        read_profile: Reader for a named connection profile.
        config_label: Config origin label, or None for no config layer.

    Returns:
        Resolved options with any private seconds parsed.

    Raises:
        AdapterOptionsError: Public resolution or a seconds value is
            refused.
    """
    resolved = resolve_options(
        specs,
        adapter=adapter,
        flags=flags,
        config=config,
        environ=environ,
        read_profile=read_profile,
        config_label=config_label,
    )
    declaration = (
        _builtin_seconds_options(adapter_name) if seconds_options is None else seconds_options
    )
    return ensure_seconds(resolved, specs, declaration)


def resolved_seconds(resolved: ResolvedOptions, key: str) -> int | None:
    """The parsed value of a private seconds option, or None when unset.

    Args:
        resolved: Options internal resolution has typed.
        key: An option in the built-in adapter's declaration.

    Returns:
        The seconds parsed at resolution, or None when unset.

    Raises:
        AdapterOptionsError: The key is not in the declaration.
    """
    state = getattr(resolved, "_dataprune_seconds", None)
    if (
        not isinstance(state, tuple)
        or len(state) != 2
        or not isinstance(state[0], dict)
        or not isinstance(state[1], dict)
        or key not in state[0]
    ):
        raise AdapterOptionsError(f"option {key!r} is not declared as seconds")
    value = state[1].get(key)
    return value if isinstance(value, int) else None


def constructor_seconds(seconds_options: Mapping[str, Seconds], key: str, value: int) -> int:
    """Check one constructor timeout against its declared seconds.

    The declared parsing decides, so a constructor accepts exactly
    the values resolution accepts and an already-parsed value passes
    through unchanged. Only a plain integer is spelled for it: a
    boolean, a float or a string is not the constructor's integer,
    and an integer with too many digits to spell refuses as its
    spelling would.

    Args:
        seconds_options: Private bounded seconds by option key.
        key: An option in the built-in adapter's declaration.
        value: Timeout handed to the constructor, in seconds.

    Returns:
        The seconds, inside the declared bounds.

    Raises:
        AdapterOptionsError: The value is not a plain integer inside
            the declared bounds.
    """
    try:
        raw = str(value) if type(value) is int else ""
    except ValueError:
        raw = ""
    try:
        return seconds_options[key].parse(raw)
    except ValueError as exc:
        raise _invalid_seconds(
            key, _shown_constructor_value(value), "the constructor", exc
        ) from exc


def optional_constructor_seconds(
    seconds_options: Mapping[str, Seconds], key: str, value: int | None
) -> int | None:
    """Check one optional constructor timeout, with None meaning unset.

    Args:
        seconds_options: Private bounded seconds by option key.
        key: An option in the built-in adapter's declaration.
        value: Timeout handed to the constructor, or None for unset.

    Returns:
        The seconds inside the declared bounds, or None when unset.

    Raises:
        AdapterOptionsError: The value is not a plain integer inside
            the declared bounds.
    """
    return None if value is None else constructor_seconds(seconds_options, key, value)
