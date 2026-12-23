# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Generic adapter-option resolution: flag, environment, config, profile.

An adapter declares what it reads with :class:`OptionSpec` and, when it
supports named profiles, a reader returning a :class:`ConnectionProfile`.
:func:`resolve_options` resolves every option flag → env → config →
profile, recording where each value came from. A blank value at any
layer means unset. Secrets come from env or a profile only, never appear
in a repr, and options that steer credentials may not be set in config.
A profile is read only when named, exactly once. Pure stdlib: no
printing, no exiting, no adapter names.
"""

from __future__ import annotations

import difflib
import hashlib
import json
import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

# The stable surface (docs/adapter-protocol.md). The connection-report
# and spec-validation helpers stay importable from this module.
__all__ = [
    "OptionSpec",
    "ConnectionProfile",
    "ResolvedOptions",
    "ConnectionReport",
    "ReportEntry",
    "AdapterOptionsError",
    "resolve_options",
]

OptionSource = Literal["flag", "env", "config", "profile"]

_KEY_RE = re.compile(r"^[a-z][a-z0-9_]*$")
_ENV_RE = re.compile(r"^[A-Z][A-Z0-9_]*$")


class AdapterOptionsError(ValueError):
    """Refused adapter option.

    Unknown key, misplaced secret, bad value, or missing required value.
    """


@dataclass(frozen=True)
class OptionSpec:
    """One option an adapter reads: its key, its layers, and its handling.

    ``key`` is the flag and config key. ``env`` holds the env vars,
    first non-blank one wins. ``profile_key`` is the key's name in the
    native profile file, for messages; ``None`` means never read from
    profiles. A ``secret`` is never a flag, config, or display value: env
    or profile only. ``display_value`` shows the value (the auth method
    only). ``offline_key`` names the offline slot this option fills.
    ``show_value`` is ``config show``'s explicit marking: ``True`` shows
    the value, ``False`` masks it, and ``None`` (the default) means
    unmarked, which ``config show`` also masks. Mark ``True`` only a
    value that is needed to understand behavior and identifies no
    account, person, host, or credential.
    ``source_identity`` marks an option whose resolved value identifies
    the warehouse source (an account, a host); its values feed the
    source digest, never a secret. ``source_identity_lowercase``
    lowercases the value before hashing: identifiers that match
    case-insensitively (an account, a hostname) then digest the same.
    ``matcher_input`` marks a non-secret option the tag matcher needs as
    data (an alias file, a manifest): core passes exactly the
    marked options, resolved, to every tag matcher it builds, so
    adding an adapter never changes core. Defaults like
    database/schema are NOT marked: the scan passes them from
    the instance, and hold-evaluation paths leave the matcher
    bare so a hold never stops matching because the defaults
    changed.
    """

    key: str
    env: tuple[str, ...] = ()
    profile_key: str | None = None
    flag: bool = True
    config: bool = True
    secret: bool = False
    display_value: bool = False
    offline_key: str | None = None
    show_value: bool | None = None
    source_identity: bool = False
    source_identity_lowercase: bool = False
    matcher_input: bool = False


def option_is_secret(spec: OptionSpec, key: str, value: object) -> bool:
    """One secret rule for remedies."""
    # Local: adapters.options must stay below core.models.
    from dataprune.core.models import option_entry_is_secret

    return spec.secret or option_entry_is_secret(key, value)


@dataclass(frozen=True)
class ReportEntry:
    """One option in a connection report: its key, where it came from, and its value when shown.

    ``value`` is set only for options the header shows the value of; the
    rest report their origin alone, so values (and secrets) never print.
    """

    key: str
    origin: str
    value: str | None = None


@dataclass(frozen=True)
class ConnectionReport:
    """What a scan names about its connection: the display name, the profile, and the options used.

    ``entries`` are the options the adapter used, in spec order, plus
    derived entries; the ``connection`` option itself is the profile
    header, not an entry. ``profile_named_by`` is the origin that named
    the profile, when one was named.
    """

    display_name: str
    profile_name: str | None = None
    profile_location: str | None = None
    profile_named_by: str | None = None
    entries: tuple[ReportEntry, ...] = ()


def render_connection_line(report: ConnectionReport) -> str:
    """One ``Connection:`` line for a report, unescaped: the caller escapes it for the terminal.

    With a profile: ``Connection: <display> via profile <name> (<location>,
    named by <origin>) — <key>=<origin> …``; without one: ``Connection:
    <display>, no profile — <key>=<origin> …``. Display-value entries
    render as ``key=value(origin)``.
    """
    head = f"Connection: {report.display_name}"
    if report.profile_name is not None:
        if report.profile_named_by is not None:
            head += (
                f" via profile {report.profile_name} "
                f"({report.profile_location}, named by {report.profile_named_by})"
            )
        else:
            head += f" via profile {report.profile_name} ({report.profile_location})"
    else:
        head += ", no profile"
    parts = [
        f"{entry.key}={entry.value}({entry.origin})"
        if entry.value is not None
        else f"{entry.key}={entry.origin}"
        for entry in report.entries
    ]
    return head + " — " + " ".join(parts) if parts else head


@dataclass(frozen=True)
class ConnectionProfile:
    """One named entry from an adapter's native profile file.

    ``values`` maps option keys to values, already mapped by the reader
    from the file's native keys; undeclared keys are ignored. It never
    appears in the repr: it may hold secrets.
    """

    name: str
    location: str
    values: Mapping[str, str] = field(default_factory=dict, repr=False)


def validate_option_specs(specs: Sequence[OptionSpec]) -> None:
    """Raise unless ``specs`` is sound.

    Unique keys matching ``[a-z][a-z0-9_]*``, env names matching
    ``[A-Z][A-Z0-9_]*``, a secret that is not a flag, config, or display
    value, a ``show_value`` that is a bool or ``None``, a secret that
    never shows its value, a secret that is never a matcher input or
    source identity, and no profile key on ``connection``. The
    reader requirement is a registration check, not a spec check.
    """
    if isinstance(specs, (str, bytes)) or not isinstance(specs, Sequence):
        raise AdapterOptionsError(
            f"option_specs must be a sequence of OptionSpec, got {type(specs).__name__}",
        )
    seen: set[str] = set()
    for spec in specs:
        if not isinstance(spec, OptionSpec):
            raise AdapterOptionsError(f"option spec {spec!r} must be an OptionSpec")
        if not isinstance(spec.key, str) or not _KEY_RE.match(spec.key):
            raise AdapterOptionsError(
                f"option key {spec.key!r} must match [a-z][a-z0-9_]*",
            )
        if spec.key in seen:
            raise AdapterOptionsError(f"duplicate option key {spec.key!r}")
        seen.add(spec.key)
        for field_name in (
            "flag",
            "config",
            "secret",
            "display_value",
            "source_identity",
            "source_identity_lowercase",
        ):
            if type(getattr(spec, field_name)) is not bool:
                raise AdapterOptionsError(
                    f"option {spec.key!r}: {field_name} must be a bool, "
                    f"got {type(getattr(spec, field_name)).__name__}",
                )
        if spec.show_value is not None and type(spec.show_value) is not bool:
            raise AdapterOptionsError(
                f"option {spec.key!r}: show_value must be a bool or None, "
                f"got {type(spec.show_value).__name__}",
            )
        if not isinstance(spec.env, tuple):
            raise AdapterOptionsError(f"option {spec.key!r}: env must be a tuple of env var names")
        for name in spec.env:
            if not isinstance(name, str) or not _ENV_RE.match(name):
                raise AdapterOptionsError(
                    f"option {spec.key!r}: env var {name!r} must match [A-Z][A-Z0-9_]*",
                )
        for field_name in ("profile_key", "offline_key"):
            value = getattr(spec, field_name)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise AdapterOptionsError(
                    f"option {spec.key!r}: {field_name} must be a non-empty string"
                )
        if spec.secret and (spec.flag or spec.config or spec.display_value):
            raise AdapterOptionsError(
                f"secret option {spec.key!r} must not be a flag, config, or display value",
            )
        if spec.secret and spec.show_value:
            raise AdapterOptionsError(
                f"secret option {spec.key!r} must not show its value in config show",
            )
        if spec.secret and spec.source_identity:
            raise AdapterOptionsError(
                f"secret option {spec.key!r} must not identify the source: "
                "a digest of a secret would still depend on the secret",
            )
        if spec.secret and spec.matcher_input:
            raise AdapterOptionsError(
                f"secret option {spec.key!r} must not be a matcher input: "
                "a matcher input reaches the tag matcher and the digest",
            )
        if spec.source_identity_lowercase and not spec.source_identity:
            raise AdapterOptionsError(
                f"option {spec.key!r}: source_identity_lowercase needs source_identity",
            )
        if spec.key == "connection" and spec.profile_key is not None:
            raise AdapterOptionsError("connection option must not have a profile_key")
    if any(spec.profile_key is not None for spec in specs) and "connection" not in seen:
        raise AdapterOptionsError(
            "a profile_key is declared but no 'connection' option is; "
            "a profile can never be named, so the profile key is dead",
        )


def source_identity_digest(specs: Sequence[OptionSpec], values: Mapping[str, str]) -> str | None:
    """Digest of the resolved source-identifying option values, or None.

    Only options flagged ``source_identity`` contribute, keyed by option
    key so different keys never collide; an option with no resolved
    value contributes nothing. Values flagged
    ``source_identity_lowercase`` hash lowercased, so a case change
    alone never changes the digest. None when no spec flags an option:
    the adapter declares no source identity, so the relation alone
    identifies the place. Only the digest is stored or compared; raw
    values never leave this function, and secrets can never carry the
    flag (see :func:`validate_option_specs`).

    Args:
        specs: Declared option specs for the adapter.
        values: Resolved non-blank option values, by key.

    Returns:
        The source digest as ``sha256:<hex>``, or None.
    """
    if not any(spec.source_identity for spec in specs):
        return None
    identifying = {
        spec.key: values[spec.key].lower() if spec.source_identity_lowercase else values[spec.key]
        for spec in specs
        if spec.source_identity
        and isinstance(values.get(spec.key), str)
        and values[spec.key].strip()
    }
    canonical = json.dumps(identifying, sort_keys=True, separators=(",", ":"))
    return f"sha256:{hashlib.sha256(canonical.encode('utf-8')).hexdigest()}"


def _join_ways(ways: Sequence[str]) -> str:
    """``ways`` as ``A``, ``A, or B``, or ``A, B, or C``."""
    if len(ways) == 2:
        return f"{ways[0]}, or {ways[1]}"
    if len(ways) > 2:
        return ", ".join(ways[:-1]) + ", or " + ways[-1]
    return ", ".join(ways)


def _coerce_value(key: str, raw: Any, *, source_label: str, secret: bool = False) -> str | None:
    """``raw`` as a string, or None when blank.

    Integers become strings; any other type is refused, naming the key
    and its source. Booleans are checked first: ``True`` is an ``int``,
    and must never read as ``"True"``. A secret is returned unchanged:
    ``strip()`` only decides whether it is blank, since the value is
    sent verbatim. Other values are stripped.
    """
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, (int, str)):
        raise AdapterOptionsError(
            f"Invalid {key} from {source_label}: expected a string or an integer, "
            f"got {type(raw).__name__}",
        )
    if secret and isinstance(raw, str):
        return raw if raw.strip() else None
    text = str(raw) if isinstance(raw, int) else raw
    return text.strip() or None


def _given_value(
    mapping: Mapping[str, Any], key: str, *, source_label: str, secret: bool = False
) -> str | None:
    """The coerced non-blank value for ``key`` in ``mapping``, or None."""
    if key not in mapping:
        return None
    return _coerce_value(key, mapping[key], source_label=source_label, secret=secret)


def _secret_message(spec: OptionSpec, *, config_label: str | None) -> str:
    """Why a secret flag or config key is refused, naming its real homes."""
    ways: list[str] = ["set " + " or ".join(spec.env)] if spec.env else []
    if spec.profile_key is not None:
        ways.append(f"put {spec.profile_key} in the connection profile")
    tail = "secrets never go on the command line"
    if config_label is not None:
        tail += f" or in {config_label}"
    detail = f": {_join_ways(ways)}; " if ways else ": "
    return f"{spec.key} is a secret{detail}{tail}"


def _flag_message(spec: OptionSpec, *, config_label: str | None) -> str:
    """Why a key that is not a flag may not be set with ``--adapter-option``."""
    ways: list[str] = list(spec.env)
    if spec.config and config_label is not None:
        ways.append(f"adapter.{spec.key} in {config_label}")
    if spec.profile_key is not None:
        ways.append("the connection profile")
    if not ways:
        return f"{spec.key} cannot be set with --adapter-option"
    return f"{spec.key} cannot be set with --adapter-option: set {spec.key} with {_join_ways(ways)}"


def _steering_message(spec: OptionSpec, *, config_label: str) -> str:
    """Why a credential-steering key may not be set in config."""
    ways: list[str] = ["--adapter-option", *spec.env]
    if spec.profile_key is not None:
        ways.append("the connection profile")
    return (
        f"adapter.{spec.key}: set {spec.key} with {_join_ways(ways)}; "
        f"{config_label} must not redirect credentials"
    )


def _unknown_message(
    adapter: str,
    unknown: list[Any],
    accepted: list[str],
    *,
    label: str,
) -> str:
    """Unknown keys in one layer, with that layer's accepted keys only."""
    parts: list[str] = []
    for key in unknown:
        matches = (
            difflib.get_close_matches(key, accepted, n=1, cutoff=0.6)
            if isinstance(key, str)
            else []
        )
        parts.append(f"{key} (did you mean {matches[0]}?)" if matches else str(key))
    return f"Unknown {adapter} option(s){label}: {', '.join(parts)}. Valid: {', '.join(accepted)}."


def _refuse_misplaced(
    specs: Mapping[str, OptionSpec],
    *,
    adapter: str,
    flags: Mapping[str, Any],
    config: Mapping[str, Any],
    config_label: str | None,
) -> None:
    """Refuse unknown, secret, non-flag, and steering keys before reading anything."""
    errors: list[str] = []
    for mapping, accepted, label in (
        (flags, sorted(key for key, spec in specs.items() if spec.flag), ""),
        (
            config,
            sorted(key for key, spec in specs.items() if spec.config),
            f" in {config_label}" if config_label is not None else "",
        ),
    ):
        unknown = sorted(set(mapping) - set(specs), key=str)
        if unknown:
            errors.append(_unknown_message(adapter, unknown, accepted, label=label))
    if errors:
        raise AdapterOptionsError(" ".join(errors))
    secret_keys = sorted(
        key
        for key in set(flags) | set(config)
        if key in specs
        and specs[key].secret
        and (
            _given_value(flags, key, source_label="--adapter-option", secret=True) is not None
            or (
                config_label is not None
                and _given_value(config, key, source_label=config_label, secret=True) is not None
            )
        )
    )
    if secret_keys:
        raise AdapterOptionsError(
            "; ".join(_secret_message(specs[key], config_label=config_label) for key in secret_keys)
        )
    flagged = sorted(
        key
        for key in set(flags) & set(specs)
        if not specs[key].flag
        and not specs[key].secret
        and _given_value(flags, key, source_label="--adapter-option") is not None
    )
    if flagged:
        raise AdapterOptionsError(
            "; ".join(_flag_message(specs[key], config_label=config_label) for key in flagged),
        )
    if config_label is not None:
        steering = sorted(
            key
            for key in set(config) & set(specs)
            if not specs[key].config
            and not specs[key].secret
            and _given_value(config, key, source_label=config_label) is not None
        )
        if steering:
            raise AdapterOptionsError(
                "; ".join(
                    _steering_message(specs[key], config_label=config_label) for key in steering
                ),
            )


def _resolve_one(
    spec: OptionSpec,
    *,
    flags: Mapping[str, Any],
    config: Mapping[str, Any],
    environ: Mapping[str, Any],
    profile: ConnectionProfile | None,
    config_label: str | None,
) -> tuple[str, str, OptionSource] | None:
    """The first non-blank value for ``spec`` with its origin and source, or None."""
    if spec.flag:
        value = _given_value(flags, spec.key, source_label="--adapter-option", secret=spec.secret)
        if value is not None:
            return value, "--adapter-option", "flag"
    for env_name in spec.env:
        value = _given_value(environ, env_name, source_label=env_name, secret=spec.secret)
        if value is not None:
            return value, env_name, "env"
    if spec.config and config_label is not None:
        value = _given_value(config, spec.key, source_label=config_label, secret=spec.secret)
        if value is not None:
            return value, config_label, "config"
    if profile is not None and spec.profile_key is not None:
        value = _given_value(
            profile.values,
            spec.key,
            source_label=f"profile {profile.name} ({profile.location})",
            secret=spec.secret,
        )
        if value is not None:
            return value, "profile", "profile"
    return None


class ResolvedOptions(Mapping[str, str]):
    """Final non-blank option values; unset keys are absent.

    A mapping, so ``options.get(...)`` keeps working; ``origin``/``source``
    report where each value came from, ``require`` builds the
    missing-value error, and ``fingerprint_values`` gives the evidence
    fingerprint input.
    """

    def __init__(
        self,
        values: Mapping[str, str],
        *,
        origins: Mapping[str, str],
        sources: Mapping[str, OptionSource],
        specs: Mapping[str, OptionSpec],
        profile: ConnectionProfile | None,
        profile_named_by: str | None,
        config_label: str | None,
    ) -> None:
        self._values = dict(values)
        self._origins = dict(origins)
        self._sources = dict(sources)
        self._specs = dict(specs)
        self._profile = profile
        self._profile_named_by = profile_named_by
        self._config_label = config_label
        self._secret_keys = frozenset(key for key, spec in specs.items() if spec.secret)

    @property
    def profile(self) -> ConnectionProfile | None:
        """The profile the values were read from, or None when no profile was named."""
        return self._profile

    @property
    def profile_named_by(self) -> str | None:
        """The origin of the ``connection`` option that named the profile, or None."""
        return self._profile_named_by

    @property
    def config_label(self) -> str | None:
        """The label reported as the origin of config-sourced values, or None."""
        return self._config_label

    def __getitem__(self, key: str) -> str:
        return self._values[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._values)

    def __len__(self) -> int:
        return len(self._values)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, Mapping):
            return dict(self) == dict(other)
        return False

    def __repr__(self) -> str:
        shown = {k: "***" if k in self._secret_keys else v for k, v in self._values.items()}
        return f"ResolvedOptions({shown!r}, profile={self._profile!r})"

    def report(self, *, display_name: str, extra: Sequence[ReportEntry] = ()) -> ConnectionReport:
        """Connection report for these options.

        The options used, in spec order, plus derived entries.
        ``connection`` itself is the profile header, not an entry. Values
        show only for display-value options; the rest show their origin.
        A derived entry for a key the resolution left unset lands in
        that key's spec position; one for an already-set key is
        ignored, and one with no spec goes last.
        """
        by_key = {entry.key: entry for entry in extra}
        entries: list[ReportEntry] = []
        for key, spec in self._specs.items():
            if key == "connection":
                continue
            if key in self._values:
                entries.append(
                    ReportEntry(
                        key,
                        self._origins[key],
                        self._values[key] if spec.display_value else None,
                    )
                )
            elif key in by_key:
                entries.append(by_key.pop(key))
        entries.extend(by_key.values())
        profile = self._profile
        return ConnectionReport(
            display_name=display_name,
            profile_name=profile.name if profile is not None else None,
            profile_location=profile.location if profile is not None else None,
            profile_named_by=self._profile_named_by,
            entries=tuple(entries),
        )

    def offline_values(self) -> dict[str, str | None]:
        """Offline hook options: ``{offline_key: value or None}``.

        Every spec's offline slot is present: the resolved value when
        set, ``None`` when unset. A present ``None`` tells the hook
        "no value, no fallback": the env layer was already consulted
        by resolution, so the hook must not re-read it.
        """
        return {
            spec.offline_key: self._values.get(spec.key)
            for spec in self._specs.values()
            if spec.offline_key is not None
        }

    def fingerprint_values(self) -> dict[str, str]:
        """Non-secret values, without ``connection``: the evidence fingerprint input.

        Secrets are never hashed, so a changed password still reuses the
        stored evidence. The profile name is not hashed either, but the
        profile's values are, so a changed profile value scans fresh.
        """
        return {
            key: value
            for key, value in self._values.items()
            if key != "connection" and key not in self._secret_keys
        }

    def origin(self, key: str) -> str | None:
        """Where ``key`` came from.

        ``--adapter-option``, an env var name, the config label, or ``profile``.
        """
        return self._origins.get(key)

    def source(self, key: str) -> OptionSource | None:
        """The layer ``key`` came from, or None when unset."""
        return self._sources.get(key)

    def require(
        self, keys: Sequence[str], *, adapter: str, profile_location: str | None = None
    ) -> None:
        """Raise naming every way to set each missing key.

        A secret's ways are its env vars and profile key only; a config
        way appears only for keys allowed in config. With no profile,
        one line names how to name one.
        """
        missing = [key for key in keys if key not in self._values]
        if not missing:
            return
        lines = [f"{adapter} is missing {', '.join(missing)}. Set each one of these ways:"]
        for key in missing:
            spec = self._specs.get(key)
            if spec is None:
                raise AdapterOptionsError(
                    f"{adapter} option {key!r} is not declared; cannot build a missing-value message",
                )
            ways: list[str] = []
            if spec.flag and not spec.secret:
                ways.append(f"--adapter-option {key}=…")
            ways.extend(spec.env)
            if spec.config and not spec.secret and self._config_label is not None:
                ways.append(f"adapter.{key} in {self._config_label}")
            if spec.profile_key is not None:
                if self._profile is not None:
                    where = f"in profile {self._profile.name} ({self._profile.location})"
                else:
                    where = "in a connection profile"
                ways.append(f"{spec.profile_key} {where}")
            if not ways:
                ways.append("(no supported way to set this option)")
            label = f"{key} (secret)" if spec.secret else key
            lines.append(f"  {label}: {_join_ways(ways)}")
        if self._profile is None and any(
            self._specs[key].profile_key is not None for key in missing
        ):
            connection = self._specs.get("connection")
            parts = ["--adapter-option connection=…"]
            if connection is not None:
                parts.extend(connection.env)
                if connection.config and self._config_label is not None:
                    parts.append(f"adapter.connection in {self._config_label}")
            line = "Name a connection profile with " + _join_ways(parts)
            if profile_location is not None:
                line += f" (profiles: {profile_location})"
            lines.append(line + ".")
        raise AdapterOptionsError("\n".join(lines))


def resolve_options(
    specs: Sequence[OptionSpec],
    *,
    adapter: str,
    flags: Mapping[str, Any] | None = None,
    config: Mapping[str, Any] | None = None,
    environ: Mapping[str, Any] | None = None,
    read_profile: Callable[[str], ConnectionProfile] | None = None,
    config_label: str | None,
) -> ResolvedOptions:
    """Resolve ``specs`` from flags, environment, config, and a named profile.

    ``connection`` resolves first; when it names a profile, the reader
    runs exactly once. Unknown, secret, and credential-steering keys are
    refused before anything is read. Undeclared profile keys are ignored.
    ``config_label=None`` turns the config layer off: config values are
    then refused, and no message lists a config way.
    """
    validate_option_specs(specs)
    by_key = {spec.key: spec for spec in specs}
    flag_values: Mapping[str, Any] = flags or {}
    config_values: Mapping[str, Any] = config or {}
    env_values: Mapping[str, Any] = environ or {}
    if config_label is None and config_values:
        raise AdapterOptionsError(
            "config values were supplied with config_label=None; "
            "pass a config label to enable the config layer",
        )
    _refuse_misplaced(
        by_key, adapter=adapter, flags=flag_values, config=config_values, config_label=config_label
    )
    values: dict[str, str] = {}
    origins: dict[str, str] = {}
    sources: dict[str, OptionSource] = {}
    profile: ConnectionProfile | None = None
    profile_named_by: str | None = None
    connection = by_key.get("connection")
    if connection is not None:
        resolved = _resolve_one(
            connection,
            flags=flag_values,
            config=config_values,
            environ=env_values,
            profile=None,
            config_label=config_label,
        )
        if resolved is not None:
            name, origin, source = resolved
            if read_profile is None:
                raise AdapterOptionsError(
                    "a connection profile was named but no profile reader is available",
                )
            found = read_profile(name)
            if not isinstance(found, ConnectionProfile):
                raise AdapterOptionsError(
                    f"profile reader returned {type(found).__name__}, expected ConnectionProfile",
                )
            if found.name != name:
                raise AdapterOptionsError(
                    f"profile reader returned profile {found.name!r} for requested {name!r}",
                )
            profile = found
            profile_named_by = origin
            values["connection"] = name
            origins["connection"] = origin
            sources["connection"] = source
    for spec in specs:
        if spec.key == "connection":
            continue
        resolved = _resolve_one(
            spec,
            flags=flag_values,
            config=config_values,
            environ=env_values,
            profile=profile,
            config_label=config_label,
        )
        if resolved is not None:
            value, origin, source = resolved
            values[spec.key] = value
            origins[spec.key] = origin
            sources[spec.key] = source
    return ResolvedOptions(
        values,
        origins=origins,
        sources=sources,
        specs=by_key,
        profile=profile,
        profile_named_by=profile_named_by,
        config_label=config_label,
    )
