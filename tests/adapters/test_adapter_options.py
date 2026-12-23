# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Generic adapter-option resolution: precedence, refusals, and errors.

A fake reader stands in for a platform profile file: it records the
names it was asked for and returns canned profiles, so these tests
never touch a real profile file.
"""

from __future__ import annotations

import pytest

from dataprune.adapters._seconds_options import resolve_typed_options, resolved_seconds
from dataprune.adapters.options import (
    AdapterOptionsError,
    ConnectionProfile,
    OptionSpec,
    ResolvedOptions,
    resolve_options,
    validate_option_specs,
)
from dataprune.core.types import Seconds

SPECS = (
    OptionSpec(key="connection", env=("APP_DEFAULT_CONNECTION",)),
    OptionSpec(key="account", env=("APP_ACCOUNT",), profile_key="account", config=False),
    OptionSpec(key="user", env=("APP_USER",), profile_key="user"),
    OptionSpec(
        key="password",
        env=("APP_PASSWORD",),
        profile_key="password",
        secret=True,
        flag=False,
        config=False,
    ),
    OptionSpec(key="warehouse", env=("APP_WAREHOUSE",), profile_key="warehouse"),
    OptionSpec(key="role", env=("APP_ROLE", "APP_ROLE_FALLBACK"), profile_key="role"),
    OptionSpec(key="timeout", env=("APP_TIMEOUT",), profile_key="timeout"),
    OptionSpec(key="auth", env=("APP_AUTH",), profile_key="auth_type"),
)

PROFILES = {
    "prod": {
        "warehouse": "PROF_WH",
        "role": "PROF_ROLE",
        "timeout": 30,
        "unmapped_key": "ignored",
    },
}


class _FakeReader:
    def __init__(self, profiles):
        self.profiles = profiles
        self.calls: list[str] = []

    def __call__(self, name):
        self.calls.append(name)
        if name not in self.profiles:
            raise AdapterOptionsError(
                f"No profile {name!r}; known profiles: {sorted(self.profiles)}"
            )
        return ConnectionProfile(name, "~/.app/profiles.toml", self.profiles[name])


def _resolve(**kwargs):
    kwargs.setdefault("adapter", "Demo")
    kwargs.setdefault("config_label", "dataprune.yml")
    return resolve_options(SPECS, **kwargs)


def test_flag_beats_env_beats_config_beats_profile():
    reader = _FakeReader(PROFILES)
    base = {"read_profile": reader, "environ": {"APP_WAREHOUSE": "ENV_WH"}}
    assert (
        _resolve(flags={"warehouse": "FLAG_WH"}, config={"warehouse": "CFG_WH"}, **base)[
            "warehouse"
        ]
        == "FLAG_WH"
    )
    assert _resolve(config={"warehouse": "CFG_WH"}, **base)["warehouse"] == "ENV_WH"
    resolved = _resolve(
        flags={"connection": "prod"},
        config={"warehouse": "CFG_WH"},
        environ={},
        read_profile=reader,
    )
    assert resolved["warehouse"] == "CFG_WH"
    resolved = _resolve(flags={"connection": "prod"}, environ={}, read_profile=reader)
    assert resolved["warehouse"] == "PROF_WH"
    assert resolved.source("warehouse") == "profile"
    assert resolved.origin("warehouse") == "profile"


def test_blank_means_unset_at_every_layer():
    reader = _FakeReader(PROFILES)
    resolved = _resolve(
        flags={"warehouse": "  ", "connection": "prod"},
        environ={"APP_WAREHOUSE": ""},
        config={"warehouse": " "},
        read_profile=reader,
    )
    assert resolved["warehouse"] == "PROF_WH"
    resolved = _resolve(
        flags={"warehouse": "  "}, environ={"APP_WAREHOUSE": ""}, config={"warehouse": " "}
    )
    assert "warehouse" not in resolved


def test_env_first_nonblank_wins_and_origin_names_it():
    resolved = _resolve(environ={"APP_ROLE": "  ", "APP_ROLE_FALLBACK": "FALLBACK"})
    assert resolved["role"] == "FALLBACK"
    assert resolved.origin("role") == "APP_ROLE_FALLBACK"
    assert resolved.source("role") == "env"
    # Both set: the first non-blank variable wins.
    resolved = _resolve(environ={"APP_ROLE": "FIRST", "APP_ROLE_FALLBACK": "SECOND"})
    assert resolved["role"] == "FIRST"
    assert resolved.origin("role") == "APP_ROLE"


def test_unknown_key_refused_with_suggestion():
    with pytest.raises(AdapterOptionsError) as excinfo:
        _resolve(flags={"warehous": "x"})
    assert str(excinfo.value) == (
        "Unknown Demo option(s): warehous (did you mean warehouse?). Valid: account, auth, "
        "connection, role, timeout, user, warehouse."
    )
    # The config layer lists only config-accepted keys.
    with pytest.raises(AdapterOptionsError) as excinfo:
        _resolve(config={"bogus": "x"})
    assert str(excinfo.value) == (
        "Unknown Demo option(s) in dataprune.yml: bogus. Valid: auth, connection, role, "
        "timeout, user, warehouse."
    )
    # Two unknown keys: joined, with a separator before Valid.
    with pytest.raises(AdapterOptionsError) as excinfo:
        _resolve(flags={"zzz1": "x", "zzz2": "y"})
    assert "zzz1, zzz2. Valid:" in str(excinfo.value)
    # Secrets are never listed or suggested for a layer that cannot set them.
    with pytest.raises(AdapterOptionsError) as excinfo:
        _resolve(flags={"pasword": "x"})
    assert "password" not in str(excinfo.value)
    assert "Did you mean" not in str(excinfo.value)


def test_secret_as_flag_or_config_refused():
    with pytest.raises(AdapterOptionsError) as excinfo:
        _resolve(flags={"password": "s3cr3t"})
    assert "password is a secret: set APP_PASSWORD" in str(excinfo.value)
    # A refused secret's value never appears in the message.
    assert "s3cr3t" not in str(excinfo.value)
    with pytest.raises(AdapterOptionsError, match="secrets never go on the command line"):
        _resolve(config={"password": "s3cr3t"})
    # A blank secret is unset, not a refusal.
    assert "password" not in _resolve(flags={"password": "  "})
    # A secret from env or a profile is fine.
    assert _resolve(environ={"APP_PASSWORD": "s3cr3t"})["password"] == "s3cr3t"


def test_secret_must_not_be_matcher_input():
    with pytest.raises(AdapterOptionsError, match="must not be a matcher input"):
        validate_option_specs(
            [
                OptionSpec(
                    key="token",
                    secret=True,
                    flag=False,
                    config=False,
                    matcher_input=True,
                )
            ]
        )


def test_secret_must_not_show_value():
    with pytest.raises(AdapterOptionsError, match="must not show its value"):
        validate_option_specs(
            [OptionSpec(key="password", secret=True, flag=False, config=False, show_value=True)]
        )


def test_show_value_must_be_bool_or_none():
    with pytest.raises(AdapterOptionsError, match="show_value must be a bool or None"):
        validate_option_specs([OptionSpec(key="timeout", show_value="yes")])  # type: ignore[arg-type]


def test_secret_values_are_sent_verbatim():
    # Surrounding whitespace is significant in a secret: it is sent as is.
    assert _resolve(environ={"APP_PASSWORD": "  s3cr3t  "})["password"] == "  s3cr3t  "
    assert (
        _resolve(
            flags={"connection": "prod"},
            read_profile=_FakeReader({"prod": {"password": "  s3cr3t  "}}),
        )["password"]
        == "  s3cr3t  "
    )
    # Non-secret values are still stripped.
    assert _resolve(environ={"APP_WAREHOUSE": "  WH  "})["warehouse"] == "WH"


def test_non_flag_option_refused():
    specs = (
        OptionSpec(key="connection", env=("APP_DEFAULT_CONNECTION",)),
        OptionSpec(key="cfgonly", env=("APP_CFGONLY",), config=True, flag=False),
    )
    with pytest.raises(AdapterOptionsError, match="cfgonly cannot be set with --adapter-option"):
        resolve_options(specs, adapter="Demo", config_label="dataprune.yml", flags={"cfgonly": "x"})
    # The same holds for a connection spec that is not a flag.
    specs = (
        OptionSpec(key="connection", env=("APP_DEFAULT_CONNECTION",), flag=False),
        OptionSpec(key="warehouse", env=("APP_WAREHOUSE",)),
    )
    with pytest.raises(AdapterOptionsError, match="connection cannot be set with --adapter-option"):
        resolve_options(
            specs,
            adapter="Demo",
            config_label="dataprune.yml",
            flags={"connection": "prod"},
            read_profile=lambda name: ConnectionProfile(name, "loc", {}),
        )
    # A blank value is unset, not a refusal.
    resolved = resolve_options(
        specs, adapter="Demo", config_label="dataprune.yml", flags={"connection": "  "}
    )
    assert resolved.profile is None


def test_profile_key_none_gate():
    specs = (
        OptionSpec(key="connection", env=("APP_DEFAULT_CONNECTION",)),
        OptionSpec(key="nostore", env=()),
    )
    resolved = resolve_options(
        specs,
        adapter="Demo",
        config_label="dataprune.yml",
        flags={"connection": "prod"},
        read_profile=_FakeReader({"prod": {"nostore": "SHOULD_NOT_APPEAR"}}),
    )
    assert "nostore" not in resolved


def test_steering_key_in_config_refused():
    with pytest.raises(AdapterOptionsError, match="adapter.account: set account with"):
        _resolve(config={"account": "ACME"})
    with pytest.raises(AdapterOptionsError, match="dataprune.yml must not redirect credentials"):
        _resolve(config={"account": "ACME"})
    # A blank steering value is unset, not a refusal.
    assert "account" not in _resolve(config={"account": "   "})


def test_connection_resolves_before_profile_and_reader_runs_once():
    reader = _FakeReader(PROFILES)
    resolved = _resolve(flags={"connection": "prod"}, read_profile=reader)
    assert reader.calls == ["prod"]
    assert resolved.profile is not None and resolved.profile.name == "prod"
    assert resolved.profile_named_by == "--adapter-option"
    assert resolved["connection"] == "prod"
    assert resolved.origin("connection") == "--adapter-option"


def test_connection_from_env_and_config_name_the_profile():
    reader = _FakeReader(PROFILES)
    resolved = _resolve(environ={"APP_DEFAULT_CONNECTION": "prod"}, read_profile=reader)
    assert resolved.profile_named_by == "APP_DEFAULT_CONNECTION"
    reader = _FakeReader(PROFILES)
    resolved = _resolve(config={"connection": "prod"}, read_profile=reader)
    assert resolved.profile_named_by == "dataprune.yml"


def test_no_connection_means_no_profile_read():
    reader = _FakeReader(PROFILES)
    resolved = _resolve(environ={"APP_WAREHOUSE": "ENV_WH"}, read_profile=reader)
    assert reader.calls == []
    assert resolved.profile is None
    assert resolved.profile_named_by is None
    # A blank connection names nothing.
    resolved = _resolve(flags={"connection": "  "}, read_profile=reader)
    assert reader.calls == []
    assert resolved.profile is None


def test_profile_values_for_unmapped_keys_ignored():
    resolved = _resolve(flags={"connection": "prod"}, read_profile=_FakeReader(PROFILES))
    assert "unmapped_key" not in resolved
    assert resolved["timeout"] == "30"


def test_int_becomes_string_and_other_types_refused():
    resolved = _resolve(flags={"connection": "prod"}, read_profile=_FakeReader(PROFILES))
    assert resolved["timeout"] == "30"
    assert _resolve(config={"timeout": 5})["timeout"] == "5"
    for bad in (True, 1.5, ["x"], {"x": 1}):
        with pytest.raises(AdapterOptionsError, match="Invalid timeout from profile prod"):
            _resolve(
                flags={"connection": "prod"},
                read_profile=_FakeReader({"prod": {"timeout": bad}}),
            )
    # A bool is refused at the config layer too.
    with pytest.raises(AdapterOptionsError, match="Invalid timeout from dataprune.yml.*got bool"):
        _resolve(config={"timeout": True})


def test_reader_errors_propagate():
    with pytest.raises(AdapterOptionsError, match="No profile 'nope'"):
        _resolve(flags={"connection": "nope"}, read_profile=_FakeReader(PROFILES))
    with pytest.raises(AdapterOptionsError, match="expected ConnectionProfile"):
        _resolve(flags={"connection": "prod"}, read_profile=lambda name: "oops")
    # A reader that returns a different profile than requested is refused.
    with pytest.raises(AdapterOptionsError, match="returned profile 'other' for requested 'prod'"):
        _resolve(
            flags={"connection": "prod"},
            read_profile=lambda name: ConnectionProfile("other", "loc", {}),
        )


def test_connection_without_reader_refused_only_when_named():
    # No profile named: resolving without a reader is fine.
    assert _resolve() is not None
    with pytest.raises(AdapterOptionsError, match="no profile reader is available"):
        resolve_options(
            SPECS, adapter="Demo", config_label="dataprune.yml", flags={"connection": "prod"}
        )


def test_missing_value_message_with_profile():
    resolved = _resolve(flags={"connection": "prod"}, read_profile=_FakeReader(PROFILES))
    with pytest.raises(AdapterOptionsError) as excinfo:
        resolved.require(["account", "password"], adapter="Demo")
    assert str(excinfo.value) == (
        "Demo is missing account, password. Set each one of these ways:\n"
        "  account: --adapter-option account=…, APP_ACCOUNT, or account in profile prod (~/.app/profiles.toml)\n"
        "  password (secret): APP_PASSWORD, or password in profile prod (~/.app/profiles.toml)"
    )


def test_missing_value_message_without_profile():
    resolved = _resolve()
    with pytest.raises(AdapterOptionsError) as excinfo:
        resolved.require(["account", "warehouse"], adapter="Demo")
    assert str(excinfo.value) == (
        "Demo is missing account, warehouse. Set each one of these ways:\n"
        "  account: --adapter-option account=…, APP_ACCOUNT, or account in a connection profile\n"
        "  warehouse: --adapter-option warehouse=…, APP_WAREHOUSE, adapter.warehouse in dataprune.yml, "
        "or warehouse in a connection profile\n"
        "Name a connection profile with --adapter-option connection=…, APP_DEFAULT_CONNECTION, "
        "or adapter.connection in dataprune.yml."
    )
    with pytest.raises(AdapterOptionsError) as excinfo:
        resolved.require(["account"], adapter="Demo", profile_location="~/.app/profiles.toml")
    # The parenthetical sits before the final period.
    assert str(excinfo.value).endswith("(profiles: ~/.app/profiles.toml).")


def test_config_layer_off():
    # With no config label, the config layer is off: no config way is listed.
    resolved = resolve_options(SPECS, adapter="Demo", config_label=None)
    with pytest.raises(AdapterOptionsError) as excinfo:
        resolved.require(["warehouse"], adapter="Demo")
    assert str(excinfo.value) == (
        "Demo is missing warehouse. Set each one of these ways:\n"
        "  warehouse: --adapter-option warehouse=…, APP_WAREHOUSE, or warehouse in a connection profile\n"
        "Name a connection profile with --adapter-option connection=…, or APP_DEFAULT_CONNECTION."
    )
    # Config values with the layer off are refused, not dropped.
    with pytest.raises(AdapterOptionsError, match="config_label=None"):
        resolve_options(SPECS, adapter="Demo", config_label=None, config={"warehouse": "WH"})
    # A denied secret names no config way either.
    with pytest.raises(AdapterOptionsError) as excinfo:
        resolve_options(SPECS, adapter="Demo", config_label=None, flags={"password": "s3cr3t"})
    assert "dataprune.yml" not in str(excinfo.value)
    assert "secrets never go on the command line" in str(excinfo.value)


def test_require_passes_when_nothing_missing():
    resolved = _resolve(environ={"APP_ACCOUNT": "ACME"})
    resolved.require(["account"], adapter="Demo")
    resolved.require([], adapter="Demo")


def test_repr_masks_secrets():
    resolved = _resolve(environ={"APP_PASSWORD": "s3cr3t-value", "APP_ACCOUNT": "ACME"})
    assert "s3cr3t-value" not in repr(resolved)
    assert "'***'" in repr(resolved)
    assert "ACME" in repr(resolved)
    profile = ConnectionProfile("prod", "loc", {"password": "s3cr3t-value"})
    assert "s3cr3t-value" not in repr(profile)
    assert "s3cr3t-value" not in repr(
        ResolvedOptions(
            {"password": "s3cr3t-value"},
            origins={},
            sources={},
            specs={"password": SPECS[3]},
            profile=profile,
            profile_named_by=None,
            config_label="dataprune.yml",
        )
    )


def test_resolved_is_a_mapping():
    resolved = _resolve(environ={"APP_WAREHOUSE": "ENV_WH"})
    assert dict(resolved) == {"warehouse": "ENV_WH"}
    assert resolved.get("warehouse") == "ENV_WH"
    assert resolved.get("missing") is None
    assert resolved["warehouse"] == "ENV_WH"
    with pytest.raises(KeyError):
        resolved["missing"]
    assert len(resolved) == 1
    assert resolved == {"warehouse": "ENV_WH"}


_SECONDS_SPECS = (
    OptionSpec(key="connection", env=("APP_DEFAULT_CONNECTION",)),
    OptionSpec(key="timeout", env=("APP_TIMEOUT",), profile_key="timeout"),
    OptionSpec(key="warehouse", env=("APP_WAREHOUSE",)),
    OptionSpec(key="password", secret=True, flag=False, config=False),
)


def _resolve_seconds(**kwargs):
    kwargs.setdefault("adapter", "Demo")
    kwargs.setdefault("config_label", "dataprune.yml")
    kwargs.setdefault("seconds_options", {"timeout": Seconds(1, 60)})
    return resolve_typed_options(_SECONDS_SPECS, **kwargs)


def test_seconds_option_keeps_its_string_and_parses_the_integer():
    resolved = _resolve_seconds(flags={"timeout": "0005"})
    assert resolved["timeout"] == "0005"
    assert resolved_seconds(resolved, "timeout") == 5
    assert resolved_seconds(_resolve_seconds(), "timeout") is None
    assert resolved_seconds(_resolve_seconds(config={"timeout": 5}), "timeout") == 5
    resolved = _resolve_seconds(
        flags={"connection": "prod"},
        read_profile=_FakeReader({"prod": {"timeout": 30}}),
    )
    assert resolved_seconds(resolved, "timeout") == 30


@pytest.mark.parametrize(
    ("kwargs", "source"),
    [
        ({"flags": {"timeout": "0"}}, "--adapter-option"),
        ({"environ": {"APP_TIMEOUT": "61"}}, "APP_TIMEOUT"),
        ({"config": {"timeout": "١٢"}}, "dataprune.yml"),
        (
            {
                "flags": {"connection": "prod"},
                "read_profile": _FakeReader({"prod": {"timeout": "+5"}}),
            },
            "profile prod (~/.app/profiles.toml)",
        ),
    ],
)
def test_seconds_option_refusal_names_the_option_and_source(kwargs, source):
    with pytest.raises(AdapterOptionsError) as caught:
        _resolve_seconds(**kwargs)
    message = str(caught.value)
    assert "timeout" in message
    assert source in message
    assert "1 to 60" in message


def test_seconds_accessor_refuses_an_untyped_or_unknown_option():
    resolved = _resolve_seconds(flags={"warehouse": "WH"})
    with pytest.raises(AdapterOptionsError, match="warehouse"):
        resolved_seconds(resolved, "warehouse")
    with pytest.raises(AdapterOptionsError, match="missing"):
        resolved_seconds(resolved, "missing")


@pytest.mark.parametrize(
    "declaration",
    [
        {"timeout": "seconds"},
        {"password": Seconds(1)},
        {"connection": Seconds(1)},
        {"missing": Seconds(1)},
    ],
)
def test_seconds_option_declaration_is_validated(declaration):
    with pytest.raises(AdapterOptionsError, match=next(iter(declaration))):
        _resolve_seconds(seconds_options=declaration)


@pytest.mark.parametrize("bounds", [(-1, None), (2, 1), (True, None), (1, True), (1.5, None)])
def test_seconds_bounds_are_validated(bounds):
    with pytest.raises(ValueError, match="seconds"):
        Seconds(*bounds)  # type: ignore[arg-type]


def test_seconds_mechanism_stays_private():
    import dataprune.adapters.options as public_options

    assert "Seconds" not in public_options.__all__
    assert not hasattr(public_options, "Seconds")
    assert "value_type" not in OptionSpec.__dataclass_fields__
    assert not hasattr(ResolvedOptions, "seconds")
