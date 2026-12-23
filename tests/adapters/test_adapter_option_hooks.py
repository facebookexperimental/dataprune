# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Option hooks: registration validation and accessor defaults.

The hook names are reserved: an adapter that declares ``option_specs``
or ``read_connection_profile`` must match the contract, or registration
refuses it. A hook-less adapter gets the documented defaults, and a
reader that returns anything but a profile is a contract error.
"""

from __future__ import annotations

import pytest

from dataprune.adapters import ADAPTER_REGISTRY
from dataprune.adapters._accessors import adapter_option_specs, adapter_read_connection_profile
from dataprune.adapters._contract import AdapterContractError, validate_adapter_hooks
from dataprune.adapters.options import ConnectionProfile, OptionSpec


def _declares(**attrs):
    return type("FakeAdapter", (), attrs)


def test_hookless_adapter_gets_defaults(monkeypatch):
    monkeypatch.setitem(ADAPTER_REGISTRY, "hookless", _declares())
    assert adapter_option_specs("hookless") == ()
    assert adapter_read_connection_profile("hookless", "prod") is None
    assert adapter_option_specs("no-such-adapter") == ()
    assert adapter_read_connection_profile("no-such-adapter", "prod") is None


def test_declared_hooks_apply(monkeypatch):
    specs = (
        OptionSpec(key="connection", env=("APP_DEFAULT_CONNECTION",)),
        OptionSpec(key="account", env=("APP_ACCOUNT",), profile_key="account", config=False),
    )
    profile = ConnectionProfile("prod", "~/.app/profiles.toml", {"account": "ACME"})

    class _Hooked:
        option_specs = specs

        @classmethod
        def read_connection_profile(cls, name):
            assert name == "prod"
            return profile

    monkeypatch.setitem(ADAPTER_REGISTRY, "hooked", _Hooked)
    assert adapter_option_specs("hooked") == specs
    assert adapter_read_connection_profile("hooked", "prod") == profile


def test_valid_specs_pass_registration():
    validate_adapter_hooks(
        "valid",
        _declares(
            option_specs=(
                OptionSpec(key="connection", env=("APP_DEFAULT_CONNECTION",)),
                OptionSpec(
                    key="account", env=("APP_ACCOUNT",), profile_key="account", config=False
                ),
                OptionSpec(
                    key="password",
                    env=("APP_PASSWORD",),
                    profile_key="password",
                    secret=True,
                    flag=False,
                    config=False,
                ),
            ),
            read_connection_profile=classmethod(lambda cls, name: None),
        ),
    )
    # Specs without a `connection` key need no reader.
    validate_adapter_hooks(
        "noreader",
        _declares(option_specs=(OptionSpec(key="warehouse", env=("APP_WAREHOUSE",)),)),
    )
    # No specs at all: both hooks absent.
    validate_adapter_hooks("hookless", _declares())


@pytest.mark.parametrize(
    ("attrs", "match"),
    [
        ({"option_specs": ("not-a-spec",)}, "must be an OptionSpec"),
        ({"option_specs": (OptionSpec(key="a"), OptionSpec(key="a"))}, "duplicate option key"),
        ({"option_specs": (OptionSpec(key="Account"),)}, "must match"),
        ({"option_specs": (OptionSpec(key="has-dash"),)}, "must match"),
        ({"option_specs": (OptionSpec(key="9lives"),)}, "must match"),
        ({"option_specs": (OptionSpec(key=123),)}, "must match"),
        ({"option_specs": (OptionSpec(key="a", env=("lowercase",)),)}, "must match"),
        ({"option_specs": (OptionSpec(key="a", env=("HAS-DASH",)),)}, "must match"),
        ({"option_specs": (OptionSpec(key="a", env=["APP_A"]),)}, "env must be a tuple"),
        ({"option_specs": (OptionSpec(key="a", flag=1),)}, "must be a bool"),
        ({"option_specs": (OptionSpec(key="a", secret="yes"),)}, "must be a bool"),
        # A secret is not a flag, config, or display value.
        (
            {"option_specs": (OptionSpec(key="password", secret=True),)},
            "must not be a flag, config, or display value",
        ),
        (
            {"option_specs": (OptionSpec(key="password", secret=True, flag=False),)},
            "must not be a flag, config, or display value",
        ),
        (
            {
                "option_specs": (
                    OptionSpec(
                        key="password", secret=True, flag=False, config=False, display_value=True
                    ),
                )
            },
            "must not be a flag, config, or display value",
        ),
        # A `connection` spec has no profile key and needs the reader.
        (
            {
                "option_specs": (OptionSpec(key="connection", profile_key="connection"),),
                "read_connection_profile": classmethod(lambda cls, name: None),
            },
            "must not have a profile_key",
        ),
        (
            {"option_specs": (OptionSpec(key="connection", env=("APP_DEFAULT_CONNECTION",)),)},
            "must also define 'read_connection_profile'",
        ),
        # A profile key with no `connection` spec can never be read.
        (
            {"option_specs": (OptionSpec(key="a", profile_key="a"),)},
            "no 'connection' option",
        ),
    ],
)
def test_malformed_specs_refuse_registration(attrs, match):
    with pytest.raises(AdapterContractError, match=match):
        validate_adapter_hooks("malformed", _declares(**attrs))


def test_option_specs_must_be_a_tuple():
    with pytest.raises(AdapterContractError, match="must be tuple"):
        validate_adapter_hooks("listed", _declares(option_specs=[OptionSpec(key="a")]))


def test_reader_must_be_a_classmethod_with_a_name():
    with pytest.raises(AdapterContractError, match="must be a classmethod or staticmethod"):
        validate_adapter_hooks("attr", _declares(read_connection_profile="prod"))
    with pytest.raises(AdapterContractError, match="cannot be called as"):
        validate_adapter_hooks(
            "nosig",
            _declares(
                option_specs=(OptionSpec(key="connection", env=("APP_DEFAULT_CONNECTION",)),),
                read_connection_profile=classmethod(lambda cls: "x"),
            ),
        )


def test_reader_returning_the_wrong_type_is_a_contract_error(monkeypatch):
    class _BadReader:
        option_specs = (OptionSpec(key="connection", env=("APP_DEFAULT_CONNECTION",)),)

        @classmethod
        def read_connection_profile(cls, name):
            return "not-a-profile"

    monkeypatch.setitem(ADAPTER_REGISTRY, "badreader", _BadReader)
    with pytest.raises(AdapterContractError, match="expected ConnectionProfile"):
        adapter_read_connection_profile("badreader", "prod")
