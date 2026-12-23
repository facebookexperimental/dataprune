# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Notifier registry: built-ins register, lookup resolves, errors list types."""

from __future__ import annotations

import sys
from typing import get_type_hints
from unittest.mock import MagicMock

import pytest

from dataprune.core.config import NotificationConfig
from dataprune.core.models import PipelineResult
from dataprune.notifiers import discovery as discovery_module
from dataprune.notifiers.builtins import (
    GChatNotifier,
    SlackNotifier,
    StdoutNotifier,
    get_notifier,
)
from dataprune.notifiers.protocol import (
    _NOTIFIER_REGISTRY,
    NOTIFIER_API_VERSION,
    NOTIFIER_REGISTRY,
    BaseNotifier,
    NotifierApiVersionError,
    _register_notifier,
    normalized_notifier_api_version,
)


class _FakeEntryPoint:
    def __init__(self, name, target=None, error=None):
        self.name = name
        self._target = target
        self._error = error

    def load(self):
        if self._error is not None:
            raise self._error
        # Stubs stand in for current plugins, which declare the version.
        target = self._target
        if isinstance(target, tuple) and target and callable(target[0]):
            target[0].notifier_api_version = NOTIFIER_API_VERSION
        elif callable(target):
            target.notifier_api_version = NOTIFIER_API_VERSION
        return target


@pytest.fixture(autouse=True)
def _reset_discovery():
    saved_registry = dict(NOTIFIER_REGISTRY)
    saved_discovered = discovery_module._DISCOVERED
    discovery_module._DISCOVERED = False
    yield
    _NOTIFIER_REGISTRY.clear()
    _NOTIFIER_REGISTRY.update(saved_registry)
    discovery_module._DISCOVERED = saved_discovered


def _stub_entry_points(monkeypatch, points):
    monkeypatch.setattr("dataprune.notifiers.discovery.entry_points", lambda group: list(points))


def test_builtin_types_resolve() -> None:
    assert isinstance(get_notifier(NotificationConfig(type="stdout")), StdoutNotifier)
    with pytest.raises(ValueError, match="webhook_url_env"):
        get_notifier(NotificationConfig(type="slack"))
    with pytest.raises(ValueError, match="webhook_url_env"):
        get_notifier(NotificationConfig(type="gchat"))
    with pytest.raises(ValueError, match="Unknown notification type 'email'"):
        get_notifier(NotificationConfig(type="email"))


def test_unknown_type_error_lists_registered_types() -> None:
    with pytest.raises(ValueError) as exc:
        get_notifier(NotificationConfig(type="nope"))
    assert "Unknown notification type 'nope'" in str(exc.value)
    assert "Valid types: ['stdout', 'slack', 'gchat']" in str(exc.value)


def test_type_lookup_is_case_insensitive() -> None:
    with pytest.raises(ValueError) as exc:
        get_notifier(NotificationConfig(type=" SlAcK "))
    assert "Unknown" not in str(exc.value)
    assert "webhook_url_env" in str(exc.value)


def test_notifier_registry_is_read_only() -> None:
    """Writing into the public registry view fails; it cannot win a name."""
    with pytest.raises(TypeError):
        NOTIFIER_REGISTRY["file"] = None
    with pytest.raises(AttributeError):
        NOTIFIER_REGISTRY.clear()


def test_entry_point_registers_custom_type(monkeypatch) -> None:
    def factory(options, type_name) -> BaseNotifier:
        return StdoutNotifier()

    _stub_entry_points(monkeypatch, [_FakeEntryPoint("custom", target=factory)])
    assert isinstance(get_notifier(NotificationConfig(type="custom")), StdoutNotifier)


def test_entry_point_name_is_normalized(monkeypatch) -> None:
    def factory(options, type_name) -> BaseNotifier:
        return StdoutNotifier()

    _stub_entry_points(monkeypatch, [_FakeEntryPoint(" Custom ", target=factory)])
    assert isinstance(get_notifier(NotificationConfig(type="CUSTOM")), StdoutNotifier)


def test_registration_rejects_non_model_options() -> None:
    """An options model that is not a model class is a type error."""

    def factory(options, type_name) -> BaseNotifier:
        return StdoutNotifier()

    with pytest.raises(TypeError, match="must be a model class"):
        _register_notifier("bad-model", factory, "not-a-model")
    with pytest.raises(TypeError, match="must be a model class"):
        _register_notifier("bad-model", factory, 123)
    with pytest.raises(TypeError, match="must be a model class"):
        _register_notifier("bad-model", factory, object)


def test_registration_rejects_bad_name_and_factory() -> None:
    def factory(options, type_name) -> BaseNotifier:
        return StdoutNotifier()

    with pytest.raises(ValueError, match="must not be blank"):
        _register_notifier("   ", factory)
    with pytest.raises(TypeError, match="must be a string"):
        _register_notifier(123, factory)
    with pytest.raises(TypeError, match="must be callable"):
        _register_notifier("bad", "not-a-factory")


def test_registered_factories_build_the_builtin_classes(monkeypatch) -> None:
    monkeypatch.setenv("DATAPRUNE_SLACK_WEBHOOK_URL", "https://hooks.example/x")
    monkeypatch.setenv("DATAPRUNE_GCHAT_WEBHOOK_URL", "https://hooks.example/y")
    monkeypatch.setitem(sys.modules, "requests", MagicMock())
    slack = get_notifier(
        NotificationConfig(type="slack", webhook_url_env="DATAPRUNE_SLACK_WEBHOOK_URL")
    )
    assert isinstance(slack, SlackNotifier)
    gchat = get_notifier(
        NotificationConfig(type="gchat", webhook_url_env="DATAPRUNE_GCHAT_WEBHOOK_URL")
    )
    assert isinstance(gchat, GChatNotifier)


def test_registration_refuses_missing_or_wrong_version() -> None:
    """A factory must declare the current version: missing, bool, float, or wrong int fails."""

    def factory(options, type_name) -> BaseNotifier:
        return StdoutNotifier()

    for declared in (None, True, 1.0, 0, 2):
        if declared is not None:
            factory.notifier_api_version = declared
        with pytest.raises(NotifierApiVersionError) as caught:
            _register_notifier("stale", factory)
        assert str(caught.value) == (
            f"Notifier 'stale' declares notifier_api_version={declared!r}, expected 1"
        )
        assert "stale" not in NOTIFIER_REGISTRY
        if declared is not None:
            del factory.notifier_api_version


def test_registration_accepts_declared_version() -> None:
    def factory(options, type_name) -> BaseNotifier:
        return StdoutNotifier()

    factory.notifier_api_version = NOTIFIER_API_VERSION
    _register_notifier("current", factory)
    assert NOTIFIER_REGISTRY["current"].factory is factory


def test_builtin_factories_declare_the_version() -> None:
    for name in ("stdout", "slack", "gchat"):
        assert normalized_notifier_api_version(NOTIFIER_REGISTRY[name].factory) == 1


def test_notify_input_type_is_a_read_only_result() -> None:
    """The listed input type: notify takes PipelineResult, documented read-only."""
    hints = get_type_hints(BaseNotifier.notify)
    assert hints["result"] is PipelineResult
    assert "read-only" in BaseNotifier.notify.__doc__


def test_notifier_version_error_parents() -> None:
    """The notifier version error shares the product base, not ValueError."""
    from dataprune.errors import DataPruneError

    assert issubclass(NotifierApiVersionError, DataPruneError)
    assert not issubclass(NotifierApiVersionError, ValueError)
