# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Plugin notifiers declare their own settings, validated per type."""

from __future__ import annotations

import pytest
from helpers import TESTS_DIR
from pydantic import BaseModel, ConfigDict, Field

from dataprune.core.config import DataPruneConfig, NotificationConfig
from dataprune.core.models import PipelineResult
from dataprune.notifiers import discovery as discovery_module
from dataprune.notifiers.builtins import get_notifier
from dataprune.notifiers.protocol import (
    _NOTIFIER_REGISTRY,
    NOTIFIER_API_VERSION,
    NOTIFIER_REGISTRY,
    BaseNotifier,
)


@pytest.fixture(autouse=True)
def _reset_discovery(monkeypatch):
    saved_registry = dict(NOTIFIER_REGISTRY)
    saved_discovered = discovery_module._DISCOVERED
    discovery_module._DISCOVERED = False
    yield
    _NOTIFIER_REGISTRY.clear()
    _NOTIFIER_REGISTRY.update(saved_registry)
    discovery_module._DISCOVERED = saved_discovered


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


def _stub_entry_points(monkeypatch, points):
    monkeypatch.setattr("dataprune.notifiers.discovery.entry_points", lambda group: list(points))


class _FileNotifierOptions(BaseModel):
    """Settings for the test file notifier."""

    model_config = ConfigDict(extra="forbid")

    path: str = Field(description="File the notification is appended to")


class _FileNotifier(BaseNotifier):
    def __init__(self, path: str, type_name: str) -> None:
        self.path = path
        self.type_name = type_name

    def notify(self, result: PipelineResult) -> str:
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(f"scan of {result.table}: {len(result.prunable)} prunable\n")
        return ""


def _file_factory(options: _FileNotifierOptions, type_name: str) -> BaseNotifier:
    return _FileNotifier(options.path, type_name)


def test_plugin_notifier_with_own_setting(monkeypatch):
    """A registered plugin type validates and receives its own setting."""
    _stub_entry_points(
        monkeypatch, [_FakeEntryPoint("file", target=(_file_factory, _FileNotifierOptions))]
    )
    notifier = get_notifier(NotificationConfig(type="file", path="/tmp/notes.txt"))
    assert isinstance(notifier, _FileNotifier)
    assert notifier.path == "/tmp/notes.txt"
    assert notifier.type_name == "file"
    config = DataPruneConfig.model_validate(
        {"notification": {"type": "file", "path": "/tmp/notes.txt"}}
    )
    assert config.notification.model_extra == {"path": "/tmp/notes.txt"}


def test_plugin_unknown_key_names_type_and_key(monkeypatch):
    """An unknown key for a plugin type is an error naming the type and the key."""
    _stub_entry_points(
        monkeypatch, [_FakeEntryPoint("file", target=(_file_factory, _FileNotifierOptions))]
    )
    with pytest.raises(ValueError) as caught:
        get_notifier(NotificationConfig(type="file", bogus="x"))
    assert "Unknown notification setting 'bogus' for type 'file'" in str(caught.value)


def test_plugin_bad_value_names_type_and_field(monkeypatch):
    """A bad value for a plugin setting is an error naming the type and the field."""
    _stub_entry_points(
        monkeypatch, [_FakeEntryPoint("file", target=(_file_factory, _FileNotifierOptions))]
    )
    with pytest.raises(ValueError) as caught:
        get_notifier(NotificationConfig(type="file", path=123))
    assert "Invalid notification settings for type 'file': path:" in str(caught.value)


def test_factory_without_model_takes_no_settings(monkeypatch):
    """A factory registered without a model accepts no settings at all."""
    _stub_entry_points(
        monkeypatch,
        [
            _FakeEntryPoint(
                "bare", target=lambda options, type_name: _FileNotifier("/tmp/x", type_name)
            )
        ],
    )
    with pytest.raises(ValueError) as caught:
        get_notifier(NotificationConfig(type="bare", path="/tmp/x"))
    assert "Unknown notification setting 'path' for type 'bare'" in str(caught.value)
    assert isinstance(get_notifier(NotificationConfig(type="bare")), _FileNotifier)


def test_entry_point_pair_supplies_options_model(monkeypatch):
    """An entry point resolving to a (factory, options model) pair registers both."""
    _stub_entry_points(
        monkeypatch, [_FakeEntryPoint("file", target=(_file_factory, _FileNotifierOptions))]
    )
    notifier = get_notifier(NotificationConfig(type="file", path="/tmp/notes.txt"))
    assert isinstance(notifier, _FileNotifier)
    assert notifier.path == "/tmp/notes.txt"


def test_moved_key_hint_names_where_it_lives():
    """A key that moved to another type's model hints where it lives now."""
    with pytest.raises(ValueError) as caught:
        get_notifier(NotificationConfig(type="stdout", webhook_url_env="X"))
    assert (
        "Unknown notification setting 'webhook_url_env' for type 'stdout' "
        "(applies only to slack and gchat)" in str(caught.value)
    )
    with pytest.raises(ValueError) as caught:
        get_notifier(NotificationConfig(type="slack", gchat_action_url_base="https://x"))
    assert (
        "Unknown notification setting 'gchat_action_url_base' for type 'slack' "
        "(applies only to gchat)" in str(caught.value)
    )


def test_mistyped_key_hint_suggests_the_field():
    """A mistyped key suggests the field it resembles."""
    with pytest.raises(ValueError) as caught:
        get_notifier(NotificationConfig(type="slack", webhok_url_env="X"))
    assert "Did you mean 'webhook_url_env'?" in str(caught.value)


def test_alias_key_is_accepted(monkeypatch):
    """A key matching a field alias validates, and the factory sees the field name."""

    class _AliasOptions(BaseModel):
        model_config = ConfigDict(extra="forbid")
        api_key_env: str = Field(alias="apiKeyEnv", description="Env var naming the key")

    seen: dict = {}

    def _alias_factory(options: _AliasOptions, type_name: str) -> BaseNotifier:
        seen["value"] = options.api_key_env
        return _FileNotifier("/tmp/x", type_name)

    _stub_entry_points(
        monkeypatch, [_FakeEntryPoint("alias", target=(_alias_factory, _AliasOptions))]
    )
    assert isinstance(
        get_notifier(NotificationConfig(type="alias", apiKeyEnv="MY_KEY_ENV")), _FileNotifier
    )
    assert seen["value"] == "MY_KEY_ENV"


def test_get_notifier_revalidates_mutated_settings(monkeypatch):
    """Mutating settings after parsing still fails at build time (re-validation)."""
    _stub_entry_points(
        monkeypatch, [_FakeEntryPoint("file", target=(_file_factory, _FileNotifierOptions))]
    )
    config = NotificationConfig(type="file", path="/tmp/notes.txt")
    config.__pydantic_extra__["path"] = 123
    with pytest.raises(ValueError) as caught:
        get_notifier(config)
    assert "Invalid notification settings for type 'file': path:" in str(caught.value)


def test_typo_on_default_extra_model_is_rejected(monkeypatch):
    """A model with pydantic's default extra (ignore) still rejects typos."""

    class _LooseOptions(BaseModel):
        retries: int = Field(default=1, description="Retries")

    def _loose_factory(options: _LooseOptions, type_name: str) -> BaseNotifier:
        return _FileNotifier("/tmp/x", type_name)

    _stub_entry_points(
        monkeypatch, [_FakeEntryPoint("loose", target=(_loose_factory, _LooseOptions))]
    )
    with pytest.raises(ValueError) as caught:
        get_notifier(NotificationConfig(type="loose", retires=5))
    assert "Unknown notification setting 'retires' for type 'loose'" in str(caught.value)
    assert "Did you mean 'retries'?" in str(caught.value)


def test_entry_point_bad_pair_is_skipped(monkeypatch):
    """An entry point resolving to a malformed pair is skipped, never a crash."""
    _stub_entry_points(monkeypatch, [_FakeEntryPoint("file", target=(_file_factory, str))])
    with (
        pytest.warns(UserWarning, match="not a callable factory"),
        pytest.raises(ValueError, match="Unknown notification type 'file'"),
    ):
        get_notifier(NotificationConfig(type="file", path="/tmp/notes.txt"))


def test_plugin_notifier_setting_through_cli(monkeypatch, tmp_path, cli_runner):
    """A plugin file notifier receives its path setting through a CLI scan."""
    from dataprune.cli.app import cli

    notes = tmp_path / "notes.txt"
    _stub_entry_points(
        monkeypatch, [_FakeEntryPoint("file", target=(_file_factory, _FileNotifierOptions))]
    )
    monkeypatch.setenv("DATAPRUNE_ACTOR", "plugin_tester")
    monkeypatch.chdir(tmp_path)
    example = (TESTS_DIR.parent / "dataprune.yml.example").read_text()
    config_text = example.replace(
        "notification:\n"
        "  type: stdout          # stdout, slack, gchat, or a registered plugin type\n"
        "  # type-specific settings go here: webhook_url_env for slack/gchat\n",
        f"notification:\n  type: file\n  path: {notes}\n",
    )
    assert config_text != example
    cfg = tmp_path / "dataprune.yml"
    cfg.write_text(config_text)
    result = cli_runner.invoke(
        cli, ["scan", "--config", str(cfg), "--store", str(tmp_path / "rec.db")]
    )
    assert result.exit_code == 0, result.output
    assert "scan of synthetic_wide_table:" in notes.read_text()
