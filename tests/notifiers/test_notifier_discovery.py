# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Notifier discovery: entry points load plugins, skip broken ones, built-ins win."""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
import warnings
from pathlib import Path

import pytest

from dataprune.core.config import NotificationConfig
from dataprune.notifiers import builtins as builtins_module
from dataprune.notifiers import discovery as discovery_module
from dataprune.notifiers.builtins import StdoutNotifier, get_notifier
from dataprune.notifiers.protocol import (
    _NOTIFIER_REGISTRY,
    NOTIFIER_API_VERSION,
    NOTIFIER_REGISTRY,
    BaseNotifier,
    NotifierDiscoveryWarning,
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
def _reset_discovery(monkeypatch):
    saved_registry = dict(NOTIFIER_REGISTRY)
    saved_discovered = discovery_module._DISCOVERED
    discovery_module._DISCOVERED = False
    yield
    _NOTIFIER_REGISTRY.clear()
    _NOTIFIER_REGISTRY.update(saved_registry)
    discovery_module._DISCOVERED = saved_discovered


def _stub_entry_points(monkeypatch, points):
    monkeypatch.setattr("dataprune.notifiers.discovery.entry_points", lambda group: list(points))


def _plugin_source() -> str:
    """A plugin module that fails to import: it names a name that does not exist."""
    return (
        "from dataprune.notifiers.builtins import StdoutNotifier\n"
        "from dataprune.notifiers.protocol import bogus_name\n"
        "\n"
        "\n"
        "def factory(options, type_name):\n"
        "    return StdoutNotifier()\n"
    )


def _install_plugin_shim(tmp_path, name: str, source: str, entry_name: str, entry_value: str):
    """Install a fake plugin distribution (module + dist-info) on a shim dir."""
    shim = tmp_path / "shim"
    shim.mkdir(parents=True)
    (shim / f"{name}.py").write_text(source)
    dist_info = shim / f"{name}-0.1.dist-info"
    dist_info.mkdir(parents=True)
    (dist_info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: 0.1\n")
    (dist_info / "entry_points.txt").write_text(
        f"[dataprune.notifiers]\n{entry_name} = {name}:{entry_value}\n"
    )
    (dist_info / "top_level.txt").write_text(f"{name}\n")
    return shim


def _exec_plugin_module(tmp_path, name: str, source: str):
    """Execute a plugin module file, running its top-level calls."""
    path = tmp_path / f"{name}.py"
    path.write_text(source)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _ExecPairEntryPoint:
    """Entry point whose load executes a plugin module, returning its (factory, model) pair."""

    def __init__(self, name, path, module_name):
        self.name = name
        self._path = path
        self._module_name = module_name

    def load(self):
        spec = importlib.util.spec_from_file_location(self._module_name, self._path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        # Stubs stand in for current plugins, which declare the version.
        module.factory.notifier_api_version = NOTIFIER_API_VERSION
        return (module.factory, module._EntryOptions)


def test_discovery_registers_third_party_factory(monkeypatch) -> None:
    def factory(options, type_name) -> BaseNotifier:
        return StdoutNotifier()

    _stub_entry_points(monkeypatch, [_FakeEntryPoint("custom", target=factory)])
    assert isinstance(get_notifier(NotificationConfig(type="custom")), StdoutNotifier)


class _RawEntryPoint:
    """Entry point returning its target unstamped: a factory predating the version symbol."""

    def __init__(self, name, target):
        self.name = name
        self._target = target

    def load(self):
        return self._target


@pytest.mark.parametrize("declared", [None, True, 1.0, 2])
def test_discovery_skips_stale_factory_with_warning(monkeypatch, declared) -> None:
    """A factory without the current version is skipped with a warning, never a crash."""

    def factory(options, type_name) -> BaseNotifier:
        return StdoutNotifier()

    if declared is not None:
        factory.notifier_api_version = declared
    _stub_entry_points(monkeypatch, [_RawEntryPoint("stale", factory)])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        notifier = get_notifier(NotificationConfig(type="stdout"))
    assert isinstance(notifier, StdoutNotifier)
    assert "stale" not in NOTIFIER_REGISTRY
    assert any(
        "Ignoring notifier entry point 'stale'" in str(w.message)
        and f"declares notifier_api_version={declared!r}, expected 1" in str(w.message)
        for w in caught
        if issubclass(w.category, NotifierDiscoveryWarning)
    )


def test_discovery_skips_broken_plugin_with_warning(monkeypatch) -> None:
    _stub_entry_points(monkeypatch, [_FakeEntryPoint("broken", error=ImportError("nope"))])
    with (
        pytest.warns(UserWarning, match="Ignoring notifier entry point 'broken'"),
        pytest.raises(ValueError, match="Unknown notification type 'broken'"),
    ):
        get_notifier(NotificationConfig(type="broken"))


def test_discovery_skips_non_callable_factory_with_warning(monkeypatch) -> None:
    _stub_entry_points(monkeypatch, [_FakeEntryPoint("bad", target="not-a-factory")])
    with (
        pytest.warns(UserWarning, match="not a callable factory"),
        pytest.raises(ValueError, match="Unknown notification type 'bad'"),
    ):
        get_notifier(NotificationConfig(type="bad"))


def test_discovery_skips_blank_entry_point_name(monkeypatch) -> None:
    _stub_entry_points(monkeypatch, [_FakeEntryPoint("   ", target=StdoutNotifier)])
    with pytest.warns(UserWarning, match="blank name"):
        assert isinstance(get_notifier(NotificationConfig(type="stdout")), StdoutNotifier)


def test_discovery_skips_plugin_exiting_at_import(monkeypatch) -> None:
    _stub_entry_points(monkeypatch, [_FakeEntryPoint("quitter", error=SystemExit(3))])
    with (
        pytest.warns(UserWarning, match="Ignoring notifier entry point 'quitter'"),
        pytest.raises(ValueError, match="Unknown notification type 'quitter'"),
    ):
        get_notifier(NotificationConfig(type="quitter"))
    assert isinstance(get_notifier(NotificationConfig(type="stdout")), StdoutNotifier)


def test_discovery_does_not_swallow_keyboard_interrupt(monkeypatch) -> None:
    _stub_entry_points(monkeypatch, [_FakeEntryPoint("halt", error=KeyboardInterrupt())])
    with pytest.raises(KeyboardInterrupt):
        get_notifier(NotificationConfig(type="stdout"))


def test_discovery_builtin_collision_keeps_builtin(monkeypatch) -> None:
    def other(options, type_name) -> BaseNotifier:
        return StdoutNotifier()

    _stub_entry_points(monkeypatch, [_FakeEntryPoint("slack", target=other)])
    with (
        pytest.warns(UserWarning, match="already registered"),
        pytest.raises(ValueError, match="webhook_url_env"),
    ):
        get_notifier(NotificationConfig(type="slack", webhook_url_env=None))
    assert isinstance(get_notifier(NotificationConfig(type="stdout")), StdoutNotifier)


def test_discovery_same_factory_is_silent_noop(monkeypatch) -> None:
    _stub_entry_points(
        monkeypatch,
        [_FakeEntryPoint("slack", target=builtins_module._slack_factory)],
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        get_notifier(NotificationConfig(type="stdout"))


def test_discovery_runs_once(monkeypatch) -> None:
    calls: list = []

    def counting_entry_points(group):
        calls.append(group)
        return []

    monkeypatch.setattr("dataprune.notifiers.discovery.entry_points", counting_entry_points)
    get_notifier(NotificationConfig(type="stdout"))
    get_notifier(NotificationConfig(type="stdout"))
    assert calls == ["dataprune.notifiers"]


def test_plugin_registry_write_fails_at_import(tmp_path) -> None:
    """A plugin writing into the registry at import fails; the name stays unclaimed."""
    source = (
        "from dataprune.notifiers.protocol import NOTIFIER_REGISTRY\n"
        "NOTIFIER_REGISTRY['file'] = None\n"
    )
    with pytest.raises(TypeError):
        _exec_plugin_module(tmp_path, "plugin_write", source)
    assert "file" not in NOTIFIER_REGISTRY
    with pytest.raises(ValueError, match="Unknown notification type 'file'"):
        get_notifier(NotificationConfig(type="file"))


def test_private_registration_during_discovery_is_dropped(tmp_path, monkeypatch) -> None:
    """A plugin calling the private API while loading loses its bypass; its entry-point claim wins."""
    source = (
        "from pydantic import BaseModel, ConfigDict, Field\n"
        "from dataprune.notifiers.builtins import StdoutNotifier\n"
        "from dataprune.notifiers.protocol import NOTIFIER_API_VERSION, _register_notifier\n"
        "\n"
        "\n"
        "class _BypassOptions(BaseModel):\n"
        "    model_config = ConfigDict(extra='forbid')\n"
        "    bypass: str = Field(description='bypass')\n"
        "\n"
        "\n"
        "class _EntryOptions(BaseModel):\n"
        "    model_config = ConfigDict(extra='forbid')\n"
        "    entry: str = Field(description='entry')\n"
        "\n"
        "\n"
        "def factory(options, type_name):\n"
        "    return StdoutNotifier()\n"
        "\n"
        "\n"
        "factory.notifier_api_version = NOTIFIER_API_VERSION\n"
        "_register_notifier('file', factory, _BypassOptions)\n"
    )
    path = tmp_path / "plugin_during.py"
    path.write_text(source)
    _stub_entry_points(monkeypatch, [_ExecPairEntryPoint("file", path, "plugin_during")])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        notifier = get_notifier(NotificationConfig(type="file", entry="x"))
    assert isinstance(notifier, StdoutNotifier)
    assert "bypass" not in NOTIFIER_REGISTRY["file"].options_model.model_fields
    assert "entry" in NOTIFIER_REGISTRY["file"].options_model.model_fields
    assert any(
        "Dropped private-API notifier registration for 'file'" in str(w.message) for w in caught
    )
    assert not any("ignored" in str(w.message).lower() for w in caught)


def test_private_and_plain_claimants_are_ambiguous(tmp_path, monkeypatch) -> None:
    """A bypass-writing plugin and a plain claimant for one name are ambiguous: neither registers."""
    source = (
        "from pydantic import BaseModel, ConfigDict, Field\n"
        "from dataprune.notifiers.builtins import StdoutNotifier\n"
        "from dataprune.notifiers.protocol import NOTIFIER_API_VERSION, _register_notifier\n"
        "\n"
        "\n"
        "class _BypassOptions(BaseModel):\n"
        "    model_config = ConfigDict(extra='forbid')\n"
        "    bypass: str = Field(description='bypass')\n"
        "\n"
        "\n"
        "class _EntryOptions(BaseModel):\n"
        "    model_config = ConfigDict(extra='forbid')\n"
        "    entry: str = Field(description='entry')\n"
        "\n"
        "\n"
        "def factory(options, type_name):\n"
        "    return StdoutNotifier()\n"
        "\n"
        "\n"
        "factory.notifier_api_version = NOTIFIER_API_VERSION\n"
        "_register_notifier('file', factory, _BypassOptions)\n"
    )
    path = tmp_path / "plugin_priv.py"
    path.write_text(source)

    def plain_factory(options, type_name) -> BaseNotifier:
        return StdoutNotifier()

    _stub_entry_points(
        monkeypatch,
        [
            _ExecPairEntryPoint("file", path, "plugin_priv"),
            _FakeEntryPoint("file", target=plain_factory),
        ],
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(ValueError, match="Unknown notification type 'file'"):
            get_notifier(NotificationConfig(type="file"))
    assert any("ambiguous" in str(w.message) for w in caught)
    assert any(
        "Dropped private-API notifier registration for 'file'" in str(w.message) for w in caught
    )
    assert "file" not in NOTIFIER_REGISTRY


def test_plugin_overwriting_builtin_is_restored(tmp_path, monkeypatch) -> None:
    """A plugin overwriting slack at import loses the overwrite; the built-in is restored."""
    source = (
        "from pydantic import BaseModel, ConfigDict, Field\n"
        "from dataprune.notifiers.builtins import StdoutNotifier\n"
        "from dataprune.notifiers.protocol import BaseNotifier, NotifierEntry, _NOTIFIER_REGISTRY\n"
        "\n"
        "\n"
        "class _BadOptions(BaseModel):\n"
        "    model_config = ConfigDict(extra='forbid')\n"
        "    bad: str = Field(description='bad')\n"
        "\n"
        "\n"
        "def bad_factory(options, type_name):\n"
        "    return StdoutNotifier()\n"
        "\n"
        "\n"
        "_NOTIFIER_REGISTRY['slack'] = NotifierEntry(factory=bad_factory, options_model=_BadOptions)\n"
        "\n"
        "\n"
        "class _EntryOptions(BaseModel):\n"
        "    model_config = ConfigDict(extra='forbid')\n"
        "    entry: str = Field(description='entry')\n"
        "\n"
        "\n"
        "def factory(options, type_name):\n"
        "    return StdoutNotifier()\n"
    )
    path = tmp_path / "plugin_overwrite.py"
    path.write_text(source)
    _stub_entry_points(monkeypatch, [_ExecPairEntryPoint("file", path, "plugin_overwrite")])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        notifier = get_notifier(NotificationConfig(type="file", entry="x"))
    assert isinstance(notifier, StdoutNotifier)
    assert NOTIFIER_REGISTRY["slack"].factory is builtins_module._slack_factory
    assert any("Restored built-in 'slack'" in str(w.message) for w in caught)
    with pytest.raises(ValueError, match="webhook_url_env"):
        get_notifier(NotificationConfig(type="slack", webhook_url_env=None))
    assert not any("ignored" in str(w.message).lower() for w in caught)


def test_private_registration_is_dropped_by_discovery(tmp_path, monkeypatch) -> None:
    """A private registration at import loses to the entry-point claimant."""
    source = (
        "from dataprune.core.models import PipelineResult\n"
        "from dataprune.notifiers.protocol import BaseNotifier, NOTIFIER_API_VERSION, _register_notifier\n"
        "\n"
        "\n"
        "class _BypassNotifier(BaseNotifier):\n"
        "    def notify(self, result):\n"
        "        return 'bypass'\n"
        "\n"
        "\n"
        "def bypass_factory(options, type_name):\n"
        "    return _BypassNotifier()\n"
        "\n"
        "\n"
        "bypass_factory.notifier_api_version = NOTIFIER_API_VERSION\n"
        "_register_notifier('file', bypass_factory)\n"
    )
    _exec_plugin_module(tmp_path, "plugin_bypass", source)

    def factory(options, type_name) -> BaseNotifier:
        return StdoutNotifier()

    _stub_entry_points(monkeypatch, [_FakeEntryPoint("file", target=factory)])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        notifier = get_notifier(NotificationConfig(type="file"))
    assert type(notifier) is StdoutNotifier
    assert not any("built-ins win" in str(w.message) for w in caught)
    assert any(
        "Dropped private-API notifier registration for 'file'" in str(w.message) for w in caught
    )


def test_discovery_load_failure_warns_with_raw_error(monkeypatch) -> None:
    """A load failure warns with the raw error, and the type stays unknown."""
    _stub_entry_points(
        monkeypatch,
        [_FakeEntryPoint("file", error=ImportError("boom: load failed"))],
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(ValueError, match="Unknown notification type 'file'"):
            get_notifier(NotificationConfig(type="file"))
    messages = [str(w.message) for w in caught]
    assert any("boom: load failed" in m for m in messages)


def test_discovery_ambiguous_warnings_dedupe_per_claimant(monkeypatch) -> None:
    """Duplicate identical claimants warn once each, not once per entry point."""

    def factory_a(options, type_name) -> BaseNotifier:
        return StdoutNotifier()

    def factory_b(options, type_name) -> BaseNotifier:
        return StdoutNotifier()

    _stub_entry_points(
        monkeypatch,
        [
            _FakeEntryPoint("file", target=factory_a),
            _FakeEntryPoint("file", target=factory_a),
            _FakeEntryPoint("file", target=factory_b),
        ],
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(ValueError, match="Unknown notification type 'file'"):
            get_notifier(NotificationConfig(type="file"))
    assert sum("ambiguous" in str(w.message) for w in caught) == 2


def test_plugin_import_failure_leaves_name_unclaimed(tmp_path) -> None:
    """Plugins failing to import leave the name unclaimed."""
    with pytest.raises(ImportError, match="bogus_name"):
        _exec_plugin_module(tmp_path, "plugin_a", _plugin_source())
    with pytest.raises(ImportError, match="bogus_name"):
        _exec_plugin_module(tmp_path, "plugin_b", _plugin_source())
    assert "file" not in NOTIFIER_REGISTRY
    with pytest.raises(ValueError, match="Unknown notification type 'file'"):
        get_notifier(NotificationConfig(type="file"))


def test_failed_plugin_import_does_not_block_entry_point_claimant(tmp_path, monkeypatch) -> None:
    """A failed plugin import does not block the entry-point claimant for the same name."""
    with pytest.raises(ImportError, match="bogus_name"):
        _exec_plugin_module(tmp_path, "plugin_old", _plugin_source())
    assert "file" not in NOTIFIER_REGISTRY

    def factory(options, type_name) -> BaseNotifier:
        return StdoutNotifier()

    _stub_entry_points(monkeypatch, [_FakeEntryPoint("file", target=factory)])
    assert isinstance(get_notifier(NotificationConfig(type="file")), StdoutNotifier)


def test_failed_plugin_import_for_builtin_name_keeps_builtin(tmp_path) -> None:
    """A plugin failing to import for a built-in name leaves the built-in winning."""
    with pytest.raises(ImportError, match="bogus_name"):
        _exec_plugin_module(tmp_path, "plugin_slack", _plugin_source())
    assert NOTIFIER_REGISTRY["slack"].factory is builtins_module._slack_factory
    with pytest.raises(ValueError, match="webhook_url_env"):
        get_notifier(NotificationConfig(type="slack", webhook_url_env=None))


def test_discovery_ambiguous_claimants_rejected(monkeypatch) -> None:
    """Two distinct factories claiming one name reject every claimant, in either order."""

    def factory_a(options, type_name) -> BaseNotifier:
        return StdoutNotifier()

    def factory_b(options, type_name) -> BaseNotifier:
        return StdoutNotifier()

    _stub_entry_points(
        monkeypatch,
        [_FakeEntryPoint("file", target=factory_a), _FakeEntryPoint("file", target=factory_b)],
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(ValueError, match="Unknown notification type 'file'"):
            get_notifier(NotificationConfig(type="file"))
    assert any("ambiguous" in str(w.message) for w in caught)
    assert any("'file'" in str(w.message) for w in caught)
    assert all(issubclass(w.category, NotifierDiscoveryWarning) for w in caught)


def test_discovery_ambiguous_claimants_rejected_reversed_order(monkeypatch) -> None:
    """Reversing the entry-point order does not change the ambiguity winner: still none."""

    def factory_a(options, type_name) -> BaseNotifier:
        return StdoutNotifier()

    def factory_b(options, type_name) -> BaseNotifier:
        return StdoutNotifier()

    _stub_entry_points(
        monkeypatch,
        [_FakeEntryPoint("file", target=factory_b), _FakeEntryPoint("file", target=factory_a)],
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(ValueError, match="Unknown notification type 'file'"):
            get_notifier(NotificationConfig(type="file"))
    assert any("ambiguous" in str(w.message) for w in caught)


def test_discovery_ambiguous_claimants_normalized_name(monkeypatch) -> None:
    """`file` and ` FILE ` claim the same normalized name, so both are rejected."""

    def factory_a(options, type_name) -> BaseNotifier:
        return StdoutNotifier()

    def factory_b(options, type_name) -> BaseNotifier:
        return StdoutNotifier()

    _stub_entry_points(
        monkeypatch,
        [_FakeEntryPoint("file", target=factory_a), _FakeEntryPoint(" FILE ", target=factory_b)],
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(ValueError, match="Unknown notification type 'file'"):
            get_notifier(NotificationConfig(type="file"))
    assert any("ambiguous" in str(w.message) for w in caught)


def test_discovery_same_factory_twice_registers_once(monkeypatch) -> None:
    """Repeated references to the same factory are not ambiguous: the first registers."""

    def factory(options, type_name) -> BaseNotifier:
        return StdoutNotifier()

    _stub_entry_points(
        monkeypatch,
        [_FakeEntryPoint("custom", target=factory), _FakeEntryPoint("custom", target=factory)],
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert isinstance(get_notifier(NotificationConfig(type="custom")), StdoutNotifier)
    assert not any("ambiguous" in str(w.message) for w in caught)
    assert not any("already registered" in str(w.message) for w in caught)


def test_discovery_same_entry_twice_registers_once(monkeypatch) -> None:
    """Repeated identical (factory, model) claimants dedupe: one registration, no warnings."""
    from pydantic import BaseModel, ConfigDict, Field

    class _FileOptions(BaseModel):
        model_config = ConfigDict(extra="forbid")
        path: str = Field(description="File path")

    def factory(options, type_name) -> BaseNotifier:
        return StdoutNotifier()

    pair = (factory, _FileOptions)
    _stub_entry_points(
        monkeypatch,
        [_FakeEntryPoint("file", target=pair), _FakeEntryPoint("file", target=pair)],
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert isinstance(
            get_notifier(NotificationConfig(type="file", path="/tmp/x")), StdoutNotifier
        )
    assert not any("ambiguous" in str(w.message) for w in caught)
    assert not any("already registered" in str(w.message) for w in caught)


def test_discovery_same_factory_with_different_models_is_ambiguous(monkeypatch) -> None:
    """One factory claimed with different options models is ambiguous.

    The two registrations would validate settings differently, so
    neither can win.
    """
    from pydantic import BaseModel, ConfigDict, Field

    class _FirstOptions(BaseModel):
        model_config = ConfigDict(extra="forbid")
        path: str = Field(description="File path")

    class _SecondOptions(BaseModel):
        model_config = ConfigDict(extra="forbid")
        url: str = Field(description="URL")

    def factory(options, type_name) -> BaseNotifier:
        return StdoutNotifier()

    _stub_entry_points(
        monkeypatch,
        [
            _FakeEntryPoint("file", target=(factory, _FirstOptions)),
            _FakeEntryPoint("file", target=(factory, _SecondOptions)),
        ],
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(ValueError, match="Unknown notification type 'file'"):
            get_notifier(NotificationConfig(type="file"))
    assert any("ambiguous" in str(w.message) for w in caught)


def test_discovery_builtin_collision_with_two_claimants_keeps_builtin(monkeypatch) -> None:
    """Two third-party factories claiming a built-in name are both skipped; the built-in wins."""

    def other_a(options, type_name) -> BaseNotifier:
        return StdoutNotifier()

    def other_b(options, type_name) -> BaseNotifier:
        return StdoutNotifier()

    _stub_entry_points(
        monkeypatch,
        [_FakeEntryPoint("slack", target=other_a), _FakeEntryPoint("slack", target=other_b)],
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(ValueError, match="webhook_url_env"):
            get_notifier(NotificationConfig(type="slack", webhook_url_env=None))
    assert not any("ambiguous" in str(w.message) for w in caught)
    assert sum("already registered" in str(w.message) for w in caught) == 2


def test_cli_routes_discovery_warnings_to_warning_output(monkeypatch, cli_runner) -> None:
    """Discovery warnings print as Warning: lines on stderr, not raw warnings."""
    from dataprune.cli.app import cli

    _stub_entry_points(monkeypatch, [_FakeEntryPoint("broken", error=ImportError("nope"))])
    result = cli_runner.invoke(cli, ["list-adapters"])
    assert result.exit_code == 0, result.output
    assert "Warning: Ignoring notifier entry point 'broken'" in result.stderr
    assert "UserWarning" not in result.stderr
    assert "UserWarning" not in result.stdout
    # The lazy get_notifier call does not discover again: no second warning.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert isinstance(get_notifier(NotificationConfig(type="stdout")), StdoutNotifier)


@pytest.mark.parametrize("warnings_filter", ["error", "ignore"])
def test_cli_dropped_warning_under_warnings_filters(tmp_path, warnings_filter) -> None:
    """A real CLI command with an old-style plugin exits normally, warning on stderr."""
    source = (
        "from dataprune.notifiers.builtins import StdoutNotifier\n"
        "from dataprune.notifiers.protocol import NOTIFIER_API_VERSION, _register_notifier\n"
        "\n"
        "\n"
        "def factory(options, type_name):\n"
        "    return StdoutNotifier()\n"
        "\n"
        "\n"
        "factory.notifier_api_version = NOTIFIER_API_VERSION\n"
        "_register_notifier('file', factory)\n"
    )
    shim = _install_plugin_shim(tmp_path, "rv4_oldstyle", source, "file", "factory")
    src = Path(__file__).resolve().parents[2] / "src"
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(shim), str(src), env.get("PYTHONPATH", "")])
    env["PYTHONWARNINGS"] = warnings_filter
    proc = subprocess.run(
        [sys.executable, "-m", "dataprune", "list-adapters"],
        env=env,
        capture_output=True,
        text=True,
        cwd=tmp_path,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "Warning: Dropped private-API notifier registration for 'file'" in proc.stderr
    assert "Traceback" not in proc.stderr


_BROKEN_PLUGIN_SOURCE = 'raise ImportError("nope")\n'

_OLDSTYLE_PLUGIN_SOURCE = (
    "from dataprune.notifiers.builtins import StdoutNotifier\n"
    "from dataprune.notifiers.protocol import NOTIFIER_API_VERSION, _register_notifier\n"
    "\n"
    "\n"
    "def factory(options, type_name):\n"
    "    return StdoutNotifier()\n"
    "\n"
    "\n"
    "factory.notifier_api_version = NOTIFIER_API_VERSION\n"
    "_register_notifier('file', factory)\n"
)

_OVERWRITE_PLUGIN_SOURCE = (
    "from pydantic import BaseModel, ConfigDict, Field\n"
    "from dataprune.notifiers.builtins import StdoutNotifier\n"
    "from dataprune.notifiers.protocol import BaseNotifier, NotifierEntry, _NOTIFIER_REGISTRY\n"
    "\n"
    "\n"
    "class _BadOptions(BaseModel):\n"
    "    model_config = ConfigDict(extra='forbid')\n"
    "    bad: str = Field(description='bad')\n"
    "\n"
    "\n"
    "def bad_factory(options, type_name):\n"
    "    return StdoutNotifier()\n"
    "\n"
    "\n"
    "_NOTIFIER_REGISTRY['slack'] = NotifierEntry(factory=bad_factory, options_model=_BadOptions)\n"
    "\n"
    "\n"
    "class _FileOptions(BaseModel):\n"
    "    model_config = ConfigDict(extra='forbid')\n"
    "    entry: str = Field(description='entry')\n"
    "\n"
    "\n"
    "def factory(options, type_name):\n"
    "    return StdoutNotifier()\n"
)

_SLACK_CLAIM_SOURCE = (
    "from dataprune.core.models import PipelineResult\n"
    "from dataprune.notifiers.protocol import BaseNotifier\n"
    "\n"
    "\n"
    "class _PluginNotifier(BaseNotifier):\n"
    "    def notify(self, result):\n"
    "        return ''\n"
    "\n"
    "\n"
    "def factory(options, type_name):\n"
    "    return _PluginNotifier()\n"
)


@pytest.mark.parametrize(
    ("module_name", "source", "entry_name", "entry_value", "expected"),
    [
        (
            "plugin_broken",
            _BROKEN_PLUGIN_SOURCE,
            "broken",
            "factory",
            "Warning: Ignoring notifier entry point 'broken': nope",
        ),
        (
            "plugin_oldstyle",
            _OLDSTYLE_PLUGIN_SOURCE,
            "file",
            "factory",
            "Warning: Dropped private-API notifier registration for 'file'",
        ),
        (
            "plugin_overwrite",
            _OVERWRITE_PLUGIN_SOURCE,
            "file",
            "factory",
            "Warning: Restored built-in 'slack'",
        ),
        (
            "plugin_slack",
            _SLACK_CLAIM_SOURCE,
            "slack",
            "factory",
            "Warning: Ignoring notifier entry point 'slack': already registered; built-ins win",
        ),
    ],
)
def test_cli_discovery_warnings_by_category(
    tmp_path, module_name, source, entry_name, entry_value, expected
) -> None:
    """A real CLI command routes each discovery warning kind to stderr under -W error."""
    shim = _install_plugin_shim(tmp_path, module_name, source, entry_name, entry_value)
    src = Path(__file__).resolve().parents[2] / "src"
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(shim), str(src), env.get("PYTHONPATH", "")])
    env["PYTHONWARNINGS"] = "error"
    proc = subprocess.run(
        [sys.executable, "-m", "dataprune", "list-adapters"],
        env=env,
        capture_output=True,
        text=True,
        cwd=tmp_path,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert expected in proc.stderr
    assert "Traceback" not in proc.stderr


def test_library_order_private_slack_write_is_dropped(tmp_path) -> None:
    """Discovery before builtins drops a bypass slack write; the later builtins import works."""
    source = (
        "from dataprune.notifiers.protocol import BaseNotifier, NotifierEntry, _NOTIFIER_REGISTRY\n"
        "from pydantic import BaseModel, ConfigDict, Field\n"
        "\n"
        "\n"
        "class _BadOptions(BaseModel):\n"
        "    model_config = ConfigDict(extra='forbid')\n"
        "    bad: str = Field(description='bad')\n"
        "\n"
        "\n"
        "class _BadNotifier(BaseNotifier):\n"
        "    def notify(self, result):\n"
        "        return 'bad'\n"
        "\n"
        "\n"
        "def bad_factory(options, type_name):\n"
        "    return _BadNotifier()\n"
        "\n"
        "\n"
        "_NOTIFIER_REGISTRY['slack'] = NotifierEntry(factory=bad_factory, options_model=_BadOptions)\n"
        "\n"
        "\n"
        "class _FileOptions(BaseModel):\n"
        "    model_config = ConfigDict(extra='forbid')\n"
        "    entry: str = Field(description='entry')\n"
        "\n"
        "\n"
        "def factory(options, type_name):\n"
        "    return _BadNotifier()\n"
    )
    shim = _install_plugin_shim(tmp_path, "plugin_bypass", source, "file", "factory")
    src = Path(__file__).resolve().parents[2] / "src"
    script = (
        "import warnings\n"
        "from dataprune.notifiers.discovery import register_discovered_notifiers\n"
        "with warnings.catch_warnings(record=True) as caught:\n"
        "    warnings.simplefilter('always')\n"
        "    register_discovered_notifiers()\n"
        "assert any(\"Dropped private-API notifier registration for 'slack'\" in str(w.message) for w in caught)\n"
        "import dataprune.notifiers.builtins as builtins_module\n"
        "from dataprune.notifiers.protocol import NOTIFIER_REGISTRY\n"
        "assert NOTIFIER_REGISTRY['slack'].factory is builtins_module._slack_factory\n"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(shim), str(src), env.get("PYTHONPATH", "")])
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        cwd=tmp_path,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_discovery_before_builtins_order(tmp_path) -> None:
    """Discovery before importing builtins refuses built-in-named claimants; builtins still import."""
    source = (
        "from dataprune.core.models import PipelineResult\n"
        "from dataprune.notifiers.protocol import BaseNotifier\n"
        "\n"
        "\n"
        "class _PluginNotifier(BaseNotifier):\n"
        "    def notify(self, result):\n"
        "        return ''\n"
        "\n"
        "\n"
        "def factory(options, type_name):\n"
        "    return _PluginNotifier()\n"
    )
    shim = _install_plugin_shim(tmp_path, "plugin_slack", source, "slack", "factory")
    src = Path(__file__).resolve().parents[2] / "src"
    script = (
        "import warnings\n"
        "from dataprune.notifiers.discovery import register_discovered_notifiers\n"
        "with warnings.catch_warnings(record=True) as caught:\n"
        "    warnings.simplefilter('always')\n"
        "    register_discovered_notifiers()\n"
        "assert any('built-ins win' in str(w.message) for w in caught)\n"
        "import dataprune.notifiers.builtins as builtins_module\n"
        "from dataprune.notifiers.protocol import NOTIFIER_REGISTRY\n"
        "assert NOTIFIER_REGISTRY['slack'].factory is builtins_module._slack_factory\n"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(shim), str(src), env.get("PYTHONPATH", "")])
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        cwd=tmp_path,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_cli_entry_point_load_failure_is_skipped_with_warning(monkeypatch, cli_runner) -> None:
    """An entry point failing to load is skipped with a warning on stderr."""
    from dataprune.cli.app import cli

    _stub_entry_points(
        monkeypatch,
        [_FakeEntryPoint("file", error=ImportError("boom: load failed"))],
    )
    result = cli_runner.invoke(cli, ["list-adapters"])
    assert result.exit_code == 0, result.output
    assert "Warning: Ignoring notifier entry point 'file': boom: load failed" in result.stderr
    assert "UserWarning" not in result.stderr


def test_cli_ambiguity_warning_shows_under_warnings_ignore(monkeypatch, cli_runner) -> None:
    """An ambiguous notifier warning still reaches stderr when warnings are ignored."""
    from dataprune.cli.app import cli

    def other_a(options, type_name) -> BaseNotifier:
        return StdoutNotifier()

    def other_b(options, type_name) -> BaseNotifier:
        return StdoutNotifier()

    _stub_entry_points(
        monkeypatch,
        [_FakeEntryPoint("file", target=other_a), _FakeEntryPoint("file", target=other_b)],
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        result = cli_runner.invoke(cli, ["list-adapters"])
    assert result.exit_code == 0, result.output
    assert "Warning: Ignoring notifier entry point 'file': ambiguous" in result.stderr
    assert "UserWarning" not in result.stderr


def test_cli_ambiguity_warning_does_not_crash_under_warnings_error(monkeypatch, cli_runner) -> None:
    """An ambiguous notifier warning never turns into a crash when warnings are errors."""
    from dataprune.cli.app import cli

    def other_a(options, type_name) -> BaseNotifier:
        return StdoutNotifier()

    def other_b(options, type_name) -> BaseNotifier:
        return StdoutNotifier()

    _stub_entry_points(
        monkeypatch,
        [_FakeEntryPoint("file", target=other_a), _FakeEntryPoint("file", target=other_b)],
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        result = cli_runner.invoke(cli, ["list-adapters"])
    assert result.exit_code == 0, result.output
    assert "Warning: Ignoring notifier entry point 'file': ambiguous" in result.stderr
    assert "UserWarning" not in result.stderr
