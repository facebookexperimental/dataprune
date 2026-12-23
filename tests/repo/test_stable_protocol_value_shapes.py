# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Stable plugin protocols declare the source values core requires."""

from __future__ import annotations

import ast
import inspect
import textwrap
import types
import typing
from pathlib import Path

from dataprune.adapters import protocols
from dataprune.adapters.protocols import Failed, Known, Unknown
from dataprune.core import adapter_values
from dataprune.core.config import KeepAliveGuardConfig
from dataprune.core.guards.base import GuardContext
from dataprune.core.guards.keep_alive import KeepAliveGuard
from dataprune.core.models import ColumnMetadata

ROOT = Path(__file__).resolve().parents[2]


def _methods():
    tree = ast.parse(textwrap.dedent(inspect.getsource(adapter_values._AdapterView._typed)))
    field = {
        key.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Dict)
        for key in node.keys
        if isinstance(key, ast.Constant) and isinstance(key.value, str)
    }
    views = (
        adapter_values.KeepAliveView,
        adapter_values.CleanupView,
        adapter_values.LineageView,
        adapter_values.OwnerView,
        adapter_values.OwnerContactView,
    )
    retyped = set().union(*(view._retyped for view in views))
    # _typed's field map is the source-value set; view handlers
    # outside it check other shapes (owner warnings).
    return field & retyped


def test_retyped_stable_methods_return_source_values():
    """Every view-retyped stable method declares Known | Unknown | Failed."""
    methods = _methods()
    assert {"is_keep_alive", "get_keep_alive_tags", "covers_table"} <= methods
    checked = []
    for name in protocols.__all__:
        cls = getattr(protocols, name)
        if not inspect.isclass(cls):
            continue
        for method in methods:
            if method not in vars(cls):
                continue
            hint = typing.get_type_hints(vars(cls)[method])["return"]
            assert typing.get_origin(hint) in (types.UnionType, typing.Union), (name, method, hint)
            args = typing.get_args(hint)
            assert len(args) == 3 and Unknown in args and Failed in args, (name, method, hint)
            assert sum(typing.get_origin(arg) is Known for arg in args) == 1
            checked.append((name, method))
    assert checked


def test_keep_alive_reader_stays_internal():
    """Internal reader is not a plugin interface."""
    assert "KeepAliveReader" not in protocols.__all__
    assert not hasattr(protocols, "KeepAliveReader")
    for path in (ROOT / "README.md", ROOT / "docs" / "adapter-protocol.md"):
        assert "KeepAliveReader" not in path.read_text()


def test_protocol_plugin_holds_and_raw_is_provider_error():
    """Known holds; raw True keeps column not evaluated."""
    col = ColumnMetadata("cold", "t", 0, "2020-01-01")

    class KnownPlugin:
        def is_keep_alive(self, table, column):
            return Known(True)

        def get_keep_alive_tags(self, table, column):
            return Known([{"tag": "keep", "reason": "needed"}])

    class RawPlugin:
        def is_keep_alive(self, table, column):
            return True

        def get_keep_alive_tags(self, table, column):
            return Known([])

    def run(plugin):
        return KeepAliveGuard().run(
            [col],
            KeepAliveGuardConfig(),
            context=GuardContext(
                keep_alive_provider=adapter_values.KeepAliveView(plugin, "rawplugin")
            ),
        )

    assert run(KnownPlugin()).failed == [col]
    result = run(RawPlugin())
    assert result.failed == [col]
    assert "expected a source value" in str(result.metadata)
    assert result.metadata.get("provider_errors")
