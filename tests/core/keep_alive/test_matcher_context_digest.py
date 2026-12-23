# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Spec-less matcher options pass through unresolved."""

from __future__ import annotations

import pytest

from dataprune.adapters._registry import ADAPTER_REGISTRY
from dataprune.core.keep_alive.holds import matcher_options_for_adapter


class _SpecLessAdapter:
    """Plugin-shaped adapter: a matcher, but no option specs."""

    @classmethod
    def keep_alive_tag_matcher(cls, options=None, for_removal=False):
        return lambda *args: False


@pytest.fixture
def _specless(monkeypatch):
    monkeypatch.setitem(ADAPTER_REGISTRY, "specless", _SpecLessAdapter)


def test_specless_matcher_receives_every_option(_specless) -> None:
    """Options pass through unresolved to a spec-less matcher."""
    assert matcher_options_for_adapter("specless", {"database": "DB", "dsn": "x"}) == {
        "database": "DB",
        "dsn": "x",
    }
    assert matcher_options_for_adapter("specless", {"database": None}) == {"database": None}
    assert matcher_options_for_adapter("specless", {}) is None
    assert matcher_options_for_adapter("specless", None) is None
