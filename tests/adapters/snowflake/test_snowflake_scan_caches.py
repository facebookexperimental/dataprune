# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Snowflake per-scan caches: the reset covers every one of them."""

from snowflake_canned import FakeScript, make_adapter


def test_reset_scan_caches_reassigns_every_cache():
    # Guard: every instance attribute ending in _cache or _error is
    # re-assigned by _reset_scan_caches(). The explicit exclusions
    # are adapter-lifetime (_single_flight) and scan output
    # (_schema_warnings), as documented in _init_caches.
    adapter = make_adapter(FakeScript(columns=["A"]))
    excluded = {"_single_flight", "_schema_warnings"}
    names = [
        name
        for name in vars(adapter)
        if name.endswith(("_cache", "_error")) and name not in excluded
    ]
    assert names
    sentinel = object()
    for name in names:
        setattr(adapter, name, sentinel)
    adapter._reset_scan_caches()
    assert [name for name in names if getattr(adapter, name) is sentinel] == []
