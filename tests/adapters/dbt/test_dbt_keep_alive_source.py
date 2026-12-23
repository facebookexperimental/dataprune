# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""dbt keep-alive comes from the file/store, never the adapter.

The dbt adapter has no keep-alive source of its own: it must not be a
`KeepAliveProvider`, and a dbt scan's keep-alive verdicts come from the
keep-alive repo the CLI wires.
"""

from __future__ import annotations

from helpers import fixture_path

from dataprune.adapters._contract import provides_protocol
from dataprune.adapters.dbt_adapter import DbtAdapter
from dataprune.adapters.protocols import KeepAliveProvider
from dataprune.core.keep_alive.providers import adapter_keep_alive_provider

TABLE = "model.jaffle_shop.stg_orders"


def test_dbt_adapter_is_not_a_keep_alive_provider() -> None:
    adapter = DbtAdapter(manifest_path=str(fixture_path("dbt_manifest.json")), table_name=TABLE)
    assert not provides_protocol(adapter, KeepAliveProvider)
    assert adapter_keep_alive_provider(adapter, "dbt") is None
