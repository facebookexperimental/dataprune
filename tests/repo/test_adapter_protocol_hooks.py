# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""The adapter hooks documentation matches the hook registry.

The protocol document lists the instance-method hooks, gives every
registered hook a contract row, and names each built-in adapter's
hooks. Each list is checked against the code so a new hook or a
new implementer cannot leave the document behind.
"""

from __future__ import annotations

import inspect
import re

from helpers import TESTS_DIR

from dataprune.adapters._contract import HOOK_SPECS
from dataprune.adapters.databricks import DatabricksAdapter
from dataprune.adapters.dbt_adapter import DbtAdapter
from dataprune.adapters.duckdb_adapter import DuckDBAdapter
from dataprune.adapters.snowflake import SnowflakeAdapter

REPO = TESTS_DIR.parent
DOC = REPO / "docs" / "adapter-protocol.md"

_IMPLEMENTERS = {
    "DuckDB": DuckDBAdapter,
    "dbt": DbtAdapter,
    "Snowflake": SnowflakeAdapter,
    "Databricks": DatabricksAdapter,
}


def _section(start: str, end: str) -> str:
    text = DOC.read_text(encoding="utf-8")
    return text.split(start, 1)[1].split(end, 1)[0]


def _contract_sections() -> str:
    instance = _section("### Instance-method contracts", "### `usage_review_reason")
    class_level = _section("### Class-level contracts", "## Experimental")
    return instance + class_level


def _instance_methods() -> set[str]:
    return {name for name, (kind, _) in HOOK_SPECS.items() if kind == "instance_method"}


def _backticked(fragment: str) -> list[str]:
    return re.findall(r"`([a-z_]+)`", fragment)


def test_prose_lists_every_instance_method_hook() -> None:
    """The prose instance-method list equals the registry's."""
    section = _section("## Scan and record hooks", "## Class-level hooks")
    match = re.search(
        r"The registered\ninstance methods are\n(.*?)\. Adding a hook", section, re.DOTALL
    )
    assert match is not None
    assert set(_backticked(match.group(1))) == _instance_methods()


def test_hook_table_covers_every_registered_hook() -> None:
    """Every HOOK_SPECS hook has a row, marked with its kind."""
    section = _contract_sections()
    rows: dict[str, str] = {}
    for line in section.splitlines():
        if not line.startswith("| `"):
            continue
        first_cell = line.split("|")[1]
        name_match = re.search(r"`([a-z_]+)", first_cell)
        assert name_match is not None, line
        rows[name_match.group(1)] = first_cell
    assert set(HOOK_SPECS) <= set(rows), sorted(set(HOOK_SPECS) - set(rows))
    instance_rows = {name for name, cell in rows.items() if "(instance method)" in cell}
    assert instance_rows == _instance_methods()


def test_implementer_lists_match_the_adapter_classes() -> None:
    """Each built-in's documented hooks equal the hooks it defines."""
    section = _section("## Class-level hooks", "## Experimental")
    paragraph = section.split("Current implementers:", 1)[1].split("No-adapter offline", 1)[0]
    markers = list(re.finditer(r"(DuckDB|dbt|Snowflake|Databricks)\s+defines", paragraph))
    assert [m.group(1) for m in markers] == list(_IMPLEMENTERS)
    for index, marker in enumerate(markers):
        end = markers[index + 1].start() if index + 1 < len(markers) else len(paragraph)
        documented = set(_backticked(paragraph[marker.end() : end]))
        cls = _IMPLEMENTERS[marker.group(1)]
        defined = {
            name for name in HOOK_SPECS if inspect.getattr_static(cls, name, None) is not None
        }
        assert documented == defined, (marker.group(1), documented ^ defined)
