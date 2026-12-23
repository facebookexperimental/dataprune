# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Golden emit regression test: one fixture record per built-in adapter.

The fixture pins run id and timestamp, so the emitted DDL, cleanup
snippet and checklist are byte-deterministic. Any refactor that changes
emitted output must update these goldens deliberately; parity across
refactors is the point (the adapter-hook refactor kept every byte).
"""

from __future__ import annotations

import json
import textwrap

from helpers import make_run_record

from dataprune.cli.app import cli
from dataprune.core.emit import emit_cleanup_list, emit_ddl


def _record(adapter: str, table: str, **overrides):
    return make_run_record(["col_a"], table=table, adapter=adapter, **overrides)


def _checklist(tmp_path, rec, runner) -> str:
    from helpers import seed_run

    store_path = tmp_path / "rec.db"
    seed_run(store_path, rec)
    result = runner.invoke(cli, ["checklist", "--store", str(store_path)])
    assert result.exit_code == 0, result.output
    # Stdout only, via the stream-separating runner: stderr may carry
    # warnings that must never land in a redirected checklist. A bare
    # CliRunner mixes stderr into stdout on click 8.1, which would
    # corrupt this golden.
    return result.stdout


_CHECKLIST_TAIL = textwrap.dedent(
    """\
    DataPrune never deletes — it emits instructions a human executes.

    ## Columns to Review

    - None

    ## Withheld Pending Approval

    These columns were prunable but have no APPROVED recommendation and are withheld:

    - `col_a`

    ## Checklist Before DROP

    - [ ] Verified column has no downstream consumers — lineage guard was evaluated in this record
    - [ ] Confirmed with column owner
    - [ ] Checked no keep-alive hold protects it
    - [ ] Confirmed not already in cleanup config

    ## Guard Evidence (from funnel)

    Funnel:

    - discovered: 1
    - final_prunable: 1
    """
)


def _checklist_golden(table: str, adapter: str) -> str:
    return (
        textwrap.dedent(
            f"""\
        # Removal Review Checklist — {table}

        **Run ID:** run1
        **Recorded at:** 2026-09-10T00:00:00+00:00
        **Table:** {table}
        **Adapter:** {adapter}
        **Prunable columns:** 1
        **Approved columns:** 0
        **Not applicable:** none

        """
        )
        + _CHECKLIST_TAIL
    )


def _snippet_golden(table: str) -> str:
    return textwrap.dedent(
        f"""\
        # -*- coding: utf-8 -*-
        # DataPrune cleanup-list snippet: comment lines, then one JSON document
        # Run: run1, recorded_at: 2026-09-10T00:00:00+00:00
        # Cleanup-list snippet for column_cleanup
        # Table: {table}, run: run1
        {{
          "index": [
            "col_a"
          ]
        }}
        """
    )


_SYNTHETIC_NOTE = (
    "SYNTHETIC demo data — generated in memory, not read from any database; "
    "do not apply it to a real table."
)


def test_golden_duckdb(tmp_path, cli_runner):
    rec = _record("duckdb", "demo.events")
    raw = rec.to_dict()
    assert (
        emit_ddl(rec, raw, approved_columns=["col_a"]) == f"-- {_SYNTHETIC_NOTE}\n"
        "-- Run: run1, recorded_at: 2026-09-10T00:00:00+00:00\n"
        'ALTER TABLE "demo"."events" DROP COLUMN "col_a";\n'
    )
    assert emit_cleanup_list(rec, raw, approved_columns=["col_a"]) == (
        textwrap.dedent(
            """\
            # -*- coding: utf-8 -*-
            # DataPrune cleanup-list snippet: comment lines, then one JSON document
            # Run: run1, recorded_at: 2026-09-10T00:00:00+00:00
            # Cleanup-list snippet for column_cleanup
            # Table: demo.events, run: run1
            """
        )
        + f"# {_SYNTHETIC_NOTE}\n"
        + textwrap.dedent(
            """\
            {
              "index": [
                "col_a"
              ]
            }
            """
        )
    )
    assert _checklist(tmp_path, rec, cli_runner) == (
        "# Removal Review Checklist — demo.events\n\n"
        f"> **{_SYNTHETIC_NOTE}**\n\n"
        "**Run ID:** run1\n"
        "**Recorded at:** 2026-09-10T00:00:00+00:00\n"
        "**Table:** demo.events\n"
        "**Adapter:** duckdb\n"
        "**Prunable columns:** 1\n"
        "**Approved columns:** 0\n"
        "**Not applicable:** none\n\n" + _CHECKLIST_TAIL
    )


def test_golden_dbt(tmp_path, cli_runner):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "metadata": {
                    "dbt_schema_version": "https://schemas.getdbt.com/dbt/manifest/v12.json",
                    "adapter_type": "duckdb",
                },
                "nodes": {
                    "model.proj.orders": {
                        "unique_id": "model.proj.orders",
                        "name": "orders",
                        "resource_type": "model",
                        "database": "prod",
                        "schema": "analytics",
                        "alias": "orders",
                        "columns": {"col_a": {"name": "col_a"}},
                        "depends_on": {"nodes": []},
                        "compiled_code": "select 1 as col_a",
                        "config": {"materialized": "table"},
                    }
                },
                "child_map": {},
            }
        )
    )
    rec = _record(
        "dbt",
        "model.proj.orders",
        relation_name="prod.analytics.orders",
        adapter_data={"manifest": str(manifest), "adapter_type": "duckdb"},
    )
    raw = rec.to_dict()
    assert (
        emit_ddl(rec, raw, approved_columns=["col_a"])
        == "-- Run: run1, recorded_at: 2026-09-10T00:00:00+00:00\n"
        'ALTER TABLE "prod"."analytics"."orders" DROP COLUMN "col_a";\n'
    )
    assert emit_cleanup_list(rec, raw, approved_columns=["col_a"]) == (
        _snippet_golden("model.proj.orders")
    )
    assert _checklist(tmp_path, rec, cli_runner) == _checklist_golden("model.proj.orders", "dbt")


def test_golden_snowflake(tmp_path, cli_runner):
    rec = _record("snowflake", "DB.SCH.ORDERS", relation_name="DB.SCH.ORDERS")
    raw = rec.to_dict()
    assert emit_ddl(rec, raw, approved_columns=["col_a"]) == (
        "-- Snowflake usage backing this recommendation is complete up to ~3h ago; "
        "Access History retains 365 days.\n"
        "-- Run: run1, recorded_at: 2026-09-10T00:00:00+00:00\n"
        'ALTER TABLE "DB"."SCH"."ORDERS" DROP COLUMN "col_a";\n'
    )
    # Cleanup-list carries adapter header notes like DDL does (the latency
    # note describes the same recommendation), so it gains the Snowflake line.
    assert emit_cleanup_list(rec, raw, approved_columns=["col_a"]) == (
        textwrap.dedent(
            """\
            # -*- coding: utf-8 -*-
            # DataPrune cleanup-list snippet: comment lines, then one JSON document
            # Run: run1, recorded_at: 2026-09-10T00:00:00+00:00
            # Cleanup-list snippet for column_cleanup
            # Table: DB.SCH.ORDERS, run: run1
            # Snowflake usage backing this recommendation is complete up to ~3h ago; Access History retains 365 days.
            {
              "index": [
                "col_a"
              ]
            }
            """
        )
    )
    assert _checklist(tmp_path, rec, cli_runner) == _checklist_golden("DB.SCH.ORDERS", "snowflake")
