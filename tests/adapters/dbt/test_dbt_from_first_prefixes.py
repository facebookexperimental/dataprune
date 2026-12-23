# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""FROM-first queries after a statement prefix read the whole relation.

An INSERT INTO prefix (with AS, BY NAME/BY POSITION or a column
list), an EXPLAIN prefix, and AS TABLE in a macro each open a
FROM-first query block, so the relation it names reads whole.
Controls pin the shapes that stay attributable: a select list
after the prefix, a nested query, and keywords that merely spell
like a prefix.
"""

from __future__ import annotations

import json

from dataprune.adapters.dbt_adapter import DbtAdapter

PARENT = "model.test.orders"
CHILD = "model.test.child"
PARENT_COLUMNS = ("order_id", "status", "amount")
RELATION = "prod.analytics.orders"
OTHER = "prod.analytics.other"


def _adapter(case_dir, sql: str) -> DbtAdapter:
    case_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "metadata": {
            "dbt_schema_version": "https://schemas.getdbt.com/dbt/manifest/v12.json",
            "adapter_type": "duckdb",
        },
        "nodes": {
            PARENT: {
                "unique_id": PARENT,
                "name": "orders",
                "alias": "orders",
                "resource_type": "model",
                "schema": "analytics",
                "database": "prod",
                "columns": {name: {"name": name} for name in PARENT_COLUMNS},
                "depends_on": {"nodes": []},
                "compiled_code": "select order_id, status, amount from raw_orders",
                "raw_code": "select order_id, status, amount from raw_orders",
            },
            CHILD: {
                "unique_id": CHILD,
                "name": "child",
                "alias": "child",
                "resource_type": "model",
                "schema": "analytics",
                "database": "prod",
                "columns": {},
                "depends_on": {"nodes": [PARENT]},
                "compiled_code": sql,
                "raw_code": "",
            },
        },
        "child_map": {PARENT: [CHILD]},
    }
    (case_dir / "manifest.json").write_text(json.dumps(manifest))
    return DbtAdapter(manifest_path=case_dir / "manifest.json")


def _counts(tmp_path, sql: str) -> None:
    adapter = _adapter(tmp_path, sql)
    assert adapter.get_downstream_consumers(PARENT, "status").value == [CHILD]


def _misses(tmp_path, sql: str) -> None:
    adapter = _adapter(tmp_path, sql)
    assert adapter.get_downstream_consumers(PARENT, "status").value == []


def test_insert_into_prefix_opens_from_first_query(tmp_path):
    _counts(tmp_path, f"insert into {OTHER} from {RELATION}")


def test_insert_by_name_prefix_opens_from_first_query(tmp_path):
    _counts(tmp_path, f"insert into {OTHER} by name from {RELATION}")


def test_insert_by_position_prefix_opens_from_first_query(tmp_path):
    _counts(tmp_path, f"insert into {OTHER} by position from {RELATION}")


def test_insert_column_list_prefix_opens_from_first_query(tmp_path):
    _counts(tmp_path, f"insert into {OTHER} (id, cid) from {RELATION}")


def test_insert_alias_prefix_opens_from_first_query(tmp_path):
    _counts(tmp_path, f"insert into {OTHER} as q from {RELATION}")


def test_insert_alias_column_list_prefix_opens_from_first_query(tmp_path):
    _counts(tmp_path, f"insert into {OTHER} as q (id, cid) from {RELATION}")


def test_insert_prefix_after_cte_opens_from_first_query(tmp_path):
    _counts(tmp_path, f"with q as (select 1) insert into {OTHER} from {RELATION}")


def test_insert_prefix_after_explain_opens_from_first_query(tmp_path):
    _counts(tmp_path, f"explain insert into {OTHER} from {RELATION}")


def test_insert_or_replace_prefix_opens_from_first_query(tmp_path):
    _counts(tmp_path, f"insert or replace into {OTHER} from {RELATION}")


def test_insert_or_ignore_prefix_opens_from_first_query(tmp_path):
    _counts(tmp_path, f"insert or ignore into {OTHER} from {RELATION}")


def test_explain_prefix_opens_from_first_query(tmp_path):
    _counts(tmp_path, f"explain from {RELATION}")


def test_explain_analyze_prefix_opens_from_first_query(tmp_path):
    _counts(tmp_path, f"explain analyze from {RELATION}")


def test_explain_analyse_prefix_opens_from_first_query(tmp_path):
    _counts(tmp_path, f"explain analyse from {RELATION}")


def test_explain_options_prefix_opens_from_first_query(tmp_path):
    _counts(tmp_path, f"explain (format json) from {RELATION}")


def test_macro_as_table_opens_from_first_query(tmp_path):
    _counts(tmp_path, f"create macro m() as table from {RELATION}")


def test_function_as_table_opens_from_first_query(tmp_path):
    _counts(tmp_path, f"create function m() as table from {RELATION}")


def test_insert_prefix_with_returning_opens_from_first_query(tmp_path):
    _counts(tmp_path, f"insert into {OTHER} from {RELATION} returning order_id")


def test_insert_prefix_before_union_opens_from_first_query(tmp_path):
    # The union arm lists its columns, so only the insert arm opens: a
    # select-less union arm would already count on base through the
    # set-operator context.
    _counts(
        tmp_path,
        f"insert into {OTHER} by name from {RELATION} union all select order_id from {RELATION}",
    )


def test_insert_prefix_with_quoted_relation_opens_from_first_query(tmp_path):
    _counts(tmp_path, f'insert into "other" from {RELATION}')


def test_insert_prefix_with_bracket_relation_opens_from_first_query(tmp_path):
    _counts(tmp_path, f"insert into [other] from {RELATION}")


def test_insert_select_lists_its_columns(tmp_path):
    _misses(tmp_path, f"insert into {OTHER} select order_id from {RELATION}")


def test_insert_from_nested_select_lists_its_columns(tmp_path):
    _misses(tmp_path, f"insert into {OTHER} from (select order_id from {RELATION})")


def test_explain_select_lists_its_columns(tmp_path):
    _misses(tmp_path, f"explain select order_id from {RELATION}")


def test_explain_column_does_not_open_from_first_query(tmp_path):
    _misses(tmp_path, f"select order_id, explain from {RELATION}")


def test_insert_spelled_column_does_not_open_from_first_query(tmp_path):
    _misses(tmp_path, f"select order_id from {RELATION} where insert_id in (select 1)")


def test_delete_using_names_its_columns(tmp_path):
    _misses(
        tmp_path,
        f"delete from other using {RELATION} where other.id = {RELATION}.order_id",
    )


def test_select_into_without_insert_column_lists_its_columns(tmp_path):
    _misses(tmp_path, f"select order_id into other from {RELATION}")


def test_select_into_with_insert_column_over_keeps(tmp_path):
    """Postgres SELECT INTO with a column named insert counts the block.

    The prefix cannot tell it from INSERT INTO; contrived, and fails
    closed.
    """
    _counts(tmp_path, f"select order_id, insert into other from {RELATION}")
