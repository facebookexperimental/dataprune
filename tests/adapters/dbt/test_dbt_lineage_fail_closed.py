# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""dbt lineage keeps columns a child read cannot be attributed away from.

Each child below reads the parent through a form token matching
cannot attribute to named columns, so every parent column stays a
consumer read. Controls pin the reads that stay attributable:
multiplication, ``count(*)``, literal or comment stars, and stars
resolved to another source.
"""

from __future__ import annotations

import json
import re
from typing import Any

import pytest

from dataprune.adapters.dbt_adapter import DbtAdapter
from dataprune.adapters.protocols import (
    Failed,
    Unknown,
)

PARENT = "model.test.orders"
CHILD = "model.test.child"
PARENT_COLUMNS = ("order_id", "status", "amount")
RELATION = "prod.analytics.orders"


def _adapter(tmp_path, child: dict, *, strict: bool = True) -> DbtAdapter:
    manifest = {
        "metadata": {"dbt_schema_version": "https://schemas.getdbt.com/dbt/manifest/v12.json"},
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
                **child,
            },
        },
        "child_map": {PARENT: [CHILD]},
    }
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    return DbtAdapter(manifest_path=path, strict_lineage=strict)


def _sql_adapter(tmp_path, sql: str) -> DbtAdapter:
    return _adapter(tmp_path, {"compiled_code": sql, "raw_code": sql})


def _reads_every_column(adapter: DbtAdapter) -> None:
    for column in PARENT_COLUMNS:
        assert CHILD in adapter.get_downstream_consumers(PARENT, column).value, column


# ---------------------------------------------------------------------------
# Star reads keep every parent column
# ---------------------------------------------------------------------------


def test_star_inside_function_call_reads_every_column(tmp_path):
    adapter = _sql_adapter(tmp_path, f"select order_id, hash(*) as h from {RELATION}")
    _reads_every_column(adapter)


def test_star_inside_object_construct_reads_every_column(tmp_path):
    adapter = _sql_adapter(tmp_path, f"select object_construct(*) as o from {RELATION}")
    _reads_every_column(adapter)


def test_star_in_parenthesized_subquery_reads_every_column(tmp_path):
    adapter = _sql_adapter(tmp_path, f"select * from (select * from {RELATION}) s")
    _reads_every_column(adapter)


def test_qualified_star_inside_expression_reads_every_column(tmp_path):
    adapter = _sql_adapter(tmp_path, f"select hash(o.*) as h from {RELATION} o")
    _reads_every_column(adapter)


def test_top_star_without_catalog_reads_every_column(tmp_path):
    adapter = _sql_adapter(tmp_path, f"select top 10 * from {RELATION}")
    assert not adapter.has_catalog
    _reads_every_column(adapter)


def test_top_parenthesized_star_reads_every_column(tmp_path):
    adapter = _sql_adapter(tmp_path, f"select top (10) * from {RELATION}")
    _reads_every_column(adapter)


def test_all_star_reads_every_column(tmp_path):
    adapter = _sql_adapter(tmp_path, f"select all * from {RELATION}")
    _reads_every_column(adapter)


def test_star_after_optimizer_hint_reads_every_column(tmp_path):
    adapter = _sql_adapter(tmp_path, f"select /*+ hint */ * from {RELATION}")
    _reads_every_column(adapter)


def test_star_after_comment_reads_every_column(tmp_path):
    adapter = _sql_adapter(tmp_path, f"select /* note */ * from {RELATION}")
    _reads_every_column(adapter)


def test_distinct_on_star_reads_every_column(tmp_path):
    adapter = _sql_adapter(tmp_path, f"select distinct on (order_id) * from {RELATION}")
    _reads_every_column(adapter)


def test_top_star_exclude_list_is_undeterminable(tmp_path):
    adapter = _sql_adapter(tmp_path, f"select top 10 * exclude (amount) from {RELATION}")
    assert isinstance(adapter.get_downstream_consumers(PARENT, "status"), Unknown)


def test_distinct_on_star_exclude_list_is_undeterminable(tmp_path):
    adapter = _sql_adapter(
        tmp_path, f"select distinct on (order_id) * exclude (amount) from {RELATION}"
    )
    assert isinstance(adapter.get_downstream_consumers(PARENT, "status"), Unknown)


def test_top_star_ilike_reads_every_column(tmp_path):
    adapter = _sql_adapter(tmp_path, f"select top 10 * ilike '%id%' from {RELATION}")
    _reads_every_column(adapter)


def test_star_with_unknown_alias_keeps_columns(tmp_path):
    # The alias is bound nowhere in the SQL, so the star cannot be
    # attributed to another source; the parent columns stay.
    adapter = _sql_adapter(tmp_path, f"select x.* from {RELATION}")
    _reads_every_column(adapter)


def test_bare_star_joined_with_other_source_reads_parent(tmp_path):
    adapter = _sql_adapter(
        tmp_path,
        f"select * from prod.analytics.customers c join {RELATION} o on c.id = o.order_id",
    )
    _reads_every_column(adapter)


def test_star_qualified_by_shared_source_name_keeps_columns(tmp_path):
    # Two sources share the qualifier name, so the star cannot be
    # attributed to either one; the parent columns stay.
    adapter = _sql_adapter(
        tmp_path,
        f"select orders.* from {RELATION} join raw.orders on {RELATION}.order_id = raw.orders.id",
    )
    _reads_every_column(adapter)


def test_bare_star_without_visible_parent_source_keeps_columns(tmp_path):
    # The graph says the child depends on the parent, but the SQL
    # shows no parent source to attribute the star to; it stays.
    adapter = _sql_adapter(tmp_path, "select * from prod.analytics.customers")
    _reads_every_column(adapter)


def test_star_inside_cte_reads_every_column(tmp_path):
    adapter = _sql_adapter(tmp_path, f"with c as (select * from {RELATION}) select c.* from c")
    _reads_every_column(adapter)


def test_qualified_star_except_fails_closed(tmp_path):
    adapter = _sql_adapter(tmp_path, f"select o.* except (status) from {RELATION} o")
    assert isinstance(adapter.get_downstream_consumers(PARENT, "status"), Unknown)


# ---------------------------------------------------------------------------
# Whole-row reads keep every parent column
# ---------------------------------------------------------------------------


def test_whole_row_function_argument_reads_every_column(tmp_path):
    adapter = _sql_adapter(tmp_path, f"select to_json(o) as j from {RELATION} o")
    _reads_every_column(adapter)


def test_bare_alias_in_select_list_reads_every_column(tmp_path):
    adapter = _sql_adapter(tmp_path, f"select o from {RELATION} o")
    _reads_every_column(adapter)


def test_table_name_as_value_reads_every_column(tmp_path):
    adapter = _sql_adapter(tmp_path, f"select to_json(orders) as j from {RELATION}")
    _reads_every_column(adapter)


def test_alias_cast_reads_every_column(tmp_path):
    adapter = _sql_adapter(tmp_path, f"select o::varchar as j from {RELATION} o")
    _reads_every_column(adapter)


def test_ref_alias_in_raw_code_attributes_named_columns_only(tmp_path):
    # The raw ref hides the alias binding behind a Jinja call, so
    # whole-row detection reads the compiled code: the alias reads
    # qualify to named columns instead of expanding to every column.
    adapter = _adapter(
        tmp_path,
        {
            "compiled_code": f"select o.order_id from {RELATION} o",
            "raw_code": "select o.order_id from {{ ref('orders') }} o",
        },
    )
    assert CHILD in adapter.get_downstream_consumers(PARENT, "order_id").value
    assert adapter.get_downstream_consumers(PARENT, "status").value == []


def test_cte_named_like_parent_attributes_named_columns_only(tmp_path):
    # A CTE definition names its result; it does not read the
    # parent as a whole-row value.
    adapter = _sql_adapter(
        tmp_path,
        f"with orders as (select order_id from {RELATION}) select order_id from orders",
    )
    assert CHILD in adapter.get_downstream_consumers(PARENT, "order_id").value
    assert adapter.get_downstream_consumers(PARENT, "status").value == []


def test_cte_list_item_named_like_parent_attributes_named_columns_only(tmp_path):
    adapter = _sql_adapter(
        tmp_path,
        f"with a as (select 1 as x), orders as (select order_id from {RELATION}) "
        "select order_id from orders",
    )
    assert CHILD in adapter.get_downstream_consumers(PARENT, "order_id").value
    assert adapter.get_downstream_consumers(PARENT, "status").value == []


def test_comma_join_whole_row_reads_every_column(tmp_path):
    adapter = _sql_adapter(
        tmp_path,
        f"select to_json(o) as j from prod.analytics.customers c, {RELATION} o",
    )
    _reads_every_column(adapter)


# ---------------------------------------------------------------------------
# Parse-only Python children are undeterminable
# ---------------------------------------------------------------------------


def _python_child(compiled_code: str) -> dict:
    return {
        "language": "python",
        "raw_code": "def model(dbt, session):\n    return dbt.ref('orders')",
        "compiled_code": compiled_code,
    }


def test_python_child_without_compiled_code_is_undeterminable(tmp_path):
    adapter = _adapter(tmp_path, _python_child(""))
    assert isinstance(adapter.get_downstream_consumers(PARENT, "status"), Unknown)


def test_python_child_without_compiled_code_counts_as_consumer_when_not_strict(tmp_path):
    adapter = _adapter(tmp_path, _python_child(""), strict=False)
    with pytest.warns(UserWarning, match="undeterminable"):
        assert CHILD in adapter.get_downstream_consumers(PARENT, "status").value


def test_compiled_python_child_reads_every_column(tmp_path):
    # A compiled Python model carries user code plus the generated
    # ref helper; its reads are not SQL, so every column stays.
    user_code = (
        "def model(dbt, session):\n    df = dbt.ref('orders')\n    return df[['order_id']]\n"
    )
    compiled = user_code + (
        "\n# This part is user provided model code\n"
        "def ref(*args, **kwargs):\n"
        '    refs = {"orders": "prod.analytics.orders"}\n'
        "    key = '.'.join(args)\n"
        '    return kwargs.get("dbt_load_df_function")(refs[key])\n'
    )
    adapter = _adapter(
        tmp_path,
        {"language": "python", "raw_code": user_code, "compiled_code": compiled},
    )
    _reads_every_column(adapter)


# ---------------------------------------------------------------------------
# Attributable reads stay attributable
# ---------------------------------------------------------------------------


def test_count_star_reads_no_columns(tmp_path):
    adapter = _sql_adapter(tmp_path, f"select count(*) as n from {RELATION}")
    assert adapter.get_downstream_consumers(PARENT, "status").value == []


def test_count_star_with_spaces_reads_no_columns(tmp_path):
    adapter = _sql_adapter(tmp_path, f"select count( * ) as n from {RELATION}")
    assert adapter.get_downstream_consumers(PARENT, "status").value == []


def test_multiplication_reads_only_named_columns(tmp_path):
    adapter = _sql_adapter(tmp_path, f"select amount * 2 as x from {RELATION}")
    assert CHILD in adapter.get_downstream_consumers(PARENT, "amount").value
    assert adapter.get_downstream_consumers(PARENT, "status").value == []


def test_parenthesized_multiplication_reads_only_named_columns(tmp_path):
    adapter = _sql_adapter(tmp_path, f"select (amount) * (2) as x from {RELATION}")
    assert adapter.get_downstream_consumers(PARENT, "status").value == []


def test_multiplication_with_negative_operand_reads_only_named_columns(tmp_path):
    adapter = _sql_adapter(tmp_path, f"select amount * -2 as x from {RELATION}")
    assert adapter.get_downstream_consumers(PARENT, "status").value == []


def test_star_in_string_literal_reads_no_columns(tmp_path):
    adapter = _sql_adapter(tmp_path, f"select '*' as s from {RELATION}")
    assert adapter.get_downstream_consumers(PARENT, "status").value == []


def test_star_in_comment_reads_no_columns(tmp_path):
    adapter = _sql_adapter(tmp_path, f"select order_id /* * */ from {RELATION}")
    assert adapter.get_downstream_consumers(PARENT, "status").value == []


def test_qualified_star_of_other_source_reads_no_parent_columns(tmp_path):
    adapter = _sql_adapter(
        tmp_path,
        f"select s.* from prod.analytics.customers s join {RELATION} o on s.id = o.order_id",
    )
    assert adapter.get_downstream_consumers(PARENT, "status").value == []


def test_qualified_column_read_attributes_one_column(tmp_path):
    adapter = _sql_adapter(tmp_path, f"select o.order_id from {RELATION} o")
    assert CHILD in adapter.get_downstream_consumers(PARENT, "order_id").value
    assert adapter.get_downstream_consumers(PARENT, "status").value == []


def test_multiplication_with_case_operand_reads_only_named_columns(tmp_path):
    adapter = _sql_adapter(
        tmp_path,
        f"select amount * case when amount > 0 then 2 else 1 end as x from {RELATION}",
    )
    assert CHILD in adapter.get_downstream_consumers(PARENT, "amount").value
    assert adapter.get_downstream_consumers(PARENT, "status").value == []


def test_multiplication_after_case_expression_reads_only_named_columns(tmp_path):
    adapter = _sql_adapter(
        tmp_path,
        f"select case when amount > 0 then amount end * 2 as x from {RELATION}",
    )
    assert CHILD in adapter.get_downstream_consumers(PARENT, "amount").value
    assert adapter.get_downstream_consumers(PARENT, "status").value == []


def test_multiplication_chain_reads_only_named_columns(tmp_path):
    adapter = _sql_adapter(tmp_path, f"select amount * amount * 2 as x from {RELATION}")
    assert adapter.get_downstream_consumers(PARENT, "status").value == []


def test_cte_star_over_named_columns_keeps_parent_columns(tmp_path):
    # The qualifier is a CTE name, not a FROM/JOIN alias, so the
    # star cannot be attributed to the CTE's named outputs without
    # scope analysis; the parent columns stay.
    adapter = _sql_adapter(
        tmp_path, f"with c as (select order_id from {RELATION}) select c.* from c"
    )
    _reads_every_column(adapter)


def test_named_column_read_attributes_one_column(tmp_path):
    adapter = _sql_adapter(tmp_path, f"select order_id from {RELATION}")
    assert adapter.get_downstream_consumers(PARENT, "status").value == []


def test_star_form_inside_comment_still_keeps_columns(tmp_path):
    # Matching is textual: a star form inside a comment counts the
    # way the simple star forms count it, so columns stay.
    adapter = _sql_adapter(tmp_path, f"select order_id /* select * */ from {RELATION}")
    _reads_every_column(adapter)


def test_star_form_inside_string_still_keeps_columns(tmp_path):
    adapter = _sql_adapter(tmp_path, f"select 'select *' as s from {RELATION}")
    _reads_every_column(adapter)


def _assert_named_columns_only(adapter: DbtAdapter, kept: str, passed: str) -> None:
    assert CHILD in adapter.get_downstream_consumers(PARENT, kept).value
    assert adapter.get_downstream_consumers(PARENT, passed).value == []


def test_dollar_quoted_star_reads_every_column(tmp_path):
    # Unreadable quoting falls back to the unstripped text, where
    # the star still expands instead of hiding.
    adapter = _sql_adapter(tmp_path, f"select $$*$$ as s from {RELATION}")
    _reads_every_column(adapter)


def test_unterminated_string_attributes_named_columns(tmp_path):
    adapter = _sql_adapter(tmp_path, f"select order_id, 'oops from {RELATION}")
    _assert_named_columns_only(adapter, "order_id", "status")


def test_quoted_identifier_star_keeps_columns(tmp_path):
    adapter = _sql_adapter(tmp_path, 'select * from "prod"."analytics"."orders"')
    _reads_every_column(adapter)


def test_backslash_escaped_quote_attributes_named_columns(tmp_path):
    adapter = _sql_adapter(tmp_path, f"select order_id, 'it\\'s' as s from {RELATION}")
    _assert_named_columns_only(adapter, "order_id", "status")


def test_dollar_quoted_body_reads_every_column(tmp_path):
    adapter = _sql_adapter(tmp_path, f"select $$select *$$ as s from {RELATION}")
    _reads_every_column(adapter)


def test_jinja_comment_apostrophe_keeps_named_attribution(tmp_path):
    adapter = _adapter(
        tmp_path,
        {
            "compiled_code": f"select order_id from {RELATION}",
            "raw_code": "{# don't touch #}\nselect order_id from {{ ref('orders') }}",
        },
    )
    assert CHILD in adapter.get_downstream_consumers(PARENT, "order_id").value
    assert adapter.get_downstream_consumers(PARENT, "status").value == []


def test_star_after_nested_looking_comment_reads_every_column(tmp_path):
    adapter = _sql_adapter(tmp_path, f"select /* a /* b */ hash(*) as h from {RELATION}")
    _reads_every_column(adapter)


# ---------------------------------------------------------------------------
# Valid SQL with dialect comments and backslashes stays attributable
# ---------------------------------------------------------------------------


def test_slash_comment_apostrophe_attributes_named_columns(tmp_path):
    adapter = _sql_adapter(tmp_path, f"select order_id // don't\nfrom {RELATION}")
    _assert_named_columns_only(adapter, "order_id", "status")


def test_hash_comment_apostrophe_attributes_named_columns(tmp_path):
    adapter = _sql_adapter(tmp_path, f"select order_id # customer's id\nfrom {RELATION}")
    _assert_named_columns_only(adapter, "order_id", "status")


def test_star_after_slash_comment_apostrophe_reads_every_column(tmp_path):
    adapter = _sql_adapter(tmp_path, f"select order_id // don't\n, hash(*) as h from {RELATION}")
    _reads_every_column(adapter)


def test_integer_division_multiplication_attributes_named_columns(tmp_path):
    adapter = _sql_adapter(tmp_path, f"select amount // 2 * 3 as x from {RELATION}")
    _assert_named_columns_only(adapter, "amount", "status")


def test_escaped_quote_in_literal_attributes_named_columns(tmp_path):
    adapter = _sql_adapter(tmp_path, f"select order_id, 'O\\'Reilly' as publisher from {RELATION}")
    _assert_named_columns_only(adapter, "order_id", "status")


def test_escaped_quote_in_filter_attributes_named_columns(tmp_path):
    adapter = _sql_adapter(
        tmp_path, f"select order_id from {RELATION} where status != 'it\\'s fine'"
    )
    _assert_named_columns_only(adapter, "status", "amount")


def test_backslash_replace_attributes_named_columns(tmp_path):
    adapter = _sql_adapter(
        tmp_path, f"select order_id, replace(status, '\\', '/') as s from {RELATION}"
    )
    _assert_named_columns_only(adapter, "status", "amount")


def test_like_escape_backslash_attributes_named_columns(tmp_path):
    adapter = _sql_adapter(
        tmp_path, f"select order_id from {RELATION} where status like '%\\_%' escape '\\'"
    )
    _assert_named_columns_only(adapter, "status", "amount")


def test_raw_jinja_escaped_quote_attributes_named_columns(tmp_path):
    adapter = _adapter(
        tmp_path,
        {
            "compiled_code": f"select order_id from {RELATION}",
            "raw_code": (
                "{% if var('x', none) is none %}"
                "{{ exceptions.warn('can\\'t find x') }}"
                "{% endif %}\nselect order_id from {{ ref('orders') }}"
            ),
        },
    )
    _assert_named_columns_only(adapter, "order_id", "status")


def test_double_quoted_escape_attributes_named_columns(tmp_path):
    adapter = _sql_adapter(
        tmp_path, f'select order_id from {RELATION} where status = "say \\"hi\\""'
    )
    _assert_named_columns_only(adapter, "status", "amount")


# ---------------------------------------------------------------------------
# Superset guard: every column the base rule keeps stays kept
# ---------------------------------------------------------------------------
# Frozen reference copy of the base star rule and mention match.
# Copied, not imported, so later edits to the adapter cannot move
# the floor this guard measures against.

_BARE_STAR_RE = re.compile(r"(?:\bselect\b(?:\s+distinct)?|,)\s*\*", re.IGNORECASE)
_QUALIFIED_STAR_RE = re.compile(r"\b([A-Za-z_][\w$]*)\s*\.\s*\*", re.IGNORECASE)
_FROM_REF_RE = re.compile(
    r"\b(?:from|join)\s+([A-Za-z_][\w$]*(?:\.[A-Za-z_][\w$]*)*)"
    r"(?:\s+(?:as\s+)?([A-Za-z_][\w$]*))?",
    re.IGNORECASE,
)
_FROM_ALIAS_KEYWORDS = frozenset(
    {
        "where",
        "on",
        "group",
        "order",
        "limit",
        "inner",
        "left",
        "right",
        "full",
        "cross",
        "join",
        "union",
        "select",
        "and",
        "or",
        "using",
        "having",
        "window",
        "qualify",
        "pivot",
        "lateral",
    }
)


def _normalize_ref(text: str) -> str:
    return text.replace('"', "").replace("`", "").replace("[", "").replace("]", "").strip().lower()


def _as_optional_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _parent_refs(node: dict[str, Any]) -> tuple[set[str], set[str]]:
    name = _normalize_ref(_as_optional_str(node.get("name")) or "")
    identifier = _normalize_ref(
        _as_optional_str(node.get("identifier") or node.get("alias")) or name
    )
    names = {name, identifier} - {""}
    refs = set(names)
    schema = _normalize_ref(_as_optional_str(node.get("schema")) or "")
    database = _normalize_ref(_as_optional_str(node.get("database")) or "")
    if schema:
        refs.update(f"{schema}.{base}" for base in names)
        if database:
            refs.update(f"{database}.{schema}.{base}" for base in names)
    relation = _normalize_ref(_as_optional_str(node.get("relation_name")) or "")
    if relation:
        parts = relation.split(".")
        refs.update(".".join(parts[index:]) for index in range(len(parts)))
    return refs, names


def _ref_is_parent(ref: str, refs: set[str], names: set[str]) -> bool:
    ref = _normalize_ref(ref)
    return ref in refs or ref.rsplit(".", 1)[-1] in names


def _star_reads_parent(sql: str, parent_node: dict[str, Any], child_node: dict[str, Any]) -> bool:
    normalized = _normalize_ref(sql)
    bare = _BARE_STAR_RE.search(normalized) is not None
    qualified = _QUALIFIED_STAR_RE.findall(normalized)
    if not bare and not qualified:
        return False
    refs, names = _parent_refs(parent_node)
    alias_map: dict[str, str] = {}
    sources: list[str] = []
    for ref, alias in _FROM_REF_RE.findall(normalized):
        sources.append(ref)
        if alias and alias not in _FROM_ALIAS_KEYWORDS:
            alias_map[alias] = ref
    depends_on = child_node.get("depends_on")
    depends = depends_on.get("nodes") if isinstance(depends_on, dict) else []
    parent_uid = _as_optional_str(parent_node.get("unique_id")) or ""
    depends_on_parent = parent_uid in (depends or [])
    if qualified:
        for alias in qualified:
            if alias in alias_map:
                if _ref_is_parent(alias_map[alias], refs, names):
                    return True
            elif alias in names or depends_on_parent:
                return True
        if not bare:
            return False
    if any(_ref_is_parent(source, refs, names) for source in sources):
        return True
    return depends_on_parent


def _mentions_identifier(text: str, name: str) -> bool:
    if not text or not name:
        return False
    pattern = re.compile(
        rf"(?<![A-Za-z0-9_]){re.escape(name)}(?![A-Za-z0-9_])",
        re.IGNORECASE,
    )
    return pattern.search(text) is not None


def _sql_child(sql: str) -> dict:
    return {"compiled_code": sql, "raw_code": sql}


# Every SQL text used above, plus tripwires for the simple star
# forms: stars inside comments and strings, a comma star in a
# literal, a CTE qualifier, a bare-name qualifier, an unbound
# alias, and a raw-only Jinja branch holding a star.
_CORPUS: list[dict] = [
    _sql_child(f"select order_id, hash(*) as h from {RELATION}"),
    _sql_child(f"select object_construct(*) as o from {RELATION}"),
    _sql_child(f"select * from (select * from {RELATION}) s"),
    _sql_child(f"select hash(o.*) as h from {RELATION} o"),
    _sql_child(f"select top 10 * from {RELATION}"),
    _sql_child(f"select top (10) * from {RELATION}"),
    _sql_child(f"select all * from {RELATION}"),
    _sql_child(f"select /*+ hint */ * from {RELATION}"),
    _sql_child(f"select /* note */ * from {RELATION}"),
    _sql_child(f"select distinct on (order_id) * from {RELATION}"),
    _sql_child(f"select top 10 * exclude (amount) from {RELATION}"),
    _sql_child(f"select distinct on (order_id) * exclude (amount) from {RELATION}"),
    _sql_child(f"select top 10 * ilike '%id%' from {RELATION}"),
    _sql_child(f"select x.* from {RELATION}"),
    _sql_child(f"select * from prod.analytics.customers c join {RELATION} o on c.id = o.order_id"),
    _sql_child(
        f"select orders.* from {RELATION} join raw.orders on {RELATION}.order_id = raw.orders.id"
    ),
    _sql_child("select * from prod.analytics.customers"),
    _sql_child(f"with c as (select * from {RELATION}) select c.* from c"),
    _sql_child(f"select o.* except (status) from {RELATION} o"),
    _sql_child(f"select to_json(o) as j from {RELATION} o"),
    _sql_child(f"select o from {RELATION} o"),
    _sql_child(f"select to_json(orders) as j from {RELATION}"),
    _sql_child(f"select o::varchar as j from {RELATION} o"),
    _sql_child(f"select to_json(o) as j from prod.analytics.customers c, {RELATION} o"),
    {
        "compiled_code": f"select o.order_id from {RELATION} o",
        "raw_code": "select o.order_id from {{ ref('orders') }} o",
    },
    _sql_child(f"select count(*) as n from {RELATION}"),
    _sql_child(f"select count( * ) as n from {RELATION}"),
    _sql_child(f"select amount * 2 as x from {RELATION}"),
    _sql_child(f"select (amount) * (2) as x from {RELATION}"),
    _sql_child(f"select amount * -2 as x from {RELATION}"),
    _sql_child(f"select amount * amount * 2 as x from {RELATION}"),
    _sql_child(f"select amount * case when amount > 0 then 2 else 1 end as x from {RELATION}"),
    _sql_child(f"select case when amount > 0 then amount end * 2 as x from {RELATION}"),
    _sql_child(f"with orders as (select order_id from {RELATION}) select order_id from orders"),
    _sql_child(
        f"with a as (select 1 as x), orders as (select order_id from {RELATION}) "
        "select order_id from orders"
    ),
    _sql_child(f"select '*' as s from {RELATION}"),
    _sql_child(f"select order_id /* * */ from {RELATION}"),
    _sql_child(
        f"select s.* from prod.analytics.customers s join {RELATION} o on s.id = o.order_id"
    ),
    _sql_child(f"select o.order_id from {RELATION} o"),
    _sql_child(f"with c as (select order_id from {RELATION}) select c.* from c"),
    _sql_child(f"select order_id from {RELATION}"),
    _sql_child(f"select order_id /* select * */ from {RELATION}"),
    _sql_child(f"select 'select *' as s from {RELATION}"),
    _sql_child(f"select $$*$$ as s from {RELATION}"),
    _sql_child(f"select 'oops from {RELATION}"),
    _sql_child(f"select order_id, 'oops from {RELATION}"),
    _sql_child('select * from "prod"."analytics"."orders"'),
    _sql_child(f"select order_id, 'it\\'s' as s from {RELATION}"),
    _sql_child(f"select $$select *$$ as s from {RELATION}"),
    {
        "compiled_code": f"select order_id from {RELATION}",
        "raw_code": "{# don't touch #}\nselect order_id from {{ ref('orders') }}",
    },
    _sql_child(f"select /* a /* b */ hash(*) as h from {RELATION}"),
    _sql_child(f"select order_id // don't\nfrom {RELATION}"),
    _sql_child(f"select order_id # customer's id\nfrom {RELATION}"),
    _sql_child(f"select order_id // don't\n, hash(*) as h from {RELATION}"),
    _sql_child(f"select amount // 2 * 3 as x from {RELATION}"),
    _sql_child(f"select order_id, 'O\\'Reilly' as publisher from {RELATION}"),
    _sql_child(f"select order_id from {RELATION} where status != 'it\\'s fine'"),
    _sql_child(f"select order_id, replace(status, '\\', '/') as s from {RELATION}"),
    _sql_child(f"select order_id from {RELATION} where status like '%\\_%' escape '\\'"),
    {
        "compiled_code": f"select order_id from {RELATION}",
        "raw_code": (
            "{% if var('x', none) is none %}"
            "{{ exceptions.warn('can\\'t find x') }}"
            "{% endif %}\nselect order_id from {{ ref('orders') }}"
        ),
    },
    _sql_child(f'select order_id from {RELATION} where status = "say \\"hi\\""'),
    _sql_child(f"select order_id, ', *' as s from {RELATION}"),
    _sql_child("select orders.* from prod.analytics.customers"),
    {"compiled_code": "", "raw_code": "select * from {{ ref('orders') }}"},
]


def _corpus_sql(child: dict) -> str:
    parts = [
        str(child.get(key) or "")
        for key in ("compiled_code", "raw_code", "compiled_sql", "raw_sql")
    ]
    return "\n".join(part for part in parts if part.strip())


def test_every_column_the_base_rule_keeps_stays_kept(tmp_path):
    parent_node = {
        "unique_id": PARENT,
        "name": "orders",
        "alias": "orders",
        "resource_type": "model",
        "schema": "analytics",
        "database": "prod",
    }
    for index, child in enumerate(_CORPUS):
        case_dir = tmp_path / f"case{index}"
        case_dir.mkdir()
        adapter = _adapter(case_dir, child)
        child_node = {"depends_on": {"nodes": [PARENT]}, **child}
        sql = _corpus_sql(child)
        star_reads = _star_reads_parent(sql, parent_node, child_node)
        for column in PARENT_COLUMNS:
            if not (star_reads or _mentions_identifier(sql, column)):
                continue
            result = adapter.get_downstream_consumers(PARENT, column)
            if isinstance(result, (Unknown, Failed)):
                continue
            assert result.value, f"case {index} column {column}: {sql!r}"


def test_long_dollar_run_classifies_in_linear_time(tmp_path):
    """A long dollar-laden string cannot hang lineage classification."""
    import time

    blob = "x$" * 32000
    adapter = _adapter(
        tmp_path,
        {"compiled_code": f"select status, '{blob}' as junk from {RELATION}", "raw_code": ""},
    )
    started = time.monotonic()
    assert CHILD in adapter.get_downstream_consumers(PARENT, "status").value
    assert time.monotonic() - started < 2


def test_qualified_star_aliases_match_the_simple_forms():
    """Token detection finds every qualified alias the textual form found."""
    from dataprune.adapters.dbt_adapter import _qualified_star_aliases

    old = re.compile(r"\b([A-Za-z_][\w$]*)\s*\.\s*\*", re.IGNORECASE)
    samples = [
        f"select hash(o.*) as h from {RELATION} o",
        f"select o . * from {RELATION} o",
        "select t.*, s.* from a t join b s",
        "select object_construct(s.*) as x from a s",
        "select t.** from a t",
        "select +$t.* from a t",
        "select amount * 2, count(*) from a",
    ]
    for sql in samples:
        assert _qualified_star_aliases(sql.lower()) == old.findall(sql.lower()), sql
    assert _qualified_star_aliases("select 9abc.* from a") == ["abc"]


def test_reused_from_alias_keeps_the_parents_binding(tmp_path):
    """A later table reusing an alias cannot hide the parent's star."""
    adapter = _sql_adapter(
        tmp_path,
        f"with a as (select t.* from {RELATION} t), "
        "b as (select 1 as k from other_table as t) "
        "select object_construct(s.*) as x from a s",
    )
    assert CHILD in adapter.get_downstream_consumers(PARENT, "status").value


def test_reused_from_alias_wrapped_star_keeps_the_parents_binding(tmp_path):
    """The wrapped-star reading also sees every alias binding."""
    adapter = _sql_adapter(
        tmp_path,
        f"with a as (select hash(t.*) as h from {RELATION} t), "
        "b as (select 1 as k from other_table as t) select h from a",
    )
    assert CHILD in adapter.get_downstream_consumers(PARENT, "status").value


@pytest.mark.parametrize(
    "sql",
    [
        f"select o.order_id from {RELATION} natural join other o",
        f"select o.s2 from {RELATION} as o (oid, s2, amt2)",
        f"select $2 from {RELATION}",
        f"pivot {RELATION} on order_id using sum(amount)",
        f"select columns(c -> c like '%tatus') from {RELATION}",
        f"select x from {RELATION} unpivot (v for k in (amount))",
        f"from {RELATION}",
        f"from {RELATION} o where o.amount > 1",
        f"with x as (select 1 as k) from {RELATION}",
        f"from other join {RELATION} using (order_id)",
        f"from other, {RELATION}",
        f"select order_id from other union all by name from {RELATION}",
        f"from {RELATION} |> where amount > 1",
        f"table {RELATION}",
        "select order_id from table(exclude_columns("
        f"input => table({RELATION}), columns => descriptor(amount)))",
        f"summarize {RELATION}",
        f"summarize from {RELATION}",
        f"describe {RELATION}",
        f"show {RELATION}",
        f"pivot_wider {RELATION} on order_id using sum(amount)",
        f"pivot_longer {RELATION} on amount into name k value v",
        f"select c.x from other c natural left semi join {RELATION}",
        f"select c.x from other c natural anti join {RELATION}",
        f"select #2 from {RELATION}",
    ],
    ids=[
        "natural-join",
        "alias-column-list",
        "positional",
        "pivot",
        "columns",
        "unpivot",
        "from-first",
        "from-first-where",
        "from-first-after-cte",
        "from-first-join",
        "from-first-comma-join",
        "from-first-set-op",
        "from-first-pipe",
        "table",
        "table-argument",
        "summarize",
        "summarize-from",
        "describe",
        "show",
        "pivot-wider",
        "pivot-longer",
        "natural-semi",
        "natural-anti",
        "hash-positional",
    ],
)
def test_implicit_read_reads_every_parent_column(tmp_path, sql):
    """A read with no column names cannot be attributed away."""
    adapter = _sql_adapter(tmp_path, sql)
    assert CHILD in adapter.get_downstream_consumers(PARENT, "status").value


def test_implicit_read_controls_stay_attributable(tmp_path):
    """Named reads, a columns column, and a string dollar do not count."""
    cases = [
        f"select order_id from {RELATION}",
        f"select columns from {RELATION}",
        f"select order_id, '$2' as junk from {RELATION}",
        f"select max(order_id) from {RELATION}",
        f"select cast(order_id as int) from {RELATION}",
        f"select extract(year from order_id) from {RELATION}",
        f"with x as (select order_id from {RELATION}) select order_id from x",
        f"from {RELATION} select order_id",
        f"from {RELATION} |> select order_id",
        f"with x as (from {RELATION} select order_id) select order_id from x",
        f"select order_id from {RELATION} where exists (select 1 from other)",
        f"select o.order_id from {RELATION} o, lateral table(flatten(input => o.items)) f",
        f"with o as (select order_id from {RELATION}) table o",
        f"select [order_id, amount] from {RELATION}",
        f"select arr[1] from {RELATION}",
        f'with "x" as (select order_id from {RELATION}) select order_id from "x"',
    ]
    for index, sql in enumerate(cases):
        (tmp_path / str(index)).mkdir()
        adapter = _sql_adapter(tmp_path / str(index), sql)
        assert adapter.get_downstream_consumers(PARENT, "status").value == [], sql


@pytest.mark.parametrize(
    "sql",
    [
        f'select "pivot", order_id from {RELATION}',
        f'select "pivot_wider", order_id from {RELATION}',
        f'select n.order_id from other as "natural" join {RELATION} using (order_id)',
        f'select "columns"(order_id) from {RELATION}',
        f'select "table" from {RELATION}',
        f'select order_id as "from" from {RELATION}',
        f'select order_id "as" from {RELATION}',
        f"select order_id, show from {RELATION}",
        f"select order_id, describe from {RELATION}",
        f"select order_id, summarize from {RELATION}",
        f"select order_id as show from {RELATION}",
        f"select order_id # 5 from {RELATION}",
        f"select (order_id) # 2 from {RELATION}",
        f"select `pivot`, order_id from {RELATION}",
        f"select [natural].order_id from other [natural] join {RELATION} using (order_id)",
    ],
    ids=[
        "pivot-quoted",
        "pivot-wider-quoted",
        "natural-quoted",
        "columns-quoted",
        "table-quoted",
        "from-quoted",
        "as-quoted",
        "show-column",
        "describe-column",
        "summarize-column",
        "show-aliased",
        "hash-xor",
        "hash-xor-paren",
        "pivot-backtick",
        "natural-bracket",
    ],
)
def test_quoted_keyword_and_misplaced_head_stays_attributable(tmp_path, sql):
    """A quoted keyword, a misplaced head, or `#` as an operator is not a read."""
    adapter = _sql_adapter(tmp_path, sql)
    assert adapter.get_downstream_consumers(PARENT, "status").value == [], sql


@pytest.mark.parametrize(
    "sql",
    [
        f"summarize {RELATION}",
        f"; summarize {RELATION}",
        f"select * from (summarize {RELATION})",
        f"with x as (select 1) summarize {RELATION}",
        f"select 1 union all summarize {RELATION}",
        f"describe {RELATION}",
        f"show {RELATION}",
        f"select * from (show {RELATION})",
        f"summarize from {RELATION}",
        f"select * from (describe from {RELATION})",
        f"select order_id, #2 from {RELATION}",
        f"select order_id from {RELATION} order by #2",
        f"select (#2) from {RELATION}",
        f"select -#2 from {RELATION}",
        f"select case when true then #2 end from {RELATION}",
        f"select [#2] from {RELATION}",
        f"select \"pivot\", note from {RELATION} where x = 'it\\'s'",
        f"select x, show from other where y in (select order_id from {RELATION}) and z = 'it\\'s'",
        f"select x, summarize from other where y in (select order_id from {RELATION})"
        " and z = 'it\\'s'",
    ],
    ids=[
        "summarize-start",
        "summarize-after-semicolon",
        "summarize-paren",
        "summarize-after-cte",
        "summarize-after-setop",
        "describe-start",
        "show-start",
        "show-paren",
        "summarize-from",
        "describe-from-paren",
        "hash-after-comma",
        "hash-after-by",
        "hash-paren",
        "hash-minus",
        "hash-then",
        "hash-bracket",
        "unreadable-fallback",
        "unreadable-fallback-show",
        "unreadable-fallback-summarize",
    ],
)
def test_positioned_implicit_read_reads_every_parent_column(tmp_path, sql):
    """A head at a statement start, or `#` with no operand before it, reads whole."""
    adapter = _sql_adapter(tmp_path, sql)
    assert CHILD in adapter.get_downstream_consumers(PARENT, "status").value, sql


@pytest.mark.parametrize(
    "sql",
    [
        f"select order_id glob #2 from {RELATION}",
        f"SELECT order_id GLOB #2 FROM {RELATION}",
        f"select order_id similar to #2 from {RELATION}",
        f"select order_id not similar to #2 from {RELATION}",
        f"select order_id like 'a' escape #2 from {RELATION}",
        f"select order_id at time zone #2 from {RELATION}",
        f"insert into z select order_id from {RELATION} returning #1",
        f"select substring(order_id from 1 for #2) from {RELATION}",
        f"select trim(leading #2 from order_id) from {RELATION}",
        f"select trim(trailing #2 from order_id) from {RELATION}",
        f"select trim(both #2 from order_id) from {RELATION}",
        f"select [x for x in l if #2 > 0] from {RELATION}",
    ],
    ids=[
        "hash-after-glob",
        "hash-after-glob-uppercase",
        "hash-after-similar-to",
        "hash-after-not-similar-to",
        "hash-after-escape",
        "hash-after-time-zone",
        "hash-after-returning",
        "hash-after-for",
        "hash-after-leading",
        "hash-after-trailing",
        "hash-after-both",
        "hash-after-if",
    ],
)
def test_hash_after_operator_word_reads_every_parent_column(tmp_path, sql):
    """A `#N` after an operator keyword is positional and reads whole."""
    adapter = _sql_adapter(tmp_path, sql)
    assert CHILD in adapter.get_downstream_consumers(PARENT, "status").value, sql


@pytest.mark.parametrize(
    "sql",
    [
        f"select order_id[#2] from {RELATION}",
        f"select [order_id + #2] from {RELATION}",
        f"select [order_id glob #2] from {RELATION}",
        f"select [1,2][#2] from {RELATION}",
    ],
    ids=[
        "hash-in-index",
        "hash-in-list",
        "hash-in-list-after-word",
        "hash-in-second-index",
    ],
)
def test_hash_inside_brackets_reads_every_parent_column(tmp_path, sql):
    """A `#N` inside brackets starts a positional reference and reads whole."""
    adapter = _sql_adapter(tmp_path, sql)
    assert CHILD in adapter.get_downstream_consumers(PARENT, "status").value, sql


@pytest.mark.parametrize(
    "sql",
    [
        f"select order_id like #2 from {RELATION}",
        f"select order_id ilike #2 from {RELATION}",
        f"select order_id not like #2 from {RELATION}",
        f"select order_id is distinct from #2 from {RELATION}",
        f"select order_id is not distinct from #2 from {RELATION}",
        f"select order_id between #2 and #3 from {RELATION}",
        f"select order_id in (#2) from {RELATION}",
        f"select order_id not in (#2) from {RELATION}",
        f"select order_id = any(#2) from {RELATION}",
        f"select order_id = all(#2) from {RELATION}",
        f"select order_id = some(#2) from {RELATION}",
        f"select order_id ^@ #2 from {RELATION}",
        f"select order_id <-> #2 from {RELATION}",
        f"select order_id ~~ #2 from {RELATION}",
        f"select order_id !~~ #2 from {RELATION}",
        f"select order_id || #2 from {RELATION}",
        f"select order_id >> #2 from {RELATION}",
        f"select @ #2 from {RELATION}",
        f"select not #2 from {RELATION}",
        f"select position(#2 in order_id) from {RELATION}",
        f"select extract(year from #2) from {RELATION}",
        f"select struct_pack(k := #2) from {RELATION}",
        f"select {{'a': #2}} from {RELATION}",
        f"select list_transform(l, x -> x + #2) from {RELATION}",
        f"select list_transform(l, lambda x: x + #2) from {RELATION}",
        f"select case #2 when 1 then #3 else #2 end from {RELATION}",
        f"select interval (#2) day from {RELATION}",
    ],
    ids=[
        "hash-after-like",
        "hash-after-ilike",
        "hash-after-not-like",
        "hash-after-is-distinct-from",
        "hash-after-is-not-distinct-from",
        "hash-after-between",
        "hash-after-in",
        "hash-after-not-in",
        "hash-after-any",
        "hash-after-all",
        "hash-after-some",
        "hash-after-match",
        "hash-after-distance",
        "hash-after-like-op",
        "hash-after-not-like-op",
        "hash-after-concat",
        "hash-after-rshift",
        "hash-after-abs",
        "hash-after-not",
        "hash-after-position",
        "hash-after-extract",
        "hash-after-assign",
        "hash-after-dict",
        "hash-after-lambda-arrow",
        "hash-after-lambda",
        "hash-after-case",
        "hash-after-interval",
    ],
)
def test_hash_after_plain_operator_keeps_reading_every_parent_column(tmp_path, sql):
    """A `#N` after an already-right operator keeps reading whole."""
    adapter = _sql_adapter(tmp_path, sql)
    assert CHILD in adapter.get_downstream_consumers(PARENT, "status").value, sql


@pytest.mark.parametrize(
    "sql",
    [
        f"select order_id, 7 # 2 from {RELATION}",
        f'select order_id, "glob" # 2 from {RELATION}',
        f"select case when true then order_id end # 2 from {RELATION}",
        f"select order_id, zone # 5 from {RELATION}",
        f"select order_id, [order] # 2 from {RELATION}",
    ],
    ids=[
        "xor-after-number",
        "xor-after-quoted-keyword",
        "xor-after-end",
        "xor-after-zone-without-time",
        "xor-after-bracket-name",
    ],
)
def test_hash_after_value_stays_an_operator(tmp_path, sql):
    """A `#` after a value, a quoted name, or a bare `zone` is XOR, not a read."""
    adapter = _sql_adapter(tmp_path, sql)
    assert adapter.get_downstream_consumers(PARENT, "status").value == [], sql


def test_hash_after_bare_glob_column_counts_as_declared_over_keep(tmp_path):
    """A column literally named `glob` before `#` counts: the keyword wins, safely."""
    adapter = _sql_adapter(tmp_path, f"select glob # 5 from {RELATION}")
    assert CHILD in adapter.get_downstream_consumers(PARENT, "status").value


def test_hash_inside_quoted_name_counts_as_declared_over_keep(tmp_path):
    """A quoted identifier containing `#N` counts: a quoted `#` is positional."""
    adapter = _sql_adapter(tmp_path, f'select "col #2" from {RELATION}')
    assert CHILD in adapter.get_downstream_consumers(PARENT, "status").value


@pytest.mark.parametrize(
    "sql",
    [
        f"create table z as summarize {RELATION}",
        f"create view v as describe {RELATION}",
        f"create view v as show {RELATION}",
        f"insert into z summarize {RELATION}",
        f"explain summarize {RELATION}",
        f"explain analyze summarize {RELATION}",
        f"prepare p as summarize {RELATION}",
        f"explain summarize from {RELATION}",
        f"prepare p as summarize from {RELATION}",
        f"create table z as summarize from {RELATION}",
    ],
    ids=[
        "create-table-summarize",
        "create-view-describe",
        "create-view-show",
        "insert-into-summarize",
        "explain-summarize",
        "explain-analyze-summarize",
        "prepare-summarize",
        "explain-summarize-from",
        "prepare-summarize-from",
        "create-table-summarize-from",
    ],
)
def test_statement_prefix_head_reads_every_parent_column(tmp_path, sql):
    """A head plus a relation reads whole past any statement prefix."""
    adapter = _sql_adapter(tmp_path, sql)
    assert CHILD in adapter.get_downstream_consumers(PARENT, "status").value, sql


@pytest.mark.parametrize(
    "sql",
    [
        f"select distinct show from {RELATION}",
        f"select order_id, show from {RELATION} union all select order_id, describe from {RELATION}",
        f"with x as (select order_id, show from {RELATION}) select order_id from x",
        f"select order_id from (select order_id, summarize from {RELATION})",
    ],
    ids=[
        "distinct-show",
        "union-show-describe",
        "cte-show",
        "subquery-summarize",
    ],
)
def test_select_list_head_stays_attributable(tmp_path, sql):
    """A head word inside a select list is a column name, not a read."""
    adapter = _sql_adapter(tmp_path, sql)
    assert adapter.get_downstream_consumers(PARENT, "status").value == [], sql


@pytest.mark.parametrize(
    "sql",
    [
        f"insert into other as show from {RELATION}",
        f"explain summarize from {RELATION}",
        f"insert into other summarize {RELATION}",
        f"create macro m() as table from {RELATION}",
    ],
    ids=[
        "insert-alias-show-from",
        "explain-summarize-from",
        "insert-summarize",
        "macro-as-table-from",
    ],
)
def test_prefix_and_head_contexts_compose(tmp_path, sql):
    """Prefix openings and head words count together."""
    adapter = _sql_adapter(tmp_path, sql)
    assert CHILD in adapter.get_downstream_consumers(PARENT, "status").value, sql


def test_select_list_head_stays_attributable_after_prefixes(tmp_path):
    """A select-list head word stays a name with the prefix contexts in."""
    adapter = _sql_adapter(tmp_path, f"select order_id, show from {RELATION}")
    assert adapter.get_downstream_consumers(PARENT, "status").value == []


@pytest.mark.parametrize(
    "sql",
    [
        f"select order_id, show from {RELATION} where amount = (1",
        f"select order_id, summarize from {RELATION} where amount = 1)",
        f"select order_id) #2 from {RELATION}",
    ],
    ids=[
        "unbalanced-open-show",
        "unbalanced-close-summarize",
        "unbalanced-close-hash",
    ],
)
def test_unbalanced_parens_count_paren_judged_reads(tmp_path, sql):
    """A select-list head or `#` after `)` counts when parens don't balance."""
    adapter = _sql_adapter(tmp_path, sql)
    assert CHILD in adapter.get_downstream_consumers(PARENT, "status").value, sql


def test_unbalanced_parentheses_count_every_from_first_read(tmp_path):
    """A stray paren makes block ends untrustworthy, so every opening from counts."""
    adapter = _sql_adapter(tmp_path, f"from other $$)$$ join {RELATION} using (order_id)")
    assert CHILD in adapter.get_downstream_consumers(PARENT, "status").value


_QUOTES = {"dq": ('"', '"'), "bt": ("`", "`"), "br": ("[", "]")}
_QUOTED_SHAPES = [
    ("where-select", "from {R} where {a}select{b} = 1"),
    ("alias-select", "from {R} as {a}select{b}"),
    ("union-alias", "from other as {a}union{b} join {R} using (id)"),
    ("except-comma", "from other {a}except{b}, {R}"),
    ("minus-alias", "from other as {a}minus{b} join {R} using (id)"),
    ("semicolon", "from other as {a};{b} join {R} using (id)"),
]


@pytest.mark.parametrize("qname", ["dq", "bt", "br"])
@pytest.mark.parametrize("sname,tmpl", _QUOTED_SHAPES, ids=[name for name, _ in _QUOTED_SHAPES])
def test_quoted_keyword_never_fools_the_block_check(tmp_path, qname, sname, tmpl):
    """A quoted keyword is an identifier, so the whole read still counts."""
    left, right = _QUOTES[qname]
    sql = tmpl.format(R=RELATION, a=left, b=right)
    adapter = _sql_adapter(tmp_path, sql)
    assert CHILD in adapter.get_downstream_consumers(PARENT, "status").value, sql


def test_unreadable_quoting_counts_every_from_first_read(tmp_path):
    """A backslash-escaped quote hides the quoting, so the coarse rule applies."""
    adapter = _sql_adapter(tmp_path, f"from {RELATION} where note = 'it\\'s' and \"select\" = 1")
    assert CHILD in adapter.get_downstream_consumers(PARENT, "status").value


def test_quoted_keyword_alias_with_column_list_reads_every_parent_column(tmp_path):
    """A quoted word is always an alias, even when it spells a keyword."""
    adapter = _sql_adapter(tmp_path, f'select w1 from {RELATION} as "where" (w1, w2, w3)')
    assert CHILD in adapter.get_downstream_consumers(PARENT, "status").value


def test_quoted_paren_keeps_the_cte_body_match(tmp_path):
    """A quoted `)` doesn't fool the CTE matcher, so the opening from counts."""
    adapter = _sql_adapter(tmp_path, f'with x as (select 1 ")") from {RELATION}')
    assert CHILD in adapter.get_downstream_consumers(PARENT, "status").value


def test_semicolon_in_plain_brackets_fails_closed(tmp_path):
    """A `;` no list or subscript can hold makes the quoting unreadable."""
    adapter = _sql_adapter(tmp_path, f"from other as [a;b,c] join {RELATION} using (order_id)")
    assert CHILD in adapter.get_downstream_consumers(PARENT, "status").value


def test_backtick_path_still_reads_whole(tmp_path):
    """A BigQuery backtick path counts, as before."""
    adapter = _sql_adapter(tmp_path, f"from `{RELATION}`")
    assert CHILD in adapter.get_downstream_consumers(PARENT, "status").value


def test_keyword_view_tokens_match_sql_tokens():
    """The view's tokens equal the reading's tokens; flags mark quoted spans."""
    from dataprune.adapters.dbt_adapter import _keyword_views, _readable_sql, _sql_tokens

    cases = [
        'select "order_id", `amount` from prod.analytics.orders',
        "select [order details] from t",
        'select "a""b", `c``d` from t',
        "select a[b[1]] from t",
        "select ΑΣ, İ from t",
        'from "prod"."analytics"."orders"',
        "select [order_id, amount] from t",
    ]
    for sql in cases:
        node = {"compiled_code": sql, "raw_code": sql}
        readings = _readable_sql(node)
        views = _keyword_views(node)
        for reading, view in zip(readings, views):
            assert view.tokens == _sql_tokens(reading), sql
    items = 'select "a""b" from t'
    node = {"compiled_code": items}
    (view, _) = _keyword_views(node)
    assert view.tokens == ["select", "ab", "from", "t"]
    assert view.quoted == [False, True, False, False]
    assert view.readable is True
    dotted = 'from "prod"."analytics"."orders"'
    node = {"compiled_code": dotted}
    (view, _) = _keyword_views(node)
    assert view.tokens == ["from", "prod", ".", "analytics", ".", "orders"]
    assert view.quoted == [False, True, True, True, True, True]
    assert view.readable is True
    bracketed = "select [order_id, amount] from t"
    node = {"compiled_code": bracketed}
    (view, _) = _keyword_views(node)
    assert view.quoted == [False] * len(view.tokens)
    assert view.readable is True
    nested = "select a[b[1]] from t"
    node = {"compiled_code": nested}
    (view, _) = _keyword_views(node)
    assert view.readable is False
    dotted_i = "select İ from t"
    node = {"compiled_code": dotted_i}
    (view, _) = _keyword_views(node)
    assert view.readable is False


def test_cte_named_like_the_parent_is_not_an_alias_column_list():
    """A CTE definition is not a table-alias binding."""
    from dataprune.adapters.dbt_adapter import _implicit_reads_parent

    parent = {"unique_id": PARENT, "name": "orders", "alias": "orders"}
    child = {"depends_on": {"nodes": [PARENT]}}
    sql = "with orders (a, b) as (select 1 as a, 2 as b) select a from orders"
    assert not _implicit_reads_parent((sql, sql), parent, child)
