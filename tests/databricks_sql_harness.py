# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Execute Databricks SQL templates in DuckDB, via sqlglot transpilation.

Test-only harness for the SQL-execution checks: transpile a template from
Databricks to DuckDB, map the ``system.*`` relations to bare DuckDB
tables, bind the named parameters, and run it. Other layers reuse it for
their own templates.
"""

from __future__ import annotations

import pytest
import sqlglot
from sqlglot import exp

duckdb = pytest.importorskip("duckdb")


def _timestamp_add_to_interval(node: exp.TimestampAdd) -> exp.Expression:
    """``TIMESTAMP_ADD(ts, amount, unit)`` as naive-timestamp interval math.

    sqlglot 26.7 emits ``TIMESTAMP_ADD``, which DuckDB 1.2.2 (the pinned
    lane version) does not know; newer sqlglot emits the interval form
    directly. The CAST keeps the arithmetic on naive timestamps, so it
    needs no time-zone support.
    """
    amount = node.args.get("expression")
    unit = node.args.get("unit")
    if amount is None or unit is None:
        return node
    return exp.Add(
        this=exp.Cast(this=node.this.copy(), to=exp.DataType.build("TIMESTAMP")),
        expression=exp.Interval(this=amount.copy(), unit=unit.copy()),
    )


def _negate_sum(node: exp.Mul) -> exp.Expression | None:
    """``(a + b) * -1`` as ``-(a + b)``, or None when it is not that shape.

    sqlglot 26.7's generator prints ``Mul(Add, -1)`` without parens
    (``a + b * -1``), changing the meaning. This is how ``date_sub`` of
    a compound expression arrives: the parser builds the correct
    ``(a + b) * -1`` tree and the generator drops the parens. The
    ``Paren`` wrapper forces them back.
    """
    this = node.args.get("this")
    factor = node.args.get("expression")
    if (
        isinstance(this, (exp.Add, exp.Sub))
        and isinstance(factor, exp.Literal)
        and factor.this == "-1"
    ):
        return exp.Neg(this=exp.Paren(this=this.copy()))
    return None


def transpile_to_duckdb(sql: str) -> str:
    """A Databricks template as runnable DuckDB SQL."""
    try:
        parsed = sqlglot.parse_one(sql, read="databricks")
    except Exception as exc:
        raise AssertionError(f"Template does not parse as Databricks SQL: {exc}") from exc
    # Repair the ``(a + b) * -1`` trees sqlglot builds for ``date_sub``
    # BEFORE transpiling: after transpiling they are already mangled
    # into ``a + b * -1`` and no longer match this shape.
    for node in list(parsed.find_all(exp.Mul)):
        replacement = _negate_sum(node)
        if replacement is not None:
            node.replace(replacement)
    try:
        transpiled = sqlglot.transpile(
            parsed.sql(dialect="databricks"), read="databricks", write="duckdb"
        )[0]
    except Exception as exc:
        raise AssertionError(f"Template does not transpile to DuckDB: {exc}") from exc
    parsed = sqlglot.parse_one(transpiled, read="duckdb")
    for node in list(parsed.find_all(exp.TimestampAdd)):
        node.replace(_timestamp_add_to_interval(node))
    for table in parsed.find_all(exp.Table):
        if table.catalog == "system":
            replacement = exp.to_table(table.name)
            alias = table.args.get("alias")
            if alias is not None:
                # Keep the alias: the template may reference the table
                # through it (for example in a JOIN condition).
                replacement.set("alias", alias)
            table.replace(replacement)
    return parsed.sql(dialect="duckdb")


def duckdb_connection():
    """A fresh in-memory DuckDB connection."""
    conn = duckdb.connect()
    # Databricks' timestamp_seconds has no DuckDB spelling: the product
    # binds whole seconds, so a second-precision reconstruction matches.
    conn.execute("CREATE MACRO timestamp_seconds(x) AS (to_timestamp(x)::TIMESTAMP)")
    return conn


def execute(conn, sql: str, params: dict[str, object] | None = None) -> list[tuple]:
    """Transpile and execute one template, returning plain tuples."""
    rows = conn.execute(transpile_to_duckdb(sql), params or {}).fetchall()
    return [tuple(row) for row in rows]
