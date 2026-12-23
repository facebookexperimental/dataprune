# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""DuckDB identifier quoting: column names are validated on the CREATE path."""

from __future__ import annotations

import pytest

from dataprune.adapters.duckdb_adapter import DuckDBAdapter


def test_column_name_injection_rejected(monkeypatch):
    """Column identifiers are validated through _quote_identifier on both paths.

    Behavioral: spy on the module-level _quote_identifier and assert the
    primary CREATE path routes every column through it, so interpolating
    a column name into the statement directly fails here.
    """
    import dataprune.adapters.duckdb_adapter as dk

    calls: list[str] = []
    orig = dk._quote_identifier

    # Direct validation — valid identifiers pass, invalid raise
    assert orig("valid_col") == '"valid_col"'
    assert orig("_private") == '"_private"'
    with pytest.raises(ValueError):
        orig('bad col"; DROP--')
    with pytest.raises(ValueError, match="Invalid SQL identifier"):
        orig("bad-col")
    with pytest.raises(ValueError, match="Invalid SQL identifier"):
        orig("123invalid")

    # Spy: primary CREATE path must route every column through _quote_identifier
    monkeypatch.setattr(
        dk,
        "_quote_identifier",
        lambda n: (calls.append(n), orig(n))[1],
    )
    a = DuckDBAdapter(table_name="t", num_columns=25, seed=7)
    cols = a.get_all_columns("t")
    # Every column must have been validated (table name adds +1 call)
    assert [c.name for c in cols if c.name not in calls] == [], (
        f"Columns not validated via _quote_identifier: {[c.name for c in cols if c.name not in calls]}"
    )
    # Observed: 25 cols -> 26 calls (25 cols + 1 table)
    assert len(calls) >= len(cols)
