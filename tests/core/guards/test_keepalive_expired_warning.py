# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Keep-alive guard must warn about expired tags only when one actually expired."""

from __future__ import annotations

from guard_contexts import make_guard_context
from helpers import make_column

from dataprune.core.guards.keep_alive import KeepAliveGuard, KeepAliveGuardConfig
from dataprune.core.models import ColumnMetadata


def _col(name: str) -> ColumnMetadata:
    return make_column(name, age_days=100)


class _Provider:
    def __init__(self, tags_map: dict, keep: set):
        self._tags_map = tags_map
        self._keep = keep

    def is_keep_alive(self, table: str, column: str) -> bool:
        return column in self._keep

    def get_keep_alive_tags(self, table: str, column: str) -> list:
        return self._tags_map.get(column, [])


def _run(tags_map: dict, keep: set) -> object:
    guard = KeepAliveGuard()
    return guard.run(
        [_col("clean_col"), _col("old_col")],
        KeepAliveGuardConfig(enabled=True),
        context=make_guard_context(keep_alive_provider=_Provider(tags_map, keep)),
    )


def test_no_tags_means_no_expired_warning():
    result = _run({}, set())
    assert "tags expired" not in (result.metadata.get("warning") or "")
    assert result.metadata["expired_tags_map"] == {}


def test_permanent_tag_means_no_expired_warning():
    result = _run({"clean_col": ["keep"]}, {"clean_col"})
    assert "tags expired" not in (result.metadata.get("warning") or "")
    assert result.metadata["expired_tags_map"] == {}


def test_one_expired_tag_warns_only_for_that_column():
    result = _run(
        {"old_col": [{"tag": "keep", "expires_at": "2020-01-01"}]},
        {"old_col"},
    )
    warning = result.metadata.get("warning") or ""
    assert "keep-alive tags expired for 1 column(s): old_col" in warning
    assert "clean_col" not in warning
    assert list(result.metadata["expired_tags_map"]) == ["old_col"]


def test_all_expired_tags_still_warn_when_not_keep_alive():
    """File providers report an all-expired tag set as not keep-alive, so
    the guard must fetch tags (and warn) even when is_keep_alive is False."""
    result = _run(
        {"old_col": [{"tag": "keep", "expires_at": "2020-01-01"}]},
        set(),
    )
    warning = result.metadata.get("warning") or ""
    assert "keep-alive tags expired for 1 column(s): old_col" in warning
    assert list(result.metadata["expired_tags_map"]) == ["old_col"]
    assert "expired" in result.reasons["old_col"]


def test_expired_warning_names_only_reentered_columns():
    """The expired-tag warning names columns that actually re-entered,
    not columns kept by another live hold.

    clean_col carries an expired tag AND a live hold tag, so it stays
    kept; old_col carries only the expired tag, so it re-enters. The
    warning must name old_col only: naming every column with an
    expired tag (including kept ones) would claim clean_col was
    treated as unprotected when it was not.
    """
    result = _run(
        {
            "clean_col": [
                {"tag": "keep", "expires_at": "2020-01-01"},
                {"tag": "keep"},
            ],
            "old_col": [{"tag": "keep", "expires_at": "2020-01-01"}],
        },
        {"clean_col"},
    )
    assert [c.name for c in result.failed] == ["clean_col"]
    assert [c.name for c in result.passed] == ["old_col"]
    warning = result.metadata.get("warning") or ""
    assert "keep-alive tags expired for 1 column(s): old_col" in warning
    assert "clean_col" not in warning
    assert "treated as unprotected" in warning
