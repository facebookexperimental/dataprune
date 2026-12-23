# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Audited expiring keep-alive.

Old tags without actor + timestamp read back None. Expired tags
surface a run-level warning (treated as unprotected, column
re-enters the pipeline), not only per-column reasons.
"""

from __future__ import annotations

from datetime import date

from dataprune.adapters.protocols import ColumnReport, Known
from dataprune.core.models import KeepAliveTag


def test_legacy_tag_without_audit_fields_reads_none():
    tag = KeepAliveTag.from_raw({"tag": "keep", "reason": "old"})
    assert tag.actor is None
    assert tag.created_at is None
    assert KeepAliveTag.from_raw("keep").actor is None


def test_expired_tag_surfaces_run_warning():
    from dataprune.core.config import DataPruneConfig
    from dataprune.core.pipeline import DataPrunePipeline

    class _ExpiredProvider:
        def is_keep_alive(self, table, column):
            return True

        def get_keep_alive_tags(self, table, column):
            return [{"tag": "keep", "reason": "lapsed", "expires_at": "2020-01-01"}]

    class _SchemaUsage:
        # No kind distinction: previously this fake had no with-kind method.
        declared_capabilities = {"column_kind": False}

        def get_all_columns(self, table):
            from dataprune.adapters.protocols import SchemaColumn

            return [SchemaColumn(name="c_exp")]

        def get_column_usage(self, table, window_days):
            return [
                ColumnReport(
                    name="c_exp",
                    table=table,
                    query_count=Known(0),
                    created_on=Known(date(2020, 1, 1)),
                    data_type=Known("VARCHAR"),
                ),
            ]

    provider = _ExpiredProvider()
    adapter = _SchemaUsage()
    config = DataPruneConfig(table="t")
    config.keep_alive_guard.enabled = True
    config.column_kind_guard.enabled = False
    config.cleanup_list_guard.enabled = False
    config.lineage_guard.enabled = False
    config.pii_guard.enabled = False
    config.critical_guard.protected_columns = []
    config.critical_guard.protected_patterns = []
    config.circuit_breaker.max_prune_fraction = 1.0
    pipeline = DataPrunePipeline(
        usage_provider=adapter,
        schema_provider=adapter,
        keep_alive_provider=provider,
        config=config,
    )
    result = pipeline.run("t")
    assert "keep_alive" in result.warnings
    assert "expired" in result.warnings["keep_alive"]
    assert "c_exp" in result.warnings["keep_alive"]
    # Expired tag no longer protects: column continues past keep_alive.
    assert "c_exp" in result.prunable or any(s.name == "keep_alive_passed" for s in result.funnel)


def test_duplicate_column_names_accumulate_parse_errors() -> None:
    from dataprune.core.guards.base import GuardContext
    from dataprune.core.guards.keep_alive import KeepAliveGuard, KeepAliveGuardConfig
    from dataprune.core.models import ColumnMetadata

    class _Provider:
        def is_keep_alive(self, table, column):
            return True

        def get_keep_alive_tags(self, table, column):
            if table == "t1":
                return [{"tag": "keep", "reason": "first", "expires_at": "not-a-date", "k1": "x"}]
            return [{"tag": "keep", "reason": "second", "expires_at": "also-bad", "k2": "y"}]

    cols = [
        ColumnMetadata(name="c", table="t1", query_count=0, created_date="2020-01-01"),
        ColumnMetadata(name="c", table="t2", query_count=0, created_date="2020-01-01"),
    ]
    context = GuardContext(keep_alive_provider=_Provider())
    result = KeepAliveGuard().run(cols, KeepAliveGuardConfig(), context=context)
    errors = result.metadata["expiry_parse_errors"]["c"]
    assert len(errors) == 2
    assert "not-a-date" in errors[0]
    assert "also-bad" in errors[1]
    assert "k1" in result.metadata["warning"]
    assert "k2" in result.metadata["warning"]
