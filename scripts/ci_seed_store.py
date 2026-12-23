# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Seed a store with one approved column, for the emit smoke test.

The seeded record mirrors a scan result: one prunable column with an
evidence card and an approval, with null keep-alive provenance as
scans now record, so emit reads it instead of refusing it.

Usage:
    python scripts/ci_seed_store.py <store-path>
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
from pathlib import Path

from dataprune.cli.app import open_sqlite_services
from dataprune.core.models import ColumnMetadata, EvidenceCard, Verdict
from dataprune.core.runs import RUN_RECORD_VERSION, RunRecord
from dataprune.services.scan_save import save_table_scan


def main(argv: list[str] | None = None) -> int:
    """Seed the store at the given path with one approved column."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("store", type=Path, help="Path of the store to seed.")
    args = parser.parse_args(argv)
    record = {
        "run_id": "ci-emit-smoke",
        "recorded_at": "2026-09-08T00:00:00+00:00",
        "table": "synthetic_wide_table",
        "adapter": "duckdb",
        "record_version": RUN_RECORD_VERSION,
        "funnel": {"discovered": 10, "usage_passed": 5, "final_prunable": 1},
        "prunable": ["Client Org/Team"],
        "halted": False,
        "halt_reason": None,
        "warnings": {},
        "not_evaluated": [],
        "evaluated_per_column": {},
        "error": None,
        "failed_stage": None,
        "notify_error": None,
    }
    rec = RunRecord.from_dict(record)
    card = EvidenceCard(
        column=ColumnMetadata(
            name="Client Org/Team",
            table="synthetic_wide_table",
            query_count=None,
            created_date="",
        ),
        verdict=Verdict.PRUNE,
        checks=[],
    )
    rec = dataclasses.replace(rec, evidence_cards=[card], total_columns=1)
    services = open_sqlite_services(str(args.store))
    try:
        save_table_scan(services.runs, services.recommendations, rec)
        services.recommendations.record_observation(
            "duckdb",
            "synthetic_wide_table",
            {"Client Org/Team": "VARCHAR"},
            schema_fingerprint="fp",
            run_id="ci-emit-smoke",
        )
        services.recommendations.record_decision(
            "duckdb",
            "synthetic_wide_table",
            "Client Org/Team",
            actor="ci",
            action="approve",
            reason="ok",
        )
    finally:
        services.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
