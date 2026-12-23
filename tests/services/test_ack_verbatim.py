# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Acknowledgements keep the table, run id and column names they were given."""

from types import SimpleNamespace

import pytest
from fakes_storage import FakeDecisionRepo
from store_harness import SqliteStore

from dataprune.cli.commands.checklist import _stored_acknowledgements_for_record
from dataprune.core.recommendations import UnevaluatedAcknowledgement
from dataprune.services.recommendations import RecommendationService


@pytest.fixture(params=["sqlite", "memory"])
def repo(request, tmp_path):
    """Both decision repos."""
    if request.param == "sqlite":
        store = SqliteStore(tmp_path / "s.db")
        yield store._repo
        store.close()
    else:
        yield FakeDecisionRepo()


def ack(columns, *, table=" t ", run_id=" r1 "):
    """One lineage acknowledgement."""
    return UnevaluatedAcknowledgement(
        guard="lineage",
        reason="ok",
        actor="u",
        run_id=run_id,
        adapter="duckdb",
        table=table,
        columns=columns,
    )


def test_table_run_and_columns_are_stored_verbatim(repo):
    """The table, run id and column names round-trip exactly; blank columns drop."""
    service = RecommendationService(repo)
    service.record_unevaluated_acknowledgement(ack([" c", "c ", "  "]))
    found = service.unevaluated_acknowledgements(adapter="duckdb", table=" t ", run_id=" r1 ")
    assert [a.columns for a in found] == [[" c", "c "]]
    assert not service.unevaluated_acknowledgements(adapter="duckdb", table="t")
    assert not service.unevaluated_acknowledgements(adapter="duckdb", run_id="r1")


def test_checklist_credits_only_the_acknowledged_column(repo):
    """An acknowledgement for " c" covers " c", never the different column "c"."""
    service = RecommendationService(repo)
    for column in (" c", "c"):
        service.propose("duckdb", "t", column, schema_fingerprint="fp", run_id="r1")
        service.record_decision(
            "duckdb", "t", column, actor="u", action="approve", reason="x", force=True
        )
    service.record_unevaluated_acknowledgement(ack([" c"], table="t", run_id="r1"))
    rec = SimpleNamespace(
        adapter="duckdb", table="t", run_id="r1", prunable=[" c", "c"], needs_review=[]
    )
    assert [a.columns for a in _stored_acknowledgements_for_record(service, rec)] == [[" c"]]


def test_checklist_matches_a_spaced_table_and_run(repo):
    """A record whose table and run id carry spaces finds its acknowledgement."""
    service = RecommendationService(repo)
    service.propose("duckdb", " t ", "c", schema_fingerprint="fp", run_id=" r1 ")
    service.record_decision(
        "duckdb", " t ", "c", actor="u", action="approve", reason="x", force=True
    )
    service.record_unevaluated_acknowledgement(ack(["c"]))
    rec = SimpleNamespace(
        adapter="duckdb", table=" t ", run_id=" r1 ", prunable=["c"], needs_review=[]
    )
    assert [a.columns for a in _stored_acknowledgements_for_record(service, rec)] == [["c"]]
