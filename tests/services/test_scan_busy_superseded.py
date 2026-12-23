# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""A busy store while labelling a superseded save keeps the save.

The label only picks between two wordings for a step that
already recorded superseded and wrote nothing, so a busy read
falls back to the superseded wording instead of failing the
scan over tables that already recorded.
"""

from __future__ import annotations

from types import SimpleNamespace

from dataprune.services.scan import _report_saved_table
from dataprune.storage.contracts import StoreBusyError, StoreUnavailableError


class _BusyRecommendations:
    def recommendations_refreshed(self, key):
        raise StoreBusyError("store busy")

    def latest_by_column(self, adapter, table):
        return {}

    def reenter_expired_keep_alives(self, adapter, table, columns, *, now=None):
        return SimpleNamespace(reentered=[], reject_credited=[])

    def reenter_expired_rejections(self, adapter, table, columns, *, now=None):
        return SimpleNamespace(notes=[], reject_credited=[])


class _Reporter:
    def __init__(self) -> None:
        self.saved = []

    def table_saved(self, table, saved) -> None:
        self.saved.append(saved)

    def table_saved_absent(self, table, saved, absent) -> None:
        pass

    def keep_alive_expired(self, reentered) -> None:
        pass

    def reentry_notes(self, table, notes) -> None:
        pass

    def rejection_expired(self, credited) -> None:
        pass


def test_busy_store_falls_back_to_superseded_label() -> None:
    reporter = _Reporter()
    request = SimpleNamespace(
        adapter_name="duckdb",
        cfg=SimpleNamespace(store=SimpleNamespace(path="store.db")),
    )
    deps = SimpleNamespace(
        services=SimpleNamespace(recommendations=_BusyRecommendations()),
        pipeline=SimpleNamespace(run_id="run1"),
    )
    result = SimpleNamespace(
        data_source_failures=[],
        prunable=[],
        kept=[],
        needs_review=[],
    )
    outcome = SimpleNamespace(failed_step=None, proposals=None, superseded=True)
    failed = _report_saved_table(request, deps, "t", result, outcome, {}, None, reporter)
    assert failed is None
    assert len(reporter.saved) == 1
    assert reporter.saved[0].outcome_kind == "superseded"


class _UnavailableRecommendations(_BusyRecommendations):
    def recommendations_refreshed(self, key):
        raise StoreUnavailableError("disk gone")


def test_unavailable_store_falls_back_to_superseded_label(caplog) -> None:
    """A non-busy store error while labelling still reports superseded.

    The label only picks the wording for a step that already
    recorded superseded, so the error is logged and the table
    keeps its label instead of aborting the remaining tables.
    """
    reporter = _Reporter()
    request = SimpleNamespace(
        adapter_name="duckdb",
        cfg=SimpleNamespace(store=SimpleNamespace(path="store.db")),
    )
    deps = SimpleNamespace(
        services=SimpleNamespace(recommendations=_UnavailableRecommendations()),
        pipeline=SimpleNamespace(run_id="run1"),
    )
    result = SimpleNamespace(
        data_source_failures=[],
        prunable=[],
        kept=[],
        needs_review=[],
    )
    outcome = SimpleNamespace(failed_step=None, proposals=None, superseded=True)
    with caplog.at_level("WARNING"):
        failed = _report_saved_table(request, deps, "t", result, outcome, {}, None, reporter)
    assert failed is None
    assert len(reporter.saved) == 1
    assert reporter.saved[0].outcome_kind == "superseded"
    assert (
        "Could not label the superseded save for 't' "
        "(StoreUnavailableError); reporting it as superseded: disk gone"
    ) in caplog.text
