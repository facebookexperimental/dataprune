# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Service errors carry their routing fields; re-exports are identical."""

from __future__ import annotations

from dataprune.core import recommendations, runs
from dataprune.services import errors
from dataprune.storage.contracts import StaleVersionError


def test_decision_input_error_carries_usage():
    from dataprune.errors import DataPruneError

    assert errors.DecisionInputError("blank actor").usage is False
    assert errors.DecisionInputError("past expiry", usage=True).usage is True
    assert issubclass(errors.DecisionInputError, DataPruneError)
    assert not issubclass(errors.DecisionInputError, ValueError)
    assert str(errors.DecisionInputError("blank actor")) == "blank actor"


def test_decision_refused_carries_kind_and_detail():
    err = errors.DecisionRefusedError("live_hold", "held by bob")
    assert err.kind == "live_hold"
    assert err.detail == "held by bob"


def test_stale_version_carries_current():
    assert StaleVersionError(7).current == 7


def test_idempotency_conflict_has_a_message():
    assert str(errors.IdempotencyConflictError())


def test_reexported_errors_are_the_original_classes():
    assert errors.IllegalTransitionError is recommendations.IllegalTransitionError
    assert errors.RecommendationNotFoundError is recommendations.RecommendationNotFoundError
    assert errors.StoredRunError is runs.StoredRunError
    assert errors.EvidenceUndecodableError is runs.EvidenceUndecodableError


def test_recorded_unconfirmed_names_the_read_back():
    err = errors.DecisionRecordedUnconfirmedError()
    assert "reading it back failed" in str(err)
