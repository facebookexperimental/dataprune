# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Regression: from_dict must validate per-item for funnel and prunable."""

from __future__ import annotations

import pytest

from dataprune.core.models import (
    ColumnMetadata,
    EvidenceCard,
    FunnelStage,
    GuardCheckDetail,
    Verdict,
)
from dataprune.core.runs import RUN_RECORD_VERSION, EvidencePayload, RunRecord


def _base_dict(**overrides):
    base = {
        "run_id": "r1",
        "recorded_at": "2026-08-12T00:00:00+00:00",
        "table": "tbl",
        "adapter": "duckdb",
        "funnel": {"discovered": 10, "with_lineage": -1},
        "prunable": ["good", "col_b"],
        "halted": False,
        "record_version": RUN_RECORD_VERSION,
    }
    base.update(overrides)
    return base


# ---- funnel per-item validation ----


def test_funnel_string_value_rejected():
    d = _base_dict(funnel={"discovered": "bad"})
    with pytest.raises(TypeError, match="funnel values"):
        RunRecord.from_dict(d)


def test_funnel_nested_dict_value_rejected():
    d = _base_dict(funnel={"active": {"nested": 1}})
    with pytest.raises(TypeError, match="funnel values"):
        RunRecord.from_dict(d)


def test_funnel_bool_value_rejected():
    d = _base_dict(funnel={"bad": True})
    with pytest.raises(TypeError, match="funnel values"):
        RunRecord.from_dict(d)


# ---- prunable per-item validation ----


def test_prunable_dict_item_rejected():
    d = _base_dict(prunable=["good", {"dict": 1}])
    with pytest.raises(TypeError, match="prunable items"):
        RunRecord.from_dict(d)


def test_prunable_int_item_rejected():
    d = _base_dict(prunable=["good", 123])
    with pytest.raises(TypeError, match="prunable items"):
        RunRecord.from_dict(d)


def test_prunable_none_item_rejected():
    d = _base_dict(prunable=["good", None])
    with pytest.raises(TypeError, match="prunable items"):
        RunRecord.from_dict(d)


def test_prunable_valid_roundtrips():
    rec = RunRecord.from_dict(_base_dict(prunable=["a", "b_c"]))
    assert rec.prunable == ["a", "b_c"]
    assert RunRecord.from_dict(rec.to_dict()) == rec


# ---- record shell: shape, required keys, unknown keys ----


def test_non_object_record_rejected():
    with pytest.raises(TypeError, match="expected a JSON object"):
        RunRecord.from_dict(["not", "an", "object"])


def test_missing_required_keys_rejected():
    d = _base_dict()
    del d["run_id"]
    del d["table"]
    with pytest.raises(ValueError, match="missing required key"):
        RunRecord.from_dict(d)


def test_unknown_keys_rejected():
    with pytest.raises(ValueError, match="unknown key"):
        RunRecord.from_dict(_base_dict(bogus_key=1))


def test_newer_record_version_refuses_before_unknown_keys():
    """A newer version refuses as too new even with unknown keys present."""
    with pytest.raises(Exception, match="written by a newer DataPrune"):
        RunRecord.from_dict(_base_dict(record_version=RUN_RECORD_VERSION + 1, bogus_key=1))


def test_newer_record_version_without_new_keys_refuses():
    with pytest.raises(Exception, match="written by a newer DataPrune"):
        RunRecord.from_dict(_base_dict(record_version=RUN_RECORD_VERSION + 1))


def test_newer_record_version_raises_standalone_error():
    """The too-new error stands outside the corrupt-row handlers."""
    from dataprune.core.runs import RunRecordTooNewError, StoredRunError

    assert not issubclass(RunRecordTooNewError, StoredRunError)
    assert not issubclass(RunRecordTooNewError, ValueError)
    with pytest.raises(RunRecordTooNewError, match="written by a newer DataPrune"):
        RunRecord.from_dict(_base_dict(record_version=RUN_RECORD_VERSION + 1, bogus_key=1))


def test_too_new_message_names_record_or_falls_back():
    from dataprune.core.runs import RunRecordTooNewError

    named = RunRecordTooNewError("run1", "tbl", RUN_RECORD_VERSION + 1)
    assert str(named) == (
        "run run1 for table tbl was written by a newer DataPrune "
        f"(run record version {RUN_RECORD_VERSION + 1}; this DataPrune reads version "
        f"{RUN_RECORD_VERSION}): "
        "upgrade DataPrune to read it; the store is not corrupt"
    )
    fallback = RunRecordTooNewError(None, "tbl", RUN_RECORD_VERSION + 1)
    assert str(fallback).startswith("a stored run was written by a newer DataPrune")
    assert "upgrade DataPrune" in str(fallback)


def test_funnel_non_object_rejected():
    with pytest.raises(TypeError, match="funnel must be an object"):
        RunRecord.from_dict(_base_dict(funnel=["discovered"]))


def test_funnel_int_key_rejected():
    with pytest.raises(TypeError, match="funnel keys"):
        RunRecord.from_dict(_base_dict(funnel={1: 10}))


def test_prunable_non_array_rejected():
    with pytest.raises(TypeError, match="prunable must be an array"):
        RunRecord.from_dict(_base_dict(prunable={"a": 1}))


# ---- evaluated map, kept-on-request, version ----


def test_evaluated_per_column_non_object_rejected():
    with pytest.raises(TypeError, match="evaluated_per_column must be an object"):
        RunRecord.from_dict(_base_dict(evaluated_per_column=["usage"]))


def test_evaluated_per_column_bad_shapes_rejected():
    with pytest.raises(TypeError, match="guard keys"):
        RunRecord.from_dict(_base_dict(evaluated_per_column={1: {}}))
    with pytest.raises(TypeError, match="column map must be an object"):
        RunRecord.from_dict(_base_dict(evaluated_per_column={"usage": ["a"]}))
    with pytest.raises(TypeError, match="column keys"):
        RunRecord.from_dict(_base_dict(evaluated_per_column={"usage": {1: True}}))
    with pytest.raises(TypeError, match="values must be booleans"):
        RunRecord.from_dict(_base_dict(evaluated_per_column={"usage": {"a": "yes"}}))


def test_kept_on_request_non_array_rejected():
    with pytest.raises(TypeError, match="kept_on_request must be an array"):
        RunRecord.from_dict(_base_dict(kept_on_request={"a": "b"}))


def test_kept_on_request_bad_item_rejected():
    with pytest.raises(TypeError, match="must be an object"):
        RunRecord.from_dict(_base_dict(kept_on_request=["a"]))
    with pytest.raises(TypeError, match="name must be a string"):
        RunRecord.from_dict(_base_dict(kept_on_request=[{"name": 1, "source": "tag"}]))
    with pytest.raises(TypeError, match="source must be a string"):
        RunRecord.from_dict(_base_dict(kept_on_request=[{"name": "a", "source": 2}]))


def test_record_version_missing_or_non_integer_rejected():
    d = _base_dict()
    del d["record_version"]
    with pytest.raises(TypeError, match="record_version is required"):
        RunRecord.from_dict(d)
    with pytest.raises(TypeError, match="record_version must be an integer"):
        RunRecord.from_dict(_base_dict(record_version="1"))
    with pytest.raises(TypeError, match="record_version must be an integer"):
        RunRecord.from_dict(_base_dict(record_version=True))


# ---- scalar fields ----


def test_required_string_fields_rejected():
    with pytest.raises(TypeError, match="run_id must be a string"):
        RunRecord.from_dict(_base_dict(run_id=1))
    with pytest.raises(TypeError, match="table must be a string"):
        RunRecord.from_dict(_base_dict(table=None))
    with pytest.raises(TypeError, match="adapter must be a string"):
        RunRecord.from_dict(_base_dict(adapter=["duckdb"]))


def test_halted_non_boolean_rejected():
    with pytest.raises(TypeError, match="halted must be a boolean"):
        RunRecord.from_dict(_base_dict(halted="false"))


def test_keep_alive_file_existed_non_boolean_rejected():
    with pytest.raises(TypeError, match="keep_alive_file_existed must be a boolean"):
        RunRecord.from_dict(_base_dict(keep_alive_file_existed="yes"))


def test_retired_v3_fields_validate_types():
    """Retired v3 keys still validate their types when present."""
    with pytest.raises(TypeError, match="keep_alive_file"):
        RunRecord.from_dict(_base_dict(keep_alive_file=42))


def test_total_columns_non_integer_rejected():
    with pytest.raises(TypeError, match="total_columns must be an integer"):
        RunRecord.from_dict(_base_dict(total_columns="3"))
    with pytest.raises(TypeError, match="total_columns must be an integer"):
        RunRecord.from_dict(_base_dict(total_columns=True))


def test_synthetic_data_non_boolean_rejected():
    with pytest.raises(TypeError, match="synthetic_data must be a boolean"):
        RunRecord.from_dict(_base_dict(synthetic_data=1))


def test_optional_string_and_list_fields_rejected():
    with pytest.raises(TypeError, match="warnings must be an object"):
        RunRecord.from_dict(_base_dict(warnings=["x"]))
    with pytest.raises(TypeError, match="warnings values"):
        RunRecord.from_dict(_base_dict(warnings={"usage": 1}))
    with pytest.raises(TypeError, match="needs_review must be an array"):
        RunRecord.from_dict(_base_dict(needs_review="a"))
    with pytest.raises(TypeError, match="error must be a string"):
        RunRecord.from_dict(_base_dict(error=1))


def test_warnings_non_string_keys_rejected():
    with pytest.raises(TypeError, match="warnings keys"):
        RunRecord.from_dict(_base_dict(warnings={1: "x"}))


def test_empty_evaluated_column_map_reads_as_empty():
    rec = RunRecord.from_dict(_base_dict(evaluated_per_column={"usage": {}}))
    assert rec.evaluated_per_column == {}


# ---- evidence payload: strict parse of cards, stages, and kept ----


def _payload_dict() -> dict:
    payload = EvidencePayload(
        run_id="r1",
        table="tbl",
        adapter="duckdb",
        evidence_cards=[
            EvidenceCard(
                column=ColumnMetadata(
                    name="col_a",
                    table="tbl",
                    query_count=0,
                    created_date="2020-01-01",
                    data_type="VARCHAR",
                ),
                verdict=Verdict.PRUNE,
                checks=[
                    GuardCheckDetail(
                        guard="usage",
                        passed=True,
                        reason="0 queries",
                        metadata={"evaluated": True},
                    )
                ],
                downstream_consumers=[],
                owner_team="team-alpha",
            )
        ],
        funnel_stages=[FunnelStage(name="discovered", count=1, columns=["col_a"])],
        kept=["col_b"],
    )
    return payload.to_dict()


def _card_dict(**overrides) -> dict:
    card = _payload_dict()["evidence_cards"][0]
    card.update(overrides)
    return card


def test_evidence_payload_non_object_rejected():
    with pytest.raises(TypeError, match="evidence payload must be an object"):
        EvidencePayload.from_dict("not an object")


def test_evidence_payload_unknown_keys_rejected():
    payload = _payload_dict()
    payload["bogus_key"] = 1
    with pytest.raises(ValueError, match="unknown key"):
        EvidencePayload.from_dict(payload)


def test_evidence_payload_kept_items_must_be_strings():
    payload = _payload_dict()
    payload["kept"] = ["col_b", 1]
    with pytest.raises(TypeError, match="kept items must be strings"):
        EvidencePayload.from_dict(payload)


def test_evidence_card_non_object_rejected():
    payload = _payload_dict()
    payload["evidence_cards"] = ["not a card"]
    with pytest.raises(TypeError, match="evidence card must be an object"):
        EvidencePayload.from_dict(payload)


def test_evidence_card_checks_must_be_an_array():
    payload = _payload_dict()
    payload["evidence_cards"] = [_card_dict(checks={})]
    with pytest.raises(TypeError, match="evidence card checks must be an array"):
        EvidencePayload.from_dict(payload)


def test_evidence_card_check_non_object_rejected():
    payload = _payload_dict()
    payload["evidence_cards"] = [_card_dict(checks=["not a check"])]
    with pytest.raises(TypeError, match="evidence card check must be an object"):
        EvidencePayload.from_dict(payload)


def test_evidence_card_column_non_object_rejected():
    payload = _payload_dict()
    payload["evidence_cards"] = [_card_dict(column="not a column")]
    with pytest.raises(TypeError, match="evidence card column must be an object"):
        EvidencePayload.from_dict(payload)


def test_evidence_card_column_name_must_be_a_string():
    payload = _payload_dict()
    column = _card_dict()["column"]
    column["name"] = 1
    payload["evidence_cards"] = [_card_dict(column=column)]
    with pytest.raises(TypeError, match="evidence card column name must be a string"):
        EvidencePayload.from_dict(payload)


def test_evidence_card_column_query_count_must_be_an_integer():
    payload = _payload_dict()
    column = _card_dict()["column"]
    column["query_count"] = True
    payload["evidence_cards"] = [_card_dict(column=column)]
    with pytest.raises(TypeError, match="evidence card column query_count must be an integer"):
        EvidencePayload.from_dict(payload)


def test_evidence_card_check_without_metadata_reads_empty():
    payload = _payload_dict()
    card = _card_dict()
    del card["checks"][0]["metadata"]
    payload["evidence_cards"] = [card]
    rebuilt = EvidencePayload.from_dict(payload)
    assert rebuilt.evidence_cards[0].checks[0].metadata == {}


def test_funnel_stage_non_object_rejected():
    payload = _payload_dict()
    payload["funnel_stages"] = ["not a stage"]
    with pytest.raises(TypeError, match="funnel stage must be an object"):
        EvidencePayload.from_dict(payload)


def test_export_only_notify_keys_accepted_and_dropped():
    """Export lines carry the latest notify outcome; the record drops them."""
    rec = RunRecord.from_dict(
        _base_dict(
            notify_error="RuntimeError: webhook down",
            notify_undelivered=["a"],
        )
    )
    assert rec == RunRecord.from_dict(_base_dict())


def test_malformed_notify_undelivered_refused():
    """Export-only keys are type-checked like other fields, then dropped."""
    with pytest.raises(TypeError, match="notify_undelivered must be an array"):
        RunRecord.from_dict(_base_dict(notify_undelivered="a"))


def test_malformed_failure_entry_refused():
    """A stored failure entry decodes strictly, naming the failure."""
    with pytest.raises(TypeError, match="data source failure check must be a string"):
        RunRecord.from_dict(_base_dict(data_source_failures=[{"check": 5}]))


def test_non_list_failures_refused():
    """Stored failures that are not a list are refused, naming the field."""
    with pytest.raises(TypeError, match="data_source_failures must be an array"):
        RunRecord.from_dict(_base_dict(data_source_failures="usage outage"))


def test_empty_failure_entry_refused():
    """A stored failure entry without its keys is refused."""
    with pytest.raises(TypeError, match="data source failure check must be a string"):
        RunRecord.from_dict(_base_dict(data_source_failures=[{}]))
