# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Encode by decode: the store never holds what its reader rejects."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from helpers import make_run_record

from dataprune.core.models import DataSourceFailure, FunnelStage
from dataprune.core.runs import RUN_RECORD_VERSION, EvidencePayload, RunRecord
from dataprune.storage.sqlite_backend import SqliteBackend


def test_append_run_with_bad_warnings_refused(tmp_path: Path) -> None:
    from dataprune.core.runs import RecordInvalidError

    backend = SqliteBackend(tmp_path / "rec.db")
    try:
        rec = make_run_record()
        rec.warnings = {"k": 5}
        with pytest.raises(RecordInvalidError) as excinfo:
            backend.append_run(rec)
        assert excinfo.value.field == "warnings"
        assert backend.latest_run(rec.adapter, rec.table) is None
    finally:
        backend.close()


def test_append_run_with_mixed_warning_keys_refused(tmp_path: Path) -> None:
    from dataprune.core.runs import RecordInvalidError

    backend = SqliteBackend(tmp_path / "rec.db")
    try:
        rec = make_run_record()
        rec.warnings = {"a": "x", 7: "y"}
        with pytest.raises(RecordInvalidError) as excinfo:
            backend.append_run(rec)
        assert excinfo.value.field == "warnings"
        assert backend.latest_run(rec.adapter, rec.table) is None
    finally:
        backend.close()


def test_append_evidence_with_rejected_payload_writes_nothing(tmp_path: Path) -> None:
    from dataprune.core.runs import RecordInvalidError

    backend = SqliteBackend(tmp_path / "rec.db")
    try:
        stored = backend.append_run(make_run_record())
        payload = EvidencePayload(
            run_id=stored.record.run_id,
            table=stored.record.table,
            adapter=stored.record.adapter,
            kept=[5],
        )
        with pytest.raises(RecordInvalidError) as excinfo:
            backend.append_evidence(stored, payload)
        assert excinfo.value.field == "kept"
        (count,) = backend._conn.execute("SELECT COUNT(*) FROM scan_evidence").fetchone()
        assert count == 0
    finally:
        backend.close()


def _golden_records() -> list[tuple[str, dict]]:
    """Every run record line in the scan differential goldens' exports."""
    root = Path(__file__).resolve().parent.parent / "fixtures" / "differential" / "scan"
    found: list[tuple[str, dict]] = []
    for golden in sorted(root.glob("*.golden.txt")):
        export = False
        stdout = False
        for line in golden.read_text(encoding="utf-8").splitlines():
            if line.startswith("=== "):
                export = line.startswith("=== export ")
                stdout = False
            elif line.startswith("--- stdout ---"):
                stdout = export
            elif line.startswith("--- "):
                stdout = False
            elif stdout and line.startswith("{"):
                found.append((golden.name, json.loads(line)))
    return found


def _fresh_records() -> list[RunRecord]:
    """Freshly built records across result shapes, including a crash."""
    return [
        make_run_record(),
        make_run_record(
            prunable=["a", "b"],
            warnings={"snowflake": "no ADR data"},
            kept=["c"],
            needs_review=["d"],
        ),
        make_run_record(
            halted=True,
            halt_reason="circuit breaker tripped",
            data_source_failures=[
                DataSourceFailure(check="usage", table="t", columns=["a"], cause="down")
            ],
        ),
        RunRecord.from_failure(
            table="t",
            adapter="duckdb",
            run_id="run-crash-1",
            error="boom",
            failed_stage="scan",
        ),
    ]


def _fresh_payloads() -> list[EvidencePayload]:
    return [
        EvidencePayload(run_id="r1", table="t", adapter="duckdb", kept=["a"]),
        EvidencePayload(
            run_id="r2",
            table="t",
            adapter="duckdb",
            funnel_stages=[FunnelStage(name="discovered", count=1, columns=["a"])],
            kept=[],
        ),
    ]


def test_stored_json_is_a_fixed_point() -> None:
    """Golden records and fresh builds all survive decode∘encode unchanged."""
    from dataprune.core.runs import encode_evidence_payload_json, encode_run_record_json

    records = _golden_records()
    assert len(records) > 0
    for _name, data in records:
        encode_run_record_json(RunRecord.from_dict(data))
    for rec in _fresh_records():
        encode_run_record_json(rec)
    for payload in _fresh_payloads():
        encode_evidence_payload_json(payload)


def test_round_trip_mismatch_names_the_field() -> None:
    """A decode that re-encodes differently names the first differing field."""
    from dataprune.core.runs import (
        _RUN_RECORD_DECODE_PROBE,
        RecordInvalidError,
        _checked_store_json,
    )

    class _Rewriter:
        def __init__(self, data):
            self._data = data

        def to_dict(self):
            return {**self._data, "warnings": {"mutated": "yes"}}

    with pytest.raises(RecordInvalidError) as excinfo:
        _checked_store_json(
            {"run_id": "r", "warnings": {}},
            lambda obj: _Rewriter(obj),
            _RUN_RECORD_DECODE_PROBE,
        )
    assert excinfo.value.field == "warnings"


def test_reencode_with_an_extra_key_names_it() -> None:
    """A decode that re-encodes a key the written JSON lacks names that key."""
    from dataprune.core.runs import (
        _RUN_RECORD_DECODE_PROBE,
        RecordInvalidError,
        _checked_store_json,
    )

    class _Adder:
        def to_dict(self):
            return {"run_id": "r", "warnings": {}, "injected": True}

    with pytest.raises(RecordInvalidError) as excinfo:
        _checked_store_json(
            {"run_id": "r", "warnings": {}},
            lambda obj: _Adder(),
            _RUN_RECORD_DECODE_PROBE,
        )
    assert excinfo.value.field == "injected"


def test_decode_probes_decode_cleanly() -> None:
    """The attribution envelopes are themselves valid payloads."""
    from dataprune.core.runs import (
        _EVIDENCE_PAYLOAD_DECODE_PROBE,
        _RUN_RECORD_DECODE_PROBE,
    )

    RunRecord.from_dict(dict(_RUN_RECORD_DECODE_PROBE))
    EvidencePayload.from_dict(dict(_EVIDENCE_PAYLOAD_DECODE_PROBE))


def test_decode_failure_without_a_match_names_the_record() -> None:
    """A failure no single value reproduces (a missing key) still names a field."""
    from dataprune.core.runs import (
        _RUN_RECORD_DECODE_PROBE,
        RecordInvalidError,
        _checked_store_json,
    )

    data = {
        "recorded_at": "2020-01-01T00:00:00+00:00",
        "table": "t",
        "adapter": "duckdb",
        "record_version": RUN_RECORD_VERSION,
    }
    with pytest.raises(RecordInvalidError) as excinfo:
        _checked_store_json(data, RunRecord.from_dict, _RUN_RECORD_DECODE_PROBE)
    # No single value reproduces it: blame the record, not a field.
    assert excinfo.value.field == "record"


def test_dump_failure_without_a_single_culprit_names_the_record() -> None:
    """A dump failure no single value reproduces still names a field."""
    from dataprune.core.runs import (
        _RUN_RECORD_DECODE_PROBE,
        RecordInvalidError,
        _checked_store_json,
    )

    with pytest.raises(RecordInvalidError) as excinfo:
        _checked_store_json({1: "a", "b": "c"}, RunRecord.from_dict, _RUN_RECORD_DECODE_PROBE)
    assert excinfo.value.field == "record"
