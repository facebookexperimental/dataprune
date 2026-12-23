# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""No compatibility for old field names.

Stored JSON readers refuse unknown top-level keys, so a renamed key
(``held``, ``timestamp``, ``keep_alive_content_hash``,
``cleanup_config_path``, ``sidecar_version``) can never read as empty.
A keep-alive tag carrying ``justification`` (or any unknown key) still
holds — fail closed — and the guard warning names the key.
"""

from __future__ import annotations

import pytest
from guard_contexts import make_guard_context

from dataprune.core.guards.keep_alive import KeepAliveGuard, KeepAliveGuardConfig
from dataprune.core.models import ColumnMetadata, KeepAliveTag
from dataprune.core.runs import EvidencePayload, RunRecord

_RECORD_BASE = {
    "run_id": "r",
    "recorded_at": "2026-01-01T00:00:00Z",
    "table": "t",
    "adapter": "test",
    "record_version": 1,
}


@pytest.mark.parametrize(
    "old_key,value",
    [
        ("held", []),
        ("timestamp", "2026-01-01T00:00:00Z"),
        ("keep_alive_content_hash", "abc"),
        ("cleanup_config_path", "x"),
    ],
)
def test_run_record_refuses_old_keys(old_key: str, value: object) -> None:
    with pytest.raises(ValueError, match=f"unknown key.*{old_key}"):
        RunRecord.from_dict({**_RECORD_BASE, old_key: value})


def test_run_record_missing_required_still_reported_first() -> None:
    """An old-shaped record (old keys, no recorded_at) keeps the
    missing-required error: unknown-key refusal never masks it."""
    old = {k: v for k, v in _RECORD_BASE.items() if k != "recorded_at"}
    old["timestamp"] = "2026-01-01T00:00:00Z"
    with pytest.raises(ValueError, match="missing required key.*recorded_at"):
        RunRecord.from_dict(old)


def test_evidence_payload_refuses_sidecar_version() -> None:
    blob = EvidencePayload(run_id="r", table="t", adapter="test").to_dict()
    blob["sidecar_version"] = 1
    with pytest.raises(ValueError, match="unknown key.*sidecar_version"):
        EvidencePayload.from_dict(blob)


class _DictProvider:
    """In-memory tag provider returning one raw tag dict."""

    def __init__(self, tag: dict[str, object]) -> None:
        self._tag = tag

    def is_keep_alive(self, table: str, column: str) -> bool:
        return True

    def get_keep_alive_tags(self, table: str, column: str) -> list:
        return [self._tag]


def _guard_result_for_tag(tag: dict[str, object]):
    col = ColumnMetadata(name="c", table="t", query_count=0, created_date="2020-01-01")
    return KeepAliveGuard().run(
        [col],
        KeepAliveGuardConfig(),
        make_guard_context(keep_alive_provider=_DictProvider(tag)),
    )


def test_justification_only_tag_still_holds_and_warns() -> None:
    assert KeepAliveTag.from_raw({"tag": "c", "justification": "old reason"}).reason is None
    result = _guard_result_for_tag({"tag": "c", "justification": "old reason"})
    assert [c.name for c in result.failed] == ["c"]
    assert [c.name for c in result.passed] == []
    warning = result.metadata.get("warning") or ""
    assert "justification" in warning


def test_unknown_tag_key_warns_and_holds() -> None:
    result = _guard_result_for_tag({"tag": "c", "bogus_key": "x"})
    assert [c.name for c in result.failed] == ["c"]
    assert [c.name for c in result.passed] == []
    warning = result.metadata.get("warning") or ""
    assert "bogus_key" in warning


def test_alias_keyed_tags_still_hold_and_warn() -> None:
    """Dropped aliases are unknown keys: the column stays held, the warning
    names the keys only — never their values, never `owner`."""
    tag = {
        "tag": "c",
        "expiry": "expiry-sentinel",
        "key": "key-sentinel",
        "comment": "comment-sentinel",
        "stakeholder": "stakeholder-sentinel",
        "created_by": "actor-sentinel",
        "created": "created-sentinel",
        "owner": "alice-sentinel",
    }
    parsed = KeepAliveTag.from_raw(tag)
    assert parsed.reason is None
    assert parsed.expires_at is None
    assert parsed.actor is None
    assert parsed.created_at is None
    result = _guard_result_for_tag(tag)
    assert [c.name for c in result.failed] == ["c"]
    assert [c.name for c in result.passed] == []
    warning = result.metadata.get("warning") or ""
    for key in ("expiry", "key", "comment", "stakeholder", "created_by", "created"):
        assert f"'{key}'" in warning
    for value in (
        "expiry-sentinel",
        "key-sentinel",
        "comment-sentinel",
        "stakeholder-sentinel",
        "actor-sentinel",
        "created-sentinel",
        "alice-sentinel",
    ):
        assert value not in warning
    assert "owner" not in warning


def test_expiry_date_no_longer_sets_expiry() -> None:
    """A tag that used `expiry_date` becomes a permanent hold: the
    expiry is not read, so the column stays protected (fail closed)."""
    tag = {"tag": "c", "expiry_date": "2020-01-01"}
    parsed = KeepAliveTag.from_raw(tag)
    assert parsed.expires_at is None
    assert parsed.is_expired() is False
    result = _guard_result_for_tag(tag)
    assert [c.name for c in result.failed] == ["c"]
    assert [c.name for c in result.passed] == []
    warning = result.metadata.get("warning") or ""
    assert "expiry_date" in warning


def test_tag_without_tag_key_still_holds_dict() -> None:
    """A dict tag with no `tag` key still holds: the tag reads back
    empty, the reason still reads, and the guard keeps the column."""
    parsed = KeepAliveTag.from_raw({"reason": "hold"})
    assert parsed.tag == ""
    assert parsed.reason == "hold"
    result = _guard_result_for_tag({"reason": "hold"})
    assert [c.name for c in result.failed] == ["c"]
    assert [c.name for c in result.passed] == []


def test_tag_without_tag_key_still_holds_object() -> None:
    """Same for attribute objects: a tag object with no `tag`
    attribute still holds."""
    from types import SimpleNamespace

    from dataprune.core.guards.keep_alive import KeepAliveGuard, KeepAliveGuardConfig
    from dataprune.core.models import ColumnMetadata

    parsed = KeepAliveTag.from_raw(SimpleNamespace(reason="hold"))
    assert parsed.tag == ""
    assert parsed.reason == "hold"

    class _StubProvider:
        def is_keep_alive(self, table: str, column: str) -> bool:
            return True

        def get_keep_alive_tags(self, table: str, column: str) -> list:
            return [SimpleNamespace(reason="hold")]

    result = KeepAliveGuard().run(
        [ColumnMetadata(name="c", table="t", query_count=0, created_date="2020-01-01")],
        KeepAliveGuardConfig(),
        context=make_guard_context(keep_alive_provider=_StubProvider()),
    )
    assert [c.name for c in result.failed] == ["c"]
    assert [c.name for c in result.passed] == []
