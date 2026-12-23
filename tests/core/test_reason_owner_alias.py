# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""``owner`` is not a reason, and no alias key is read.

``KeepAliveTag.from_raw`` treated ``"owner"`` as a reason alias,
so a provider's ``{"owner": "alice"}`` rendered a person's username into
reports as the reason. Only the canonical keys (``tag``, ``reason``,
``expires_at``, ``actor``, ``created_at``) are read now; alias keys
are not read for dicts or attribute objects.

FAILS on unfixed code, PASSES after the fix.
"""

from __future__ import annotations

from types import SimpleNamespace

from guard_contexts import make_guard_context

from dataprune.core.models import KeepAliveTag


def test_owner_is_not_a_reason():
    assert KeepAliveTag.from_raw({"owner": "alice"}).reason is None
    assert KeepAliveTag.from_raw({"tag": "keep", "owner": "alice"}).reason is None
    assert KeepAliveTag.from_raw(SimpleNamespace(tag="keep", owner="alice")).reason is None


def test_owner_does_not_shadow_a_real_reason():
    assert (
        KeepAliveTag.from_raw({"tag": "keep", "owner": "alice", "reason": "hold"}).reason == "hold"
    )


def test_dropped_reason_aliases_not_read():
    for alias in ("justification_reason", "justification_text", "comment", "stakeholder"):
        assert KeepAliveTag.from_raw({"tag": "t", alias: "hold"}).reason is None
        assert KeepAliveTag.from_raw(SimpleNamespace(tag="t", **{alias: "hold"})).reason is None


def test_owner_redacted_from_guard_reason_dump():
    """The raw tag dump in keep-alive reasons must not carry `owner`.

    A provider tag like {"tag": "keep", "owner": "alice"} used to render
    verbatim as tags=[{'tag': 'keep', 'owner': 'alice'}] in reports, so
    the username still reached reports even though it is no longer a
    reason. The column must still be kept_on_request.
    """
    from dataprune.core.guards.keep_alive import KeepAliveGuard, KeepAliveGuardConfig
    from dataprune.core.models import ColumnMetadata

    class _StubProvider:
        def is_keep_alive(self, table: str, column: str) -> bool:
            return True

        def get_keep_alive_tags(self, table: str, column: str) -> list:
            return [{"tag": "keep", "owner": "alice", "actor": "bob"}]

    result = KeepAliveGuard().run(
        [ColumnMetadata(name="c1", table="t", query_count=5, created_date="")],
        KeepAliveGuardConfig(),
        context=make_guard_context(keep_alive_provider=_StubProvider()),
    )
    assert [c.name for c in result.failed] == ["c1"]
    reason = result.reasons["c1"]
    assert "alice" not in reason
    assert "owner" not in reason
    assert "bob" in reason
    assert "tags=[{'tag': 'keep', 'actor': 'bob'}]" in reason


def test_owner_redacted_from_invalid_expiry_warning():
    """The unparsable-expiry warning also dumps the raw tag; redact `owner` there too."""
    from dataprune.core.guards.keep_alive import KeepAliveGuard, KeepAliveGuardConfig
    from dataprune.core.models import ColumnMetadata

    class _StubProvider:
        def is_keep_alive(self, table: str, column: str) -> bool:
            return True

        def get_keep_alive_tags(self, table: str, column: str) -> list:
            return [{"tag": "keep", "owner": "alice", "actor": "bob", "expires_at": "garbage"}]

    result = KeepAliveGuard().run(
        [ColumnMetadata(name="c1", table="t", query_count=5, created_date="")],
        KeepAliveGuardConfig(),
        context=make_guard_context(keep_alive_provider=_StubProvider()),
    )
    assert [c.name for c in result.failed] == ["c1"]
    warning = str(result.metadata.get("warning", ""))
    assert "alice" not in warning
    assert "bob" in warning


def test_owner_not_logged_for_invalid_expiry(caplog):
    """The invalid-expiry log line must not carry `owner` (stderr/CI logs)."""
    import logging

    from dataprune.core.guards.keep_alive import KeepAliveGuard, KeepAliveGuardConfig
    from dataprune.core.models import ColumnMetadata

    class _StubProvider:
        def is_keep_alive(self, table: str, column: str) -> bool:
            return True

        def get_keep_alive_tags(self, table: str, column: str) -> list:
            return [{"tag": "keep", "owner": "alice4", "actor": "bob", "expires_at": "garbage"}]

    with caplog.at_level(logging.WARNING, logger=KeepAliveGuard.__module__):
        result = KeepAliveGuard().run(
            [ColumnMetadata(name="c1", table="t", query_count=5, created_date="")],
            KeepAliveGuardConfig(),
            context=make_guard_context(keep_alive_provider=_StubProvider()),
        )
    assert [c.name for c in result.failed] == ["c1"]
    assert "KeepAlive invalid expiry" in caplog.text
    assert "alice4" not in caplog.text
    assert "'owner'" not in caplog.text
    assert "bob" in caplog.text


def _run_guard(tags, *, is_keep: bool):
    from dataprune.core.guards.keep_alive import KeepAliveGuard, KeepAliveGuardConfig
    from dataprune.core.models import ColumnMetadata

    class _StubProvider:
        def is_keep_alive(self, table: str, column: str) -> bool:
            return is_keep

        def get_keep_alive_tags(self, table: str, column: str) -> list:
            return tags

    return KeepAliveGuard().run(
        [ColumnMetadata(name="c1", table="t", query_count=5, created_date="")],
        KeepAliveGuardConfig(),
        context=make_guard_context(keep_alive_provider=_StubProvider()),
    )


def test_owner_redacted_from_expired_reason_dump():
    """The expired-tag reason dump redacts `owner` and keeps `actor`."""
    result = _run_guard(
        [{"tag": "keep", "owner": "alice", "actor": "bob", "expires_at": "2020-01-01"}],
        is_keep=True,
    )
    assert [c.name for c in result.passed] == ["c1"]
    reason = result.reasons["c1"]
    assert "alice" not in reason
    assert "owner" not in reason
    assert "bob" in reason


def test_owner_redacted_from_defensive_valid_reason_dump():
    """Defensive valid branch (is_keep False, valid tags) redacts `owner`."""
    result = _run_guard(
        [{"tag": "keep", "owner": "alice", "actor": "bob"}],
        is_keep=False,
    )
    assert [c.name for c in result.failed] == ["c1"]
    reason = result.reasons["c1"]
    assert "alice" not in reason
    assert "owner" not in reason
    assert "bob" in reason


def test_owner_redacted_from_defensive_expired_reason_dump():
    """Defensive expired branch (is_keep False, expired tags) redacts `owner`."""
    result = _run_guard(
        [{"tag": "keep", "owner": "alice", "actor": "bob", "expires_at": "2020-01-01"}],
        is_keep=False,
    )
    assert [c.name for c in result.passed] == ["c1"]
    reason = result.reasons["c1"]
    assert "alice" not in reason
    assert "owner" not in reason
    assert "bob" in reason
