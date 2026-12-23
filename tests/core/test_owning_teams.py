# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Owner teams: persist a team, resolve a person on demand, scope by table.

Scans persist a team artifact (rotation -> team -> group -> org) for each
column and resolve the oncall individual only live, at render time, never
into artifacts. Owner entries carrying a table key resolve per-table, so
the same column name in events_wide and events_archive no longer shares one
attribution.

User-name shape used here: a whole Owner-cell value that is one bare lowercase
token (e.g. "persona", "personb"). Team artifacts always carry a separator —
rotations and team names use underscores ("rotation_a", "team_b"), sentinels
have parens/spaces. The DuckDB demo's synthetic teams are "team-*" prefixed
for the same reason.
"""

from __future__ import annotations

import json
import re
from datetime import date, timedelta

from dataprune.adapters.protocols import ColumnReport, Known
from dataprune.core.config import DataPruneConfig
from dataprune.core.evidence import generate_markdown_report
from dataprune.core.models import ColumnMetadata, EvidenceCard, Verdict
from dataprune.core.pipeline import DataPrunePipeline
from dataprune.notifiers.builtins import SlackNotifier

# Whole-cell person shape: bare lowercase token, no separator, no capitals.
PERSON_SHAPED = re.compile(r"^[a-z][a-z0-9]+$")

PERSON_A = "persona"
PERSON_B = "personb"
ROTATION_A = "rotation_a"
TEAM_B = "team_b"


class _Schema:
    def __init__(self, cols):
        self._cols = cols

    def get_all_columns(self, table):
        from dataprune.adapters.protocols import SchemaColumn

        return [SchemaColumn(name=c, kind=Known("native")) for c in self._cols]


class _Usage:
    def __init__(self, metas):
        self._metas = metas

    def get_column_usage(self, table, window_days):
        return list(self._metas)


def _old_date(days=400):
    return (date.today() - timedelta(days=days)).isoformat()


def _scan(cols, metas, owner_provider):
    config = DataPruneConfig(table="t")
    config.keep_alive_guard.enabled = False
    config.cleanup_list_guard.enabled = False
    config.lineage_guard.enabled = False
    # critical_guard has no enabled flag (always on); alpha_col/beta_col match
    # none of its protected columns/patterns.
    config.pii_guard.enabled = False
    config.circuit_breaker.max_prune_fraction = 1.0

    pipeline = DataPrunePipeline(
        usage_provider=_Usage(metas),
        schema_provider=_Schema(cols),
        owner_provider=owner_provider,
        config=config,
    )
    return pipeline.run("t")


class _FakeOwnerAdapter:
    """Stub owner provider: fixed teams per column.

    The pipeline/evidence tests exercise the pipeline, not the owner
    client, so the stub returns the same teams the client would for
    the two columns in OWNER_CONFIG.
    """

    def resolve_owner(self, table, column):
        return Known(
            {"alpha_col": ROTATION_A, "beta_col": TEAM_B}.get(column, "unknown (not in config)")
        )

    def get_owner_warnings(self):
        return []


def _run_scan(owner_client=None):
    cols = ["alpha_col", "beta_col"]
    metas = [
        ColumnReport(
            name=c,
            table="t",
            query_count=Known(0),
            created_on=Known(date.fromisoformat(_old_date())),
        )
        for c in cols
    ]
    if owner_client is None:
        owner_client = _FakeOwnerAdapter()
    return _scan(cols, metas, owner_client)


class _ExplodingOwnerProvider:
    """Owner provider that fails for every column — failure branch must render
    lookup-failed, never substitute the row-carried owner."""

    def resolve_owner(self, table, column):
        raise RuntimeError("owner backend down")


def _person_metas():
    """Typed usage reports: the type has no person field to carry."""
    return [
        ColumnReport(
            name=c,
            table="t",
            query_count=Known(0),
            created_on=Known(date.fromisoformat(_old_date())),
        )
        for c in ("alpha_col", "beta_col")
    ]


def _assert_report_and_payload_clean(result, *, expected_sentinel):
    md = generate_markdown_report(result)
    assert PERSON_A not in md, f"person user name leaked into report: {md}"
    assert PERSON_B not in md
    assert expected_sentinel in md, f"expected {expected_sentinel!r} in report"

    cells = _owner_team_cells(md)
    assert cells, "expected Owning-team cells in report"
    for cell in cells:
        assert not PERSON_SHAPED.match(cell), f"person-shaped team value: {cell!r}"
        assert cell == expected_sentinel, f"expected sentinel, got {cell!r}"

    text = SlackNotifier("https://hooks.example/x")._build_slack_text(result)
    assert PERSON_A not in text, "person user name leaked into notification payload"
    assert PERSON_B not in text
    assert expected_sentinel in text
    return md


def _owner_team_cells(md: str) -> list[str]:
    """Extract Owning-team cell values from markdown table rows."""
    cells = []
    for line in md.splitlines():
        if not line.startswith("|"):
            continue
        parts = [p.strip() for p in line.strip("|").split("|")]
        if len(parts) >= 5 and parts[0] in ("alpha_col", "beta_col"):
            cells.append(parts[4])
    # Plus the per-card detail lines
    for line in md.splitlines():
        if line.startswith("- Owner team:"):
            cells.append(line.split(":", 1)[1].strip())
    return cells


def test_scan_report_contains_no_user_name():
    """Generated markdown must carry teams, never individuals.

    FAILS on pre-redesign code: the report renders 'persona' / 'personb'.
    """
    result = _run_scan()
    assert sorted(result.prunable) == ["alpha_col", "beta_col"]
    md = generate_markdown_report(result)

    assert PERSON_A not in md, f"person user name {PERSON_A!r} persisted in report"
    assert PERSON_B not in md, f"person user name {PERSON_B!r} persisted in report"
    assert ROTATION_A in md
    assert TEAM_B in md

    cells = _owner_team_cells(md)
    assert cells, "expected Owning-team cells in report"
    for cell in cells:
        assert not PERSON_SHAPED.match(cell), f"person-shaped team value: {cell!r}"


def test_notification_payload_contains_no_user_name():
    """Slack text carries the team for outreach routing, never the person."""
    result = _run_scan()
    text = SlackNotifier("https://hooks.example/x")._build_slack_text(result)

    assert PERSON_A not in text
    assert PERSON_B not in text
    assert ROTATION_A in text
    assert TEAM_B in text


def test_provider_failure_renders_lookup_failed_not_person():
    """Provider raises -> both report and payload carry the lookup-failed
    sentinel, never the person-shaped row owner.

    FAILS pre-fix: pipeline filled the map from col.owner ("persona"),
    silently converting "could not resolve" into a confident wrong answer.
    """
    result = _scan(
        ["alpha_col", "beta_col"],
        _person_metas(),
        _ExplodingOwnerProvider(),
    )
    assert sorted(result.prunable) == ["alpha_col", "beta_col"]
    _assert_report_and_payload_clean(
        result, expected_sentinel="unknown (owner lookup failed: owner backend down)"
    )


def test_no_provider_renders_not_in_config_not_person():
    """No provider configured -> genuine-absence sentinel, never the row owner.

    FAILS pre-fix: pipeline filled the map from col.owner ("persona").
    """
    result = _scan(["alpha_col", "beta_col"], _person_metas(), None)
    assert sorted(result.prunable) == ["alpha_col", "beta_col"]
    _assert_report_and_payload_clean(result, expected_sentinel="unknown (not in config)")


def test_evidence_card_serialization_carries_team_not_person():
    """to_dict() persists owner_team; no 'owner' key, no user name anywhere."""
    card = EvidenceCard(
        column=ColumnMetadata(
            name="alpha_col",
            table="t",
            query_count=0,
            created_date=_old_date(),
            data_type="VARCHAR",
        ),
        verdict=Verdict.PRUNE,
        checks=[],
        downstream_consumers=[],
        owner_team=ROTATION_A,
    )
    d = card.to_dict()
    assert d["owner_team"] == ROTATION_A
    assert "owner" not in d, "renamed field must not keep an 'owner' key"
    blob = json.dumps(d)
    assert PERSON_A not in blob and PERSON_B not in blob


def test_person_shaped_column_owner_does_not_leak_into_to_dict():
    """ColumnMetadata.owner can be person-shaped (direct construction) even
    though usage rows are team-only and the persisted team never is. to_dict()
    must not substitute it for an unset owner_team — the honest value is
    the existing unknown, rendered downstream as "unknown".

    FAILS on code with the `or self.column.owner` fallback (emits "persona"
    under the "owner_team" key).
    """
    col = ColumnMetadata(
        name="alpha_col",
        table="t",
        query_count=0,
        created_date=_old_date(),
        data_type="VARCHAR",
        owner=PERSON_A,  # person-shaped, as a future usage-row SELECT could carry
    )
    card = EvidenceCard(
        column=col,
        verdict=Verdict.PRUNE,
        checks=[],
        downstream_consumers=[],
        owner_team=None,
    )
    d = card.to_dict()
    assert d["owner_team"] is None
    assert PERSON_A not in json.dumps(d)


# ---------------------------------------------------------------------------
# Table dimension: the same column name in events_wide and events_archive must
# resolve per-table instead of sharing one flat-map attribution.
# ---------------------------------------------------------------------------
