# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""A relation-only hold gets a preview mapping, never a ready-to-run one.

A time check cannot settle direction, since regenerating a
manifest resets its time: readers refuse with the dry-run
preview and a confirm line, plus update advice when this
checkout may be outdated.
"""

from __future__ import annotations

import json
import re
import shlex
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest
from strict_cli_runner import StrictCliRunner

from dataprune.cli.app import cli

OLD = "model.demo.fct_orders"
NEW = "model.demo.orders_v2"
RELATION = "prod.analytics.orders"
RELATION_LINE = (
    f"{NEW} shares recorded relation {RELATION} with {OLD}; "
    "the table-scoped rekey does not find it."
)
BEHIND = f"The store recorded {NEW} after this checkout's manifest was generated ("
ADVICE = "Update or regenerate it before confirming."


def _manifest(proj: Path, uid: str, generated_at: str | None = None) -> None:
    metadata = {
        "dbt_schema_version": "https://schemas.getdbt.com/dbt/manifest/v12.json",
        "adapter_type": "duckdb",
    }
    if generated_at is not None:
        metadata["generated_at"] = generated_at
    path = proj / "target" / "manifest.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "metadata": metadata,
                "nodes": {
                    uid: {
                        "unique_id": uid,
                        "name": uid.split(".")[-1],
                        "resource_type": "model",
                        "package_name": "demo",
                        "schema": "analytics",
                        "database": "prod",
                        "alias": "orders",
                        "columns": {"cold": {"name": "cold"}, "hot": {"name": "hot"}},
                        "depends_on": {"nodes": []},
                        "compiled_code": "select 1 as cold, 2 as hot",
                    }
                },
                "child_map": {},
            }
        )
    )


def _setup(tmp_path: Path, generated_at: str | None = None):
    """Current and old checkouts sharing one store; manifests written first."""
    proj, old = tmp_path / "proj", tmp_path / "oldcheckout"
    _manifest(proj, NEW)
    _manifest(old, OLD, generated_at)
    store = tmp_path / "rec.db"
    return proj, old, ["--store", str(store)]


def _run(monkeypatch, cwd: Path, args: list[str]):
    monkeypatch.chdir(cwd)
    return StrictCliRunner().invoke(cli, args)


def _scan(monkeypatch, cwd: Path, table: str, common: list[str]):
    return _run(
        monkeypatch, cwd, ["scan", "--adapter", "dbt", "--table", table, *common, "--no-notify"]
    )


def _decide(monkeypatch, cwd: Path, command: str, table: str, column: str, common: list[str]):
    argv = {"hold-add": ["hold", "add"], "hold-remove": ["hold", "remove"]}.get(command, [command])
    return _run(
        monkeypatch,
        cwd,
        [*argv, "--table", table, "--column", column, "--reason", "why", *common],
    )


def _current_decisions(monkeypatch, proj: Path, common: list[str]) -> None:
    assert _scan(monkeypatch, proj, NEW, common).exit_code == 0
    assert _decide(monkeypatch, proj, "hold-add", NEW, "cold", common).exit_code == 0
    assert _decide(monkeypatch, proj, "approve", NEW, "hot", common).exit_code == 0


def _assert_preview_only(output: str, stale: str = NEW, canonical: str = OLD) -> None:
    assert "Move it with" not in output, output
    assert "Fix with:" not in output, output
    commands = [
        command for command in re.findall(r"`([^`]*dataprune[^`]*)`", output) if "--from" in command
    ]
    assert commands, output
    assert all("--dry-run" in command for command in commands), commands
    assert "Preview the move with: `dataprune hold rekey" in output, output
    assert f"--from {stale} --to {canonical}" in output, output
    assert (
        f"Confirm {canonical} is the current name in your project's manifest, "
        "then run the same command without --dry-run." in output
    ), output


def _assert_behind(output: str) -> None:
    assert RELATION_LINE in output, output
    assert BEHIND in output, output
    assert f"): this checkout's manifest may be outdated. {ADVICE}" in output, output
    _assert_preview_only(output)


def test_old_checkout_scan_refuses_without_reverse_mapping(tmp_path: Path, monkeypatch) -> None:
    """The old checkout is told to update; the current model stays intact."""
    proj, old, common = _setup(tmp_path)
    _current_decisions(monkeypatch, proj, common)
    refused = _scan(monkeypatch, old, OLD, common)
    assert refused.exit_code == 1, refused.output
    _assert_behind(refused.output)
    rescanned = _scan(monkeypatch, proj, NEW, common)
    assert rescanned.exit_code == 0, rescanned.output
    assert "kept=1" in " ".join(rescanned.output.split())
    emitted = _run(monkeypatch, proj, ["emit", "--format", "ddl", "--table", NEW, *common])
    assert emitted.exit_code == 0, emitted.output
    assert 'DROP COLUMN "hot"' in emitted.output
    assert 'DROP COLUMN "cold"' not in emitted.output


def test_old_checkout_offline_readers_refuse_without_mapping(tmp_path: Path, monkeypatch) -> None:
    """Approve and emit on the old model refuse with a preview only."""
    proj, old, common = _setup(tmp_path)
    assert _scan(monkeypatch, old, OLD, common).exit_code == 0
    _current_decisions(monkeypatch, proj, common)
    approved = _decide(monkeypatch, old, "approve", OLD, "hot", common)
    assert approved.exit_code == 1, approved.output
    _assert_behind(approved.output)
    emitted = _run(monkeypatch, old, ["emit", "--format", "ddl", "--table", OLD, *common])
    assert emitted.exit_code == 1, emitted.output
    _assert_behind(emitted.output)
    assert "DROP COLUMN" not in emitted.output


@pytest.mark.parametrize(
    ("generated_at", "behind"),
    [("2000-01-01T00:00:00Z", True), ("2999-01-01T00:00:00Z", False)],
)
def test_generated_at_decides_the_direction(
    tmp_path: Path, monkeypatch, generated_at: str, behind: bool
) -> None:
    """Generation time changes only the advice; both directions preview."""
    proj, old, common = _setup(tmp_path, generated_at)
    _current_decisions(monkeypatch, proj, common)
    refused = _scan(monkeypatch, old, OLD, common)
    assert refused.exit_code == 1, refused.output
    if behind:
        _assert_behind(refused.output)
        assert f"generated ({generated_at})" in refused.output
    else:
        _assert_preview_only(refused.output)
        assert ADVICE not in refused.output


@pytest.mark.parametrize("answer", ["raises", "none", "malformed"])
def test_unknown_manifest_time_is_behind(tmp_path: Path, monkeypatch, answer: str) -> None:
    """A raising, None or malformed timestamp gets unknown advice, preview only."""
    from dataprune.adapters.dbt_adapter import DbtAdapter

    proj, old, common = _setup(tmp_path)
    _current_decisions(monkeypatch, proj, common)

    def hook(cls, options=None):
        if answer == "raises":
            raise RuntimeError("no clock")
        return None if answer == "none" else 42

    monkeypatch.setattr(DbtAdapter, "source_generated_at", classmethod(hook))
    refused = _scan(monkeypatch, old, OLD, common)
    assert refused.exit_code == 1, refused.output
    _assert_preview_only(refused.output)
    assert RELATION_LINE in refused.output, refused.output
    assert (
        f"The store's records for {NEW} cannot be ordered against this "
        "checkout's manifest (its generation time or the records' times "
        f"are unknown); it may be outdated. {ADVICE}"
    ) in refused.output, refused.output
    assert "generated (unknown)" not in refused.output
    assert "Traceback" not in refused.output


def test_keep_event_after_manifest_does_not_make_checkout_behind(
    tmp_path: Path, monkeypatch
) -> None:
    """Rows predating the manifest map forward, whenever the keep landed."""
    proj, old, common = _setup(tmp_path)
    assert _scan(monkeypatch, old, OLD, common).exit_code == 0
    _manifest(proj, NEW, datetime.now(UTC).isoformat())
    assert _scan(monkeypatch, proj, NEW, common).exit_code == 0
    assert _decide(monkeypatch, proj, "hold-add", OLD, "cold", common).exit_code == 0
    refused = _scan(monkeypatch, proj, NEW, common)
    assert refused.exit_code == 1, refused.output
    _assert_preview_only(refused.output, stale=OLD, canonical=NEW)
    assert ADVICE not in refused.output


def test_recorded_relations_direction_uses_row_creation() -> None:
    """Creation counts, events do not; naive is UTC and equal is not behind."""
    from dataprune.core.keep_alive.holds import build_recorded_relations

    row = SimpleNamespace(
        relation_name=RELATION,
        created_at="2026-01-01T00:00:00",
        events=[SimpleNamespace(recorded_at="2026-01-03T00:00:00+00:00")],
    )
    rows = {OLD: [row]}
    relations = build_recorded_relations(rows, NEW, source_time="2026-01-02T00:00:00Z")
    assert relations.latest_by_table == {OLD: "2026-01-01T00:00:00"}
    assert relations.behind(OLD) is False
    assert build_recorded_relations(rows, NEW, source_time="2025-12-31T00:00:00Z").behind(OLD)
    assert (
        build_recorded_relations(rows, NEW, source_time="2026-01-01T00:00:00Z").behind(OLD) is False
    )
    assert build_recorded_relations(rows, NEW, source_time=None).behind(OLD) is None
    assert build_recorded_relations(rows, NEW, source_time="junk").behind(OLD) is None
    untimed = {OLD: [SimpleNamespace(relation_name=RELATION, created_at="junk", events=[])]}
    assert build_recorded_relations(untimed, NEW, source_time=None).behind(OLD) is None


def test_old_checkout_store_hold_refuses_without_mapping(tmp_path: Path, monkeypatch) -> None:
    """A store hold under the current model also gets a preview only."""
    proj, old, common = _setup(tmp_path)
    assert _scan(monkeypatch, proj, NEW, common).exit_code == 0
    assert _decide(monkeypatch, proj, "hold-add", NEW, "cold", common).exit_code == 0
    refused = _scan(monkeypatch, old, OLD, common)
    assert refused.exit_code == 1, refused.output
    _assert_behind(refused.output)


def _invoke(cli_runner, monkeypatch, cwd: Path, args: list[str]):
    monkeypatch.chdir(cwd)
    result = cli_runner.invoke(cli, args)
    return result, result.stdout + result.stderr


def test_regenerated_old_checkout_prints_preview_only(
    tmp_path: Path, monkeypatch, cli_runner
) -> None:
    """Regenerating the old manifest never restores a ready-to-run mapping."""
    proj, old, common = _setup(tmp_path)
    result, _ = _invoke(
        cli_runner,
        monkeypatch,
        old,
        ["scan", "--adapter", "dbt", "--table", OLD, *common, "--no-notify"],
    )
    assert result.exit_code == 0
    _current_decisions(monkeypatch, proj, common)
    _manifest(old, OLD, datetime.now(UTC).isoformat())
    attempts = [
        ["scan", "--adapter", "dbt", "--table", OLD, *common, "--no-notify"],
        ["emit", "--format", "ddl", "--table", OLD, *common],
        ["approve", "--table", OLD, "--column", "hot", "--reason", "why", *common],
        ["checklist", "--table", OLD, *common],
    ]
    for args in attempts:
        result, output = _invoke(cli_runner, monkeypatch, old, args)
        assert result.exit_code == 1, output
        _assert_preview_only(output)
        assert ADVICE not in output, output
    preview = next(
        command
        for command in re.findall(r"`([^`]*dataprune[^`]*)`", output)
        if "hold rekey" in command
    )
    pasted, _ = _invoke(cli_runner, monkeypatch, old, shlex.split(preview)[1:])
    assert pasted.exit_code == 0, pasted.stdout + pasted.stderr


def test_regenerated_current_checkout_has_no_behind_line(
    tmp_path: Path, monkeypatch, cli_runner
) -> None:
    """After regenerating, the current checkout previews with no advice."""
    proj, old, common = _setup(tmp_path)
    _manifest(proj, NEW, "2000-01-01T00:00:00Z")
    for cwd, table in ((proj, NEW), (old, OLD)):
        result, output = _invoke(
            cli_runner,
            monkeypatch,
            cwd,
            ["scan", "--adapter", "dbt", "--table", table, *common, "--no-notify"],
        )
        assert result.exit_code == 0, output
    result, output = _invoke(
        cli_runner,
        monkeypatch,
        old,
        ["hold", "add", "--table", OLD, "--column", "cold", "--reason", "teammate", *common],
    )
    assert result.exit_code == 0, output
    _manifest(proj, NEW, datetime.now(UTC).isoformat())
    result, output = _invoke(
        cli_runner,
        monkeypatch,
        proj,
        ["scan", "--adapter", "dbt", "--table", NEW, *common, "--no-notify"],
    )
    assert result.exit_code == 1, output
    _assert_preview_only(output, stale=OLD, canonical=NEW)
    assert "may be outdated" not in output, output
    assert ADVICE not in output, output


def test_current_history_unchanged_by_old_checkout(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """Old-checkout refusals leave the current model's history unchanged."""
    proj, old, common = _setup(tmp_path)
    _current_decisions(monkeypatch, proj, common)
    _, before = _invoke(
        cli_runner, monkeypatch, proj, ["history", "--table", NEW, "--store", common[1]]
    )
    for args in (
        ["scan", "--adapter", "dbt", "--table", OLD, *common, "--no-notify"],
        ["hold", "add", "--table", OLD, "--column", "hot", "--reason", "why", *common],
        ["emit", "--format", "ddl", "--table", OLD, *common],
    ):
        result, output = _invoke(cli_runner, monkeypatch, old, args)
        assert result.exit_code == 1, output
        assert "Move it with" not in output, output
    _, after = _invoke(
        cli_runner, monkeypatch, proj, ["history", "--table", NEW, "--store", common[1]]
    )
    assert after == before
    result, output = _invoke(
        cli_runner,
        monkeypatch,
        proj,
        ["scan", "--adapter", "dbt", "--table", NEW, *common, "--no-notify"],
    )
    assert result.exit_code == 0, output
    assert "kept=1" in " ".join(output.split())
