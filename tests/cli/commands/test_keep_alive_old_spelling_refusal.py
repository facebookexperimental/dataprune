# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Old-spelling decisions refuse, with the rekey remedy.

A decision recorded under another spelling of a table — an
alias or a case variant — refuses in scan, approve, emit and
evidence, naming the rows and printing the one rekey command
that moves each one to its canonical key. After running it,
the same command succeeds.
"""

from __future__ import annotations

import json
import re
import shlex
from pathlib import Path

import pytest
from store_harness import SqliteStore
from strict_cli_runner import StrictCliRunner

from dataprune.cli.app import cli
from dataprune.cli.commands._old_spellings import read_recorded_relations
from dataprune.core.keep_alive.holds import (
    SpellingSet,
    _canonical_claim,
    _classify_table_part,
    _stale_relevant_to_table,
)

UID = "model.demo.orders"
COLUMN = "cold"


def _setup(tmp_path: Path) -> tuple[Path, Path]:
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "metadata": {
                    "dbt_schema_version": "https://schemas.getdbt.com/dbt/manifest/v12.json",
                    "adapter_type": "duckdb",
                },
                "nodes": {
                    UID: {
                        "unique_id": UID,
                        "name": "orders",
                        "resource_type": "model",
                        "package_name": "demo",
                        "schema": "analytics",
                        "database": "prod",
                        "alias": "orders",
                        "columns": {COLUMN: {"name": COLUMN}},
                        "depends_on": {"nodes": []},
                        "compiled_code": "select 1 as cold",
                    }
                },
                "child_map": {},
            }
        )
    )
    cfg = tmp_path / "cfg.yml"
    cfg.write_text(f"adapter:\n  type: dbt\n  manifest: {manifest}\n")
    return cfg, tmp_path / "store.db"


def _scan(cfg: Path, table: str, store: Path):
    return StrictCliRunner().invoke(
        cli,
        [
            "scan",
            "--adapter",
            "dbt",
            "--table",
            table,
            "--config",
            str(cfg),
            "--store",
            str(store),
            "--no-notify",
        ],
    )


def _seed_decision(store: Path, spelling: str, *, action: str) -> None:
    with SqliteStore(store) as db:
        db.record_observation(
            "dbt", spelling, {COLUMN: "INT"}, schema_fingerprint="fp", run_id="run_legacy"
        )
        db.decide("dbt", spelling, COLUMN, actor="u", action=action, reason="legacy")


def test_scan_refuses_alias_and_case_variant_decisions(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    cfg, store = _setup(tmp_path)
    _seed_decision(store, "orders", action="reject")
    scanned = _scan(cfg, UID, store)
    assert scanned.exit_code != 0, scanned.output
    assert "old spelling" in scanned.output.lower()
    assert f"orders.{COLUMN}" in scanned.output
    assert "rekey" in scanned.output
    _seed_decision(store, "Orders", action="keep_alive")
    scanned = _scan(cfg, UID, store)
    assert scanned.exit_code != 0, scanned.output
    assert "old spelling" in scanned.output.lower()


def _run_rekey(output: str) -> None:
    """The backticked rekey remedy line, run as printed (without `dataprune`)."""
    lines = re.findall(r"`([^`]*dataprune[^`]*)`", output)
    for line in lines:
        if "rekey" in line:
            result = StrictCliRunner().invoke(cli, shlex.split(line)[1:])
            assert result.exit_code == 0, (line, result.output)
            return
    raise AssertionError(f"no rekey line in output:\n{output}")


def test_store_resolution_path(tmp_path: Path, monkeypatch) -> None:
    """Run the printed rekey; the same scan then succeeds."""
    monkeypatch.chdir(tmp_path)
    cfg, store = _setup(tmp_path)
    _seed_decision(store, "orders", action="reject")
    scanned = _scan(cfg, UID, store)
    assert scanned.exit_code != 0, scanned.output
    assert "rekey" in scanned.output
    _run_rekey(scanned.output)
    assert _scan(cfg, UID, store).exit_code == 0


def test_dbt_alias_input_requires_manifest(tmp_path: Path, monkeypatch) -> None:
    """An alias input cannot canonicalize without the manifest; a node ID needs none."""
    monkeypatch.chdir(tmp_path)
    cfg, store = _setup(tmp_path)
    assert _scan(cfg, UID, store).exit_code == 0
    refused = StrictCliRunner().invoke(
        cli,
        [
            "approve",
            "--adapter",
            "dbt",
            "--table",
            "orders",
            "--column",
            COLUMN,
            "--reason",
            "ok",
            "--store",
            str(store),
        ],
    )
    assert refused.exit_code != 0, refused.output
    assert "manifest" in refused.output.lower()
    approved = StrictCliRunner().invoke(
        cli,
        [
            "approve",
            "--adapter",
            "dbt",
            "--table",
            UID,
            "--column",
            COLUMN,
            "--reason",
            "ok",
            "--store",
            str(store),
        ],
    )
    assert approved.exit_code == 0, approved.output


def _emit(cfg: Path, store: Path, *, table: str | None = None):
    args = ["emit", "--format", "ddl", "--store", str(store)]
    if table is not None:
        args += ["--table", table]
    args += ["--config", str(cfg)]
    return StrictCliRunner().invoke(cli, args)


def _approve(cfg: Path, store: Path, *, table: str = UID):
    return StrictCliRunner().invoke(
        cli,
        [
            "approve",
            "--adapter",
            "dbt",
            "--table",
            table,
            "--column",
            COLUMN,
            "--reason",
            "ok",
            "--store",
            str(store),
            "--config",
            str(cfg),
        ],
    )


def test_emit_refuses_approval_under_old_spelling(tmp_path: Path, monkeypatch) -> None:
    """Emit refuses when an approval sits under an old spelling, even with a canonical approval."""
    monkeypatch.chdir(tmp_path)
    cfg, store = _setup(tmp_path)
    assert _scan(cfg, UID, store).exit_code == 0
    _seed_decision(store, UID, action="approve")
    _seed_decision(store, "orders", action="approve")
    refused = _emit(cfg, store, table=UID)
    assert refused.exit_code != 0, refused.output
    assert "old spelling" in refused.output.lower()
    assert "DROP" not in refused.output


def test_approve_refuses_approval_under_old_spelling(tmp_path: Path, monkeypatch) -> None:
    """Approve refuses when an approval already sits under an old spelling."""
    monkeypatch.chdir(tmp_path)
    cfg, store = _setup(tmp_path)
    assert _scan(cfg, UID, store).exit_code == 0
    _seed_decision(store, "orders", action="approve")
    refused = _approve(cfg, store)
    assert refused.exit_code != 0, refused.output
    assert "old spelling" in refused.output.lower()


def test_evidence_refuses_decision_under_old_spelling(tmp_path: Path, monkeypatch) -> None:
    """Evidence refuses when a decision sits under an old spelling, for another column."""
    monkeypatch.chdir(tmp_path)
    cfg, store = _setup(tmp_path)
    assert _scan(cfg, UID, store).exit_code == 0
    with SqliteStore(store) as db:
        db.record_observation(
            "dbt", "orders", {"other": "INT"}, schema_fingerprint="fp", run_id="run_legacy"
        )
        db.decide("dbt", "orders", "other", actor="u", action="reject", reason="legacy")
    refused = StrictCliRunner().invoke(
        cli,
        [
            "evidence",
            "--table",
            UID,
            "--store",
            str(store),
            "--config",
            str(cfg),
        ],
    )
    assert refused.exit_code != 0, refused.output
    assert "old spelling" in refused.output.lower()


def test_recorded_relations_read_failure_is_a_target_error() -> None:
    """A non-storage listing failure names the table read it broke."""

    class _Failing:
        def recommendation_tables(self, *, adapter):
            raise RuntimeError("listing boom")

        def list(self, *, adapter, table):
            raise AssertionError("unreached")

    from dataprune.services.recommendation_decisions import DecisionTargetReadError

    with pytest.raises(DecisionTargetReadError, match="listing boom"):
        read_recorded_relations(_Failing(), "dbt", "t")


def test_stale_relevant_when_replacement_is_the_table() -> None:
    """A stale spelling replaced by the read table matters to that read."""
    assert _stale_relevant_to_table(None, "old.t", "t", "t") is True
    assert _stale_relevant_to_table(None, "old.o", "other", "t") is False


def test_canonical_claim_contract_error_is_no_claim() -> None:
    """An adapter that cannot place a spelling claims nothing."""

    class _Unplacing:
        @classmethod
        def canonical_table(cls, table):
            from dataprune.adapters._contract import AdapterContractError

            raise AdapterContractError("cannot place")

    spellings = SpellingSet({"t"}, adapter_name="unplacing", adapter_instance=_Unplacing())
    assert _canonical_claim(spellings, "other.t") is None


def test_classify_member_is_old_and_nonmember_clears() -> None:
    """Declared spellings are old; the rest clear under an authoritative set."""
    assert _classify_table_part("old.t", "t", {"t", "old.t"})[0] is True
    assert _classify_table_part("other.t", "t", {"t", "alias.t"})[0] is False


def test_classify_padded_mismatch_is_not_old() -> None:
    """A partial spelling padded onto differing parts is another table's key."""

    class _Padding:
        def canonical_table(self, table):
            if table == "a.x.c":
                return "a.y.c"
            return None

    spellings = SpellingSet({"a.b.c"}, adapter_name="padder", adapter_instance=_Padding())
    assert _classify_table_part("x.c", "a.b.c", spellings)[0] is False
