# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""A hold follows a renamed model through its recorded relation.

A dbt model renamed while keeping its warehouse relation keeps
its holds: a stale key under the old node ID is relevant to the
new table when the store recorded the same relation for both.
Every reader refuses with the explicit `--from`/`--to` mapping,
and the printed remedy moves the hold for real.
"""

from __future__ import annotations

import json
import re
import shlex
import traceback
from pathlib import Path

import pytest
from strict_cli_runner import StrictCliRunner

from dataprune.cli.app import cli

OLD = "model.demo.fct_orders"
NEW = "model.demo.orders_v2"
UNALIASED = "model.demo.orders"
COLUMN = "cold"
RELATION = "prod.analytics.orders"


def _node(uid: str, alias: str | None) -> dict:
    return {
        "unique_id": uid,
        "name": uid.split(".")[-1],
        "resource_type": "model",
        "package_name": "demo",
        "schema": "analytics",
        "database": "prod",
        "alias": alias if alias is not None else uid.split(".")[-1],
        "columns": {
            "cold": {"name": "cold"},
            "hot": {"name": "hot"},
        },
        "depends_on": {"nodes": []},
        "compiled_code": "select 1 as cold, 2 as hot",
    }


def _write_manifest(manifest: Path, uids: dict[str, str | None]) -> None:
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(
        json.dumps(
            {
                "metadata": {
                    "dbt_schema_version": "https://schemas.getdbt.com/dbt/manifest/v12.json",
                    "adapter_type": "duckdb",
                },
                "nodes": {uid: _node(uid, alias) for uid, alias in uids.items()},
                "child_map": {},
            }
        )
    )


def _setup(tmp_path: Path, monkeypatch) -> tuple[Path, Path, Path]:
    """Project with the old manifest, store and config; cwd is the project."""
    monkeypatch.chdir(tmp_path)
    proj = tmp_path / "proj"
    manifest = proj / "target" / "manifest.json"
    _write_manifest(manifest, {OLD: "orders"})
    store = tmp_path / "rec.db"
    cfg = tmp_path / "cfg.yml"
    cfg.write_text(f"adapter:\n  type: dbt\n  manifest: {manifest}\n")
    monkeypatch.chdir(proj)
    return proj, store, cfg


def _scan(table: str, store: Path, cfg: Path):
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


def _add_hold(table: str, store: Path, cfg: Path):
    return StrictCliRunner().invoke(
        cli,
        [
            "hold",
            "add",
            "--table",
            table,
            "--column",
            COLUMN,
            "--reason",
            "finance needs it",
            "--config",
            str(cfg),
            "--store",
            str(store),
        ],
    )


def _rename(proj: Path, new: str, alias: str | None) -> None:
    _write_manifest(proj / "target" / "manifest.json", {new: alias})


def _explicit_rekey(output: str) -> list[str]:
    """The printed preview, as argv without `dataprune` or `--dry-run`."""
    lines = re.findall(r"`([^`]*dataprune[^`]*)`", output)
    commands = [line for line in lines if "rekey" in line and "--from" in line]
    assert commands and all("--dry-run" in line for line in commands), output
    return [arg for arg in shlex.split(commands[0])[1:] if arg != "--dry-run"]


def test_scan_refuses_rename_sharing_relation(tmp_path: Path, monkeypatch) -> None:
    """After a rename keeping the relation, the new table's scan refuses."""
    proj, store, cfg = _setup(tmp_path, monkeypatch)
    assert _scan(OLD, store, cfg).exit_code == 0
    assert _add_hold(OLD, store, cfg).exit_code == 0
    _rename(proj, NEW, "orders")
    refused = _scan(NEW, store, cfg)
    assert refused.exit_code == 1, refused.output
    assert f"{OLD}.{COLUMN}" in refused.output
    assert (
        f"{OLD} shares recorded relation {RELATION} with {NEW}; "
        "the table-scoped rekey does not find it." in refused.output
    )
    assert f"--from {OLD} --to {NEW}" in refused.output


def test_scan_refuses_rename_of_held_model(tmp_path: Path, monkeypatch) -> None:
    """A held model's rename refuses through the recorded relation.

    The store recorded the old node ID's relation before the
    rename, so the new table's scan refuses with the
    recorded-relation message and the explicit mapping.
    """
    proj, store, cfg = _setup(tmp_path, monkeypatch)
    assert _scan(OLD, store, cfg).exit_code == 0
    assert _add_hold(OLD, store, cfg).exit_code == 0
    _rename(proj, NEW, "orders")
    refused = _scan(NEW, store, cfg)
    assert refused.exit_code == 1, refused.output
    assert f"{OLD}.{COLUMN}" in refused.output
    assert (
        f"{OLD} shares recorded relation {RELATION} with {NEW}; "
        "the table-scoped rekey does not find it." in refused.output
    )
    assert f"--from {OLD} --to {NEW}" in refused.output


def test_scan_refuses_rename_to_unaliased_model(tmp_path: Path, monkeypatch) -> None:
    """A rename to a bare new name refuses the same way, through the relation."""
    proj, store, cfg = _setup(tmp_path, monkeypatch)
    assert _scan(OLD, store, cfg).exit_code == 0
    assert _add_hold(OLD, store, cfg).exit_code == 0
    _rename(proj, UNALIASED, None)
    refused = _scan(UNALIASED, store, cfg)
    assert refused.exit_code == 1, refused.output
    assert f"{OLD}.{COLUMN}" in refused.output
    assert f"--from {OLD} --to {UNALIASED}" in refused.output


def test_offline_readers_refuse_hold_landing_after_approval(tmp_path: Path, monkeypatch) -> None:
    """A hold landing after the new scan still blocks emit, checklist and approve."""
    proj, store, cfg = _setup(tmp_path, monkeypatch)
    assert _scan(OLD, store, cfg).exit_code == 0
    _rename(proj, NEW, "orders")
    assert _scan(NEW, store, cfg).exit_code == 0
    # A teammate's old checkout scans the old model before the approval lands.
    old_manifest = tmp_path / "old-manifest.json"
    _write_manifest(old_manifest, {OLD: "orders"})
    old_cfg = tmp_path / "old-cfg.yml"
    old_cfg.write_text(f"adapter:\n  type: dbt\n  manifest: {old_manifest}\n")
    assert _scan(OLD, store, old_cfg).exit_code == 0
    approved = StrictCliRunner().invoke(
        cli,
        [
            "approve",
            "--table",
            NEW,
            "--column",
            "hot",
            "--reason",
            "ok",
            "--config",
            str(cfg),
            "--store",
            str(store),
        ],
    )
    assert approved.exit_code == 0, approved.output
    # The hold lands after the approval, against the current manifest.
    assert _add_hold(OLD, store, cfg).exit_code == 0
    emitted = StrictCliRunner().invoke(
        cli,
        [
            "emit",
            "--format",
            "ddl",
            "--table",
            NEW,
            "--config",
            str(cfg),
            "--store",
            str(store),
        ],
    )
    assert emitted.exit_code == 1, emitted.output
    assert "DROP COLUMN" not in emitted.output.upper()
    assert f"--from {OLD} --to {NEW}" in emitted.output
    checklist = StrictCliRunner().invoke(
        cli,
        [
            "checklist",
            "--table",
            NEW,
            "--config",
            str(cfg),
            "--store",
            str(store),
        ],
    )
    assert checklist.exit_code == 1, checklist.output
    reapproved = StrictCliRunner().invoke(
        cli,
        [
            "approve",
            "--table",
            NEW,
            "--column",
            "hot",
            "--reason",
            "ok",
            "--config",
            str(cfg),
            "--store",
            str(store),
        ],
    )
    assert reapproved.exit_code == 1, reapproved.output


def test_printed_rekey_moves_hold_and_rescan_keeps(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """The printed preview without --dry-run moves the hold; rescan keeps cold."""
    proj, store, cfg = _setup(tmp_path, monkeypatch)
    assert _scan(OLD, store, cfg).exit_code == 0
    assert _add_hold(OLD, store, cfg).exit_code == 0
    _rename(proj, NEW, "orders")
    refused = _scan(NEW, store, cfg)
    assert refused.exit_code == 1, refused.output
    assert "Move it with" not in refused.output, refused.output
    assert (
        f"Confirm {NEW} is the current name in your project's manifest, "
        "then run the same command without --dry-run." in refused.output
    ), refused.output
    moved = cli_runner.invoke(cli, _explicit_rekey(refused.output))
    assert moved.exit_code == 0, moved.output
    rescanned = _scan(NEW, store, cfg)
    assert rescanned.exit_code == 0, rescanned.output
    assert "kept=1" in " ".join(rescanned.output.split())
    approved = StrictCliRunner().invoke(
        cli,
        [
            "approve",
            "--table",
            NEW,
            "--column",
            "hot",
            "--reason",
            "ok",
            "--config",
            str(cfg),
            "--store",
            str(store),
        ],
    )
    assert approved.exit_code == 0, approved.output
    emitted = StrictCliRunner().invoke(
        cli,
        [
            "emit",
            "--format",
            "ddl",
            "--table",
            NEW,
            "--config",
            str(cfg),
            "--store",
            str(store),
        ],
    )
    assert emitted.exit_code == 0, emitted.output
    assert 'DROP COLUMN "hot"' in emitted.output
    assert 'DROP COLUMN "cold"' not in emitted.output


def test_spelling_check_probes_relation_lazily(tmp_path: Path, monkeypatch) -> None:
    """The spelling check probes the relation only for a stale shape, once."""
    from dataprune.adapters.dbt_adapter import DbtAdapter

    proj, store, cfg = _setup(tmp_path, monkeypatch)
    calls: list[bool] = []
    original = DbtAdapter.get_relation_name

    def counting(self, table: str):
        calls.append(any(frame.name == "probe_relation" for frame in traceback.extract_stack()))
        return original(self, table)

    monkeypatch.setattr(DbtAdapter, "get_relation_name", counting)
    assert _scan(OLD, store, cfg).exit_code == 0
    assert calls and not any(calls), calls
    calls.clear()
    assert _add_hold(OLD, store, cfg).exit_code == 0
    _rename(proj, NEW, "orders")
    refused = _scan(NEW, store, cfg)
    assert refused.exit_code == 1, refused.output
    assert calls == [True], calls


GONE = "model.demo.gone"
CUSTOMERS = "model.demo.customers"


def _decide_gone(command: str, column: str, store: Path, cfg: Path) -> None:
    """Record one store decision on `gone`, asserting it lands."""
    argv = {"hold-add": ["hold", "add"], "hold-remove": ["hold", "remove"]}.get(command, [command])
    args = [
        *argv,
        "--table",
        GONE,
        "--column",
        column,
        "--reason",
        "hold",
        "--config",
        str(cfg),
        "--store",
        str(store),
    ]
    decided = StrictCliRunner().invoke(cli, args)
    assert decided.exit_code == 0, decided.output


def _gone_setup(
    tmp_path: Path,
    monkeypatch,
    *,
    hold: bool,
    decisions: tuple[tuple[str, str], ...] = (),
) -> tuple[Path, Path]:
    """A recorded `gone` model, held, then deleted from the manifest.

    Returns (store, cfg) with the manifest holding only
    `customers`. `decisions` are ``(command, column)`` store
    decisions recorded after the hold, before the deletion.
    """
    monkeypatch.chdir(tmp_path)
    manifest = tmp_path / "manifest.json"
    _write_manifest(manifest, {GONE: "gone"})
    cfg = tmp_path / "cfg.yml"
    cfg.write_text(f"adapter:\n  type: dbt\n  manifest: {manifest}\n")
    store = tmp_path / "rec.db"
    assert _scan(GONE, store, cfg).exit_code == 0
    if hold:
        _decide_gone("hold-add", COLUMN, store, cfg)
    for command, column in decisions:
        _decide_gone(command, column, store, cfg)
    _write_manifest(manifest, {CUSTOMERS: "customers"})
    return store, cfg


def _printed_remedy(output: str, command: str, store: Path) -> list[str]:
    """The warning's printed `command`, placeholders filled, as argv."""
    filled = {
        "<table>": GONE,
        "<column>": COLUMN,
        "<store>": str(store),
        "<reason>": "model deleted",
    }
    for line in re.findall(r"`([^`]*dataprune[^`]*)`", output):
        if line.startswith(f"dataprune {command} "):
            return [filled.get(token, token) for token in shlex.split(line)[1:]]
    raise AssertionError(f"no printed {command} line in output:\n{output}")


def test_scan_names_unrelated_stale_store_hold(tmp_path: Path, monkeypatch) -> None:
    """A stale store hold under another relation warns by name, never refuses."""
    store, cfg = _gone_setup(tmp_path, monkeypatch, hold=True)
    scanned = _scan(CUSTOMERS, store, cfg)
    assert scanned.exit_code == 0, scanned.output
    warning = (
        "Stale store decisions for other tables were skipped: "
        "model.demo.gone.cold (hold). For a renamed table, map each entry with "
        "`dataprune hold rekey --adapter dbt --from <old table> "
        "--to <current table>`; for a deleted table, lift each hold with "
        "`dataprune hold remove --table <table> --column <column> "
        "--store <store> --reason <reason>`."
    )
    assert scanned.output.count(warning) == 1, scanned.output


def test_stale_hold_lift_clears_warning(tmp_path: Path, monkeypatch) -> None:
    """The printed hold remove clears a deleted table's hold warning on rescan."""
    store, cfg = _gone_setup(tmp_path, monkeypatch, hold=True)
    scanned = _scan(CUSTOMERS, store, cfg)
    assert "model.demo.gone.cold (hold)" in scanned.output
    lifted = StrictCliRunner().invoke(cli, _printed_remedy(scanned.output, "hold remove", store))
    assert lifted.exit_code == 0, lifted.output
    rescanned = _scan(CUSTOMERS, store, cfg)
    assert rescanned.exit_code == 0, rescanned.output
    assert "Stale store decisions" not in rescanned.output


@pytest.mark.parametrize(("command", "kind"), [("reject", "rejection"), ("approve", "approval")])
def test_stale_decision_reopen_clears_warning(
    tmp_path: Path, monkeypatch, command: str, kind: str
) -> None:
    """The printed reopen retires a deleted table's rejection or approval."""
    store, cfg = _gone_setup(tmp_path, monkeypatch, hold=False, decisions=((command, COLUMN),))
    scanned = _scan(CUSTOMERS, store, cfg)
    assert scanned.exit_code == 0, scanned.output
    assert f"model.demo.gone.cold ({kind})" in scanned.output
    assert "retire each rejection or approval with `dataprune reopen " in scanned.output
    assert "`dataprune hold remove " not in scanned.output
    reopened = StrictCliRunner().invoke(cli, _printed_remedy(scanned.output, "reopen", store))
    assert reopened.exit_code == 0, reopened.output
    rescanned = _scan(CUSTOMERS, store, cfg)
    assert rescanned.exit_code == 0, rescanned.output
    assert "Stale store decisions" not in rescanned.output


def test_stale_hold_and_rejection_name_each_remedy_once(tmp_path: Path, monkeypatch) -> None:
    """One warning names hold remove for the hold and reopen for the rejection."""
    store, cfg = _gone_setup(tmp_path, monkeypatch, hold=True, decisions=(("reject", "hot"),))
    scanned = _scan(CUSTOMERS, store, cfg)
    assert scanned.exit_code == 0, scanned.output
    warning = (
        "Stale store decisions for other tables were skipped: "
        "model.demo.gone.cold (hold), model.demo.gone.hot (rejection). "
        "For a renamed table, map each entry with "
        "`dataprune hold rekey --adapter dbt --from <old table> "
        "--to <current table>`; for a deleted table, lift each hold with "
        "`dataprune hold remove --table <table> --column <column> "
        "--store <store> --reason <reason>`, and retire each rejection "
        "or approval with `dataprune reopen --table <table> "
        "--column <column> --store <store> --reason <reason>`."
    )
    assert scanned.output.count(warning) == 1, scanned.output


def test_stale_hold_rejected_after_hold_add_lifts_clean(tmp_path: Path, monkeypatch) -> None:
    """Hold remove ends a hold when a rejection followed the hold.

    The rejection stands on its own after the removal, so the
    rescan warns about it, with reopen, and no longer about
    the hold.
    """
    store, cfg = _gone_setup(tmp_path, monkeypatch, hold=True, decisions=(("reject", COLUMN),))
    scanned = _scan(CUSTOMERS, store, cfg)
    assert scanned.exit_code == 0, scanned.output
    assert "model.demo.gone.cold (hold)" in scanned.output
    lifted = StrictCliRunner().invoke(cli, _printed_remedy(scanned.output, "hold remove", store))
    assert lifted.exit_code == 0, lifted.output
    rescanned = _scan(CUSTOMERS, store, cfg)
    assert rescanned.exit_code == 0, rescanned.output
    assert "model.demo.gone.cold (hold)" not in rescanned.output
    assert "model.demo.gone.cold (rejection)" in rescanned.output
    assert "retire each rejection or approval with `dataprune reopen " in rescanned.output


def test_multi_table_scan_warns_stale_decisions_once(tmp_path: Path, monkeypatch) -> None:
    """Two tables read past one stale hold with a single warning."""
    monkeypatch.chdir(tmp_path)
    manifest = tmp_path / "manifest.json"
    _write_manifest(manifest, {GONE: "gone"})
    cfg = tmp_path / "cfg.yml"
    cfg.write_text(f"adapter:\n  type: dbt\n  manifest: {manifest}\n")
    store = tmp_path / "rec.db"
    assert _scan(GONE, store, cfg).exit_code == 0
    kept = StrictCliRunner().invoke(
        cli,
        [
            "hold",
            "add",
            "--table",
            GONE,
            "--column",
            COLUMN,
            "--reason",
            "hold",
            "--config",
            str(cfg),
            "--store",
            str(store),
        ],
    )
    assert kept.exit_code == 0, kept.output
    _write_manifest(manifest, {CUSTOMERS: "customers", NEW: "orders"})
    cfg.write_text(
        f"adapter:\n  type: dbt\n  manifest: {manifest}\n"
        "tables:\n"
        f"  - name: {CUSTOMERS}\n"
        f"  - name: {NEW}\n"
    )
    scanned = StrictCliRunner().invoke(
        cli,
        [
            "scan",
            "--adapter",
            "dbt",
            "--config",
            str(cfg),
            "--store",
            str(store),
            "--no-notify",
        ],
    )
    assert scanned.exit_code == 0, scanned.output
    assert scanned.output.count("Stale store decisions for other tables") == 1, scanned.output
