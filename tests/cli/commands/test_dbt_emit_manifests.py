# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""DDL emit checks every available dbt manifest before naming a relation."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from types import SimpleNamespace

from helpers import deny_notify, make_run_record, seed_run
from store_harness import SqliteStore

from dataprune.cli.app import cli

TABLE = "model.demo.orders"
RELATION = "prod.analytics.orders"
ALTER = 'ALTER TABLE "prod"."analytics"."orders" DROP COLUMN "cold";'


def _write_manifest(
    path: Path,
    *,
    materialized: str = "table",
    table: str = TABLE,
    description: str = "",
    project_name: str | None = None,
    adapter_type: str | None = "duckdb",
) -> Path:
    name = table.rsplit(".", 1)[-1]
    package = table.split(".")[1]
    metadata = {
        "dbt_schema_version": "https://schemas.getdbt.com/dbt/manifest/v12.json",
    }
    if adapter_type is not None:
        metadata["adapter_type"] = adapter_type
    if project_name is not None:
        metadata["project_name"] = project_name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "metadata": metadata,
                "nodes": {
                    table: {
                        "unique_id": table,
                        "name": name,
                        "resource_type": "model",
                        "package_name": package,
                        "database": "prod",
                        "schema": "analytics",
                        "alias": name,
                        "description": description,
                        "columns": {"cold": {"name": "cold"}, "hot": {"name": "hot"}},
                        "depends_on": {"nodes": []},
                        "compiled_code": "select 1 as cold, 2 as hot",
                        "config": {"materialized": materialized},
                    }
                },
                "child_map": {},
            }
        )
    )
    return path


def _invoke(runner, monkeypatch, cwd: Path, args: list[str]):
    monkeypatch.chdir(cwd)
    result = runner.invoke(cli, args)
    return SimpleNamespace(
        exit_code=result.exit_code,
        stdout=result.stdout,
        stderr=result.stderr,
        output=result.stdout + result.stderr,
        exception=result.exception,
    )


def _scan_and_approve(
    tmp_path: Path, monkeypatch, runner, cwd: Path, *, manifest: str | None = None
):
    store = tmp_path / "rec.db"
    monkeypatch.setenv("DATAPRUNE_ACTOR", "review_tester")
    deny_notify(monkeypatch)
    common = ["--store", str(store)]
    args = ["scan", "--adapter", "dbt", "--table", TABLE]
    if manifest is not None:
        args += ["--adapter-option", f"manifest={manifest}"]
    scanned = _invoke(runner, monkeypatch, cwd, [*args, *common, "--no-notify"])
    assert scanned.exit_code == 0, scanned.output
    approved = _invoke(
        runner,
        monkeypatch,
        cwd,
        ["approve", "--table", TABLE, "--column", "cold", "--reason", "ok", *common],
    )
    assert approved.exit_code == 0, approved.output
    return store


def _scanned_project(tmp_path: Path, monkeypatch, runner):
    proj = tmp_path / "proj"
    _write_manifest(proj / "target" / "manifest.json")
    store = _scan_and_approve(tmp_path, monkeypatch, runner, proj)
    return proj, store


def _emit(runner, monkeypatch, cwd: Path, store: Path, cfg: Path | None = None):
    args = ["emit", "--format", "ddl"]
    if cfg is not None:
        args += ["--config", str(cfg)]
    args += ["--table", TABLE, "--store", str(store)]
    return _invoke(runner, monkeypatch, cwd, args)


def _elsewhere(tmp_path: Path, name: str = "elsewhere") -> Path:
    path = tmp_path / name
    path.mkdir()
    return path


def _assert_ephemeral_refusal(emitted) -> None:
    assert emitted.exit_code == 1, emitted.output
    assert "ephemeral models and analyses have no warehouse relation" in emitted.output
    assert "ALTER TABLE" not in emitted.output.upper()


def test_another_checkout_marking_the_model_ephemeral_refuses(
    tmp_path: Path, monkeypatch, cli_runner
):
    """The current checkout is checked even when the scanned one still says table."""
    _proj, store = _scanned_project(tmp_path, monkeypatch, cli_runner)
    other = tmp_path / "checkout-b"
    _write_manifest(other / "target" / "manifest.json", materialized="ephemeral")
    _assert_ephemeral_refusal(_emit(cli_runner, monkeypatch, other, store))


def test_rotated_target_symlink_refuses_and_the_path_keeps_the_link(
    tmp_path: Path, monkeypatch, cli_runner
):
    """The recorded path names target itself, so a new build behind it is read."""
    proj = tmp_path / "proj"
    proj.mkdir()
    first = tmp_path / "builds" / "1"
    second = tmp_path / "builds" / "2"
    _write_manifest(first / "manifest.json", adapter_type=None)
    (proj / "target").symlink_to(first)
    store = _scan_and_approve(tmp_path, monkeypatch, cli_runner, proj)
    db = SqliteStore(store, read_only=True)
    try:
        stored = db.latest_run("dbt", TABLE)
        assert stored is not None
        assert stored.record.adapter_data == {
            "manifest": str(proj / "target" / "manifest.json"),
            "ddl_names": "no_catalog",
        }
    finally:
        db.close()
    _write_manifest(second / "manifest.json", materialized="ephemeral", adapter_type=None)
    (proj / "target").unlink()
    (proj / "target").symlink_to(second)
    _assert_ephemeral_refusal(_emit(cli_runner, monkeypatch, proj, store))


def test_cwd_ephemeral_refuses_when_the_scan_used_another_project(
    tmp_path: Path, monkeypatch, cli_runner
):
    """A recorded table never overrides the working directory's ephemeral model."""
    proj = tmp_path / "proj"
    other = tmp_path / "other"
    _write_manifest(proj / "target" / "manifest.json", materialized="ephemeral")
    recorded = _write_manifest(other / "target" / "manifest.json")
    store = _scan_and_approve(tmp_path, monkeypatch, cli_runner, proj, manifest=str(recorded))
    _assert_ephemeral_refusal(_emit(cli_runner, monkeypatch, proj, store))


def test_fresh_checkout_emits_when_the_recorded_workspace_is_gone(
    tmp_path: Path, monkeypatch, cli_runner
):
    """A missing recorded manifest falls back to the fresh checkout's target."""
    proj, store = _scanned_project(tmp_path, monkeypatch, cli_runner)
    fresh = tmp_path / "fresh"
    _write_manifest(fresh / "target" / "manifest.json")
    shutil.rmtree(proj)
    emitted = _emit(cli_runner, monkeypatch, fresh, store)
    assert emitted.exit_code == 0, emitted.output
    assert ALTER in emitted.output.splitlines()


def test_deleted_recorded_manifest_names_the_precise_remedy(
    tmp_path: Path, monkeypatch, cli_runner
):
    """With nothing else available, the refusal says the scanned manifest is gone."""
    proj, store = _scanned_project(tmp_path, monkeypatch, cli_runner)
    manifest = proj / "target" / "manifest.json"
    manifest.unlink()
    emitted = _emit(cli_runner, monkeypatch, _elsewhere(tmp_path), store)
    assert emitted.exit_code == 1, emitted.output
    assert (
        f"Cannot emit DDL for dbt table {TABLE}: the manifest the scan used, "
        f"{manifest}, is gone, and no other manifest is available to confirm "
        "dbt builds it. Set adapter.manifest in the config to the current "
        "manifest, or emit from the dbt project directory."
    ) in " ".join(emitted.output.split())
    assert "ALTER TABLE" not in emitted.output.upper()


def test_documented_scan_elsewhere_flow_still_emits(tmp_path: Path, monkeypatch, cli_runner):
    """Control: no config and no cwd target, the recorded manifest confirms."""
    proj = tmp_path / "proj"
    manifest = _write_manifest(proj / "target" / "manifest.json")
    store = _scan_and_approve(
        tmp_path, monkeypatch, cli_runner, _elsewhere(tmp_path, "scanfrom"), manifest=str(manifest)
    )
    emitted = _emit(cli_runner, monkeypatch, _elsewhere(tmp_path, "third"), store)
    assert emitted.exit_code == 0, emitted.output
    assert ALTER in emitted.output.splitlines()


def test_relative_recorded_manifest_still_emits_from_elsewhere(
    tmp_path: Path, monkeypatch, cli_runner
):
    """Control: a relative scan option is recorded absolute."""
    proj = tmp_path / "proj"
    _write_manifest(proj / "target" / "manifest.json")
    store = _scan_and_approve(
        tmp_path, monkeypatch, cli_runner, proj, manifest="target/manifest.json"
    )
    emitted = _emit(cli_runner, monkeypatch, _elsewhere(tmp_path), store)
    assert emitted.exit_code == 0, emitted.output
    assert ALTER in emitted.output.splitlines()


def test_switched_to_ephemeral_in_place_still_refuses(tmp_path: Path, monkeypatch, cli_runner):
    """Control: the regenerated recorded manifest marks the model never built."""
    proj, store = _scanned_project(tmp_path, monkeypatch, cli_runner)
    _write_manifest(proj / "target" / "manifest.json", materialized="ephemeral")
    _assert_ephemeral_refusal(_emit(cli_runner, monkeypatch, proj, store))


def test_regenerated_table_still_emits(tmp_path: Path, monkeypatch, cli_runner):
    """Control: changed content that still builds the model emits."""
    proj, store = _scanned_project(tmp_path, monkeypatch, cli_runner)
    _write_manifest(proj / "target" / "manifest.json", description="regenerated")
    emitted = _emit(cli_runner, monkeypatch, proj, store)
    assert emitted.exit_code == 0, emitted.output
    assert ALTER in emitted.output.splitlines()


def test_project_dir_config_still_emits(tmp_path: Path, monkeypatch, cli_runner):
    """Control: the configured project and recorded manifest are one file."""
    proj, store = _scanned_project(tmp_path, monkeypatch, cli_runner)
    cfg = tmp_path / "cfg.yml"
    cfg.write_text(f"adapter:\n  type: dbt\n  project_dir: {proj}\n")
    emitted = _emit(cli_runner, monkeypatch, _elsewhere(tmp_path), store, cfg)
    assert emitted.exit_code == 0, emitted.output
    assert ALTER in emitted.output.splitlines()


def _config_only_store(tmp_path: Path):
    store_path = tmp_path / "rec.db"
    record = make_run_record(
        ["cold"], table=TABLE, adapter="dbt", run_id="run1", relation_name=RELATION
    )
    data = record.to_dict()
    # No recorded manifest: emit confirms through the configured manifest
    # only. The adapter type stays, so the DDL target resolves.
    data["adapter_data"] = {"adapter_type": "duckdb"}
    seed_run(store_path, data)
    store = SqliteStore(store_path)
    try:
        store.propose(
            "dbt",
            TABLE,
            "cold",
            schema_fingerprint="fp",
            run_id="run1",
            verdict="prune",
            relation_name=RELATION,
        )
        store.decide("dbt", TABLE, "cold", actor="u", action="approve", reason="ok")
    finally:
        store.close()
    return store_path


def _manifest_config(tmp_path: Path, materialized: str) -> Path:
    manifest = _write_manifest(
        tmp_path / "configured" / "target" / "manifest.json", materialized=materialized
    )
    cfg = tmp_path / "cfg.yml"
    cfg.write_text(f"adapter:\n  type: dbt\n  manifest: {manifest}\n")
    return cfg


def test_config_only_table_emits(tmp_path: Path, monkeypatch, cli_runner):
    """Control: an older record emits when its only manifest confirms a table."""
    store = _config_only_store(tmp_path)
    emitted = _emit(
        cli_runner,
        monkeypatch,
        _elsewhere(tmp_path),
        store,
        _manifest_config(tmp_path, "table"),
    )
    assert emitted.exit_code == 0, emitted.output
    assert ALTER in emitted.output.splitlines()


def test_config_only_ephemeral_refuses(tmp_path: Path, monkeypatch, cli_runner):
    """Control: an older record refuses when its only manifest says ephemeral."""
    store = _config_only_store(tmp_path)
    _assert_ephemeral_refusal(
        _emit(
            cli_runner,
            monkeypatch,
            _elsewhere(tmp_path),
            store,
            _manifest_config(tmp_path, "ephemeral"),
        )
    )


def test_cwd_manifest_lacking_the_node_refuses_despite_the_recorded_one(
    tmp_path: Path, monkeypatch, cli_runner
):
    """A same-project cwd target must confirm too; lacking the node refuses.

    The config names the scanned manifest, so the stale-run check
    passes and the cwd manifest is the candidate that refuses.
    """
    proj, store = _scanned_project(tmp_path, monkeypatch, cli_runner)
    other = tmp_path / "other"
    _write_manifest(other / "target" / "manifest.json", table="model.demo.other")
    cfg = tmp_path / "cfg.yml"
    cfg.write_text(f"adapter:\n  type: dbt\n  manifest: {proj / 'target' / 'manifest.json'}\n")
    emitted = _emit(cli_runner, monkeypatch, other, store, cfg)
    assert emitted.exit_code == 1, emitted.output
    assert (
        f"not in the working directory's manifest at {other / 'target' / 'manifest.json'}"
        in emitted.output
    )
    assert "may have been renamed or removed" in emitted.output
    assert "ALTER TABLE" not in emitted.output.upper()


def test_another_projects_cwd_manifest_neither_confirms_nor_refuses(
    tmp_path: Path, monkeypatch, cli_runner
):
    """The right config in a monorepo neighbour's directory emits."""
    proj, store = _scanned_project(tmp_path, monkeypatch, cli_runner)
    other = tmp_path / "finance"
    _write_manifest(
        other / "target" / "manifest.json", table="model.finance.orders", project_name="finance"
    )
    cfg = tmp_path / "cfg.yml"
    cfg.write_text(f"adapter:\n  type: dbt\n  manifest: {proj / 'target' / 'manifest.json'}\n")
    monkeypatch.chdir(other)
    emitted = cli_runner.invoke(
        cli,
        [
            "emit",
            "--format",
            "ddl",
            "--config",
            str(cfg),
            "--table",
            TABLE,
            "--store",
            str(store),
        ],
    )
    assert emitted.exit_code == 0, emitted.stdout + emitted.stderr
    assert ALTER in emitted.stdout.splitlines()


def test_recorded_manifest_counts_whatever_its_project(tmp_path: Path, monkeypatch, cli_runner):
    """The recorded manifest is never skipped as another project."""
    proj, store = _scanned_project(tmp_path, monkeypatch, cli_runner)
    manifest = _write_manifest(
        proj / "target" / "manifest.json", table="model.finance.orders", project_name="finance"
    )
    emitted = _emit(cli_runner, monkeypatch, _elsewhere(tmp_path), store)
    assert emitted.exit_code == 1, emitted.output
    assert f"not in the recorded manifest at {manifest}" in emitted.output
    assert "ALTER TABLE" not in emitted.output.upper()


def test_not_in_manifest_message_names_the_recorded_source(tmp_path: Path, monkeypatch, cli_runner):
    """A same-project recorded manifest lacking the node names its source."""
    proj, store = _scanned_project(tmp_path, monkeypatch, cli_runner)
    manifest = _write_manifest(proj / "target" / "manifest.json", table="model.demo.other")
    emitted = _emit(cli_runner, monkeypatch, _elsewhere(tmp_path), store)
    assert emitted.exit_code == 1, emitted.output
    assert f"not in the recorded manifest at {manifest}" in emitted.output
    assert "ALTER TABLE" not in emitted.output.upper()


def test_configured_old_build_lacking_the_node_still_refuses(
    tmp_path: Path, monkeypatch, cli_runner
):
    """Control: an old same-project build in the config never emits."""
    proj, store = _scanned_project(tmp_path, monkeypatch, cli_runner)
    old = _write_manifest(tmp_path / "oldbuild" / "manifest.json", table="model.demo.legacy")
    cfg = tmp_path / "cfg.yml"
    cfg.write_text(f"adapter:\n  type: dbt\n  manifest: {old}\n")
    emitted = _emit(cli_runner, monkeypatch, proj, store, cfg)
    assert emitted.exit_code == 1, emitted.output
    assert "ALTER TABLE" not in emitted.output.upper()


def test_truncated_cwd_manifest_still_refuses(tmp_path: Path, monkeypatch, cli_runner):
    """Control: membership cannot be checked in a truncated manifest."""
    proj, store = _scanned_project(tmp_path, monkeypatch, cli_runner)
    elsewhere = _elsewhere(tmp_path)
    (elsewhere / "target").mkdir()
    (elsewhere / "target" / "manifest.json").write_text('{"metadata": {}, "nodes": {')
    cfg = tmp_path / "cfg.yml"
    cfg.write_text(f"adapter:\n  type: dbt\n  manifest: {proj / 'target' / 'manifest.json'}\n")
    emitted = _emit(cli_runner, monkeypatch, elsewhere, store, cfg)
    assert emitted.exit_code == 1, emitted.output
    assert "cannot read the dbt manifest at target/manifest.json" in emitted.output
    assert "ALTER TABLE" not in emitted.output.upper()


def _renamed_ephemeral_project(tmp_path: Path, monkeypatch, runner):
    proj, store = _scanned_project(tmp_path, monkeypatch, runner)
    manifest = _write_manifest(
        proj / "target" / "manifest.json",
        materialized="ephemeral",
        table="model.demo2.orders",
        project_name="demo2",
    )
    return proj, manifest, store


def test_renamed_project_ephemeral_refuses_from_an_old_checkout(
    tmp_path: Path, monkeypatch, cli_runner
):
    """The renamed recorded manifest refuses beside an old table checkout."""
    _proj, manifest, store = _renamed_ephemeral_project(tmp_path, monkeypatch, cli_runner)
    old = tmp_path / "old-checkout"
    _write_manifest(old / "target" / "manifest.json", project_name="demo")
    emitted = _emit(cli_runner, monkeypatch, old, store)
    assert emitted.exit_code == 1, emitted.output
    assert f"not in the recorded manifest at {manifest}" in emitted.output
    assert "DROP COLUMN" not in emitted.output


def test_renamed_project_ephemeral_refuses_from_its_own_directory(
    tmp_path: Path, monkeypatch, cli_runner
):
    """Control: emitting from the renamed project itself refuses."""
    proj, _manifest, store = _renamed_ephemeral_project(tmp_path, monkeypatch, cli_runner)
    emitted = _emit(cli_runner, monkeypatch, proj, store)
    assert emitted.exit_code == 1, emitted.output
    assert "DROP COLUMN" not in emitted.output


def test_renamed_project_ephemeral_refuses_from_an_empty_directory(
    tmp_path: Path, monkeypatch, cli_runner
):
    """Only the renamed recorded manifest is available, and it refuses."""
    _proj, manifest, store = _renamed_ephemeral_project(tmp_path, monkeypatch, cli_runner)
    emitted = _emit(cli_runner, monkeypatch, _elsewhere(tmp_path), store)
    assert emitted.exit_code == 1, emitted.output
    assert f"not in the recorded manifest at {manifest}" in emitted.output
    assert "DROP COLUMN" not in emitted.output


def _mutate_manifest(path: Path, **fields) -> None:
    data = json.loads(path.read_text())
    node = data["nodes"][TABLE]
    for key, value in fields.items():
        if value is None:
            node.pop(key, None)
        else:
            node[key] = value
    path.write_text(json.dumps(data))


def test_alias_moved_and_reused_refuses(tmp_path: Path, monkeypatch, cli_runner):
    """DDL must not drop from another model that took the old alias."""
    proj, store = _scanned_project(tmp_path, monkeypatch, cli_runner)
    manifest = proj / "target" / "manifest.json"
    _mutate_manifest(manifest, alias="orders_v2")
    data = json.loads(manifest.read_text())
    other = dict(
        data["nodes"][TABLE], unique_id="model.demo.archive", name="archive", alias="orders"
    )
    data["nodes"]["model.demo.archive"] = other
    manifest.write_text(json.dumps(data))
    emitted = _emit(cli_runner, monkeypatch, proj, store)
    assert emitted.exit_code == 1, emitted.output
    assert "scan recorded relation prod.analytics.orders" in emitted.output
    assert "gives prod.analytics.orders_v2" in emitted.output
    assert "DROP COLUMN" not in emitted.output


def test_schema_or_database_change_refuses(tmp_path: Path, monkeypatch, cli_runner):
    """Either qualifier moving makes the recorded relation unsafe."""
    for index, fields in enumerate(({"schema": "finance"}, {"database": "dev"})):
        case = tmp_path / str(index)
        case.mkdir()
        proj, store = _scanned_project(case, monkeypatch, cli_runner)
        _mutate_manifest(proj / "target" / "manifest.json", **fields)
        emitted = _emit(cli_runner, monkeypatch, proj, store)
        assert emitted.exit_code == 1, emitted.output
        assert "may now be another model's table" in emitted.output
        assert "DROP COLUMN" not in emitted.output


def test_working_directory_relation_change_refuses(tmp_path: Path, monkeypatch, cli_runner):
    """An unchanged recorded manifest cannot override a moved checkout."""
    _proj, store = _scanned_project(tmp_path, monkeypatch, cli_runner)
    other = tmp_path / "checkout"
    manifest = _write_manifest(other / "target" / "manifest.json", project_name="demo")
    _mutate_manifest(manifest, alias="orders_v2")
    emitted = _emit(cli_runner, monkeypatch, other, store)
    assert emitted.exit_code == 1, emitted.output
    assert f"working directory's manifest at {manifest}" in emitted.output
    assert "DROP COLUMN" not in emitted.output


def test_relation_lost_from_manifest_refuses(tmp_path: Path, monkeypatch, cli_runner):
    """No current relation cannot confirm the recorded table."""
    proj, store = _scanned_project(tmp_path, monkeypatch, cli_runner)
    _mutate_manifest(proj / "target" / "manifest.json", database=None, schema=None, alias=None)
    emitted = _emit(cli_runner, monkeypatch, _elsewhere(tmp_path), store)
    assert emitted.exit_code == 1, emitted.output
    assert "gives no relation for the model" in emitted.output
    assert "Regenerate the manifest with relation info, then emit again." in emitted.output
    assert "DROP COLUMN" not in emitted.output


def test_other_target_checkout_names_the_way_out(tmp_path: Path, monkeypatch, cli_runner):
    """A dev build in the working directory refuses with a remedy that works."""
    _proj, store = _scanned_project(tmp_path, monkeypatch, cli_runner)
    dev = tmp_path / "dev"
    manifest = _write_manifest(dev / "target" / "manifest.json", project_name="demo")
    _mutate_manifest(manifest, database="dev")
    emitted = _emit(cli_runner, monkeypatch, dev, store)
    assert emitted.exit_code == 1, emitted.output
    assert f"working directory's manifest at {manifest} gives dev.analytics.orders" in (
        emitted.output
    )
    assert (
        "If that manifest is a build of another dbt target, emit from a directory without it."
        in emitted.output
    )
    assert "DROP COLUMN" not in emitted.output
    followed = _emit(cli_runner, monkeypatch, _elsewhere(tmp_path), store)
    assert followed.exit_code == 0, followed.output
    assert ALTER in followed.output.splitlines()


def test_other_target_configured_manifest_names_the_way_out(
    tmp_path: Path, monkeypatch, cli_runner
):
    """A configured dev build refuses; configuring the scanned build emits."""
    proj, store = _scanned_project(tmp_path, monkeypatch, cli_runner)
    dev_manifest = _write_manifest(tmp_path / "devbuild" / "manifest.json")
    _mutate_manifest(dev_manifest, database="dev")
    dev_cfg = tmp_path / "dev.yml"
    dev_cfg.write_text(f"adapter:\n  type: dbt\n  manifest: {dev_manifest}\n")
    emitted = _emit(cli_runner, monkeypatch, _elsewhere(tmp_path), store, dev_cfg)
    assert emitted.exit_code == 1, emitted.output
    assert f"configured manifest at {dev_manifest} gives dev.analytics.orders" in emitted.output
    assert (
        "If that manifest is a build of another dbt target, set adapter.manifest to a "
        "build of the target the scan used, and emit from a directory with no other "
        "target's target/manifest.json: that one is checked too." in emitted.output
    )
    assert "DROP COLUMN" not in emitted.output
    prod_cfg = tmp_path / "prod.yml"
    prod_cfg.write_text(f"adapter:\n  type: dbt\n  manifest: {proj / 'target' / 'manifest.json'}\n")
    followed = _emit(cli_runner, monkeypatch, _elsewhere(tmp_path, "other"), store, prod_cfg)
    assert followed.exit_code == 0, followed.output
    assert ALTER in followed.output.splitlines()


def test_recorded_manifest_change_names_no_target_clause(tmp_path: Path, monkeypatch, cli_runner):
    """The scan's own manifest moving is a real change: re-scan is the remedy."""
    proj, store = _scanned_project(tmp_path, monkeypatch, cli_runner)
    _mutate_manifest(proj / "target" / "manifest.json", alias="orders_v2")
    emitted = _emit(cli_runner, monkeypatch, _elsewhere(tmp_path), store)
    assert emitted.exit_code == 1, emitted.output
    assert (
        "Re-scan the table so its decisions follow the model's current relation, then "
        "approve its columns again: the re-scan resets approvals made for the old relation."
        in emitted.output
    )
    assert "another dbt target" not in emitted.output


def test_configured_target_with_another_targets_cwd_build_follows_the_order(
    tmp_path: Path, monkeypatch, cli_runner
):
    """The documented order works: leave the dev build first, then configure."""
    proj, store = _scanned_project(tmp_path, monkeypatch, cli_runner)
    dev = tmp_path / "dev"
    dev_manifest = _write_manifest(dev / "target" / "manifest.json", project_name="demo")
    _mutate_manifest(dev_manifest, database="dev")
    prod_cfg = tmp_path / "prod.yml"
    prod_cfg.write_text(f"adapter:\n  type: dbt\n  manifest: {proj / 'target' / 'manifest.json'}\n")
    still = _emit(cli_runner, monkeypatch, dev, store, prod_cfg)
    assert still.exit_code == 1, still.output
    assert f"working directory's manifest at {dev_manifest}" in still.output
    assert "emit from a directory without it." in still.output
    assert "DROP COLUMN" not in still.output
    moved = _emit(cli_runner, monkeypatch, _elsewhere(tmp_path), store, prod_cfg)
    assert moved.exit_code == 0, moved.output
    assert ALTER in moved.output.splitlines()


def test_rescan_then_reapprove_emits_the_moved_relation(tmp_path: Path, monkeypatch, cli_runner):
    """Following the refusal: re-scan resets the approval; approving again emits."""
    proj, store = _scanned_project(tmp_path, monkeypatch, cli_runner)
    _mutate_manifest(proj / "target" / "manifest.json", alias="orders_v2")
    refused = _emit(cli_runner, monkeypatch, proj, store)
    assert refused.exit_code == 1, refused.output
    assert "then approve its columns again" in refused.output
    common = ["--store", str(store)]
    rescanned = _invoke(
        cli_runner,
        monkeypatch,
        proj,
        ["scan", "--adapter", "dbt", "--table", TABLE, *common, "--no-notify"],
    )
    assert rescanned.exit_code == 0, rescanned.output
    assert "Approval reset for cold" in rescanned.output
    unapproved = _emit(cli_runner, monkeypatch, proj, store)
    assert "DROP COLUMN" not in unapproved.output
    approved = _invoke(
        cli_runner,
        monkeypatch,
        proj,
        ["approve", "--table", TABLE, "--column", "cold", "--reason", "ok", *common],
    )
    assert approved.exit_code == 0, approved.output
    emitted = _emit(cli_runner, monkeypatch, proj, store)
    assert emitted.exit_code == 0, emitted.output
    assert 'ALTER TABLE "prod"."analytics"."orders_v2" DROP COLUMN "cold";' in (
        emitted.output.splitlines()
    )
