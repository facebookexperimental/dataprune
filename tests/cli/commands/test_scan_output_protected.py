# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""`scan --output` never overwrites the files the scan reads or writes.

The report path is compared against the store (and its SQLite
siblings), the default store, the loaded config file, and any
adapter option value naming an existing file. A match refuses
before anything runs; a slugged per-table path that collides
fails that table's report instead.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from outcomes import assert_ok, assert_refused, assert_usage_error

import dataprune.services.scan as scan_service
from dataprune.cli.app import cli


def _write_config(tmp_path: Path, name: str = "cfg.yml") -> str:
    path = tmp_path / name
    path.write_text(
        yaml.safe_dump(
            {
                "adapter": {"type": "duckdb"},
                "tables": [{"name": "synthetic_wide_table"}],
                "circuit_breaker": {"max_prune_fraction": 1.0},
            },
        ),
        encoding="utf-8",
    )
    return str(path)


def _seed_store(cli_runner, config: str, store: str) -> bytes:
    """Run one scan to create a real store; returns its bytes."""
    first = cli_runner.invoke(cli, ["scan", "--config", config, "--no-notify", "--store", store])
    assert first.exit_code == 0, first.output
    return Path(store).read_bytes()


def test_output_naming_the_store_refused(tmp_path: Path, cli_runner, monkeypatch) -> None:
    """`-o` equal to `--store` refuses with the store untouched."""
    monkeypatch.chdir(tmp_path)
    config = _write_config(tmp_path)
    before = _seed_store(cli_runner, config, "s.db")
    result = cli_runner.invoke(
        cli, ["scan", "--config", config, "--no-notify", "--store", "s.db", "--output", "s.db"]
    )
    assert (tmp_path / "s.db").read_bytes() == before
    assert result.exit_code == 2, result.output
    assert "--output s.db would overwrite the store s.db" in result.stderr, result.output


def test_output_symlink_to_store_refused(tmp_path: Path, cli_runner, monkeypatch) -> None:
    """`-o` as a symlink to the store refuses without following it."""
    monkeypatch.chdir(tmp_path)
    config = _write_config(tmp_path)
    before = _seed_store(cli_runner, config, "s.db")
    (tmp_path / "link.db").symlink_to(tmp_path / "s.db")
    result = cli_runner.invoke(
        cli,
        ["scan", "--config", config, "--no-notify", "--store", "s.db", "--output", "link.db"],
    )
    assert (tmp_path / "s.db").read_bytes() == before
    assert result.exit_code == 2, result.output
    assert "would overwrite the store s.db" in result.stderr, result.output


def test_output_naming_default_store_refused_without_store(
    tmp_path: Path, cli_runner, monkeypatch
) -> None:
    """A store-less scan refuses `-o dataprune.db`, which it reads."""
    monkeypatch.chdir(tmp_path)
    config = _write_config(tmp_path)
    (tmp_path / "dataprune.db").write_bytes(b"default-store-marker")
    result = cli_runner.invoke(
        cli, ["scan", "--config", config, "--no-notify", "--output", "dataprune.db"]
    )
    assert (tmp_path / "dataprune.db").read_bytes() == b"default-store-marker"
    assert result.exit_code == 2, result.output
    assert "would overwrite the default store dataprune.db" in result.stderr, result.output


def test_output_naming_store_wal_refused(tmp_path: Path, cli_runner, monkeypatch) -> None:
    """`-o` naming the store's `-wal` sibling refuses."""
    monkeypatch.chdir(tmp_path)
    config = _write_config(tmp_path)
    before = _seed_store(cli_runner, config, "s.db")
    (tmp_path / "s.db-wal").write_bytes(b"wal-marker")
    result = cli_runner.invoke(
        cli, ["scan", "--config", config, "--no-notify", "--store", "s.db", "--output", "s.db-wal"]
    )
    assert (tmp_path / "s.db-wal").read_bytes() == b"wal-marker"
    assert (tmp_path / "s.db").read_bytes() == before
    assert result.exit_code == 2, result.output
    assert "would overwrite the store s.db" in result.stderr, result.output


def _scan_to(cli_runner, config: str, output: str):
    return cli_runner.invoke(
        cli,
        ["scan", "--config", config, "--no-notify", "--store", "s.db", "--output", output],
    )


def test_output_symlink_is_replaced_and_its_target_kept(
    tmp_path: Path, cli_runner, monkeypatch
) -> None:
    """`-o` naming a symlink replaces the link with the report; its target keeps its bytes."""
    monkeypatch.chdir(tmp_path)
    config = _write_config(tmp_path)
    (tmp_path / "target.md").write_text("old\n", encoding="utf-8")
    (tmp_path / "link.md").symlink_to(tmp_path / "target.md")
    result = _scan_to(cli_runner, config, "link.md")
    assert result.exit_code == 0, result.output
    assert not (tmp_path / "link.md").is_symlink()
    report = (tmp_path / "link.md").read_bytes()
    assert b"DataPrune" in report or b"dataprune" in report
    assert (tmp_path / "target.md").read_bytes() == b"old\n"


def test_output_link_chain_is_replaced_and_its_end_kept(
    tmp_path: Path, cli_runner, monkeypatch
) -> None:
    """A chain of links is not followed either: the file at its end keeps its bytes."""
    monkeypatch.chdir(tmp_path)
    config = _write_config(tmp_path)
    (tmp_path / "victim.txt").write_text("keep me\n", encoding="utf-8")
    (tmp_path / "hop").symlink_to(tmp_path / "victim.txt")
    (tmp_path / "link.md").symlink_to("hop")
    result = _scan_to(cli_runner, config, "link.md")
    assert result.exit_code == 0, result.output
    assert not (tmp_path / "link.md").is_symlink()
    assert (tmp_path / "hop").is_symlink()
    assert (tmp_path / "victim.txt").read_bytes() == b"keep me\n"


def test_output_naming_config_file_refused(tmp_path: Path, cli_runner, monkeypatch) -> None:
    """`-o` naming the auto-loaded config file refuses."""
    monkeypatch.chdir(tmp_path)
    config = _write_config(tmp_path, "dataprune.yml")
    before = Path(config).read_bytes()
    result = cli_runner.invoke(cli, ["scan", "--no-notify", "--output", "dataprune.yml"])
    assert Path(config).read_bytes() == before
    assert result.exit_code == 2, result.output
    assert "would overwrite the config file dataprune.yml" in result.stderr, result.output


def test_output_naming_manifest_refused(tmp_path: Path, cli_runner, monkeypatch) -> None:
    """`-o` naming the dbt manifest file refuses."""
    monkeypatch.chdir(tmp_path)
    manifest = {
        "metadata": {"dbt_schema_version": "https://schemas.getdbt.com/dbt/manifest/v12.json"},
        "nodes": {
            "model.test.orders": {
                "unique_id": "model.test.orders",
                "name": "orders",
                "resource_type": "model",
                "columns": {"a": {"name": "a"}},
                "depends_on": {"nodes": []},
                "compiled_code": "select a from t",
            },
        },
        "child_map": {},
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    catalog = {
        "metadata": {"dbt_schema_version": "https://schemas.getdbt.com/dbt/catalog/v1.json"},
        "nodes": {
            "model.test.orders": {
                "columns": {"a": {"type": "VARCHAR", "index": 1}},
                "stats": {},
            },
        },
    }
    (tmp_path / "catalog.json").write_text(json.dumps(catalog))
    before = (tmp_path / "manifest.json").read_bytes()
    (tmp_path / "cfg.yml").write_text(
        yaml.safe_dump(
            {
                "adapter": {
                    "type": "dbt",
                    "manifest": str(tmp_path / "manifest.json"),
                    "catalog": str(tmp_path / "catalog.json"),
                },
                "table": "orders",
            },
        ),
        encoding="utf-8",
    )
    result = cli_runner.invoke(
        cli,
        ["scan", "--config", str(tmp_path / "cfg.yml"), "--no-notify", "--output", "manifest.json"],
    )
    assert (tmp_path / "manifest.json").read_bytes() == before
    assert result.exit_code == 2, result.output
    assert "would overwrite the file adapter option 'manifest' names" in result.stderr, (
        result.output
    )


def test_output_report_file_still_writes(tmp_path: Path, cli_runner, monkeypatch) -> None:
    """`-o report.md` still writes the report."""
    monkeypatch.chdir(tmp_path)
    config = _write_config(tmp_path)
    result = cli_runner.invoke(
        cli, ["scan", "--config", config, "--no-notify", "--output", "report.md"]
    )
    assert result.exit_code == 0, result.output
    assert (tmp_path / "report.md").exists()


def test_report_link_repointed_after_check_does_not_touch_store(
    tmp_path: Path, cli_runner, monkeypatch
) -> None:
    """A link swapped to the store between the checks and the write is harmless.

    The checks run, the link is re-pointed at the store, and only
    then does the write happen: the writer replaces the link, so
    the store keeps its bytes and the old link target is untouched.
    """
    monkeypatch.chdir(tmp_path)
    config = _write_config(tmp_path)
    # The victim is a bystander, not the live store: nothing but a
    # redirected write may touch its bytes.
    before = _seed_store(cli_runner, config, "s.db")
    (tmp_path / "target.md").write_text("old\n", encoding="utf-8")
    (tmp_path / "link.md").symlink_to(tmp_path / "target.md")
    real_check = scan_service.protected_content
    swapped = False

    def _check_then_swap(path: str) -> str | None:
        nonlocal swapped
        label = real_check(path)
        if not swapped:
            swapped = True
            (tmp_path / "link.md").unlink()
            (tmp_path / "link.md").symlink_to(tmp_path / "s.db")
        return label

    monkeypatch.setattr(scan_service, "protected_content", _check_then_swap)
    result = cli_runner.invoke(
        cli,
        [
            "scan",
            "--config",
            config,
            "--no-notify",
            "--store",
            "live.db",
            "--output",
            "link.md",
        ],
    )
    assert swapped
    assert not (tmp_path / "link.md").is_symlink()
    assert (tmp_path / "s.db").read_bytes() == before
    assert result.exit_code == 0, result.output
    assert (tmp_path / "target.md").read_bytes() == b"old\n"


def test_report_dangling_link_with_missing_parent_is_replaced(
    tmp_path: Path, cli_runner, monkeypatch
) -> None:
    """`-o` as a link into a missing directory replaces the link and creates nothing there."""
    monkeypatch.chdir(tmp_path)
    config = _write_config(tmp_path)
    (tmp_path / "link.md").symlink_to(tmp_path / "nodir" / "target.md")
    result = _scan_to(cli_runner, config, "link.md")
    assert result.exit_code == 0, result.output
    assert not (tmp_path / "link.md").is_symlink()
    assert (tmp_path / "link.md").is_file()
    assert not (tmp_path / "nodir").exists()


def test_output_naming_real_journal_through_symlinked_store_refused(
    tmp_path: Path, cli_runner, monkeypatch
) -> None:
    """`--store` through a symlink: `-o` naming the real `-journal` refuses.

    SQLite journals beside the real file, so the report would
    land on the live journal and the next write would eat it.
    """
    monkeypatch.chdir(tmp_path)
    config = _write_config(tmp_path)
    (tmp_path / "data").mkdir()
    (tmp_path / "home").mkdir(exist_ok=True)
    before = _seed_store(cli_runner, config, "data/store.db")
    (tmp_path / "home" / "dataprune.db").symlink_to(tmp_path / "data" / "store.db")
    result = cli_runner.invoke(
        cli,
        [
            "scan",
            "--config",
            config,
            "--no-notify",
            "--store",
            "home/dataprune.db",
            "--output",
            "data/store.db-journal",
        ],
    )
    assert_usage_error(result, message="would overwrite the store")
    assert not (tmp_path / "data" / "store.db-journal").exists()
    assert (tmp_path / "data" / "store.db").read_bytes() == before


def test_output_beside_store_still_allowed(tmp_path: Path, cli_runner, monkeypatch) -> None:
    """Guard: an unrelated `-o` beside the store still runs."""
    monkeypatch.chdir(tmp_path)
    config = _write_config(tmp_path)
    _seed_store(cli_runner, config, "s.db")
    result = cli_runner.invoke(
        cli,
        [
            "scan",
            "--config",
            config,
            "--no-notify",
            "--store",
            "s.db",
            "--output",
            "s.db-report.txt",
        ],
    )
    assert_ok(result)
    assert (tmp_path / "s.db-report.txt").stat().st_size > 0


def test_output_naming_sqlite_copy_refused(tmp_path: Path, cli_runner, monkeypatch) -> None:
    """`-o` on a SQLite copy no list names refuses by content, bytes unchanged."""
    monkeypatch.chdir(tmp_path)
    config = _write_config(tmp_path)
    before = _seed_store(cli_runner, config, "s.db")
    copy = tmp_path / "copy.db"
    copy.write_bytes(before)
    result = cli_runner.invoke(
        cli,
        [
            "scan",
            "--config",
            config,
            "--no-notify",
            "--store",
            "s.db",
            "--output",
            "copy.db",
        ],
    )
    assert_usage_error(result, message="would overwrite")
    assert "a SQLite database" in result.stderr, result.output
    assert copy.read_bytes() == before


def test_slugged_report_refuses_unrelated_sqlite_content(
    tmp_path: Path, cli_runner, monkeypatch
) -> None:
    """A slugged path on an unrelated SQLite file fails that table's report."""
    import sqlite3

    monkeypatch.chdir(tmp_path)
    (tmp_path / "cfg.yml").write_text(
        yaml.safe_dump(
            {
                "adapter": {"type": "duckdb"},
                "tables": [{"name": "synthetic_wide_table"}, {"name": "second_table"}],
                "circuit_breaker": {"max_prune_fraction": 1.0},
            },
        ),
        encoding="utf-8",
    )
    slugged = tmp_path / "report_synthetic_wide_table.md"
    conn = sqlite3.connect(slugged)
    try:
        conn.execute("CREATE TABLE t (id INTEGER PRIMARY KEY)")
        conn.execute("INSERT INTO t (id) VALUES (1)")
        conn.commit()
    finally:
        conn.close()
    before = slugged.read_bytes()
    result = cli_runner.invoke(
        cli,
        [
            "scan",
            "--config",
            str(tmp_path / "cfg.yml"),
            "--no-notify",
            "--store",
            "s.db",
            "--output",
            "report.md",
        ],
    )
    assert slugged.read_bytes() == before
    assert_refused(result, message="Refusing to write the report to report_synthetic_wide_table.md")
    assert "a SQLite database" in result.stderr, result.output
    assert (tmp_path / "report_second_table.md").exists()


def test_output_replaces_markdown_text_and_jsonl(tmp_path: Path, cli_runner, monkeypatch) -> None:
    """An existing markdown report, text and JSONL stay replaceable."""
    monkeypatch.chdir(tmp_path)
    config = _write_config(tmp_path)
    for name, old in (
        ("report.md", b"# old report\n"),
        ("notes.txt", b"plain text\n"),
        ("previous.jsonl", b'{"run_id": "old"}\n'),
    ):
        target = tmp_path / name
        target.write_bytes(old)
        result = cli_runner.invoke(
            cli,
            [
                "scan",
                "--config",
                config,
                "--no-notify",
                "--store",
                "s.db",
                "--output",
                name,
            ],
        )
        assert_ok(result)
        assert target.read_bytes() != old


@pytest.mark.requires_nonroot
def test_output_unreadable_unlisted_file_writes_cleanly(
    tmp_path: Path, cli_runner, monkeypatch
) -> None:
    """An unreadable, unlisted `-o` is not a content refusal."""
    monkeypatch.chdir(tmp_path)
    config = _write_config(tmp_path)
    target = tmp_path / "plain.txt"
    target.write_bytes(b"plain text\n")
    target.chmod(0o000)
    try:
        result = cli_runner.invoke(
            cli,
            [
                "scan",
                "--config",
                config,
                "--no-notify",
                "--store",
                "s.db",
                "--output",
                "plain.txt",
            ],
        )
    finally:
        target.chmod(0o644)
    assert "would overwrite" not in (result.stdout + result.stderr), result.output
    assert_ok(result)


def test_output_naming_journal_and_wal_refused(tmp_path: Path, cli_runner, monkeypatch) -> None:
    """`-o` on a rollback journal or WAL refuses by content, bytes unchanged."""
    monkeypatch.chdir(tmp_path)
    config = _write_config(tmp_path)
    journal = tmp_path / "copy.db-journal"
    journal.write_bytes(bytes.fromhex("d9d505f920a163d7") + b"\x00" * 100)
    result = cli_runner.invoke(
        cli,
        [
            "scan",
            "--config",
            config,
            "--no-notify",
            "--store",
            "s.db",
            "--output",
            "copy.db-journal",
        ],
    )
    assert_usage_error(result, message="would overwrite")
    assert "a SQLite rollback journal" in result.stderr, result.output
    assert journal.read_bytes() == bytes.fromhex("d9d505f920a163d7") + b"\x00" * 100
    for magic in ("377f0682", "377f0683"):
        wal = tmp_path / f"copy-{magic}.db-wal"
        wal.write_bytes(bytes.fromhex(magic) + b"\x00" * 100)
        result = cli_runner.invoke(
            cli,
            [
                "scan",
                "--config",
                config,
                "--no-notify",
                "--store",
                "s.db",
                "--output",
                f"copy-{magic}.db-wal",
            ],
        )
        assert_usage_error(result, message="would overwrite")
        assert "a SQLite write-ahead log" in result.stderr, result.output
        assert wal.read_bytes() == bytes.fromhex(magic) + b"\x00" * 100


def test_output_json_report_written_twice_still_writes(
    tmp_path: Path, cli_runner, monkeypatch
) -> None:
    """A JSON report target stays replaceable across two reports."""
    monkeypatch.chdir(tmp_path)
    config = _write_config(tmp_path)
    target = tmp_path / "report.json"
    old = json.dumps({"table": "t", "columns": [{"name": "a"}]}, sort_keys=True).encode("utf-8")
    target.write_bytes(old)
    for _ in range(2):
        result = cli_runner.invoke(
            cli,
            [
                "scan",
                "--config",
                config,
                "--no-notify",
                "--store",
                "s.db",
                "--output",
                "report.json",
            ],
        )
        assert_ok(result)
    assert target.read_bytes() != old
