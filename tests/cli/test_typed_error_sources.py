# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Typed errors at the source for known bad inputs.

Out-of-range run limits and surrogate run ids are usage errors,
an out-of-range recorded instant reads as unparsable, output
write failures refuse in one line, and decision and evidence
commands refuse contract and store failures cleanly.
"""

from __future__ import annotations

from pathlib import Path

from helpers import make_run_record, seed_run
from store_harness import SqliteStore

from dataprune.adapters._contract import AdapterContractError
from dataprune.cli.app import cli
from dataprune.core.evidence import parse_scan_instant
from dataprune.storage.contracts import StoreUnavailableError


def test_parse_scan_instant_out_of_range_offset_is_unparsable() -> None:
    assert parse_scan_instant("0001-01-01T00:00:00+23:59") is None
    assert parse_scan_instant("9999-12-31T23:59:59-23:59") is None


def test_parse_scan_instant_valid_instant_still_parses() -> None:
    parsed = parse_scan_instant("2024-06-01T12:00:00Z")
    assert parsed is not None
    assert parsed.year == 2024 and parsed.hour == 12


def _store_with_run(tmp_path: Path) -> Path:
    store_path = tmp_path / "store.db"
    seed_run(store_path, make_run_record(["col_a"], table="t", adapter="duckdb", run_id="run1"))
    return store_path


def test_runs_list_huge_limit_is_a_usage_error(tmp_path, monkeypatch, cli_runner) -> None:
    monkeypatch.chdir(tmp_path)
    store_path = _store_with_run(tmp_path)
    result = cli_runner.invoke(
        cli, ["runs", "list", "-n", "99999999999999999999", "--store", str(store_path)]
    )
    assert result.exit_code == 2, result.output
    assert "--limit" in result.stderr
    assert "Traceback" not in result.stderr


def test_runs_export_surrogate_run_id_is_a_usage_error(tmp_path, monkeypatch, cli_runner) -> None:
    monkeypatch.chdir(tmp_path)
    store_path = _store_with_run(tmp_path)
    result = cli_runner.invoke(
        cli, ["runs", "export", "--run-id", "bad\udcff", "--store", str(store_path)]
    )
    assert result.exit_code == 2, result.output
    assert "--run-id must not contain a lone surrogate" in result.stderr
    assert "Traceback" not in result.stderr


def test_history_plain_store_unavailable_refuses_cleanly(tmp_path, monkeypatch, cli_runner) -> None:
    monkeypatch.chdir(tmp_path)
    store_path = _store_with_run(tmp_path)
    store = SqliteStore(store_path)
    try:
        store.propose("duckdb", "t", "col_a", schema_fingerprint="fp", run_id="run1")
    finally:
        store.close()

    def _boom(self, adapter=None, table=None):
        raise StoreUnavailableError("store went away")

    from dataprune.services.recommendations import RecommendationService

    monkeypatch.setattr(RecommendationService, "list", _boom)
    result = cli_runner.invoke(cli, ["history", "--table", "t", "--store", str(store_path)])
    assert result.exit_code == 1, result.output
    assert isinstance(result.exception, SystemExit), repr(result.exception)
    assert "store went away" in result.stderr
    assert "Traceback" not in result.stderr


def test_evidence_contract_error_refuses_cleanly(tmp_path, monkeypatch, cli_runner) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "dataprune.yml").write_text(
        "adapter: {type: duckdb}\n"
        "table: synthetic_wide_table\n"
        "circuit_breaker:\n"
        "  enabled: true\n"
        "  max_prune_fraction: 0.5\n"
        "store:\n"
        "  path: dataprune.db\n",
        encoding="utf-8",
    )
    scan = cli_runner.invoke(cli, ["scan", "--no-notify"])
    assert scan.exit_code == 0, scan.output

    def _boom(*args, **kwargs):
        raise AdapterContractError(
            "Adapter 'duckdb': hook 'canonical_table_offline' raised RuntimeError: boom"
        )

    monkeypatch.setattr("dataprune.cli.commands.evidence.refuse_old_spelling_run", _boom)
    result = cli_runner.invoke(
        cli,
        [
            "evidence",
            "--adapter",
            "duckdb",
            "--table",
            "synthetic_wide_table",
        ],
    )
    assert result.exit_code == 1, result.output
    assert isinstance(result.exception, SystemExit), repr(result.exception)
    assert "canonical_table_offline" in result.stderr
    assert "Traceback" not in result.stderr
