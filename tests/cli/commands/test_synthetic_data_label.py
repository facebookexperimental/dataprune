# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""A synthetic adapter's data must be labeled synthetic on every surface
a user acts from: scan header, evidence card, markdown report, emitted
DDL, cleanup snippet, and checklist. A real-data adapter gets no label.
"""

from __future__ import annotations

import textwrap

import pytest
from helpers import make_run_record
from strict_cli_runner import StrictCliRunner

from dataprune.adapters import ADAPTER_REGISTRY
from dataprune.adapters._accessors import adapter_synthetic_data
from dataprune.adapters._contract import (
    SYNTHETIC_DATA_NOTE,
    AdapterContractError,
    validate_adapter_hooks,
)
from dataprune.cli.app import cli
from dataprune.core.emit import emit_cleanup_list, emit_ddl, emit_markdown


def _config(tmp_path) -> str:
    path = tmp_path / "dataprune.yml"
    path.write_text(
        textwrap.dedent(
            """\
            adapter: {type: duckdb}
            table: orders
            circuit_breaker:
              max_prune_fraction: 0.99
            notification:
              type: stdout
            """
        )
    )
    return str(path)


def test_scan_header_labels_synthetic_data_for_arbitrary_table_name(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result = StrictCliRunner().invoke(
        cli,
        ["scan", "--no-notify", "--config", _config(tmp_path)],
    )
    assert result.exit_code == 0, result.output
    assert SYNTHETIC_DATA_NOTE in result.output
    assert "total=500" in result.output


def test_evidence_card_labels_synthetic_data(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result = StrictCliRunner().invoke(
        cli,
        [
            "evidence",
            "--table",
            "orders",
            "--column",
            "updated_at",
            "--config",
            _config(tmp_path),
            "--max-prune-fraction",
            "0.99",
        ],
    )
    assert result.exit_code == 0, result.output
    assert SYNTHETIC_DATA_NOTE in result.output


def test_markdown_report_labels_synthetic_data(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    report = tmp_path / "report.md"
    result = StrictCliRunner().invoke(
        cli,
        ["scan", "--no-notify", "--config", _config(tmp_path), "--output", str(report)],
    )
    assert result.exit_code == 0, result.output
    assert SYNTHETIC_DATA_NOTE in report.read_text()


def test_emit_ddl_labels_synthetic_data_and_real_data_has_no_label():
    rec = make_run_record(["col_a"], table="orders", adapter="duckdb")
    out = emit_ddl(rec, rec.to_dict(), approved_columns=["col_a"])
    assert SYNTHETIC_DATA_NOTE in out
    assert 'DROP COLUMN "col_a"' in out

    real = make_run_record(["col_a"], table="model.proj.orders", adapter="dbt")
    assert SYNTHETIC_DATA_NOTE not in emit_ddl(real, real.to_dict(), approved_columns=["col_a"])


def test_emit_cleanup_list_labels_synthetic_data():
    rec = make_run_record(["col_a"], table="orders", adapter="duckdb")
    out = emit_cleanup_list(rec, rec.to_dict(), approved_columns=["col_a"])
    assert SYNTHETIC_DATA_NOTE in out
    assert '"col_a"' in out


def test_checklist_labels_synthetic_data(tmp_path):
    from helpers import seed_run

    rec = make_run_record(["col_a"], table="orders", adapter="duckdb")
    store_path = tmp_path / "rec.db"
    seed_run(store_path, rec)
    result = StrictCliRunner().invoke(cli, ["checklist", "--store", str(store_path)])
    assert result.exit_code == 0, result.output
    assert SYNTHETIC_DATA_NOTE in result.output


def test_synthetic_data_flag_defaults_to_false_for_real_adapters():
    assert adapter_synthetic_data("duckdb") is True
    assert adapter_synthetic_data("dbt") is False
    assert adapter_synthetic_data("snowflake") is False
    assert adapter_synthetic_data("no-such-adapter") is False


def test_synthetic_data_flag_labels_any_adapter_that_declares_it(monkeypatch):
    class _Synthetic:
        synthetic_data = True

        def get_all_columns(self, table):
            return ["col_a"]

        def get_column_usage(self, table, window_days):
            return []

    monkeypatch.setitem(ADAPTER_REGISTRY, "synthetic-test", _Synthetic)
    rec = make_run_record(["col_a"], table="t", adapter="synthetic-test")
    assert SYNTHETIC_DATA_NOTE in emit_ddl(rec, rec.to_dict(), approved_columns=["col_a"])
    assert SYNTHETIC_DATA_NOTE in emit_markdown(rec, rec.to_dict(), approved_columns=["col_a"])


def test_synthetic_data_flag_must_be_bool(monkeypatch):
    class _Bad:
        synthetic_data = "yes"

        def get_all_columns(self, table):
            return []

        def get_column_usage(self, table, window_days):
            return []

    monkeypatch.setitem(ADAPTER_REGISTRY, "bad-synthetic", _Bad)
    with pytest.raises(AdapterContractError, match="synthetic_data"):
        adapter_synthetic_data("bad-synthetic")
    with pytest.raises(AdapterContractError, match="synthetic_data"):
        validate_adapter_hooks("bad-synthetic", _Bad)
