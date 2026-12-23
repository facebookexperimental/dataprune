# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""A declared relation-name hook that raises or answers badly fails the table.

The failure is a data-source failure: the cause is recorded, the
scan exits 1, and the relation stays unknown. An absent hook keeps
the fallback, and an unknown relation stays unknown with no failure.
"""

from __future__ import annotations

import json
from datetime import date

import pytest
from helpers import TESTS_DIR

from dataprune.adapters.duckdb_adapter import DuckDBAdapter
from dataprune.adapters.protocols import (
    ColumnReport,
    Known,
    SchemaColumn,
    known_or_unknown,
)
from dataprune.cli.app import cli
from dataprune.core.config import DataPruneConfig
from dataprune.core.pipeline import DataPrunePipeline

SUMMARY_HEADER = "Data-source failures"


class _Schema:
    def __init__(self, relation="name"):
        self._relation = relation

    def get_all_columns(self, table):
        return [
            SchemaColumn(name="a", kind=Known("native")),
            SchemaColumn(name="b", kind=Known("native")),
        ]

    def get_relation_name(self, table):
        if isinstance(self._relation, Exception):
            raise self._relation
        return known_or_unknown(self._relation, "relation not reported for this table")


class _SchemaNoRelation:
    def get_all_columns(self, table):
        return [
            SchemaColumn(name="a", kind=Known("native")),
            SchemaColumn(name="b", kind=Known("native")),
        ]


class _Usage:
    def get_column_usage(self, table, window):
        return [
            ColumnReport(
                name="a", table=table, query_count=Known(0), created_on=Known(date(2020, 1, 1))
            ),
            ColumnReport(
                name="b", table=table, query_count=Known(5), created_on=Known(date(2020, 1, 1))
            ),
        ]


def _pipeline(schema):
    return DataPrunePipeline(
        usage_provider=_Usage(),
        schema_provider=schema,
        config=DataPruneConfig(table="t"),
    )


def test_relation_hook_raising_records_failure() -> None:
    discovery = _pipeline(_Schema(RuntimeError("relation backend down"))).discover("t")
    assert discovery.relation_name is None
    assert len(discovery.data_source_failures) == 1
    failure = discovery.data_source_failures[0]
    assert failure.check == "relation"
    assert failure.table == "t"
    assert failure.columns == ["a", "b"]
    assert "relation unknown" in failure.cause
    assert "relation backend down" in failure.cause


def test_relation_hook_absent_keeps_fallback() -> None:
    discovery = _pipeline(_SchemaNoRelation()).discover("t")
    assert discovery.relation_name is None
    assert discovery.data_source_failures == ()


def test_relation_hook_wrong_type_records_failure() -> None:
    discovery = _pipeline(_Schema(123)).discover("t")
    assert discovery.relation_name is None
    assert len(discovery.data_source_failures) == 1
    failure = discovery.data_source_failures[0]
    assert failure.check == "relation"
    assert failure.table == "t"
    assert failure.columns == ["a", "b"]
    assert "relation unknown" in failure.cause
    assert "int" in failure.cause


@pytest.mark.parametrize("answer", ["", "   ", 17, 1.5, ["x"], {"name": "x"}, b"rel"])
def test_relation_hook_malformed_answers_record_failure(answer) -> None:
    discovery = _pipeline(_Schema(answer)).discover("t")
    assert discovery.relation_name is None
    assert len(discovery.data_source_failures) == 1
    assert discovery.data_source_failures[0].check == "relation"
    assert "relation unknown" in discovery.data_source_failures[0].cause


def test_relation_hook_none_keeps_unknown_without_failure() -> None:
    discovery = _pipeline(_Schema(None)).discover("t")
    assert discovery.relation_name is None
    assert discovery.data_source_failures == ()


@pytest.fixture
def demo_paths(tmp_path, monkeypatch):
    monkeypatch.setenv("DATAPRUNE_ACTOR", "exit_tester")
    monkeypatch.chdir(tmp_path)
    tree = TESTS_DIR.parent
    return {
        "config": str(tree / "dataprune.yml.example"),
        "store": str(tmp_path / "rec.db"),
        "tmp": tmp_path,
    }


def _scan(cli_runner, paths, args, *, store=True, export_name="runs.jsonl", no_notify=True):
    cmd = ["scan", "--adapter", "duckdb", "--config", paths["config"]]
    if no_notify:
        cmd += ["--no-notify"]
    if store:
        cmd += ["--store", paths["store"]]
    cmd += args
    out = cli_runner.invoke(cli, cmd)
    if store:
        exported = cli_runner.invoke(
            cli,
            [
                "runs",
                "export",
                "--latest",
                "--store",
                paths["store"],
                "--output",
                str(paths["tmp"] / export_name),
            ],
        )
        assert exported.exit_code == 0, exported.output
    return out.exit_code, out.stdout, out.stderr


def _record(paths, export_name="runs.jsonl"):
    lines = (paths["tmp"] / export_name).read_text().splitlines()
    assert lines, "no run record written"
    return json.loads(lines[-1])


def test_relation_hook_raising_exits_1(demo_paths, monkeypatch, cli_runner):
    monkeypatch.setattr(
        DuckDBAdapter,
        "get_relation_name",
        lambda self, table: (_ for _ in ()).throw(RuntimeError("relation backend down")),
        raising=False,
    )
    exit_code, stdout, stderr = _scan(cli_runner, demo_paths, [])
    assert exit_code == 1, stdout + stderr
    assert SUMMARY_HEADER in stderr
    assert "relation" in stderr
    assert "relation backend down" in stderr
    assert "Traceback" not in stdout + stderr
    record = _record(demo_paths)
    assert any(f["check"] == "relation" for f in record["data_source_failures"])
