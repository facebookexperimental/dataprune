# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Config errors read as plain lines, and mistyped names get a suggestion.

A config typo prints one readable line per error with a "did you mean"
hint for the closest valid key, never pydantic internals or literal
``\\n`` sequences. A mistyped table or column in a decision command or
history names the column (or table) that has no recommendation in the
store, suggests the closest name, and never points at a fresh scan.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from strict_cli_runner import StrictCliRunner

from dataprune.cli.app import cli


def _invoke(args: list[str]) -> object:
    return StrictCliRunner().invoke(cli, args)


def _write(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def test_config_unknown_top_level_key_suggests_closest_key(tmp_path: Path) -> None:
    cfg = _write(tmp_path / "bad.yml", "usage_gaurd:\n  max_queries: 2\n")
    result = _invoke(["scan", "--config", str(cfg), "--no-notify"])
    assert result.exit_code == 2, result.output
    assert "Traceback" not in result.output
    assert "errors.pydantic.dev" not in result.output
    assert "extra_forbidden" not in result.output
    assert "input_value" not in result.output
    assert "\\n" not in result.output
    assert "usage_gaurd" in result.output
    assert "Did you mean 'usage_guard'?" in result.output
    assert "not permitted Did you mean" not in result.output
    assert "not permitted. Did you mean" in result.output


def test_config_unknown_nested_key_suggests_closest_key(tmp_path: Path) -> None:
    cfg = _write(tmp_path / "bad.yml", "usage_guard:\n  max_querys: 2\n")
    result = _invoke(["scan", "--config", str(cfg), "--no-notify"])
    assert result.exit_code == 2, result.output
    assert "Did you mean 'max_queries'?" in result.output
    assert "usage_guard.max_querys" in result.output


def test_config_multiple_errors_print_one_line_each(tmp_path: Path) -> None:
    cfg = _write(
        tmp_path / "bad.yml",
        "usage_gaurd:\n  max_queries: 2\ncritcal_guard:\n  protected_columns: [a]\n",
    )
    result = _invoke(["scan", "--config", str(cfg), "--no-notify"])
    assert result.exit_code == 2, result.output
    assert "Did you mean 'usage_guard'?" in result.output
    assert "Did you mean 'critical_guard'?" in result.output


def test_config_wrong_type_is_one_readable_line(tmp_path: Path) -> None:
    cfg = _write(tmp_path / "bad.yml", "adapter: 3\n")
    result = _invoke(["scan", "--config", str(cfg), "--no-notify"])
    assert result.exit_code == 2, result.output
    assert (
        "adapter: Input should be a valid dictionary or instance of AdapterConfig" in result.output
    )
    assert "errors.pydantic.dev" not in result.output


def test_config_yaml_undefined_alias_names_no_alias(tmp_path: Path) -> None:
    cfg = _write(tmp_path / "bad.yml", "adapter: *nope_alias\n")
    result = _invoke(["scan", "--config", str(cfg), "--no-notify"])
    assert result.exit_code == 2, result.output
    assert "found undefined alias" in result.output
    assert "nope_alias" not in result.output
    assert "Traceback" not in result.output


def test_config_adapter_string_form_names_the_mapping_form(tmp_path: Path) -> None:
    cfg = _write(tmp_path / "bad.yml", "adapter: snowflake\n")
    result = _invoke(["scan", "--config", str(cfg), "--no-notify"])
    assert result.exit_code == 2, result.output
    assert (
        "adapter: write `adapter: {type: <name>}` (the string form is not supported)"
        in result.output
    )
    assert "errors.pydantic.dev" not in result.output
    assert "Traceback" not in result.output


def test_config_yaml_syntax_error_is_readable(tmp_path: Path) -> None:
    cfg = _write(tmp_path / "bad.yml", "adapter: [unclosed\n")
    result = _invoke(["scan", "--config", str(cfg), "--no-notify"])
    assert result.exit_code == 2, result.output
    assert "Traceback" not in result.output
    assert "could not be parsed" in result.output
    assert "\\n" not in result.output


def _seed_store(tmp_path: Path):
    from store_harness import SqliteStore

    store = tmp_path / "recs.db"
    with SqliteStore(store) as db:
        db.propose("duckdb", "orders", "fax_number", schema_fingerprint="fp", run_id="run1")
        db.propose("duckdb", "orders", "legacy_promo_flag", schema_fingerprint="fp", run_id="run1")
    return store


@pytest.mark.parametrize("args", ["approve", "reject"])
def test_decision_mistyped_column_exact_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, args: str
) -> None:
    """The mistyped-column error prints exactly, unquoted (KeyError str).

    A RecommendationNotFoundError is a KeyError, and str() on a KeyError
    renders the message wrapped in quotes; the error must print bare.
    """
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("COLUMNS", "10000")
    store = _seed_store(tmp_path)
    result = _invoke(
        [
            args,
            "--table",
            "orders",
            "--column",
            "fax_numbr",
            "--reason",
            "unused",
            "--store",
            str(store),
        ],
    )
    assert result.exit_code == 1, result.output
    assert result.output == (
        f"Store: {store} (flag)\n"
        "No recommendation for column 'fax_numbr' in table 'orders' — "
        "the column has no recommendation in this store. "
        "Did you mean 'fax_number'?\n"
    )


def test_hold_add_mistyped_column_exact_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("COLUMNS", "10000")
    store = _seed_store(tmp_path)
    result = _invoke(
        [
            "hold",
            "add",
            "--table",
            "orders",
            "--column",
            "fax_numbr",
            "--reason",
            "legal hold",
            "--store",
            str(store),
        ],
    )
    assert result.exit_code == 1, result.output
    assert result.output == (
        f"Store: {store} (flag)\n"
        "No recommendation for column 'fax_numbr' in table 'orders' — "
        "the column has no recommendation in this store. "
        "Did you mean 'fax_number'?\n"
    )


@pytest.mark.parametrize("command", ["approve", "reject"])
def test_decision_mistyped_column_names_column_and_suggests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    monkeypatch.chdir(tmp_path)
    store = _seed_store(tmp_path)
    result = _invoke(
        [
            command,
            "--table",
            "orders",
            "--column",
            "fax_numbr",
            "--reason",
            "unused",
            "--store",
            str(store),
        ],
    )
    assert result.exit_code == 1, result.output
    assert "No recommendation for column 'fax_numbr' in table 'orders'" in result.output
    assert "Did you mean 'fax_number'?" in result.output
    assert "run scan" not in result.output
    assert "['" not in result.output


def test_decision_mistyped_table_names_table_and_suggests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    store = _seed_store(tmp_path)
    result = _invoke(
        [
            "approve",
            "--table",
            "ordes",
            "--column",
            "fax_number",
            "--reason",
            "unused",
            "--store",
            str(store),
        ],
    )
    assert result.exit_code == 1, result.output
    assert "No recommendation for table 'ordes'" in result.output
    assert "Did you mean 'orders'?" in result.output
    assert "run scan" not in result.output


def test_hold_add_mistyped_column_names_column(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    store = _seed_store(tmp_path)
    result = _invoke(
        [
            "hold",
            "add",
            "--table",
            "orders",
            "--column",
            "fax_numbr",
            "--reason",
            "legal hold",
            "--store",
            str(store),
        ],
    )
    assert result.exit_code == 1, result.output
    assert "No recommendation for column 'fax_numbr' in table 'orders'" in result.output
    assert "Did you mean 'fax_number'?" in result.output


def test_history_mistyped_column_names_column_and_exits_nonzero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    store = _seed_store(tmp_path)
    result = _invoke(
        ["history", "--table", "orders", "--column", "fax_numbr", "--store", str(store)],
    )
    assert result.exit_code == 1, result.output
    assert "No recommendation for column 'fax_numbr' in table 'orders'" in result.output
    assert "Did you mean 'fax_number'?" in result.output


def test_history_mistyped_table_names_table_and_exits_nonzero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    store = _seed_store(tmp_path)
    result = _invoke(
        ["history", "--table", "ordes", "--column", "fax_number", "--store", str(store)],
    )
    assert result.exit_code == 1, result.output
    assert "No recommendation for table 'ordes'" in result.output
    assert "Did you mean 'orders'?" in result.output


def test_history_table_without_recommendations_still_lists_empty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    store = _seed_store(tmp_path)
    result = _invoke(["history", "--table", "ordes", "--store", str(store)])
    assert result.exit_code == 0, result.output
    assert "No recommendations for table ordes" in result.output


def test_decision_mistyped_column_under_explicit_adapter_names_adapter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    store = _seed_store(tmp_path)
    result = _invoke(
        [
            "approve",
            "--table",
            "orders",
            "--column",
            "fax_numbr",
            "--adapter",
            "duckdb",
            "--reason",
            "unused",
            "--store",
            str(store),
        ],
    )
    assert result.exit_code == 1, result.output
    assert "No recommendation for column 'fax_numbr' in table 'orders'" in result.output
    assert "Did you mean 'fax_number'?" in result.output


def test_scan_adapter_failure_prints_each_error_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A multi-line adapter error prints one indented line each, controls escaped."""
    from dataprune.adapters import ADAPTER_REGISTRY

    class _TwoLineAdapter:
        adapter_api_version = 1

        @classmethod
        def from_options(cls, options, table_name=""):
            raise ValueError("first \x1b\r line\nsecond \x01 line")

        def get_all_columns(self, table):
            return []

        def get_column_usage(self, table, window_days):
            return []

    monkeypatch.setitem(ADAPTER_REGISTRY, "twoline", _TwoLineAdapter)
    monkeypatch.chdir(tmp_path)
    result = _invoke(
        ["scan", "--adapter", "twoline", "--table", "t1", "--no-notify", "--store", "rec.db"]
    )
    assert result.exit_code == 1, result.output
    assert "Traceback" not in result.output
    assert "Failed to instantiate adapter 'twoline': first " in result.output
    assert "\n  second " in result.output
    assert "\\n" not in result.output
    # Control characters on both lines are escaped, not printed raw.
    assert "\\u001b" in result.output
    assert "\\r" in result.output
    assert "\\u0001" in result.output


def test_scan_describe_failure_prints_clean_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A describe() failure fails like a construction failure: one clean message, no traceback."""
    from dataprune.adapters import ADAPTER_REGISTRY

    class _BrokenDescribeAdapter:
        adapter_api_version = 1

        @classmethod
        def from_options(cls, options, table_name=""):
            return cls()

        def describe(self):
            raise ValueError("boom")

        def get_all_columns(self, table):
            return []

        def get_column_usage(self, table, window_days):
            return []

    monkeypatch.setitem(ADAPTER_REGISTRY, "brokendescribe", _BrokenDescribeAdapter)
    monkeypatch.chdir(tmp_path)
    result = _invoke(
        ["scan", "--adapter", "brokendescribe", "--table", "t1", "--no-notify", "--store", "rec.db"]
    )
    assert result.exit_code == 1, result.output
    assert "Traceback" not in result.output
    assert "Failed to instantiate adapter 'brokendescribe': boom" in result.output
