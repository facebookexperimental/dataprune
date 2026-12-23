# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""One wrapper for adapter hook calls: typed errors pass, foreign wrap.

A hook that raises a typed adapter error keeps its type and
message. A hook that raises anything else becomes the typed error
its call site handles, naming the adapter, the hook, and the
original failure, so commands refuse in one line instead of
printing a traceback.
"""

from __future__ import annotations

import types

import pytest
from helpers import make_run_record, seed_run
from outcomes import assert_refused
from store_harness import SqliteStore

from dataprune.adapters import ADAPTER_REGISTRY
from dataprune.adapters._accessors import (
    adapter_canonical_table_offline,
    adapter_cleanup_snippet_data,
    adapter_describe_connection,
    adapter_emit_header_notes,
    adapter_emit_refusal,
    adapter_keep_alive_tag_matcher,
    adapter_offline_context_evident,
    adapter_read_connection_profile,
    adapter_run_record_data,
    call_hook,
    call_tag_matcher,
)
from dataprune.adapters._contract import AdapterContractError, LineageUnavailableError
from dataprune.adapters.databricks import DatabricksAdapter
from dataprune.adapters.protocols import AdapterError, ManifestRequiredError
from dataprune.adapters.snowflake import SnowflakeAdapter
from dataprune.cli.app import cli
from dataprune.core.keep_alive.holds import RekeyNeedsInformationError, canonical_table_or_none
from dataprune.core.recommendations import RecommendationState


class _CustomAdapterError(AdapterError):
    """Typed error a hook raises on purpose."""


def _raising_hook(exc: BaseException):
    class _Adapter:
        def hook(self, *args, **kwargs):
            raise exc

    return _Adapter()


@pytest.mark.parametrize(
    "exc",
    [
        ManifestRequiredError("manifest needed"),
        AdapterContractError("contract broken"),
        _CustomAdapterError("typed failure"),
        LineageUnavailableError("lineage down"),
        RekeyNeedsInformationError("rekey needs a manifest"),
    ],
)
def test_typed_hook_errors_pass_through_unchanged(exc: BaseException) -> None:
    with pytest.raises(type(exc)) as caught:
        call_hook(_raising_hook(exc), "hook", adapter_name="typed")
    assert caught.value is exc


def test_foreign_hook_error_wraps_as_contract_error() -> None:
    original = RuntimeError("boom")
    with pytest.raises(AdapterContractError) as caught:
        call_hook(_raising_hook(original), "hook", adapter_name="foreign")
    assert str(caught.value) == "Adapter 'foreign': hook 'hook' raised RuntimeError: boom"
    assert caught.value.__cause__ is original


def test_foreign_hook_error_wraps_into_the_named_type() -> None:
    with pytest.raises(AdapterError) as caught:
        call_hook(
            _raising_hook(KeyError("k")), "hook", adapter_name="foreign", error_type=AdapterError
        )
    assert not isinstance(caught.value, AdapterContractError)
    assert "raised KeyError" in str(caught.value)


def test_passthrough_mode_reraises_foreign_errors() -> None:
    with pytest.raises(RuntimeError, match="boom"):
        call_hook(_raising_hook(RuntimeError("boom")), "hook", adapter_name="raw", error_type=None)


@pytest.mark.parametrize("exc", [KeyboardInterrupt(), SystemExit(4)])
def test_interrupt_and_exit_are_never_wrapped(exc: BaseException) -> None:
    with pytest.raises(type(exc)):
        call_hook(_raising_hook(exc), "hook", adapter_name="raw")


def test_missing_hook_is_a_contract_error() -> None:
    with pytest.raises(AdapterContractError, match="hook"):
        call_hook(object(), "no_such_hook", adapter_name="raw")


def _register(monkeypatch, name: str, cls: type) -> None:
    monkeypatch.setitem(ADAPTER_REGISTRY, name, cls)


def test_emit_hooks_wrap_foreign_raises(monkeypatch) -> None:
    class _Raising:
        @classmethod
        def emit_refusal(cls, record, fmt, context=None):
            raise RuntimeError("refusal boom")

        @classmethod
        def cleanup_snippet_data(cls, record, columns):
            raise RuntimeError("snippet boom")

        @classmethod
        def emit_header_notes(cls, record):
            raise RuntimeError("notes boom")

        @classmethod
        def offline_context_evident(cls):
            raise RuntimeError("context boom")

    _register(monkeypatch, "raisingemit", _Raising)
    record = make_run_record(["col_a"], adapter="raisingemit")
    with pytest.raises(AdapterContractError, match="refusal boom"):
        adapter_emit_refusal("raisingemit", record, "ddl", {})
    with pytest.raises(AdapterError, match="snippet boom"):
        adapter_cleanup_snippet_data("raisingemit", record, ["col_a"])
    with pytest.raises(AdapterContractError, match="notes boom"):
        adapter_emit_header_notes("raisingemit", record)
    with pytest.raises(AdapterContractError, match="context boom"):
        adapter_offline_context_evident("raisingemit")


def test_emit_refusal_typed_error_passes_through(monkeypatch) -> None:
    class _Manifest:
        @classmethod
        def emit_refusal(cls, record, fmt, context=None):
            raise ManifestRequiredError("manifest needed")

    _register(monkeypatch, "manifestemit", _Manifest)
    record = make_run_record(["col_a"], adapter="manifestemit")
    with pytest.raises(ManifestRequiredError, match="manifest needed"):
        adapter_emit_refusal("manifestemit", record, "ddl", {})


def test_canonical_value_error_still_means_not_this_spelling(monkeypatch) -> None:
    class _RejectingCanonical:
        @classmethod
        def canonical_table_offline(cls, table, options=None):
            raise ValueError("not a databricks reference")

    _register(monkeypatch, "rejectingcanon", _RejectingCanonical)
    with pytest.raises(ValueError, match="not a databricks reference"):
        adapter_canonical_table_offline("rejectingcanon", "t1")
    assert canonical_table_or_none("rejectingcanon", "t1") is None


def test_canonical_hook_failure_is_a_contract_error(monkeypatch) -> None:
    class _RaisingCanonical:
        @classmethod
        def canonical_table_offline(cls, table, options=None):
            raise RuntimeError("cannot parse that")

    _register(monkeypatch, "raisingcanon", _RaisingCanonical)
    with pytest.raises(AdapterContractError, match="cannot parse that"):
        adapter_canonical_table_offline("raisingcanon", "t1")
    with pytest.raises(AdapterContractError, match="cannot parse that"):
        canonical_table_or_none("raisingcanon", "t1")


def test_profile_reader_foreign_raise_wraps_as_adapter_error(monkeypatch) -> None:
    class _RaisingReader:
        @classmethod
        def read_connection_profile(cls, name):
            raise RuntimeError("profile boom")

    _register(monkeypatch, "raisingreader", _RaisingReader)
    with pytest.raises(AdapterError, match="profile boom"):
        adapter_read_connection_profile("raisingreader", "prod")


def test_describe_connection_foreign_raise_wraps_as_contract_error() -> None:
    class _Raising:
        def describe_connection(self):
            raise RuntimeError("describe boom")

    with pytest.raises(AdapterContractError, match="describe boom"):
        adapter_describe_connection(_Raising())


def test_run_record_data_foreign_raise_wraps_as_contract_error() -> None:
    class _Raising:
        def run_record_data(self, table):
            raise RuntimeError("source boom")

    with pytest.raises(AdapterContractError) as caught:
        adapter_run_record_data(_Raising(), "orders")
    assert str(caught.value) == (
        "Adapter '_Raising': hook 'run_record_data' raised RuntimeError: source boom"
    )


def test_returned_matcher_wraps_foreign_raises(monkeypatch) -> None:
    class _Matcher:
        @classmethod
        def keep_alive_tag_matcher(cls, options=None, for_removal=False):
            def _match(stored_table, stored_column, table, column):
                raise RuntimeError("matcher boom")

            return _match

    _register(monkeypatch, "raisingmatcher", _Matcher)
    matcher = adapter_keep_alive_tag_matcher("raisingmatcher", {})
    assert matcher is not None
    with pytest.raises(AdapterContractError, match="matcher boom"):
        call_tag_matcher(matcher, "t", "c", "t", "c", adapter_name="raisingmatcher")


def test_driver_available_false_for_specless_stub(monkeypatch) -> None:
    for module_name, adapter_cls in (
        ("snowflake.connector", SnowflakeAdapter),
        ("databricks.sql", DatabricksAdapter),
    ):
        stub = types.ModuleType(module_name)
        stub.__spec__ = None  # type: ignore[attr-defined]
        monkeypatch.setitem(__import__("sys").modules, module_name, stub)
        assert adapter_cls.driver_available() is False


class _RaisingContextAdapter:
    """Scan adapter whose set_scan_context hook raises."""

    adapter_api_version = 1

    def __init__(self, table_name: str = ""):
        self.table_name = table_name

    @classmethod
    def from_cli(cls, table_name: str = ""):
        return cls(table_name=table_name)

    def get_all_columns(self, table):
        return []

    def get_column_usage(self, table, window_days):
        return []

    def set_scan_context(self, context):
        raise RuntimeError("tables boom")


def test_scan_set_scan_context_raise_refuses_cleanly(tmp_path, monkeypatch, cli_runner) -> None:
    _register(monkeypatch, "raisingcontext", _RaisingContextAdapter)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "dataprune.yml").write_text(
        "adapter:\n  type: raisingcontext\ntable: t1\n", encoding="utf-8"
    )
    result = cli_runner.invoke(cli, ["scan", "--no-notify"])
    assert result.exit_code == 1, result.output
    assert isinstance(result.exception, SystemExit), repr(result.exception)
    assert "Traceback" not in result.stderr
    assert "hook 'set_scan_context' failed: tables boom" in result.stderr


class _RaisingRefusalAdapter:
    """Emit hooks whose refusal hook raises instead of answering."""

    def __init__(self, *args, **kwargs):
        raise AssertionError("emit hook lookup must not instantiate the adapter")

    def get_all_columns(self, table):
        return []

    def get_column_usage(self, table, window_days):
        return []

    @classmethod
    def emit_refusal(cls, record, fmt, context=None):
        raise RuntimeError("refusal boom")


def test_emit_raising_refusal_hook_refuses_cleanly(tmp_path, monkeypatch, cli_runner) -> None:
    _register(monkeypatch, "raisingrefusal", _RaisingRefusalAdapter)
    monkeypatch.chdir(tmp_path)
    store_path = tmp_path / "store.db"
    record = make_run_record(["col_a"], table="t", adapter="raisingrefusal", run_id="run1")
    seed_run(store_path, record)
    store = SqliteStore(store_path)
    try:
        store.propose("raisingrefusal", "t", "col_a", schema_fingerprint="fp", run_id="run1")
        store.decide("raisingrefusal", "t", "col_a", actor="u", action="approve", reason="ok")
    finally:
        store.close()
    result = cli_runner.invoke(cli, ["emit", "--format", "ddl", "--store", str(store_path)])
    assert result.exit_code == 1, result.output
    assert isinstance(result.exception, SystemExit), repr(result.exception)
    assert "Traceback" not in result.stderr
    assert "refusal boom" in result.stderr
    store = SqliteStore(store_path)
    try:
        rec = store.get("raisingrefusal", "t", "col_a")
    finally:
        store.close()
    assert rec is not None and rec.state == RecommendationState.APPROVED


class _ContextRaisingRefusalAdapter(_RaisingRefusalAdapter):
    """Refusal hook that raises only for the configured manifest."""

    @classmethod
    def emit_refusal(cls, record, fmt, context=None):
        if (context or {}).get("manifest") == "configured-manifest.json":
            raise RuntimeError("context refusal boom")


class _ContextRefusalAdapter(_RaisingRefusalAdapter):
    """Refusal hook that answers only for the configured manifest."""

    @classmethod
    def emit_refusal(cls, record, fmt, context=None):
        if (context or {}).get("manifest") == "configured-manifest.json":
            return "the configured manifest never built this table"
        return None


def _configured_manifest_emit_args(tmp_path, monkeypatch, name, cls):
    _register(monkeypatch, name, cls)
    monkeypatch.chdir(tmp_path)
    config_path = tmp_path / "dataprune.yml"
    config_path.write_text(
        f"adapter:\n  type: {name}\n  manifest: configured-manifest.json\n",
        encoding="utf-8",
    )
    store_path = tmp_path / "store.db"
    seed_run(store_path, make_run_record(["col_a"], table="t", adapter=name, run_id="run1"))
    store = SqliteStore(store_path)
    try:
        store.propose(name, "t", "col_a", schema_fingerprint="fp", run_id="run1")
        store.decide(name, "t", "col_a", actor="u", action="approve", reason="ok")
    finally:
        store.close()
    return [
        "emit",
        "--format",
        "ddl",
        "--config",
        str(config_path),
        "--store",
        str(store_path),
    ]


def test_emit_ddl_refusal_hook_raising_for_context_refuses_cleanly(
    tmp_path, monkeypatch, cli_runner
) -> None:
    args = _configured_manifest_emit_args(
        tmp_path, monkeypatch, "contextraising", _ContextRaisingRefusalAdapter
    )
    result = cli_runner.invoke(cli, args)
    assert result.exit_code == 1, result.output
    assert isinstance(result.exception, SystemExit), repr(result.exception)
    assert result.stdout == ""
    assert len(result.stderr.splitlines()) == 1
    assert (
        "Adapter 'contextraising': hook 'emit_refusal' raised RuntimeError: "
        "context refusal boom" in result.stderr
    )


def test_emit_ddl_refusal_hook_answer_for_context_keeps_its_text(
    tmp_path, monkeypatch, cli_runner
) -> None:
    args = _configured_manifest_emit_args(
        tmp_path, monkeypatch, "contextrefusal", _ContextRefusalAdapter
    )
    result = cli_runner.invoke(cli, args)
    assert result.exit_code == 1, result.output
    assert isinstance(result.exception, SystemExit), repr(result.exception)
    assert result.stdout == ""
    assert len(result.stderr.splitlines()) == 1
    assert "the configured manifest never built this table" in result.stderr


def test_checklist_raising_refusal_hook_refuses_cleanly(tmp_path, monkeypatch, cli_runner) -> None:
    _register(monkeypatch, "raisingrefusal", _RaisingRefusalAdapter)
    monkeypatch.chdir(tmp_path)
    store_path = tmp_path / "store.db"
    record = make_run_record(["col_a"], table="t", adapter="raisingrefusal", run_id="run1")
    seed_run(store_path, record)
    store = SqliteStore(store_path)
    try:
        store.propose("raisingrefusal", "t", "col_a", schema_fingerprint="fp", run_id="run1")
        store.decide("raisingrefusal", "t", "col_a", actor="u", action="approve", reason="ok")
    finally:
        store.close()
    result = cli_runner.invoke(cli, ["checklist", "--store", str(store_path)])
    assert result.exit_code == 1, result.output
    assert isinstance(result.exception, SystemExit), repr(result.exception)
    assert "Traceback" not in result.stderr
    assert "refusal boom" in result.stderr + result.stdout


class _RaisingMatcherAdapter:
    """Adapter whose tag matcher raises when called."""

    adapter_api_version = 1

    def get_all_columns(self, table):
        return []

    def get_column_usage(self, table, window_days):
        return []

    @classmethod
    def keep_alive_tag_matcher(cls, options=None, for_removal=False):
        def _match(stored_table, stored_column, table, column):
            raise RuntimeError("matcher boom")

        return _match


class _SelectiveCanonicalAdapter:
    """Adapter whose canonical hook breaks only for one stored spelling."""

    adapter_api_version = 1

    def get_all_columns(self, table):
        return []

    def get_column_usage(self, table, window_days):
        return []

    @classmethod
    def canonical_table_offline(cls, table, options=None):
        if table == "odd":
            return 123
        return table


def test_rekey_with_malformed_canonical_hook_refuses_with_canonical_line(
    tmp_path, monkeypatch, cli_runner
) -> None:
    """A contract error from rekey planning refuses with the canonical line."""

    _register(monkeypatch, "selectivecanon", _SelectiveCanonicalAdapter)
    monkeypatch.chdir(tmp_path)
    cfg = tmp_path / "cfg.yml"
    cfg.write_text("adapter:\n  type: selectivecanon\n", encoding="utf-8")
    store_path = tmp_path / "store.db"
    with SqliteStore(store_path) as store:
        store.propose("selectivecanon", "odd", "col_a", schema_fingerprint="fp", run_id="run1")
        store.decide(
            "selectivecanon", "odd", "col_a", actor="u", action="keep_alive", reason="hold"
        )
    result = cli_runner.invoke(
        cli,
        [
            "hold",
            "rekey",
            "--adapter",
            "selectivecanon",
            "--table",
            "t",
            "--config",
            str(cfg),
            "--store",
            str(store_path),
        ],
    )
    assert_refused(
        result,
        code=1,
        message="could not canonicalize table t for adapter selectivecanon",
    )
    assert "expected a non-empty str" in result.stderr


class _GarbageAliasesAdapter:
    """Adapter whose offline aliases hook returns a str, not a list."""

    adapter_api_version = 1

    def get_all_columns(self, table):
        return []

    def get_column_usage(self, table, window_days):
        return []

    @classmethod
    def table_aliases_offline(cls, table, options=None):
        return "not-a-list"


class _GarbageStaleAdapter:
    """Adapter whose stale-table hook returns a str, not a tuple."""

    adapter_api_version = 1

    def get_all_columns(self, table):
        return []

    def get_column_usage(self, table, window_days):
        return []

    @classmethod
    def stale_table_replacement(cls, table, options=None):
        return "garbage"


_MALFORMED_TABLE_HOOKS = [
    pytest.param(
        _GarbageAliasesAdapter,
        "hook 'table_aliases_offline' returned str, expected list[str]",
        id="aliases",
    ),
    pytest.param(
        _GarbageStaleAdapter,
        "hook 'stale_table_replacement' returned str, expected (bool, str | None, tuple[str, ...])",
        id="stale",
    ),
]


@pytest.mark.parametrize("command", ["approve", "reject", "hold-add"])
@pytest.mark.parametrize(("adapter_cls", "contract_line"), _MALFORMED_TABLE_HOOKS)
def test_decision_with_malformed_table_hook_refuses_with_contract_line(
    tmp_path, monkeypatch, cli_runner, command, adapter_cls, contract_line
) -> None:
    """A malformed aliases or stale hook refuses the decision as one line, recording nothing."""
    _register(monkeypatch, "garbagehooks", adapter_cls)
    monkeypatch.chdir(tmp_path)
    store_path = tmp_path / "store.db"
    record = make_run_record(["col_a"], table="t", adapter="garbagehooks", run_id="run1")
    seed_run(store_path, record)
    store = SqliteStore(store_path)
    try:
        store.propose("garbagehooks", "t", "col_a", schema_fingerprint="fp", run_id="run1")
    finally:
        store.close()
    argv = {"hold-add": ["hold", "add"]}.get(command, [command])
    args = [
        *argv,
        "--adapter",
        "garbagehooks",
        "--table",
        "t",
        "--column",
        "col_a",
        "--reason",
        "r",
        "--store",
        str(store_path),
    ]
    result = cli_runner.invoke(cli, args)
    assert_refused(result, code=1, message=f"Adapter 'garbagehooks': {contract_line}")
    assert "Error: AdapterContractError" not in result.stderr
    store = SqliteStore(store_path)
    try:
        rec = store.get("garbagehooks", "t", "col_a")
    finally:
        store.close()
    assert rec is not None
    assert rec.state == RecommendationState.PROPOSED
