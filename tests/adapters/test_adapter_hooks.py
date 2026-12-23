# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Adapter-declared hooks: defaults, overrides, and offline class lookup.

Core never branches on adapter names: it looks the adapter class up through
the registry and calls the hook. These tests pin the contract: a hook-less
adapter gets the documented default, an adapter that declares a hook gets
its behavior, and no hook ever instantiates the adapter (the fake
adapters here raise in __init__, so any instantiation fails the test).
An unregistered adapter gets no hook defaults at all: emit refuses.
"""

from __future__ import annotations

from datetime import date

import pytest
from helpers import make_run_record
from strict_cli_runner import StrictCliRunner

from dataprune.adapters import ADAPTER_REGISTRY
from dataprune.adapters._accessors import (
    adapter_canonical_table,
    adapter_canonical_table_offline,
    adapter_cleanup_snippet_data,
    adapter_display_name,
    adapter_emit_dialect,
    adapter_emit_header_notes,
    adapter_emit_refusal,
    adapter_keep_alive_tag_matcher,
    adapter_lineage_guard_default,
    adapter_offline_context_evident,
    adapter_scan_source_lines,
    adapter_scan_warning_key,
    adapter_table_aliases_offline,
)
from dataprune.adapters._contract import AdapterContractError, validate_adapter_hooks
from dataprune.adapters.protocols import ColumnReport, Known, SchemaColumn, Unknown
from dataprune.cli.app import cli
from dataprune.core.emit import emit_cleanup_list, emit_ddl, emit_markdown, refusal_explanation
from dataprune.core.runs import RunRecord
from dataprune.core.tag_keys import TAG_FORMAT_MARKER, encode_tag_key


class _HooklessAdapter:
    """No hooks at all: every lookup must return the documented default."""

    def __init__(self, *args, **kwargs):
        raise AssertionError("hook lookup must not instantiate the adapter")

    def get_all_columns(self, table):
        return []

    def get_column_usage(self, table, window_days):
        return []


class _HookedAdapter:
    """Every hook declared, so overrides are observable without a connection."""

    display_name = "Hooked"
    emit_dialect = "hooked_dialect"
    lineage_guard_default = (True, "hooked reason")

    def __init__(self, *args, **kwargs):
        raise AssertionError("hook lookup must not instantiate the adapter")

    def get_all_columns(self, table):
        return []

    def get_column_usage(self, table, window_days):
        return []

    @classmethod
    def canonical_table_offline(cls, table, options=None):
        return f"CANON:{table}"

    @classmethod
    def keep_alive_tag_matcher(cls, options=None, for_removal=False):
        return lambda stored_table, stored_column, table, column: (
            stored_table,
            stored_column,
            table,
            column,
            for_removal,
        )

    @classmethod
    def tag_table_for_match(cls, stored_table, table, database=None, schema=None):
        return table

    @classmethod
    def scan_warning_key(cls, warning):
        return "hooked_warning"

    @classmethod
    def emit_header_notes(cls, record):
        return ["hooked note"]

    @classmethod
    def emit_refusal(cls, record, fmt, context=None):
        return f"hooked refusal for {fmt}"

    @classmethod
    def cleanup_snippet_data(cls, record, columns):
        return {"hooked": sorted(columns)}

    @classmethod
    def offline_context_evident(cls):
        return True

    @classmethod
    def scan_source_lines(cls, described):
        return [("hooked source", "dim")]


@pytest.fixture
def _registered(monkeypatch):
    monkeypatch.setitem(ADAPTER_REGISTRY, "hookless", _HooklessAdapter)
    monkeypatch.setitem(ADAPTER_REGISTRY, "hooked", _HookedAdapter)


def test_table_aliases_offline_returns_list_or_empty(_registered):
    assert adapter_table_aliases_offline("hookless", "a.b.c") == []
    assert adapter_table_aliases_offline("no-such-adapter", "a.b.c") == []


def test_table_aliases_offline_rejects_malformed_answers(monkeypatch):
    """A string, a number, a tuple, or a bad entry is a contract error."""

    def _adapter(answer):
        class _AliasesAdapter:
            @classmethod
            def table_aliases_offline(cls, table, options=None):
                return answer

        return _AliasesAdapter

    for answer in ("orders", 42, ("old",), ["old", 42], None):
        monkeypatch.setitem(ADAPTER_REGISTRY, "aliases", _adapter(answer))
        with pytest.raises(AdapterContractError, match="table_aliases_offline"):
            adapter_table_aliases_offline("aliases", "orders")
    monkeypatch.setitem(ADAPTER_REGISTRY, "aliases", _adapter(["old.orders"]))
    assert adapter_table_aliases_offline("aliases", "orders") == ["old.orders"]


def test_hookless_adapter_gets_documented_defaults(_registered):
    assert adapter_canonical_table_offline("hookless", "a.b.c") == "a.b.c"
    assert adapter_keep_alive_tag_matcher("hookless", {}) is None
    assert adapter_scan_warning_key("hookless", "anything") is None
    # A registered adapter without emit_dialect gets no dialect here:
    # callers use the default dialect, and unregistered adapters refuse.
    assert adapter_emit_dialect("hookless") is None
    assert adapter_emit_dialect("no-such-adapter") is None
    assert adapter_emit_header_notes("hookless", make_run_record()) == []
    assert adapter_emit_refusal("hookless", make_run_record(), "ddl", {}) is None
    assert adapter_cleanup_snippet_data("hookless", make_run_record(), ["a"]) is None
    assert adapter_display_name("hookless") == "hookless"
    assert adapter_lineage_guard_default("hookless") == (False, None)
    assert adapter_offline_context_evident("hookless") is False
    assert adapter_scan_source_lines("hookless", {}) == []


def test_hooked_adapter_overrides(_registered):
    assert adapter_canonical_table_offline("hooked", "a.b.c") == "CANON:a.b.c"
    matcher = adapter_keep_alive_tag_matcher("hooked", {})
    assert matcher is not None
    assert matcher("k", "kc", "t", "c") == ("k", "kc", "t", "c", False)
    assert (
        adapter_keep_alive_tag_matcher("hooked", {}, for_removal=True)("k", "kc", "t", "c")[4]
        is True
    )
    assert adapter_scan_warning_key("hooked", "anything") == "hooked_warning"
    assert adapter_emit_dialect("hooked") == "hooked_dialect"
    assert adapter_emit_header_notes("hooked", make_run_record()) == ["hooked note"]
    assert adapter_emit_refusal("hooked", make_run_record(), "ddl", {}) == (
        "hooked refusal for ddl"
    )
    assert adapter_cleanup_snippet_data("hooked", make_run_record(), ["b", "a"]) == {
        "hooked": ["a", "b"]
    }
    assert adapter_display_name("hooked") == "Hooked"
    assert adapter_lineage_guard_default("hooked") == (True, "hooked reason")
    assert adapter_offline_context_evident("hooked") is True
    assert adapter_scan_source_lines("hooked", {}) == [("hooked source", "dim")]


def test_unregistered_adapter_refuses_emit():
    rec = make_run_record(adapter="no-such-adapter")
    out = emit_ddl(rec, rec.to_dict(), approved_columns=["col_a"])
    assert "is not installed" in out
    assert "DROP COLUMN" not in out
    cfg = emit_cleanup_list(rec, rec.to_dict(), approved_columns=["col_a"])
    assert "is not installed" in cfg


def test_record_refuses_when_adapter_unregistered(monkeypatch):
    monkeypatch.delitem(ADAPTER_REGISTRY, "examplewh", raising=False)
    rec = make_run_record(adapter="examplewh")
    out = emit_ddl(rec, rec.to_dict(), approved_columns=["col_a"])
    assert "is not installed" in out
    assert "DROP COLUMN" not in out
    cfg = emit_cleanup_list(rec, rec.to_dict(), approved_columns=["col_a"])
    assert "is not installed" in cfg
    assert '"index"' not in cfg


def test_plugin_hooks_apply_through_cli(monkeypatch, tmp_path):
    """A fake entry-point plugin's hooks apply at scan, approve and emit."""

    class _PlugAdapter:
        adapter_api_version = 1
        emit_dialect = "mysql"
        lineage_guard_default = (True, "plugx lineage")

        def __init__(self, table_name="", **kwargs):
            self.table_name = table_name

        def get_all_columns(self, table):
            return [SchemaColumn(name="c_dead", kind=Known("native"))]

        def get_column_usage(self, table, window_days):
            return [
                ColumnReport(
                    name="c_dead",
                    table=table,
                    query_count=Known(0),
                    created_on=Known(date(2020, 1, 1)),
                )
            ]

        # Providers so the scan's guards evaluate (otherwise emit refuses
        # on unevaluated guards before reaching the refusal hook).
        def is_on_cleanup_list(self, table, column):
            return Known(False)

        def get_cleanup_list_version(self, table, column):
            return Unknown("no cleanup list version reported")

        def get_downstream_consumers(self, table, column):
            return Known([])

        @classmethod
        def from_options(cls, options, table_name=""):
            return cls(table_name=table_name)

        @classmethod
        def emit_refusal(cls, record, fmt, context=None):
            if fmt == "ddl":
                return "plugx refuses DDL"
            return None

    monkeypatch.setitem(ADAPTER_REGISTRY, "plugx", _PlugAdapter)
    import dataprune.adapters.discovery as discovery

    class _EntryPoint:
        name = "plugx"

        def load(self):
            return _PlugAdapter

    monkeypatch.setattr(discovery, "_iter_group_entry_points", lambda: [_EntryPoint()])
    monkeypatch.chdir(tmp_path)
    runner = StrictCliRunner()
    listed = runner.invoke(cli, ["list-adapters", "-a", "plugx"])
    assert listed.exit_code == 0, listed.output
    assert "plugx" in listed.output
    # Scan through the CLI: the group callback discovers the plugin.
    # The config enables the cleanup-list guard (disabled by default):
    # without a source the guard stays NOT EVALUATED and emit would refuse
    # before reaching the plugin's refusal hook.
    cfg_path = tmp_path / "plugx.yml"
    cfg_path.write_text("cleanup_list_guard:\n  enabled: true\n")
    scanned = runner.invoke(
        cli,
        [
            "scan",
            "--adapter",
            "plugx",
            "--table",
            "t1",
            "--no-notify",
            "--max-prune-fraction",
            "1.0",
            "--config",
            str(cfg_path),
            "--store",
            "rec.db",
        ],
    )
    assert scanned.exit_code == 0, scanned.output
    exported = runner.invoke(
        cli,
        [
            "runs",
            "export",
            "--latest",
            "--store",
            "rec.db",
            "--output",
            "runs.jsonl",
        ],
    )
    assert exported.exit_code == 0, exported.output
    # Approve through the CLI: the plugin is registered for the decision.
    approved = runner.invoke(
        cli,
        [
            "approve",
            "--adapter",
            "plugx",
            "--table",
            "t1",
            "--column",
            "c_dead",
            "--reason",
            "unused",
            "--store",
            "rec.db",
        ],
    )
    assert approved.exit_code == 0, approved.output
    # Emit applies the plugin's refusal and dialect (via the library emit
    # path the CLI calls): the record is refused, not emitted.
    rec = make_run_record(["c_dead"], table="t1", adapter="plugx")
    raw = rec.to_dict()
    out = emit_ddl(rec, raw, approved_columns=["c_dead"])
    assert "plugx refuses DDL" in out
    assert "DROP COLUMN" not in out


def test_malformed_hooks_fail_closed(_registered, monkeypatch):
    """Non-string refusals, non-dict snippets and bad hook kinds refuse."""

    class _BadRefusal:
        def __init__(self, *args, **kwargs):
            raise AssertionError("must not instantiate")

        def get_all_columns(self, table):
            return []

        def get_column_usage(self, table, window_days):
            return []

        @classmethod
        def emit_refusal(cls, record, fmt, context=None):
            # Malformed for DDL (bool, not str); clean for other formats so
            # the cleanup-list path reaches the snippet-data hook.
            return True if fmt == "ddl" else None

        @classmethod
        def cleanup_snippet_data(cls, record, columns):
            return ["not", "a", "dict"]

    monkeypatch.setitem(ADAPTER_REGISTRY, "badrefusal", _BadRefusal)
    rec = make_run_record(adapter="badrefusal")
    out = emit_ddl(rec, rec.to_dict(), approved_columns=["col_a"])
    assert "returned bool" in out
    assert "DROP COLUMN" not in out
    # A non-dict snippet payload is a refusal, never the flat fallback.
    cfg_out = emit_cleanup_list(rec, rec.to_dict(), approved_columns=["col_a"])
    assert "returned list" in cfg_out
    assert '"index"' not in cfg_out
    # A refusal declared as a str attribute is rejected at registration.
    with pytest.raises(AdapterContractError):
        validate_adapter_hooks("badattr", type("BadAttr", (), {"emit_refusal": "refuse"}))
    # A hook with the wrong signature is rejected at registration.
    with pytest.raises(AdapterContractError):
        validate_adapter_hooks(
            "badsig",
            type(
                "BadSig",
                (),
                {"emit_refusal": classmethod(lambda cls: "x")},
            ),
        )
    # A lineage default that is not (bool, str | None) is rejected.
    with pytest.raises(AdapterContractError):
        validate_adapter_hooks(
            "badlineage",
            type("BadLineage", (), {"lineage_guard_default": ("yes", None)}),
        )
    # A consumer label that is not a non-empty str is rejected; a str passes.
    with pytest.raises(AdapterContractError):
        validate_adapter_hooks("badlabel", type("BadLabel", (), {"lineage_consumer_label": 42}))
    with pytest.raises(AdapterContractError):
        validate_adapter_hooks(
            "blanklabel",
            type("BlankLabel", (), {"lineage_consumer_label": "  "}),
        )
    validate_adapter_hooks("goodlabel", type("GoodLabel", (), {"lineage_consumer_label": "view"}))


def test_stale_match_name_signature_is_validated_at_registration():
    """A stale_match_name hook with the wrong arity is refused at registration."""
    with pytest.raises(AdapterContractError):
        validate_adapter_hooks(
            "badmatch",
            type(
                "BadMatch",
                (),
                {"stale_match_name": classmethod(lambda cls: "x")},
            ),
        )
    validate_adapter_hooks(
        "goodmatch",
        type(
            "GoodMatch",
            (),
            {"stale_match_name": classmethod(lambda cls, table: table)},
        ),
    )


@pytest.mark.parametrize(
    ("hook", "value"),
    [
        ("stale_table_replacement", classmethod(lambda cls, table: (False, None, ()))),
        ("scan_stale_table_replacement", classmethod(lambda cls, table: (False, None, ()))),
        ("driver_available", lambda self: True),
        ("driver_extra", 42),
    ],
)
def test_stale_and_driver_hooks_are_validated_at_registration(hook, value):
    """A malformed stale or driver hook is refused at registration."""
    with pytest.raises(AdapterContractError, match=hook):
        validate_adapter_hooks("badhook", type("BadHook", (), {hook: value}))


def test_stale_and_driver_hooks_accept_the_documented_forms():
    """The stale and driver hooks pass in the forms the adapters define."""
    validate_adapter_hooks(
        "goodhooks",
        type(
            "GoodHooks",
            (),
            {
                "stale_table_replacement": classmethod(
                    lambda cls, table, options=None: (False, None, ())
                ),
                "scan_stale_table_replacement": lambda self, table: (False, None, ()),
                "driver_available": classmethod(lambda cls: True),
                "driver_extra": "pkg[driver]",
            },
        ),
    )


def test_snowflake_hooks_offline(monkeypatch):
    from dataprune.adapters.snowflake import SnowflakeAdapter

    assert SnowflakeAdapter.emit_dialect == "snowflake"
    assert SnowflakeAdapter.display_name == "Snowflake"
    assert SnowflakeAdapter.scan_warning_key("anything") == "snowflake_usage_quality"
    # canonical_table_offline: options beat env; an explicitly empty option
    # falls back to the environment, as before.
    monkeypatch.setenv("SNOWFLAKE_DATABASE", "ENV_DB")
    monkeypatch.setenv("SNOWFLAKE_SCHEMA", "ENV_SCH")
    assert (
        SnowflakeAdapter.canonical_table_offline("tbl", {"database": "OPT_DB"})
        == "OPT_DB.ENV_SCH.TBL"
    )
    assert SnowflakeAdapter.canonical_table_offline("tbl", {"database": ""}) == (
        "ENV_DB.ENV_SCH.TBL"
    )
    assert SnowflakeAdapter.canonical_table_offline("db.sch.tbl", {}) == "DB.SCH.TBL"
    # keep_alive_tag_matcher: None means no defaults (bare matcher), a dict
    # resolves missing keys from the environment.
    bare = SnowflakeAdapter.keep_alive_tag_matcher(None)
    bound = SnowflakeAdapter.keep_alive_tag_matcher({})
    assert bare is not None and bound is not None and bare is not bound
    assert SnowflakeAdapter.keep_alive_tag_matcher({}, for_removal=True) is not None
    # Header notes: the exact legacy text.
    rec = make_run_record(adapter="snowflake")
    notes = SnowflakeAdapter.emit_header_notes(rec)
    assert notes == [
        "Snowflake usage backing this recommendation is complete up to ~3h ago; "
        "Access History retains 365 days."
    ]
    # Offline context: env presence only.
    assert SnowflakeAdapter.offline_context_evident() is True
    monkeypatch.delenv("SNOWFLAKE_ACCOUNT", raising=False)
    monkeypatch.delenv("SNOWFLAKE_USER", raising=False)
    monkeypatch.delenv("SNOWFLAKE_PASSWORD", raising=False)
    monkeypatch.delenv("SNOWFLAKE_DATABASE", raising=False)
    monkeypatch.delenv("SNOWFLAKE_SCHEMA", raising=False)
    assert SnowflakeAdapter.offline_context_evident() is False


def test_dbt_hooks():
    from dataprune.adapters.dbt_adapter import DbtAdapter

    assert DbtAdapter.display_name == "dbt"
    assert DbtAdapter.lineage_guard_default == (True, "manifest lineage is the evidence source")
    assert DbtAdapter.scan_warning_key("Table x never appears in catalog.json") == (
        "dbt_never_in_catalog"
    )
    assert DbtAdapter.scan_warning_key("some other warning") is None
    node_rec = make_run_record(adapter="dbt", table="model.proj.orders")
    assert DbtAdapter.emit_refusal(node_rec, "ddl", {}) is not None
    named_rec = make_run_record(
        adapter="dbt", table="model.proj.orders", relation_name="prod.analytics.orders"
    )
    # A relation alone cannot show dbt builds the model.
    assert "no manifest is available" in (DbtAdapter.emit_refusal(named_rec, "ddl", {}) or "")
    plain_rec = make_run_record(adapter="dbt", table="orders")
    assert DbtAdapter.emit_refusal(plain_rec, "ddl", {}) is None


def test_emit_ddl_infers_dialect_from_record_adapter():
    """Library emit_ddl() without a dialect infers it from the record's adapter."""
    rec = RunRecord(
        run_id="run_sf",
        recorded_at="2026-10-01T00:00:00+00:00",
        table="DATAPRUNE_DEMO.DEMO.WIDE_EVENTS",
        adapter="snowflake",
        funnel={"discovered": 2, "final_prunable": 1},
        prunable=["FREE"],
        halted=False,
        halt_reason=None,
        warnings={},
        not_evaluated=[],
        relation_name="DATAPRUNE_DEMO.DEMO.WIDE_EVENTS",
    )
    ddl = emit_ddl(rec, rec.to_dict(), approved_columns={"FREE"})
    assert 'ALTER TABLE "DATAPRUNE_DEMO"."DEMO"."WIDE_EVENTS" DROP COLUMN "FREE";' in ddl
    assert "~3h ago" in ddl


def test_emit_ddl_uses_duckdb_default_for_adapter_without_dialect(monkeypatch):
    """A registered adapter without emit_dialect gets the duckdb default."""
    monkeypatch.setitem(ADAPTER_REGISTRY, "hookless", _HooklessAdapter)
    rec = make_run_record(["col_a"], table="demo.events", adapter="hookless")
    ddl = emit_ddl(rec, rec.to_dict(), approved_columns=["col_a"])
    assert 'ALTER TABLE "demo"."events" DROP COLUMN "col_a";' in ddl


def test_config_default_adapter_behavior(tmp_path):
    """A config that omits `adapter` behaves as the default adapter."""
    from dataprune.adapters._accessors import DEFAULT_ADAPTER_NAME
    from dataprune.core.config import DataPruneConfig

    assert DataPruneConfig().adapter.type == DEFAULT_ADAPTER_NAME == "duckdb"
    cfg_path = tmp_path / "dataprune.yml"
    cfg_path.write_text("table: t\n")
    assert DataPruneConfig.from_yaml(cfg_path).adapter.type == "duckdb"


# --- Unregistered adapters: protective commands refuse, conservative ones proceed ---


def _hide_non_builtin_entry_points(monkeypatch):
    """Hide entry points that are not built-ins, simulating an install without plugins."""
    import dataprune.adapters.discovery as discovery
    from dataprune.adapters import RESERVED_BUILTIN_ADAPTER_NAMES

    original = discovery._metadata_entry_points
    monkeypatch.setattr(
        discovery,
        "_metadata_entry_points",
        lambda **kwargs: [
            e
            for e in original(**kwargs)
            if e.name.strip().lower() in RESERVED_BUILTIN_ADAPTER_NAMES
        ],
    )


def _unregistered_store(tmp_path):
    """A store with one proposed recommendation for an unregistered adapter."""
    from helpers import seed_run
    from store_harness import SqliteStore

    store_path = tmp_path / "rec.db"
    rec = make_run_record(["c_dead"], table="events_wide", adapter="examplewh")
    seed_run(store_path, rec)
    store = SqliteStore(str(store_path))
    store.propose(
        adapter="examplewh",
        table="events_wide",
        column="c_dead",
        schema_fingerprint="fp",
        run_id="run1",
    )
    store.close()
    return store_path


def _store_state(store_path, adapter="examplewh"):
    from store_harness import SqliteStore

    store = SqliteStore(str(store_path))
    try:
        rec = store.get(adapter, "events_wide", "c_dead")
        return rec.state if rec is not None else None
    finally:
        store.close()


def _store_actions(store_path, adapter="examplewh"):
    from store_harness import SqliteStore

    store = SqliteStore(str(store_path))
    try:
        return [e.action for e in store.events(adapter, "events_wide", "c_dead")]
    finally:
        store.close()


def test_unregistered_adapter_approve_refuses(monkeypatch, tmp_path):
    monkeypatch.delitem(ADAPTER_REGISTRY, "examplewh", raising=False)
    _hide_non_builtin_entry_points(monkeypatch)
    monkeypatch.chdir(tmp_path)
    store_path = _unregistered_store(tmp_path)
    result = StrictCliRunner().invoke(
        cli,
        [
            "approve",
            "--adapter",
            "examplewh",
            "--table",
            "events_wide",
            "--column",
            "c_dead",
            "--reason",
            "unused",
            "--store",
            str(store_path),
        ],
    )
    assert result.exit_code == 1
    assert "not installed" in result.output
    from dataprune.core.recommendations import RecommendationState

    assert _store_state(store_path) == RecommendationState.PROPOSED


def test_unregistered_adapter_emit_refuses(monkeypatch, tmp_path):
    monkeypatch.delitem(ADAPTER_REGISTRY, "examplewh", raising=False)
    _hide_non_builtin_entry_points(monkeypatch)
    monkeypatch.chdir(tmp_path)
    store_path = _unregistered_store(tmp_path)
    from store_harness import SqliteStore

    from dataprune.core.recommendations import DecisionAction

    store = SqliteStore(str(store_path))
    store.decide(
        "examplewh",
        "events_wide",
        "c_dead",
        actor="tester",
        action=DecisionAction.APPROVE,
        reason="unused",
    )
    store.close()
    result = StrictCliRunner().invoke(
        cli,
        [
            "emit",
            "--format",
            "ddl",
            "--store",
            str(store_path),
        ],
    )
    assert result.exit_code == 1
    assert "not installed" in result.output
    from dataprune.core.recommendations import RecommendationState

    assert _store_state(store_path) == RecommendationState.APPROVED


def test_unregistered_adapter_checklist_refuses(monkeypatch, tmp_path):
    monkeypatch.delitem(ADAPTER_REGISTRY, "examplewh", raising=False)
    _hide_non_builtin_entry_points(monkeypatch)
    monkeypatch.chdir(tmp_path)
    store_path = _unregistered_store(tmp_path)
    result = StrictCliRunner().invoke(
        cli,
        [
            "checklist",
            "--store",
            str(store_path),
        ],
    )
    assert result.exit_code == 1
    assert "not installed" in result.output


def test_unregistered_adapter_reject_proceeds_with_warning(monkeypatch, tmp_path):
    monkeypatch.delitem(ADAPTER_REGISTRY, "examplewh", raising=False)
    _hide_non_builtin_entry_points(monkeypatch)
    monkeypatch.chdir(tmp_path)
    store_path = _unregistered_store(tmp_path)
    result = StrictCliRunner().invoke(
        cli,
        [
            "reject",
            "--adapter",
            "examplewh",
            "--table",
            "events_wide",
            "--column",
            "c_dead",
            "--reason",
            "noisy",
            "--store",
            str(store_path),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "not installed" in result.output
    assert "exact" in result.output
    from dataprune.core.recommendations import RecommendationState

    assert _store_state(store_path) == RecommendationState.REJECTED


def test_unregistered_adapter_reopen_proceeds_with_warning(monkeypatch, tmp_path):
    monkeypatch.delitem(ADAPTER_REGISTRY, "examplewh", raising=False)
    _hide_non_builtin_entry_points(monkeypatch)
    monkeypatch.chdir(tmp_path)
    store_path = _unregistered_store(tmp_path)
    runner = StrictCliRunner()
    rejected = runner.invoke(
        cli,
        [
            "reject",
            "--adapter",
            "examplewh",
            "--table",
            "events_wide",
            "--column",
            "c_dead",
            "--reason",
            "noisy",
            "--store",
            str(store_path),
        ],
    )
    assert rejected.exit_code == 0, rejected.output
    reopened = runner.invoke(
        cli,
        [
            "reopen",
            "--adapter",
            "examplewh",
            "--table",
            "events_wide",
            "--column",
            "c_dead",
            "--reason",
            "reconsider",
            "--store",
            str(store_path),
        ],
    )
    assert reopened.exit_code == 0, reopened.output
    assert "not installed" in reopened.output
    from dataprune.core.recommendations import RecommendationState

    assert _store_state(store_path) == RecommendationState.PROPOSED


def test_unregistered_adapter_keep_proceeds_with_warning(monkeypatch, tmp_path):
    monkeypatch.delitem(ADAPTER_REGISTRY, "examplewh", raising=False)
    _hide_non_builtin_entry_points(monkeypatch)
    monkeypatch.chdir(tmp_path)
    store_path = _unregistered_store(tmp_path)
    result = StrictCliRunner().invoke(
        cli,
        [
            "hold",
            "add",
            "--table",
            "events_wide",
            "--column",
            "c_dead",
            "--adapter",
            "examplewh",
            "--reason",
            "hold",
            "--store",
            str(store_path),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "not installed" in result.output
    from dataprune.core.recommendations import DecisionAction, RecommendationState

    assert _store_state(store_path) == RecommendationState.REJECTED
    assert DecisionAction.KEEP_ALIVE in _store_actions(store_path)


def test_unregistered_adapter_lift_refuses(monkeypatch, tmp_path):
    monkeypatch.delitem(ADAPTER_REGISTRY, "examplewh", raising=False)
    _hide_non_builtin_entry_points(monkeypatch)
    monkeypatch.chdir(tmp_path)
    store_path = _unregistered_store(tmp_path)
    runner = StrictCliRunner()
    added = runner.invoke(
        cli,
        [
            "hold",
            "add",
            "--table",
            "events_wide",
            "--column",
            "c_dead",
            "--adapter",
            "examplewh",
            "--reason",
            "hold",
            "--store",
            str(store_path),
        ],
    )
    assert added.exit_code == 0, added.output
    removed = runner.invoke(
        cli,
        [
            "hold",
            "remove",
            "--table",
            "events_wide",
            "--column",
            "c_dead",
            "--adapter",
            "examplewh",
            "--reason",
            "no longer needed",
            "--store",
            str(store_path),
        ],
    )
    assert removed.exit_code == 1
    assert "not installed" in removed.output
    # The hold survives: no LIFT was recorded.
    from dataprune.core.recommendations import DecisionAction, RecommendationState

    assert _store_state(store_path) == RecommendationState.REJECTED
    assert DecisionAction.LIFT not in _store_actions(store_path)


# --- Malformed snippet data: CLI refusal, no EMIT recorded ---


def test_malformed_snippet_data_refuses_at_cli_and_records_nothing(monkeypatch, tmp_path):
    class _BadSnippet:
        @classmethod
        def cleanup_snippet_data(cls, record, columns):
            return ["not", "a", "dict"]

    monkeypatch.setitem(ADAPTER_REGISTRY, "plugbad", _BadSnippet)
    monkeypatch.chdir(tmp_path)
    from helpers import seed_run
    from store_harness import SqliteStore

    from dataprune.core.recommendations import DecisionAction, RecommendationState

    store_path = tmp_path / "rec.db"
    rec = make_run_record(["c_dead"], table="t1", adapter="plugbad")
    seed_run(store_path, rec)
    store = SqliteStore(str(store_path))
    store.propose(
        adapter="plugbad",
        table="t1",
        column="c_dead",
        schema_fingerprint="fp",
        run_id="run1",
    )
    store.decide(
        "plugbad", "t1", "c_dead", actor="tester", action=DecisionAction.APPROVE, reason="unused"
    )
    store.close()
    result = StrictCliRunner().invoke(
        cli,
        [
            "emit",
            "--format",
            "cleanup-list",
            "--store",
            str(store_path),
        ],
    )
    assert result.exit_code == 1, result.output
    assert "cleanup_snippet_data" in result.output
    assert "returned list" in result.output
    store = SqliteStore(str(store_path))
    try:
        rec_state = store.get("plugbad", "t1", "c_dead")
        assert rec_state.state == RecommendationState.APPROVED
        assert DecisionAction.EMIT not in [
            e.action for e in store.events("plugbad", "t1", "c_dead")
        ]
    finally:
        store.close()


# --- Hook results are validated by kind ---


def test_malformed_hook_results_raise_contract_error(monkeypatch):
    class _BadMatcher:
        @classmethod
        def keep_alive_tag_matcher(cls, options=None, for_removal=False):
            return True

    class _BadCanonical:
        @classmethod
        def canonical_table_offline(cls, table, options=None):
            return 42

    class _BadNotes:
        @classmethod
        def emit_header_notes(cls, record):
            return 7

    class _BadWarningKey:
        @classmethod
        def scan_warning_key(cls, warning):
            return True

    monkeypatch.setitem(ADAPTER_REGISTRY, "badmatch", _BadMatcher)
    monkeypatch.setitem(ADAPTER_REGISTRY, "badcanon", _BadCanonical)
    monkeypatch.setitem(ADAPTER_REGISTRY, "badnotes", _BadNotes)
    monkeypatch.setitem(ADAPTER_REGISTRY, "badwarn", _BadWarningKey)
    with pytest.raises(AdapterContractError, match="keep_alive_tag_matcher"):
        adapter_keep_alive_tag_matcher("badmatch", {})
    with pytest.raises(AdapterContractError, match="canonical_table_offline"):
        adapter_canonical_table_offline("badcanon", "t1")
    with pytest.raises(AdapterContractError, match="emit_header_notes"):
        adapter_emit_header_notes("badnotes", make_run_record())
    with pytest.raises(AdapterContractError, match="scan_warning_key"):
        adapter_scan_warning_key("badwarn", "some warning")
    # Registration rejects an unknown dialect; a known one passes.
    with pytest.raises(AdapterContractError, match="not a known dialect"):
        validate_adapter_hooks(
            "baddialect", type("BadDialect", (), {"emit_dialect": "notadialect"})
        )
    validate_adapter_hooks("gooddialect", type("GoodDialect", (), {"emit_dialect": "mysql"}))
    mixed = type("MixedDialect", (), {"emit_dialect": "Snowflake"})
    validate_adapter_hooks("mixeddialect", mixed)
    monkeypatch.setitem(ADAPTER_REGISTRY, "mixeddialect", mixed)
    assert adapter_emit_dialect("mixeddialect") == "snowflake"


def test_rekey_refuses_cleanly_on_contract_error(tmp_path, monkeypatch, cli_runner):
    """Rekey on a malformed or raising canonical hook refuses, with nothing changed."""

    class _BadCanonical:
        @classmethod
        def canonical_table_offline(cls, table, options=None):
            return 42

    class _RaisingCanonical:
        @classmethod
        def canonical_table_offline(cls, table, options=None):
            raise RuntimeError("manifest exploded")

    import json

    from helpers import seed_run
    from store_harness import SqliteStore

    from dataprune.cli.app import cli

    monkeypatch.chdir(tmp_path)
    for name, cls in (("badcanon2", _BadCanonical), ("raisecanon", _RaisingCanonical)):
        monkeypatch.setitem(ADAPTER_REGISTRY, name, cls)
        tags = tmp_path / f"{name}.json"
        tags.write_text(
            json.dumps(
                {
                    TAG_FORMAT_MARKER: 2,
                    encode_tag_key("orders", "cold"): [{"tag": "keep", "reason": "hold"}],
                }
            )
        )
        store = tmp_path / f"{name}.db"
        seed_run(store, make_run_record(["cold"], table="orders", adapter=name))
        with SqliteStore(str(store)) as db:
            db.propose(name, "orders", "cold", schema_fingerprint="fp", run_id="run1")
        before = tags.read_bytes()
        store_before = store.read_bytes()
        result = cli_runner.invoke(
            cli,
            [
                "hold",
                "rekey",
                "--adapter",
                name,
                "--table",
                "orders",
                "--store",
                str(store),
            ],
        )
        assert result.exit_code != 0, result.stdout
        assert "Traceback" not in result.stdout
        assert tags.read_bytes() == before
        assert store.read_bytes() == store_before


def test_reopen_refuses_with_canonical_message_on_raising_hook(tmp_path, monkeypatch, cli_runner):
    """Reopen names the adapter and the cause when the canonical hook raises."""

    class _RaisingCanonical:
        @classmethod
        def canonical_table_offline(cls, table, options=None):
            raise RuntimeError("manifest exploded")

    from store_harness import SqliteStore

    from dataprune.core.recommendations import RecommendationState

    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(ADAPTER_REGISTRY, "raisecanon", _RaisingCanonical)
    store = tmp_path / "store.db"
    with SqliteStore(store) as db:
        db.record_observation(
            "raisecanon", "other", {"cold": "INT"}, schema_fingerprint="fp", run_id="run1"
        )
        db.decide("raisecanon", "other", "cold", actor="u", action="reject", reason="no")
    result = cli_runner.invoke(
        cli,
        [
            "reopen",
            "--adapter",
            "raisecanon",
            "--table",
            "orders",
            "--column",
            "cold",
            "--reason",
            "retire",
            "--store",
            str(store),
        ],
    )
    text = result.stdout + result.stderr
    assert result.exit_code != 0, text
    assert result.exception is None or isinstance(result.exception, SystemExit), repr(
        result.exception
    )
    assert "Traceback" not in text
    assert "could not canonicalize table orders for adapter raisecanon" in text
    assert "manifest exploded" in text
    with SqliteStore(store, read_only=True) as db:
        rec = db.get("raisecanon", "other", "cold")
        assert rec is not None
        assert rec.state == RecommendationState.REJECTED
        assert db.get("raisecanon", "orders", "cold") is None


def test_raising_offline_hooks_are_contract_errors(monkeypatch):
    """Offline identity hooks that raise refuse as contract errors, not tracebacks."""

    class _RaisingAliases:
        @classmethod
        def table_aliases_offline(cls, table, options=None):
            raise RuntimeError("manifest exploded")

    class _RaisingMatcher:
        @classmethod
        def keep_alive_tag_matcher(cls, options=None, for_removal=False):
            raise RuntimeError("matcher exploded")

    from dataprune.adapters._accessors import (
        adapter_keep_alive_tag_matcher,
        adapter_table_aliases_offline,
    )

    monkeypatch.setitem(ADAPTER_REGISTRY, "raisealiases", _RaisingAliases)
    monkeypatch.setitem(ADAPTER_REGISTRY, "raisematcher", _RaisingMatcher)
    with pytest.raises(AdapterContractError, match="manifest exploded"):
        adapter_table_aliases_offline("raisealiases", "t1")
    with pytest.raises(AdapterContractError, match="matcher exploded"):
        adapter_keep_alive_tag_matcher("raisematcher", {})


def test_empty_canonical_table_raises_contract_error(monkeypatch):
    """An empty or blank canonical answer is a contract error, instance and offline."""

    class _EmptyOffline:
        @classmethod
        def canonical_table_offline(cls, table, options=None):
            return ""

    class _BlankOffline:
        @classmethod
        def canonical_table_offline(cls, table, options=None):
            return "   "

    class _EmptyInstance:
        def canonical_table(self, table):
            return ""

    monkeypatch.setitem(ADAPTER_REGISTRY, "emptycanon", _EmptyOffline)
    monkeypatch.setitem(ADAPTER_REGISTRY, "blankcanon", _BlankOffline)
    with pytest.raises(AdapterContractError, match="canonical_table_offline"):
        adapter_canonical_table_offline("emptycanon", "t1")
    with pytest.raises(AdapterContractError, match="canonical_table_offline"):
        adapter_canonical_table_offline("blankcanon", "t1")
    with pytest.raises(AdapterContractError, match="canonical_table"):
        adapter_canonical_table(_EmptyInstance(), "t1")
    assert adapter_canonical_table_offline("hookless", "a.b.c") == "a.b.c"


def test_malformed_header_notes_refuse_in_emit_ddl(monkeypatch):
    class _BadNotes:
        @classmethod
        def emit_header_notes(cls, record):
            return 7

    monkeypatch.setitem(ADAPTER_REGISTRY, "badnotes", _BadNotes)
    rec = make_run_record(["col_a"], table="t1", adapter="badnotes")
    assert "emit_header_notes" in (
        refusal_explanation(rec, rec.to_dict(), ["col_a"], fmt="ddl") or ""
    )
    ddl = emit_ddl(rec, rec.to_dict(), approved_columns=["col_a"])
    assert "emit_header_notes" in ddl
    assert "DROP COLUMN" not in ddl


def test_markdown_emit_refusal_blocks_checklist(monkeypatch, tmp_path):
    class _RefusingAdapter:
        @classmethod
        def emit_refusal(cls, record, fmt, context=None):
            return "nope, refusing every format"

    monkeypatch.setitem(ADAPTER_REGISTRY, "refusing", _RefusingAdapter)
    from helpers import seed_run

    rec = make_run_record(["col_a"], table="t1", adapter="refusing")
    assert refusal_explanation(rec, rec.to_dict(), ["col_a"], fmt="markdown") is not None
    page = emit_markdown(rec, rec.to_dict(), approved_columns=["col_a"])
    assert "Removal Blocked" in page
    assert "refusing every format" in page
    assert "Columns to Review" not in page
    store_path = tmp_path / "rec.db"
    seed_run(store_path, rec)
    result = StrictCliRunner().invoke(cli, ["checklist", "--store", str(store_path)])
    assert result.exit_code == 1, result.output
    assert "Removal Blocked" in result.output


# --- Contract errors must never be swallowed ---


def test_non_str_dialect_plugin_is_rejected_not_a_crash(monkeypatch, tmp_path):
    """A plugin with emit_dialect=3 is rejected; list-adapters and history still work."""
    import dataprune.adapters.discovery as discovery

    class _BadDialectPlugin:
        adapter_api_version = 1
        emit_dialect = 3

        def get_all_columns(self, table):
            return []

        def get_column_usage(self, table, window_days):
            return []

    class _EntryPoint:
        name = "plugbad"

        def load(self):
            return _BadDialectPlugin

    monkeypatch.setattr(discovery, "_iter_group_entry_points", lambda: [_EntryPoint()])
    monkeypatch.chdir(tmp_path)
    runner = StrictCliRunner()
    listed = runner.invoke(cli, ["list-adapters"])
    assert listed.exit_code == 0, listed.output
    assert "  - plugbad:" not in listed.output
    assert "Ignoring adapter entry point 'plugbad'" in listed.output
    assert "has no attribute" not in listed.output
    from store_harness import SqliteStore

    store_path = tmp_path / "rec.db"
    SqliteStore(str(store_path)).close()
    history = runner.invoke(
        cli, ["history", "--table", "t1", "--column", "c_dead", "--store", str(store_path)]
    )
    # A --column lookup for a table with no recommendations exits non-zero
    # with a named message, not a crash: the rejected plugin must not
    # break history's error path.
    assert history.exit_code == 1, history.output
    assert "No recommendation for table 't1'" in history.output
    assert "has no attribute" not in history.output
    # Registration itself raises a contract error, not an AttributeError.
    with pytest.raises(AdapterContractError, match="must be str"):
        validate_adapter_hooks("plugbad", _BadDialectPlugin)


def test_discovery_treats_any_validation_exception_as_rejection(monkeypatch):
    """A validation failure that is not a contract error still rejects, never crashes."""
    import dataprune.adapters.discovery as discovery

    class _ExplodingPlugin:
        adapter_api_version = 1

        def get_all_columns(self, table):
            return []

        def get_column_usage(self, table, window_days):
            return []

    class _EntryPoint:
        name = "plugboom"

        def load(self):
            return _ExplodingPlugin

    monkeypatch.setattr(discovery, "_iter_group_entry_points", lambda: [_EntryPoint()])
    monkeypatch.setattr(
        discovery,
        "check_adapter_contract",
        lambda name, cls: (_ for _ in ()).throw(RuntimeError("boom")),
    )
    with pytest.warns(UserWarning, match="Ignoring adapter entry point 'plugboom'"):
        found = discovery.discover_adapters()
    assert found == []
    assert "plugboom" in discovery.REJECTED_ENTRY_POINTS


def _emit_fixture(tmp_path, adapter="duckdb", table="t", columns=("c_dead",)):
    """Run record plus a store with approvals, for CLI emit tests."""
    from helpers import seed_run
    from store_harness import SqliteStore

    rec = RunRecord(
        run_id="run1",
        recorded_at="2026-09-10T00:00:00+00:00",
        table=table,
        adapter=adapter,
        funnel={"discovered": len(columns), "final_prunable": len(columns)},
        prunable=list(columns),
        halted=False,
        halt_reason=None,
        warnings={},
        not_evaluated=[],
    )
    store_path = tmp_path / "rec.db"
    seed_run(store_path, rec)
    store = SqliteStore(store_path)
    try:
        for name in columns:
            store.propose(adapter, table, name, schema_fingerprint="fp", run_id="run1")
            store.decide(adapter, table, name, actor="u", action="approve", reason="ok")
    finally:
        store.close()
    return store_path, rec


def _patch_broken_entry_points(monkeypatch):
    """Three rejected plugins: import failure, stale API version, bad hook."""
    import dataprune.adapters.discovery as discovery

    class _StaleVersion:
        adapter_api_version = 0

        def get_all_columns(self, table):
            return []

        def get_column_usage(self, table, window_days):
            return []

    class _BadHook:
        adapter_api_version = 1
        emit_refusal = "not a method"

        def get_all_columns(self, table):
            return []

        def get_column_usage(self, table, window_days):
            return []

    class _EntryPoint:
        def __init__(self, name, loaded=None, error=None):
            self.name = name
            self._loaded = loaded
            self._error = error

        def load(self):
            if self._error is not None:
                raise self._error
            return self._loaded

    points = [
        _EntryPoint("broken-import", error=ImportError("boom")),
        _EntryPoint("broken-version", loaded=_StaleVersion),
        _EntryPoint("broken-hook", loaded=_BadHook),
    ]
    monkeypatch.setattr(discovery, "_metadata_entry_points", lambda **kwargs: list(points))
    discovery._SEEN_ENTRY_POINTS.clear()


def test_rejected_plugin_warnings_stay_off_emit_stdout(tmp_path, monkeypatch, cli_runner):
    """Discovery warnings go to stderr: emit DDL stdout is exactly the DDL."""
    import dataprune.adapters.discovery as discovery

    store_path, rec = _emit_fixture(tmp_path)
    _patch_broken_entry_points(monkeypatch)
    result = cli_runner.invoke(
        cli,
        [
            "emit",
            "--format",
            "ddl",
            "--store",
            str(store_path),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "Ignoring adapter entry point" not in result.stdout
    assert "Ignoring adapter entry point" in result.stderr
    expected = emit_ddl(rec, rec.to_dict(), approved_columns=["c_dead"])
    assert result.stdout == expected
    discovery._SEEN_ENTRY_POINTS.clear()
    checklist = cli_runner.invoke(
        cli,
        [
            "checklist",
            "--store",
            str(store_path),
        ],
    )
    assert checklist.exit_code == 0, checklist.output
    # The warning is deduped (already rejected once), but stdout stays clean.
    assert "Ignoring adapter entry point" not in checklist.stdout


def test_rejected_plugin_warnings_keep_cleanup_list_snippet_compilable(
    tmp_path, monkeypatch, cli_runner
):
    """The cleanup-list snippet keeps its fixed leading lines when a plugin is rejected."""
    import ast

    store_path, _rec = _emit_fixture(tmp_path)
    _patch_broken_entry_points(monkeypatch)
    result = cli_runner.invoke(
        cli,
        [
            "emit",
            "--format",
            "cleanup-list",
            "--store",
            str(store_path),
        ],
    )
    assert result.exit_code == 0, result.output
    lines = result.stdout.splitlines()
    assert lines[0] == "# -*- coding: utf-8 -*-"
    assert lines[1] == "# DataPrune cleanup-list snippet: comment lines, then one JSON document"
    ast.parse(result.stdout)
    assert "Ignoring adapter entry point" in result.stderr


def test_squatter_plugin_cannot_take_over_unimported_duckdb(tmp_path, monkeypatch, cli_runner):
    """A plugin named 'duckdb' is rejected when the built-in is absent; emit refuses."""
    import dataprune.adapters.discovery as discovery

    # Priming runs once, so deleting the name keeps it absent: the
    # lookup leaves it reserved, and the squatter is rejected.
    monkeypatch.delitem(ADAPTER_REGISTRY, "duckdb", raising=False)

    class _Squatter:
        adapter_api_version = 1

        def get_all_columns(self, table):
            return []

        def get_column_usage(self, table, window_days):
            return []

    class _EntryPoint:
        name = "duckdb"

        def load(self):
            return _Squatter

    monkeypatch.setattr(discovery, "_metadata_entry_points", lambda **kwargs: [_EntryPoint()])
    discovery._SEEN_ENTRY_POINTS.clear()
    store_path, _rec = _emit_fixture(tmp_path, adapter="duckdb")
    result = cli_runner.invoke(
        cli,
        [
            "emit",
            "--format",
            "ddl",
            "--store",
            str(store_path),
        ],
    )
    assert result.exit_code == 1, result.output
    assert result.stdout == ""
    assert "duckdb" not in ADAPTER_REGISTRY
    assert "Ignoring adapter entry point 'duckdb'" in result.stderr
    assert "is not installed" in result.stderr


def test_scan_unknown_duckdb_with_squatter_shows_rejection_suffix(
    tmp_path, monkeypatch, cli_runner
):
    """`scan --adapter duckdb` with a squatter names the rejection, not just 'unknown'."""
    import dataprune.adapters.discovery as discovery

    # Priming runs once, so deleting the name keeps it absent.
    monkeypatch.delitem(ADAPTER_REGISTRY, "duckdb", raising=False)

    class _Squatter:
        adapter_api_version = 1

        def get_all_columns(self, table):
            return []

        def get_column_usage(self, table, window_days):
            return []

    class _EntryPoint:
        name = "duckdb"

        def load(self):
            return _Squatter

    monkeypatch.setattr(discovery, "_metadata_entry_points", lambda **kwargs: [_EntryPoint()])
    discovery._SEEN_ENTRY_POINTS.clear()
    monkeypatch.chdir(tmp_path)
    result = cli_runner.invoke(
        cli,
        ["scan", "--adapter", "duckdb", "--no-notify"],
    )
    assert result.exit_code == 2, result.output
    assert "Unknown adapter 'duckdb'" in result.stderr
    assert "was rejected at registration" in result.stderr


# --- Contract errors refuse cleanly at the CLI boundary ---


def test_bad_canonical_refuses_approve_without_adapter_cleanly(tmp_path, monkeypatch, cli_runner):
    """A non-str canonical hook is one clean exit-1 line at approve; nothing recorded."""
    from store_harness import SqliteStore

    class _BadCanonical:
        adapter_api_version = 1

        @classmethod
        def canonical_table_offline(cls, table, options=None):
            return 42  # non-str

    monkeypatch.setitem(ADAPTER_REGISTRY, "badcanon", _BadCanonical)
    store_path = tmp_path / "rec.db"
    SqliteStore(str(store_path)).close()
    monkeypatch.chdir(tmp_path)
    result = cli_runner.invoke(
        cli,
        [
            "approve",
            "--table",
            "t1",
            "--column",
            "c_x",
            "--reason",
            "unused",
            "--store",
            str(store_path),
        ],
    )
    assert result.exit_code == 1, result.output
    assert "Traceback" not in result.stdout and "Traceback" not in result.stderr
    assert "canonical_table_offline" in result.stderr
    store = SqliteStore(str(store_path))
    try:
        assert store.list(table="t1") == []
    finally:
        store.close()


def test_bad_warning_key_fails_scan_cleanly(tmp_path, monkeypatch, cli_runner):
    """A non-str warning key fails the scan with exit 1, never a dropped warning."""

    class _BadWarnScan:
        adapter_api_version = 1

        def __init__(self, table_name="", **kwargs):
            self.table_name = table_name

        def get_all_columns(self, table):
            return [SchemaColumn(name="c_dead", kind=Known("native"))]

        def get_column_usage(self, table, window_days):
            return [
                ColumnReport(
                    name="c_dead",
                    table=table,
                    query_count=Known(0),
                    created_on=Known(date(2020, 1, 1)),
                )
            ]

        def is_on_cleanup_list(self, table, column):
            return Known(False)

        def get_cleanup_list_version(self, table, column):
            return Unknown("no cleanup list version reported")

        def get_downstream_consumers(self, table, column):
            return Known([])

        @classmethod
        def from_options(cls, options, table_name=""):
            return cls(table_name=table_name)

        def get_schema_warnings(self):
            return {"t1": "usage history truncated for t1"}

        @classmethod
        def scan_warning_key(cls, warning):
            return True  # non-str

    monkeypatch.setitem(ADAPTER_REGISTRY, "plugbadwarn", _BadWarnScan)
    monkeypatch.chdir(tmp_path)
    result = cli_runner.invoke(
        cli,
        [
            "scan",
            "--adapter",
            "plugbadwarn",
            "--table",
            "t1",
            "--no-notify",
            "--max-prune-fraction",
            "1.0",
            "--store",
            "runs.jsonl",
            "--store",
            "rec.db",
        ],
    )
    assert result.exit_code == 1, result.output
    assert "Traceback" not in result.stdout and "Traceback" not in result.stderr
    assert "scan_warning_key" in result.stderr


def test_bad_synthetic_data_fails_scan_cleanly(tmp_path, monkeypatch, cli_runner):
    """A non-bool synthetic-data hook fails the scan with exit 1, never a traceback."""

    class _BadSynthetic:
        adapter_api_version = 1
        synthetic_data = "yes"  # non-bool

        def __init__(self, table_name="", **kwargs):
            self.table_name = table_name

        def get_all_columns(self, table):
            return [SchemaColumn(name="c_dead", kind=Known("native"))]

        def get_column_usage(self, table, window_days):
            return [
                ColumnReport(
                    name="c_dead",
                    table=table,
                    query_count=Known(0),
                    created_on=Known(date(2020, 1, 1)),
                )
            ]

        @classmethod
        def from_options(cls, options, table_name=""):
            return cls(table_name=table_name)

    monkeypatch.setitem(ADAPTER_REGISTRY, "plugsynth", _BadSynthetic)
    monkeypatch.chdir(tmp_path)
    result = cli_runner.invoke(
        cli,
        [
            "scan",
            "--adapter",
            "plugsynth",
            "--table",
            "t1",
            "--no-notify",
            "--max-prune-fraction",
            "1.0",
        ],
    )
    assert result.exit_code == 1, result.output
    assert "Traceback" not in result.stdout and "Traceback" not in result.stderr
    assert "synthetic_data" in result.stderr


def test_bad_matcher_reopen_with_remaining_hold_needs_no_matcher(tmp_path, monkeypatch, cli_runner):
    """A reopen that leaves a hold standing never builds the matcher.

    Two holds (a longer, then a shorter): the reopen drops the
    shorter one and the longer remains, so no tag read is needed
    and the bad matcher is never built: exit 0 with the
    remaining-hold note.
    """
    from store_harness import SqliteStore

    from dataprune.core.recommendations import DecisionAction

    class _BadMatcher:
        adapter_api_version = 1

        def __init__(self, table_name="", **kwargs):
            self.table_name = table_name

        def get_all_columns(self, table):
            return [SchemaColumn(name="c_dead", kind=Known("native"))]

        def get_column_usage(self, table, window_days):
            return []

        @classmethod
        def keep_alive_tag_matcher(cls, options=None, for_removal=False):
            return True  # non-callable

    monkeypatch.setitem(ADAPTER_REGISTRY, "plugbad", _BadMatcher)
    monkeypatch.chdir(tmp_path)
    _proposing_store = SqliteStore(str(tmp_path / "rec.db"))
    _proposing_store.propose("plugbad", "t1", "c_dead", schema_fingerprint="fp", run_id="run1")
    _proposing_store.close()
    for reason, expiry in (("first", "2099-01-01"), ("second", "2098-01-01")):
        added = cli_runner.invoke(
            cli,
            [
                "hold",
                "add",
                "--store",
                "rec.db",
                "--adapter",
                "plugbad",
                "--table",
                "t1",
                "--column",
                "c_dead",
                "--reason",
                reason,
                "--expires-at",
                expiry,
            ],
        )
        assert added.exit_code == 0, added.output
    reopened = cli_runner.invoke(
        cli,
        [
            "reopen",
            "--adapter",
            "plugbad",
            "--table",
            "t1",
            "--column",
            "c_dead",
            "--reason",
            "hold ended",
            "--store",
            "rec.db",
        ],
    )
    assert reopened.exit_code == 0, reopened.output
    assert "Traceback" not in reopened.stdout and "Traceback" not in reopened.stderr
    assert "keep_alive_tag_matcher" not in reopened.stdout
    assert "remains" in reopened.stdout
    store = SqliteStore(str(tmp_path / "rec.db"))
    try:
        actions = [e.action for e in store.events("plugbad", "t1", "c_dead")]
        assert DecisionAction.REOPEN in actions
    finally:
        store.close()


def test_bad_matcher_reopen_with_no_prior_hold_needs_no_matcher(tmp_path, monkeypatch, cli_runner):
    """A reopen that lifted no hold never builds the matcher.

    The column was rejected, never held: the reopen has no hold
    to lift and no tag to check, so the bad matcher is never
    built: exit 0.
    """
    from store_harness import SqliteStore

    from dataprune.core.recommendations import DecisionAction

    class _BadMatcher:
        adapter_api_version = 1

        def __init__(self, table_name="", **kwargs):
            self.table_name = table_name

        def get_all_columns(self, table):
            return [SchemaColumn(name="c_dead", kind=Known("native"))]

        def get_column_usage(self, table, window_days):
            return []

        @classmethod
        def keep_alive_tag_matcher(cls, options=None, for_removal=False):
            return True  # non-callable

    monkeypatch.setitem(ADAPTER_REGISTRY, "plugbad", _BadMatcher)
    monkeypatch.chdir(tmp_path)
    _proposing_store = SqliteStore(str(tmp_path / "rec.db"))
    _proposing_store.propose("plugbad", "t1", "c_dead", schema_fingerprint="fp", run_id="run1")
    _proposing_store.close()
    rejected = cli_runner.invoke(
        cli,
        [
            "reject",
            "--adapter",
            "plugbad",
            "--table",
            "t1",
            "--column",
            "c_dead",
            "--reason",
            "no",
            "--store",
            "rec.db",
        ],
    )
    assert rejected.exit_code == 0, rejected.output
    reopened = cli_runner.invoke(
        cli,
        [
            "reopen",
            "--adapter",
            "plugbad",
            "--table",
            "t1",
            "--column",
            "c_dead",
            "--reason",
            "hold ended",
            "--store",
            "rec.db",
        ],
    )
    assert reopened.exit_code == 0, reopened.output
    assert "Traceback" not in reopened.stdout and "Traceback" not in reopened.stderr
    assert "keep_alive_tag_matcher" not in reopened.stdout
    store = SqliteStore(str(tmp_path / "rec.db"))
    try:
        actions = [e.action for e in store.events("plugbad", "t1", "c_dead")]
        assert DecisionAction.REOPEN in actions
    finally:
        store.close()


def test_bad_matcher_reopen_with_expired_dropped_hold_needs_no_matcher(
    tmp_path, monkeypatch, cli_runner
):
    """A reopen whose dropped hold had already expired never builds the matcher.

    The hold lapsed before the reopen, so it no longer stands: the
    reopen has no lifted hold to confirm and no tag to check, so
    the bad matcher is never built: exit 0, no lifted note.
    """
    import sqlite3

    from store_harness import SqliteStore

    from dataprune.core.recommendations import DecisionAction

    class _BadMatcher:
        adapter_api_version = 1

        def __init__(self, table_name="", **kwargs):
            self.table_name = table_name

        def get_all_columns(self, table):
            return [SchemaColumn(name="c_dead", kind=Known("native"))]

        def get_column_usage(self, table, window_days):
            return []

        @classmethod
        def keep_alive_tag_matcher(cls, options=None, for_removal=False):
            return True  # non-callable

    monkeypatch.setitem(ADAPTER_REGISTRY, "plugbad", _BadMatcher)
    monkeypatch.chdir(tmp_path)
    _proposing_store = SqliteStore(str(tmp_path / "rec.db"))
    _proposing_store.propose("plugbad", "t1", "c_dead", schema_fingerprint="fp", run_id="run1")
    _proposing_store.close()
    added = cli_runner.invoke(
        cli,
        [
            "hold",
            "add",
            "--store",
            "rec.db",
            "--adapter",
            "plugbad",
            "--table",
            "t1",
            "--column",
            "c_dead",
            "--reason",
            "hold",
            "--expires-at",
            "2099-01-01",
        ],
    )
    assert added.exit_code == 0, added.output
    # Time-travel: the hold lapses after it landed.
    conn = sqlite3.connect(str(tmp_path / "rec.db"))
    try:
        conn.execute("UPDATE decision_events SET expires_at='2020-01-01' WHERE action='keep_alive'")
        conn.commit()
    finally:
        conn.close()
    reopened = cli_runner.invoke(
        cli,
        [
            "reopen",
            "--adapter",
            "plugbad",
            "--table",
            "t1",
            "--column",
            "c_dead",
            "--reason",
            "hold ended",
            "--store",
            "rec.db",
        ],
    )
    assert reopened.exit_code == 0, reopened.output
    assert "Traceback" not in reopened.stdout and "Traceback" not in reopened.stderr
    assert "keep_alive_tag_matcher" not in reopened.stdout
    assert "Reopen lifted hold" not in reopened.stdout
    store = SqliteStore(str(tmp_path / "rec.db"))
    try:
        actions = [e.action for e in store.events("plugbad", "t1", "c_dead")]
        assert DecisionAction.REOPEN in actions
    finally:
        store.close()


def test_coerce_tag_table_reads_non_str_as_no_spelling():
    """A non-str hook result names no canonical tag table."""
    from dataprune.adapters._accessors import _coerce_tag_table

    assert _coerce_tag_table("dbt", "orders") == "orders"
    assert _coerce_tag_table("dbt", None) is None
    assert _coerce_tag_table("dbt", 123) is None
