# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""`evidence` reuses the newest clean scan instead of re-scanning.

This layer has no overlays: any human decision newer than the scan,
or an expired hold, falls back to a fresh scan.
"""

from __future__ import annotations

import importlib
import json
import os
import re
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
import snowflake_semantic_fake
from outcomes import assert_ok, assert_refused
from store_harness import SqliteStore

import dataprune
import dataprune.cli.app as cli_module
from dataprune import __version__
from dataprune.adapters import ADAPTER_REGISTRY
from dataprune.adapters.snowflake import SnowflakeAdapter
from dataprune.cli.app import cli, open_sqlite_services
from dataprune.cli.commands.evidence import (
    _newer_human_decision_note,
    _parse_max_age,
    _reuse_refusal_note,
)
from dataprune.core.config import DataPruneConfig
from dataprune.core.evidence import (
    format_reuse_footer,
    format_reuse_header,
    format_reuse_sources,
    generate_markdown_report,
    pipeline_result_from_record,
)
from dataprune.core.evidence_overlay import apply_live_store_overlays
from dataprune.core.keep_alive.holds import canonical_table_for_adapter
from dataprune.core.models import (
    ColumnMetadata,
    DataSourceFailure,
    EvidenceCard,
    FunnelStage,
    GuardCheckDetail,
    KeptOnRequestColumn,
    PipelineResult,
    Verdict,
)
from dataprune.core.pipeline import DataPrunePipeline
from dataprune.core.recommendations import (
    DecisionAction,
    DecisionEvent,
    DecisionOrigin,
    Recommendation,
    RecommendationState,
)
from dataprune.core.runs import RunRecord, compute_evidence_fingerprint, evidence_config_values
from dataprune.services.runs import ReuseExpectations
from dataprune.storage.contracts import StoreBusyError, StoreUnavailableError

CONFIG = """\
adapter: {type: duckdb}
table: synthetic_wide_table
circuit_breaker:
  enabled: true
  max_prune_fraction: 0.5
store:
  path: dataprune.db
"""

FAKE_CONFIG = """\
adapter: {type: fakeadapter}
table: t1
store:
  path: dataprune.db
"""

MAX_AGE = timedelta(hours=24)


def _write(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")


def _scan(tmp_path: Path, monkeypatch, cli_runner) -> dict:
    monkeypatch.chdir(tmp_path)
    _write(tmp_path / "dataprune.yml", CONFIG)
    out = cli_runner.invoke(cli, ["scan", "--no-notify"])
    assert out.exit_code == 0, out.output
    store = SqliteStore(tmp_path / "dataprune.db", read_only=True)
    try:
        stored = store.latest_run("duckdb", "synthetic_wide_table")
    finally:
        store.close()
    assert stored is not None
    return stored.record.to_dict()


def _card(name: str = "col_a", verdict: Verdict = Verdict.PRUNE) -> EvidenceCard:
    return EvidenceCard(
        column=ColumnMetadata(
            name=name,
            table="t1",
            query_count=0,
            created_date="2020-01-01",
            data_type="VARCHAR",
            column_kind="native",
        ),
        verdict=verdict,
        checks=[
            GuardCheckDetail(
                guard="keep_alive",
                passed=True,
                reason="no keep-alive tag",
                metadata={"evaluated": True},
            ),
            GuardCheckDetail(
                guard="usage",
                passed=True,
                reason="0 queries in the last 30 days",
                metadata={"evaluated": True},
            ),
        ],
        downstream_consumers=[],
        owner_team="team-alpha",
    )


def _fake_result(**overrides) -> PipelineResult:
    values: dict = {
        "table": "t1",
        "total_columns": 1,
        "funnel": [FunnelStage(name="discovered", count=1, columns=["col_a"])],
        "evidence_cards": [_card()],
        "prunable": ["col_a"],
        "kept": [],
        "needs_review": [],
    }
    values.update(overrides)
    return PipelineResult(**values)


def _fake_fingerprint() -> str:
    cfg = DataPruneConfig(adapter={"type": "fakeadapter"}, table="t1")
    return compute_evidence_fingerprint(
        adapter="fakeadapter",
        table="t1",
        adapter_options={},
        config_values=evidence_config_values(cfg.to_dict()),
    )


def _write_fake_record(
    tmp_path: Path, recorded_at: str | None = None, *, save_evidence: bool = True, **overrides
) -> RunRecord:
    kwargs: dict = {
        "run_id": "run-fake-1",
        "adapter": "fakeadapter",
        "evidence_fingerprint": _fake_fingerprint(),
    }
    if recorded_at is not None:
        kwargs["recorded_at"] = recorded_at
    rec = RunRecord.from_result(_fake_result(), **kwargs)
    for key, value in overrides.items():
        setattr(rec, key, value)
    store = SqliteStore(tmp_path / "dataprune.db")
    try:
        stored = store.record_run(rec)
        if save_evidence:
            store.save_evidence(stored)
    finally:
        store.close()
    return rec


class _ExplodingAdapter:
    """Fails if constructed or built via a class-level factory: reuse must not build it."""

    def __init__(self, *args, **kwargs):
        raise AssertionError("adapter must not be constructed in reuse mode")

    @classmethod
    def from_options(cls, options, table_name=""):
        raise AssertionError("adapter must not be built via from_options in reuse mode")

    @classmethod
    def from_cli(cls, table_name=""):
        raise AssertionError("adapter must not be built via from_cli in reuse mode")

    @classmethod
    def canonical_table_offline(cls, table, options):
        return table

    # No lineage_guard_default attribute: the default (False, None) applies.


@pytest.fixture
def _fake_adapter(monkeypatch):
    monkeypatch.setitem(ADAPTER_REGISTRY, "fakeadapter", _ExplodingAdapter)
    yield


def _fake_evidence_args() -> list[str]:
    return ["evidence", "--table", "t1", "--adapter", "fakeadapter"]


def _find_from_store(tmp_path: Path, **overrides):
    kwargs = _find_kwargs(**overrides)
    cfg = kwargs["cfg"]
    store_path = kwargs["store_path"]
    table = kwargs["table"]
    adapter_name = kwargs["adapter_name"]
    options = kwargs["adapter_options"]
    hook_options = kwargs.get("hook_options")
    try:
        canonical = canonical_table_for_adapter(
            adapter_name, table, hook_options if hook_options is not None else options
        )
    except Exception:
        canonical = table
    services = open_sqlite_services(store_path, read_only=True)
    try:
        try:
            decision = services.runs.latest_reusable(
                adapter_name,
                {table, canonical},
                expect=ReuseExpectations(
                    dataprune_version=__version__,
                    adapter_options=options,
                    config_values=evidence_config_values(cfg.to_dict()),
                    max_age=kwargs["max_age"],
                ),
            )
        except StoreBusyError:
            return (
                None,
                None,
                (
                    "evidence: store is busy "
                    "(another DataPrune process is writing to it) — running a fresh scan"
                ),
            )
        except StoreUnavailableError as exc:
            return (
                None,
                None,
                (f"evidence: store {store_path} could not be read ({exc}) — running a fresh scan"),
            )
    finally:
        services.close()
    if decision.refusal is not None:
        return (
            None,
            None,
            _reuse_refusal_note(
                decision.refusal,
                table=table,
                adapter_name=adapter_name,
                store_path=store_path,
                max_age_raw=kwargs["max_age_raw"],
            ),
        )
    assert decision.run is not None and decision.evidence is not None
    return decision.run.record, decision.evidence.payload, ""


def _find_kwargs(**overrides):
    kwargs: dict = {
        "table": "t1",
        "adapter_name": "fakeadapter",
        "adapter_options": {},
        "cfg": DataPruneConfig(adapter={"type": "fakeadapter"}, table="t1"),
        "store_path": None,
        "max_age": MAX_AGE,
        "max_age_raw": "24h",
    }
    kwargs.update(overrides)
    return kwargs


_BUILTIN_ADAPTER_MODULES = (
    "dataprune.adapters.duckdb_adapter",
    "dataprune.adapters.dbt_adapter",
    "dataprune.adapters.snowflake",
    "dataprune.adapters.databricks",
)


def _builtin_adapter_module_names() -> list[str]:
    """Loaded module names belonging to a built-in adapter package."""
    return [
        name
        for name in sys.modules
        if name in _BUILTIN_ADAPTER_MODULES
        or name.startswith("dataprune.adapters.snowflake.")
        or name.startswith("dataprune.adapters.databricks.")
    ]


@pytest.fixture
def _reimported_builtin_copies():
    """Evict and re-import the built-in adapter modules, leaving the re-imported copies behind.

    Registry priming evicts the built-in modules from ``sys.modules``
    and re-imports them, then restores the originals without touching
    the parent package attributes, so a second copy stays reachable
    through the parent. Recreate that state before the clock is
    pinned, so a pin covering only ``sys.modules`` fails whatever ran
    before. Teardown restores both ``sys.modules`` and the parent
    attributes.
    """
    for name in _BUILTIN_ADAPTER_MODULES:
        importlib.import_module(name)
    names = _builtin_adapter_module_names()
    saved_modules = {name: sys.modules[name] for name in names}
    saved_parents: dict[str, tuple] = {}
    for name in names:
        parent_name, _, leaf = name.rpartition(".")
        parent = sys.modules.get(parent_name)
        if parent is None:
            continue
        parent_vars = vars(parent)
        saved_parents[name] = (parent, leaf, parent_vars.get(leaf), leaf in parent_vars)
    for name in names:
        del sys.modules[name]
    for name in _BUILTIN_ADAPTER_MODULES:
        importlib.import_module(name)
    for name in _builtin_adapter_module_names():
        del sys.modules[name]
    sys.modules.update(saved_modules)
    yield
    for name in _builtin_adapter_module_names():
        del sys.modules[name]
    sys.modules.update(saved_modules)
    for _name, (parent, leaf, value, present) in saved_parents.items():
        if present:
            setattr(parent, leaf, value)
        else:
            vars(parent).pop(leaf, None)


@pytest.fixture
def _local_date_differs_from_utc(frozen_clock, monkeypatch: pytest.MonkeyPatch):
    """Shift the process timezone so the local date differs from the pinned UTC date.

    The pinned instant is read in UTC, so a runner in UTC sees the same
    local and UTC dates and a module reading the real local clock
    passes by luck. Picking the offset from the pinned hour keeps the
    local date on the other side of midnight at any hour: UTC-12 when
    the pinned hour is before noon, UTC+14 after it. Restores the
    previous timezone, calling tzset again, on teardown.
    """
    if not hasattr(time, "tzset"):
        pytest.skip("shifting the local date needs tzset")
    zone = "Etc/GMT+12" if frozen_clock.hour < 12 else "Etc/GMT-14"
    previous = os.environ.get("TZ")
    monkeypatch.setenv("TZ", zone)
    time.tzset()
    yield
    if previous is None:
        os.environ.pop("TZ", None)
    else:
        os.environ["TZ"] = previous
    time.tzset()


def test_frozen_clock_pins_product_date(
    _reimported_builtin_copies, frozen_clock, _local_date_differs_from_utc
) -> None:
    """The pin covers the modules that anchor and render ages, in any timezone.

    If a module ever reads the clock through a binding this walk
    misses, the midnight flake returns; this test fails first. The
    shifted timezone keeps the local date off the pinned UTC date, so
    a module reading the real clock fails here instead of only on
    runners west of UTC in the evening. A ``GuardContext`` built here
    reads the pinned date through the guards module's binding, so a
    default that captured the real clock at class definition fails
    here too.
    """
    import dataprune.adapters.duckdb_adapter as duckdb_mod
    import dataprune.core.models as models_mod
    from dataprune.core.guards.base import GuardContext

    assert duckdb_mod.date.today() == frozen_clock.date()
    assert models_mod.date.today() == frozen_clock.date()
    assert models_mod.datetime.now(UTC) == frozen_clock
    assert GuardContext().today == frozen_clock.date()
    assert GuardContext().now == frozen_clock


@pytest.mark.parametrize(
    "module_name",
    [
        "dataprune.adapters.duckdb_adapter",
        "dataprune.adapters.dbt_adapter",
        "dataprune.adapters.snowflake",
        "dataprune.core.clock",
        "dataprune.core.evidence",
        "dataprune.core.expiry",
        "dataprune.core.guards.base",
        "dataprune.core.guards.keep_alive",
        "dataprune.core.guards.recency",
        "dataprune.core.models",
        "dataprune.core.pipeline",
        "dataprune.core.recommendations",
        "dataprune.cli.commands.evidence",
    ],
)
def test_frozen_clock_pins_each_clock_reading_module(
    _reimported_builtin_copies, frozen_clock, _local_date_differs_from_utc, module_name: str
) -> None:
    """Every module that reads the clock sees the pinned instant.

    A module imported only after the fixture's walk keeps the real
    clock bindings, so importing it here, after the pin, and finding
    the pinned date proves the fixture covered it first. Both copies
    of a module are checked: a copy evicted from ``sys.modules`` and
    re-imported can stay reachable as an attribute of its parent
    package, and that copy keeps the real bindings unless the walk
    covered it too.
    """

    def _copies(name: str) -> list:
        module = importlib.import_module(name)
        copies = [module]
        parent_name, _, leaf = name.rpartition(".")
        if parent_name:
            parent = importlib.import_module(parent_name)
            attr = vars(parent).get(leaf)
            if attr is not None and attr is not module and getattr(attr, "__name__", None) == name:
                copies.append(attr)
        return copies

    for module in _copies(module_name):
        if hasattr(module, "date"):
            assert module.date.today() == frozen_clock.date()
        if hasattr(module, "datetime"):
            assert module.datetime.now(UTC) == frozen_clock


def test_frozen_clock_keeps_isinstance_true(frozen_clock) -> None:
    """The pin must not change isinstance results for real values.

    The fixture swaps in subclasses, so a plain subclass would make
    ``isinstance`` return False for real date values (a parent is not
    an instance of its subclass). Real parsed values and values from
    the frozen clock stay instances of the patched bindings.
    """
    import dataprune.adapters.duckdb_adapter as duckdb_mod
    import dataprune.core.models as models_mod

    assert isinstance(duckdb_mod.date.today(), duckdb_mod.date)
    assert isinstance(duckdb_mod.date.fromisoformat("2020-01-01"), duckdb_mod.date)
    assert isinstance(models_mod.datetime.now(UTC), models_mod.datetime)
    assert isinstance(
        models_mod.datetime.fromisoformat("2020-01-01T00:00:00+00:00"), models_mod.datetime
    )
    assert issubclass(models_mod.datetime, models_mod.date)


def test_reuse_header_on_terminal_skips_stderr_copy(tmp_path: Path, monkeypatch, cli_runner):
    """On a terminal the reuse header shows once (stdout); the stderr copy is piped-only."""
    import dataprune.cli.commands.evidence as evidence_mod

    _scan(tmp_path, monkeypatch, cli_runner)
    monkeypatch.setattr(evidence_mod, "_both_streams_are_terminals", lambda: True)
    reuse = cli_runner.invoke(cli, ["evidence", "--table", "synthetic_wide_table"])
    assert reuse.exit_code == 0, reuse.output
    assert "Reused evidence from scan" in reuse.stdout
    assert "Reused evidence from scan" not in reuse.stderr


def test_both_streams_are_terminals_checks_both(monkeypatch):
    """The stderr copy is skipped only when BOTH streams are terminals."""
    import sys

    import dataprune.cli.commands.evidence as evidence_mod

    class _TTY:
        def isatty(self):
            return True

    class _Pipe:
        def isatty(self):
            return False

    monkeypatch.setattr(sys, "stdout", _TTY())
    monkeypatch.setattr(sys, "stderr", _TTY())
    assert evidence_mod._both_streams_are_terminals() is True
    monkeypatch.setattr(sys, "stderr", _Pipe())
    assert evidence_mod._both_streams_are_terminals() is False
    monkeypatch.setattr(sys, "stdout", _Pipe())
    monkeypatch.setattr(sys, "stderr", _TTY())
    assert evidence_mod._both_streams_are_terminals() is False


def test_reuse_header_and_tail_match_fresh(tmp_path: Path, monkeypatch, cli_runner, frozen_clock):
    record = _scan(tmp_path, monkeypatch, cli_runner)
    fresh = cli_runner.invoke(cli, ["evidence", "--table", "synthetic_wide_table", "--fresh"])
    assert fresh.exit_code == 0, fresh.output
    reuse = cli_runner.invoke(cli, ["evidence", "--table", "synthetic_wide_table"])
    assert reuse.exit_code == 0, reuse.output
    assert "DataPrune scan" not in reuse.stdout
    assert "running a fresh scan" not in reuse.stderr
    stamp = record["recorded_at"].split(".")[0] + "+00:00"
    assert re.search(
        rf"Reused evidence from scan {record['run_id']} at {re.escape(stamp)} "
        r"\((.+ ago|just now)\) — stored evidence, not a fresh scan\.",
        reuse.stdout,
    )
    # The header also goes to stderr, and the output names the stores read.
    assert "Reused evidence from scan" in reuse.stderr
    # Header plus footer: the footer is the second "Reused evidence" line.
    assert sum(1 for line in reuse.stdout.splitlines() if line.startswith("Reused evidence")) == 2
    assert "Store: dataprune.db" in reuse.stdout
    assert "SYNTHETIC demo data" in reuse.stdout
    assert "--no-notify — skipping notifications" not in fresh.stdout
    fresh_tail = fresh.stdout.split("DataPrune Scan Results", 1)[1]
    reuse_tail = reuse.stdout.split("DataPrune Scan Results", 1)[1]
    reuse_tail = "\n".join(
        line for line in reuse_tail.splitlines() if not line.startswith("Reused evidence")
    )
    assert reuse_tail.rstrip("\n") == fresh_tail.rstrip("\n")


def test_reuse_column_card_matches_fresh(tmp_path: Path, monkeypatch, cli_runner, frozen_clock):
    record = _scan(tmp_path, monkeypatch, cli_runner)
    column = record["prunable"][0]
    fresh = cli_runner.invoke(
        cli, ["evidence", "--table", "synthetic_wide_table", "--fresh", "--column", column]
    )
    assert fresh.exit_code == 0, fresh.output
    reuse = cli_runner.invoke(
        cli, ["evidence", "--table", "synthetic_wide_table", "--column", column]
    )
    assert reuse.exit_code == 0, reuse.output
    assert "--no-notify — skipping notifications" not in fresh.stdout
    fresh_card = fresh.stdout.split("Evidence Card", 1)[1]
    reuse_card = reuse.stdout.split("Evidence Card", 1)[1]
    reuse_card = "\n".join(
        line for line in reuse_card.splitlines() if not line.startswith("Reused evidence")
    )
    assert fresh_card.rstrip("\n") == reuse_card.rstrip("\n")


def test_reuse_uses_no_adapter_construction(tmp_path: Path, monkeypatch, cli_runner, _fake_adapter):
    monkeypatch.chdir(tmp_path)
    _write(tmp_path / "dataprune.yml", FAKE_CONFIG)
    _write_fake_record(tmp_path)
    out = cli_runner.invoke(cli, [*_fake_evidence_args(), "--column", "col_a"])
    assert out.exit_code == 0, out.output
    assert "Reused evidence from scan run-fake-1" in out.stdout
    assert "col_a (prune)" in out.stdout


def test_fresh_always_scans(tmp_path: Path, monkeypatch, cli_runner):
    _scan(tmp_path, monkeypatch, cli_runner)
    out = cli_runner.invoke(cli, ["evidence", "--table", "synthetic_wide_table", "--fresh"])
    assert out.exit_code == 0, out.output
    assert "Reused evidence" not in out.stdout
    assert "DataPrune scan" in out.stdout


def test_fallback_no_store_configured(tmp_path: Path, monkeypatch, cli_runner):
    monkeypatch.chdir(tmp_path)
    _write(
        tmp_path / "dataprune.yml",
        "adapter: {type: duckdb}\ntable: synthetic_wide_table\n"
        "circuit_breaker:\n  enabled: true\n  max_prune_fraction: 0.5\n",
    )
    out = cli_runner.invoke(cli, ["evidence", "--table", "synthetic_wide_table"])
    assert out.exit_code == 0, out.output
    assert "no store configured" in out.stderr
    assert "DataPrune scan" in out.stdout


def test_fallback_store_not_found(tmp_path: Path, monkeypatch, cli_runner):
    monkeypatch.chdir(tmp_path)
    _write(tmp_path / "dataprune.yml", CONFIG)
    out = cli_runner.invoke(
        cli, ["evidence", "--table", "synthetic_wide_table", "--store", "missing.db"]
    )
    assert out.exit_code == 0, out.output
    assert "store missing.db not found" in out.stderr
    assert "DataPrune scan" in out.stdout


def test_fallback_no_record_for_table(tmp_path: Path, monkeypatch, cli_runner):
    _scan(tmp_path, monkeypatch, cli_runner)
    out = cli_runner.invoke(cli, ["evidence", "--table", "other_table"])
    assert out.exit_code == 0, out.output
    assert "no stored run for table 'other_table'" in out.stderr
    assert "DataPrune scan" in out.stdout


_CONFIG_OVERRIDES = [
    ("", "usage_guard:\n  max_queries: 2\n  window_days: 7\n", "usage window"),
    ("", "usage_guard:\n  max_queries: 5\n  window_days: 30\n", "max queries"),
    ("", "recency_guard:\n  min_age_days: 30\n", "min age"),
    ("", "lineage_guard:\n  enabled: true\n", "lineage enabled"),
    (
        "max_prune_fraction: 0.5",
        "max_prune_fraction: 0.2",
        "breaker threshold",
    ),
    (
        "enabled: true\n  max_prune_fraction: 0.5",
        "enabled: false\n  max_prune_fraction: 0.5",
        "breaker enabled",
    ),
    ("", "pii_guard:\n  enabled: false\n", "pii enabled"),
    ("", "critical_guard:\n  protected_columns: [user_id]\n", "critical list"),
    ("", "keep_alive_guard:\n  enabled: false\n", "keep-alive enabled"),
    ("", "cleanup_list_guard:\n  enabled: true\n", "cleanup_list enabled"),
    ("", "column_kind_guard:\n  enabled: false\n", "column-kind enabled"),
]


@pytest.mark.parametrize("old,new,_label", _CONFIG_OVERRIDES)
def test_fallback_config_mismatch(
    tmp_path: Path, monkeypatch, cli_runner, old: str, new: str, _label: str
):
    _scan(tmp_path, monkeypatch, cli_runner)
    _write(
        tmp_path / "dataprune.yml",
        CONFIG.replace(old, new, 1) if old else CONFIG + new,
    )
    out = cli_runner.invoke(cli, ["evidence", "--table", "synthetic_wide_table"])
    # The fallback fresh scan may halt (exit 4) under the changed config;
    # the point is it re-scans instead of reusing.
    assert out.exit_code in (0, 4), out.output
    assert "does not match the current adapter, config, and adapter options" in out.stderr
    assert "DataPrune scan" in out.stdout


def test_fallback_adapter_mismatch(tmp_path: Path, monkeypatch, cli_runner):
    _scan(tmp_path, monkeypatch, cli_runner)
    out = cli_runner.invoke(
        cli, ["evidence", "--table", "synthetic_wide_table", "--adapter", "nosuch"]
    )
    assert out.exit_code == 2, out.output
    assert "no stored run for table 'synthetic_wide_table' (adapter 'nosuch')" in out.stderr
    assert "Unknown adapter" in out.stderr


def test_fallback_adapter_option_mismatch(tmp_path: Path, monkeypatch, _fake_adapter):
    monkeypatch.chdir(tmp_path)
    _write(tmp_path / "dataprune.yml", FAKE_CONFIG)
    _write_fake_record(tmp_path)
    cfg = DataPruneConfig(adapter={"type": "fakeadapter"}, table="t1")
    rec, _payload, _note = _find_from_store(
        tmp_path, cfg=cfg, store_path=str(tmp_path / "dataprune.db")
    )
    assert rec is not None
    rec, _payload, note = _find_from_store(
        tmp_path,
        cfg=cfg,
        store_path=str(tmp_path / "dataprune.db"),
        adapter_options={"manifest": "other.json"},
    )
    assert rec is None
    assert "does not match" in note


def test_fallback_max_prune_flag_mismatch(tmp_path: Path, monkeypatch, cli_runner):
    _scan(tmp_path, monkeypatch, cli_runner)
    out = cli_runner.invoke(
        cli,
        ["evidence", "--table", "synthetic_wide_table", "--max-prune-fraction", "0.2"],
    )
    # The fallback fresh scan halts at the 0.2 breaker threshold.
    assert out.exit_code == 4, out.output
    assert "does not match" in out.stderr
    assert "Scan halted" in out.stderr


def test_fallback_older_record_version(tmp_path: Path, monkeypatch, cli_runner, _fake_adapter):
    monkeypatch.chdir(tmp_path)
    _write(tmp_path / "dataprune.yml", FAKE_CONFIG)
    # An older-version run has no evidence payload to save; its run row
    # alone must trip the version check.
    _write_fake_record(
        tmp_path,
        record_version=0,
        evidence_fingerprint=None,
        save_evidence=False,
    )
    out = cli_runner.invoke(cli, _fake_evidence_args())
    assert out.exit_code == 1, out.output
    assert "older record version" in out.stderr


def test_newer_record_version_refuses_without_fallback(
    tmp_path: Path, monkeypatch, cli_runner, _fake_adapter
):
    """A newer record refuses with an upgrade line instead of a fresh scan."""
    monkeypatch.chdir(tmp_path)
    _write(tmp_path / "dataprune.yml", FAKE_CONFIG)
    _write_fake_record(tmp_path, record_version=99, save_evidence=False)
    out = cli_runner.invoke(cli, _fake_evidence_args())
    assert out.exit_code == 1, out.output
    assert "written by a newer DataPrune" in out.stderr
    assert "upgrade" in out.stderr
    assert "corrupt" not in out.stderr.replace("not corrupt", "")
    assert "running a fresh scan" not in out.stderr


def test_fallback_crash_latest(tmp_path: Path, monkeypatch, cli_runner):
    _scan(tmp_path, monkeypatch, cli_runner)
    crash = RunRecord.from_failure(
        table="synthetic_wide_table",
        adapter="duckdb",
        run_id="run-crash",
        error="Boom: fail",
        failed_stage="validate",
    )
    store = SqliteStore(tmp_path / "dataprune.db")
    try:
        store.record_run(crash)
    finally:
        store.close()
    out = cli_runner.invoke(cli, ["evidence", "--table", "synthetic_wide_table"])
    assert out.exit_code == 0, out.output
    assert "run-crash" in out.stderr
    assert "crashed during validate: Boom: fail" in out.stderr
    assert "DataPrune scan" in out.stdout


def test_latest_only_newer_mismatch_falls_back(tmp_path: Path, monkeypatch, cli_runner):
    _scan(tmp_path, monkeypatch, cli_runner)
    # A newer scan with different settings that still completes cleanly
    # (column_kind is NOT APPLICABLE on the demo adapter, so the
    # outcome is unchanged but the fingerprint differs).
    _write(tmp_path / "dataprune.yml", CONFIG + "column_kind_guard:\n  enabled: false\n")
    second = cli_runner.invoke(cli, ["scan", "--no-notify"])
    assert second.exit_code == 0, second.output
    _write(tmp_path / "dataprune.yml", CONFIG)
    out = cli_runner.invoke(cli, ["evidence", "--table", "synthetic_wide_table"])
    assert out.exit_code == 0, out.output
    assert "does not match" in out.stderr
    assert "DataPrune scan" in out.stdout


def test_newest_two_scans_reuses_newest(tmp_path: Path, monkeypatch, cli_runner):
    first = _scan(tmp_path, monkeypatch, cli_runner)
    second = _scan(tmp_path, monkeypatch, cli_runner)
    assert second["run_id"] != first["run_id"]
    out = cli_runner.invoke(cli, ["evidence", "--table", "synthetic_wide_table"])
    assert out.exit_code == 0, out.output
    assert f"Reused evidence from scan {second['run_id']}" in out.stdout
    assert f"Reused evidence from scan {first['run_id']}" not in out.stdout


def test_fallback_halted_latest(tmp_path: Path, monkeypatch, cli_runner):
    monkeypatch.chdir(tmp_path)
    _write(
        tmp_path / "dataprune.yml",
        CONFIG.replace("max_prune_fraction: 0.5", "max_prune_fraction: 0.001"),
    )
    scanned = cli_runner.invoke(cli, ["scan", "--no-notify"])
    assert scanned.exit_code == 4, scanned.output
    out = cli_runner.invoke(cli, ["evidence", "--table", "synthetic_wide_table"])
    assert out.exit_code == 4, out.output
    assert "halted" in out.stderr
    assert "Scan halted" in out.stderr


def test_fallback_data_source_failure_latest(tmp_path: Path, monkeypatch, _fake_adapter):
    monkeypatch.chdir(tmp_path)
    _write(tmp_path / "dataprune.yml", FAKE_CONFIG)
    rec = RunRecord.from_result(
        _fake_result(
            data_source_failures=[
                DataSourceFailure(
                    check="usage",
                    table="t1",
                    columns=["col_a"],
                    cause="boom",
                    column_count=1,
                    cause_count=1,
                )
            ]
        ),
        run_id="run-failed",
        adapter="fakeadapter",
        evidence_fingerprint=_fake_fingerprint(),
    )
    store = SqliteStore(tmp_path / "dataprune.db")
    try:
        store.record_run(rec)
    finally:
        store.close()
    found, _payload, note = _find_from_store(tmp_path, store_path=str(tmp_path / "dataprune.db"))
    assert found is None
    assert "has data-source failures (usage)" in note


def test_reuse_leaves_stores_byte_identical(tmp_path: Path, monkeypatch, cli_runner):
    _scan(tmp_path, monkeypatch, cli_runner)
    store = tmp_path / "dataprune.db"
    store_bytes = store.read_bytes()
    out = cli_runner.invoke(cli, ["evidence", "--table", "synthetic_wide_table"])
    assert out.exit_code == 0, out.output
    assert "Reused evidence" in out.stdout
    assert store.read_bytes() == store_bytes


def test_reuse_sources_home_relative(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    assert format_reuse_sources(str(tmp_path / "dataprune.db")) == (
        "Store: ~/dataprune.db. Use --fresh to rescan."
    )


def test_reuse_header_golden():
    rec = RunRecord.from_result(
        _fake_result(),
        run_id="run-golden",
        adapter="fakeadapter",
        recorded_at="2026-01-01T00:00:00+00:00",
    )
    header = format_reuse_header(rec, now=datetime(2026, 1, 1, 3, 12, tzinfo=UTC))
    assert header == (
        "Reused evidence from scan run-golden at 2026-01-01T00:00:00+00:00 "
        "(3h 12m ago) — stored evidence, not a fresh scan."
    )
    assert format_reuse_sources("dataprune.db") == ("Store: dataprune.db. Use --fresh to rescan.")
    assert format_reuse_sources(None) == ("Store: none. Use --fresh to rescan.")
    assert format_reuse_footer(rec, now=datetime(2026, 1, 1, 3, 12, tzinfo=UTC)) == (
        "Reused evidence from scan run-golden (3h 12m ago) — stored evidence, not a fresh scan."
    )
    # Microseconds never reach the header: seconds precision only.
    rec.recorded_at = "2026-01-01T00:00:00.493032+00:00"
    assert "493032" not in format_reuse_header(rec)


def test_reuse_exit_code_ignores_stored_notify_failure(
    tmp_path: Path, monkeypatch, cli_runner, _fake_adapter
):
    monkeypatch.chdir(tmp_path)
    _write(tmp_path / "dataprune.yml", FAKE_CONFIG)
    rec = RunRecord.from_result(
        _fake_result(),
        run_id="run-notify",
        adapter="fakeadapter",
        evidence_fingerprint=_fake_fingerprint(),
    )
    store = SqliteStore(tmp_path / "dataprune.db")
    try:
        stored = store.record_run(
            rec,
            notify_status="failed",
            notify_error="SMTP: refused",
            notify_owed=["a"],
        )
        store.save_evidence(stored)
    finally:
        store.close()
    out = cli_runner.invoke(cli, _fake_evidence_args())
    assert out.exit_code == 0, out.output


def test_reuse_column_missing_falls_back(tmp_path: Path, monkeypatch, cli_runner, _fake_adapter):
    monkeypatch.chdir(tmp_path)
    _write(tmp_path / "dataprune.yml", FAKE_CONFIG)
    _write_fake_record(tmp_path)
    out = cli_runner.invoke(cli, [*_fake_evidence_args(), "--column", "nope"])
    assert out.exit_code == 1, out.output
    assert "is not in the stored evidence" in out.stderr


def test_live_hold_overlays_stored_card():
    result = PipelineResult(
        table="t1",
        total_columns=2,
        funnel=[FunnelStage(name="discovered", count=2, columns=["col_a", "col_b"])],
        evidence_cards=[_card("col_a"), _card("col_b", Verdict.KEEP)],
        prunable=["col_a"],
        kept=["col_b"],
        needs_review=[],
    )
    event = DecisionEvent(
        recommendation_id="r1",
        actor="holder",
        recorded_at="2026-01-01T00:00:00+00:00",
        action=DecisionAction.KEEP_ALIVE,
        new_state=RecommendationState.REJECTED,
        reason="contract hold",
        expires_at="2999-01-01",
    )
    latest = {
        "col_a": Recommendation(
            id="r1",
            adapter="fakeadapter",
            table="t1",
            column="col_a",
            schema_fingerprint="fp",
            generation=1,
            state=RecommendationState.REJECTED,
            run_id="run-1",
            events=[event],
        )
    }
    assert apply_live_store_overlays(result, latest=latest) == 1
    flipped = result.evidence_cards[0]
    assert flipped.verdict == Verdict.KEEP
    assert flipped.checks[0].passed is False
    assert "contract hold" in flipped.checks[0].reason
    assert flipped.checks[0].metadata.get("final_decision") is True
    assert result.prunable == []
    assert result.kept == ["col_a", "col_b"]
    assert result.kept_on_request[0].name == "col_a"


def test_disabled_keep_alive_guard_ignores_live_hold():
    """A disabled keep-alive guard still would not apply the hold."""
    card = _card("col_a")
    card.checks[0].metadata["evaluated"] = False
    result = PipelineResult(
        table="t1",
        total_columns=1,
        funnel=[FunnelStage(name="discovered", count=1, columns=["col_a"])],
        evidence_cards=[card],
        prunable=["col_a"],
        kept=[],
        needs_review=[],
    )
    event = DecisionEvent(
        recommendation_id="r1",
        actor="holder",
        recorded_at="2026-01-01T00:00:00+00:00",
        action=DecisionAction.KEEP_ALIVE,
        new_state=RecommendationState.REJECTED,
        reason="contract hold",
        expires_at="2999-01-01",
    )
    latest = {
        "col_a": Recommendation(
            id="r1",
            adapter="fakeadapter",
            table="t1",
            column="col_a",
            schema_fingerprint="fp",
            generation=1,
            state=RecommendationState.REJECTED,
            run_id="run-1",
            events=[event],
        )
    }
    assert apply_live_store_overlays(result, latest=latest) == 0
    assert result.evidence_cards[0].verdict == Verdict.PRUNE


def test_live_hold_via_store_flips_prune_to_keep(tmp_path: Path, monkeypatch, cli_runner):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATAPRUNE_ACTOR", "holder")
    record = _scan(tmp_path, monkeypatch, cli_runner)
    column = record["prunable"][0]
    added = cli_runner.invoke(
        cli,
        [
            "hold",
            "add",
            "--table",
            "synthetic_wide_table",
            "--column",
            column,
            "--reason",
            "contract hold",
            "--expires-at",
            "2999-01-01",
            "--store",
            str(tmp_path / "dataprune.db"),
        ],
    )
    assert added.exit_code == 0, added.output
    out = cli_runner.invoke(
        cli, ["evidence", "--table", "synthetic_wide_table", "--column", column]
    )
    assert out.exit_code == 0, out.output
    assert f"{column} (keep)" in out.stdout
    assert "keep-alive decision" in out.stdout
    assert "live decisions changed 1 card(s)" in out.stderr


def test_live_rejection_overlays(tmp_path: Path, monkeypatch, cli_runner):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATAPRUNE_ACTOR", "reviewer")
    record = _scan(tmp_path, monkeypatch, cli_runner)
    column = record["prunable"][0]
    rejected = cli_runner.invoke(
        cli,
        [
            "reject",
            "--table",
            "synthetic_wide_table",
            "--column",
            column,
            "--reason",
            "not yet",
            "--store",
            str(tmp_path / "dataprune.db"),
        ],
    )
    assert rejected.exit_code == 0, rejected.output
    out = cli_runner.invoke(
        cli, ["evidence", "--table", "synthetic_wide_table", "--column", column]
    )
    assert out.exit_code == 0, out.output
    assert f"{column} (keep)" in out.stdout
    assert "rejected by reviewer: not yet" in out.stdout
    assert "live decisions changed 1 card(s)" in out.stderr


def test_other_decision_falls_back(tmp_path: Path, monkeypatch, cli_runner):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATAPRUNE_ACTOR", "approver")
    record = _scan(tmp_path, monkeypatch, cli_runner)
    column = record["prunable"][0]
    from store_harness import SqliteStore

    with SqliteStore(tmp_path / "dataprune.db") as store:
        store.decide(
            "duckdb",
            "synthetic_wide_table",
            column,
            actor="approver",
            action=DecisionAction.APPROVE,
            reason="looks good",
        )
    out = cli_runner.invoke(
        cli, ["evidence", "--table", "synthetic_wide_table", "--column", column]
    )
    assert out.exit_code == 0, out.output
    assert "approve decision by approver" in out.stderr
    assert "newer than scan" in out.stderr
    assert "DataPrune scan" in out.stdout
    assert "Reused evidence" not in out.stdout


def test_newer_decision_check_ignores_system_and_old_events():
    rec = RunRecord.from_result(
        _fake_result(),
        run_id="run-1",
        adapter="fakeadapter",
        recorded_at="2026-06-01T00:00:00+00:00",
    )
    system_event = DecisionEvent(
        recommendation_id="r1",
        actor="system",
        recorded_at="2026-06-02T00:00:00+00:00",
        action=DecisionAction.PROPOSE,
        new_state=RecommendationState.PROPOSED,
        reason="proposed by scan",
        origin=DecisionOrigin.SCAN,
    )
    old_approve = DecisionEvent(
        recommendation_id="r1",
        actor="approver",
        recorded_at="2026-05-01T00:00:00+00:00",
        action=DecisionAction.APPROVE,
        new_state=RecommendationState.APPROVED,
        reason="old",
    )
    latest = {
        "col_a": Recommendation(
            id="r1",
            adapter="fakeadapter",
            table="t1",
            column="col_a",
            schema_fingerprint="fp",
            generation=1,
            state=RecommendationState.PROPOSED,
            run_id="run-1",
            events=[system_event, old_approve],
        )
    }
    assert _newer_human_decision_note(latest, rec, {"col_a"}) is None
    new_approve = DecisionEvent(
        recommendation_id="r1",
        actor="approver",
        recorded_at="2026-06-02T00:00:00+00:00",
        action=DecisionAction.APPROVE,
        new_state=RecommendationState.APPROVED,
        reason="new",
    )
    latest["col_a"].events.append(new_approve)
    note = _newer_human_decision_note(latest, rec, {"col_a"})
    assert note is not None and "approve decision by approver" in note


def test_newer_decision_check_unparsable_record_timestamp_falls_back():
    """A stored scan with an unparsable recorded_at fails closed with a fresh scan."""
    rec = RunRecord.from_result(
        _fake_result(),
        run_id="run-1",
        adapter="fakeadapter",
        recorded_at="not-a-timestamp",
    )
    note = _newer_human_decision_note({}, rec, {"col_a"})
    assert note is not None and "unparsable recorded_at" in note


def test_newer_decision_check_unparsable_timestamp_falls_back():
    """A decision with an unparsable recorded_at is corrupt: fail closed, never reused."""
    rec = RunRecord.from_result(
        _fake_result(),
        run_id="run-1",
        adapter="fakeadapter",
        recorded_at="2026-06-01T00:00:00+00:00",
    )
    bad_event = DecisionEvent(
        recommendation_id="r1",
        actor="approver",
        recorded_at="not-a-timestamp",
        action=DecisionAction.APPROVE,
        new_state=RecommendationState.APPROVED,
        reason="unparsable",
    )
    latest = {
        "col_a": Recommendation(
            id="r1",
            adapter="fakeadapter",
            table="t1",
            column="col_a",
            schema_fingerprint="fp",
            generation=1,
            state=RecommendationState.PROPOSED,
            run_id="run-1",
            events=[bad_event],
        )
    }
    note = _newer_human_decision_note(latest, rec, {"col_a"})
    assert note is not None and "unparsable recorded_at" in note


def test_expired_hold_warns(tmp_path: Path, monkeypatch, cli_runner, _fake_adapter):
    monkeypatch.chdir(tmp_path)
    _write(tmp_path / "dataprune.yml", FAKE_CONFIG)
    card = _card("col_a", Verdict.KEEP)
    card.checks[0].passed = False
    card.checks[0].reason = "keep-alive tag present — permanently excluded"
    result = _fake_result(
        evidence_cards=[card],
        prunable=[],
        kept=["col_a"],
        kept_on_request=[
            KeptOnRequestColumn(name="col_a", source="keep-alive", expires_at="2020-01-01")
        ],
    )
    rec = RunRecord.from_result(
        result,
        run_id="run-expired",
        adapter="fakeadapter",
        evidence_fingerprint=_fake_fingerprint(),
    )
    store = SqliteStore(tmp_path / "dataprune.db")
    try:
        stored = store.record_run(rec)
        store.save_evidence(stored)
    finally:
        store.close()
    out = cli_runner.invoke(cli, _fake_evidence_args())
    assert out.exit_code == 0, out.output
    assert "stored holds expired for 1 column(s): col_a" in out.stderr


def test_newer_hold_or_rejection_does_not_fall_back():
    """Newer holds/rejections are overlaid, not fallbacks."""
    rec = RunRecord.from_result(
        _fake_result(),
        run_id="run-1",
        adapter="fakeadapter",
        recorded_at="2026-06-01T00:00:00+00:00",
    )
    hold = DecisionEvent(
        recommendation_id="r1",
        actor="holder",
        recorded_at="2026-06-02T00:00:00+00:00",
        action=DecisionAction.KEEP_ALIVE,
        new_state=RecommendationState.REJECTED,
        reason="hold",
    )
    reject = DecisionEvent(
        recommendation_id="r1",
        actor="reviewer",
        recorded_at="2026-06-02T00:00:00+00:00",
        action=DecisionAction.REJECT,
        new_state=RecommendationState.REJECTED,
        reason="no",
    )
    latest = {
        "col_a": Recommendation(
            id="r1",
            adapter="fakeadapter",
            table="t1",
            column="col_a",
            schema_fingerprint="fp",
            generation=1,
            state=RecommendationState.REJECTED,
            run_id="run-1",
            events=[hold, reject],
        )
    }
    assert _newer_human_decision_note(latest, rec, {"col_a"}) is None


def test_disabled_guard_hold_then_reject_flips_via_rejection(
    tmp_path: Path, monkeypatch, cli_runner
):
    """Hold + reject with keep-alive guard disabled: the rejection still keeps."""
    monkeypatch.chdir(tmp_path)
    _write(
        tmp_path / "dataprune.yml",
        "adapter: {type: duckdb}\ntable: synthetic_wide_table\n"
        "circuit_breaker:\n  enabled: true\n  max_prune_fraction: 0.5\n"
        "keep_alive_guard:\n  enabled: false\n"
        "store:\n  path: dataprune.db\n",
    )
    out = cli_runner.invoke(cli, ["scan", "--no-notify"])
    assert out.exit_code == 0, out.output
    store = SqliteStore(tmp_path / "dataprune.db", read_only=True)
    try:
        stored = store.latest_run("duckdb", "synthetic_wide_table")
    finally:
        store.close()
    assert stored is not None
    column = stored.record.prunable[0]

    with SqliteStore(tmp_path / "dataprune.db") as store:
        store.decide(
            "duckdb",
            "synthetic_wide_table",
            column,
            actor="holder",
            action=DecisionAction.KEEP_ALIVE,
            reason="contract hold",
        )
        store.decide(
            "duckdb",
            "synthetic_wide_table",
            column,
            actor="reviewer",
            action=DecisionAction.REJECT,
            reason="not yet",
        )
    out = cli_runner.invoke(
        cli, ["evidence", "--table", "synthetic_wide_table", "--column", column]
    )
    assert out.exit_code == 0, out.output
    assert f"{column} (keep)" in out.stdout
    assert "rejected by reviewer: not yet" in out.stdout
    assert "live decisions changed 1 card(s)" in out.stderr


def test_unflippable_hold_falls_through_to_rejection():
    """A hold the keep-alive check cannot apply still lets the rejection flip."""
    card = _card("col_a")
    card.checks[0].metadata["evaluated"] = False
    card.checks.append(
        GuardCheckDetail(
            guard="human_decision",
            passed=True,
            reason="no live rejection",
            metadata={"evaluated": True},
        )
    )
    result = _fake_result(evidence_cards=[card], prunable=["col_a"], kept=[])
    hold = DecisionEvent(
        recommendation_id="r1",
        actor="holder",
        recorded_at="2026-01-01T00:00:00+00:00",
        action=DecisionAction.KEEP_ALIVE,
        new_state=RecommendationState.REJECTED,
        reason="contract hold",
        expires_at="2999-01-01",
    )
    reject = DecisionEvent(
        recommendation_id="r1",
        actor="reviewer",
        recorded_at="2026-01-02T00:00:00+00:00",
        action=DecisionAction.REJECT,
        new_state=RecommendationState.REJECTED,
        reason="not yet",
        expires_at="2999-01-01",
    )
    latest = {
        "col_a": Recommendation(
            id="r1",
            adapter="fakeadapter",
            table="t1",
            column="col_a",
            schema_fingerprint="fp",
            generation=1,
            state=RecommendationState.REJECTED,
            run_id="run-1",
            events=[hold, reject],
        )
    }
    assert apply_live_store_overlays(result, latest=latest) == 1
    assert card.verdict == Verdict.KEEP
    assert "rejected by reviewer: not yet" in card.checks[-1].reason
    assert result.kept_on_request[0].source == "rejection"


def test_rejection_leaves_already_scheduled_alone():
    """A live rejection flips PRUNE/REVIEW only: scheduled columns stay."""
    reject = DecisionEvent(
        recommendation_id="r1",
        actor="reviewer",
        recorded_at="2026-01-01T00:00:00+00:00",
        action=DecisionAction.REJECT,
        new_state=RecommendationState.REJECTED,
        reason="not yet",
        expires_at="2999-01-01",
    )
    human_check = GuardCheckDetail(
        guard="human_decision",
        passed=True,
        reason="no live rejection",
        metadata={"evaluated": True},
    )
    prune_card = _card("col_a")
    prune_card.checks.append(human_check)
    scheduled_card = _card("col_b", Verdict.ALREADY_SCHEDULED)
    scheduled_card.checks.append(
        GuardCheckDetail(
            guard="human_decision",
            passed=True,
            reason="no live rejection",
            metadata={"evaluated": True},
        )
    )
    result = _fake_result(
        evidence_cards=[prune_card, scheduled_card],
        prunable=["col_a"],
        kept=[],
        needs_review=[],
        already_scheduled=["col_b"],
    )
    latest = {
        name: Recommendation(
            id="r1",
            adapter="fakeadapter",
            table="t1",
            column=name,
            schema_fingerprint="fp",
            generation=1,
            state=RecommendationState.REJECTED,
            run_id="run-1",
            events=[reject],
        )
        for name in ("col_a", "col_b")
    }
    assert apply_live_store_overlays(result, latest=latest) == 1
    assert prune_card.verdict == Verdict.KEEP
    assert scheduled_card.verdict == Verdict.ALREADY_SCHEDULED
    assert scheduled_card.checks[-1].passed is True
    assert result.already_scheduled == ["col_b"]
    assert [kept_on_request.name for kept_on_request in result.kept_on_request] == ["col_a"]


def test_max_age_fallback(tmp_path: Path, monkeypatch, cli_runner, _fake_adapter):
    monkeypatch.chdir(tmp_path)
    _write(tmp_path / "dataprune.yml", FAKE_CONFIG)
    _write_fake_record(tmp_path, recorded_at="2020-01-01T00:00:00+00:00")
    out = cli_runner.invoke(cli, _fake_evidence_args())
    assert out.exit_code == 1, out.output
    assert "older than --max-age 24h" in out.stderr


def test_max_age_custom_window(tmp_path: Path, monkeypatch, cli_runner, _fake_adapter):
    monkeypatch.chdir(tmp_path)
    _write(tmp_path / "dataprune.yml", FAKE_CONFIG)
    stamp = (datetime.now(UTC) - timedelta(hours=2)).isoformat()
    _write_fake_record(tmp_path, recorded_at=stamp)
    short = cli_runner.invoke(cli, [*_fake_evidence_args(), "--max-age", "1h"])
    assert short.exit_code == 1, short.output
    assert "older than --max-age 1h" in short.stderr
    longer = cli_runner.invoke(cli, [*_fake_evidence_args(), "--max-age", "3h"])
    assert longer.exit_code == 0, longer.output
    assert "Reused evidence" in longer.stdout


def test_max_age_invalid(tmp_path: Path, monkeypatch, cli_runner):
    monkeypatch.chdir(tmp_path)
    _write(tmp_path / "dataprune.yml", CONFIG)
    out = cli_runner.invoke(
        cli, ["evidence", "--table", "synthetic_wide_table", "--max-age", "bogus"]
    )
    assert out.exit_code == 2, out.output
    assert "invalid --max-age" in out.stderr


def test_max_age_huge_is_usage_error(tmp_path: Path, monkeypatch, cli_runner):
    monkeypatch.chdir(tmp_path)
    _write(tmp_path / "dataprune.yml", CONFIG)
    out = cli_runner.invoke(
        cli, ["evidence", "--table", "synthetic_wide_table", "--max-age", "999999999999d"]
    )
    assert out.exit_code == 2, out.output
    assert "invalid --max-age" in out.stderr


def test_max_age_zero_disables_reuse(tmp_path: Path, monkeypatch, cli_runner, _fake_adapter):
    monkeypatch.chdir(tmp_path)
    _write(tmp_path / "dataprune.yml", FAKE_CONFIG)
    rec = _write_fake_record(tmp_path)
    record, _payload, note = _find_from_store(
        tmp_path,
        store_path=str(tmp_path / "dataprune.db"),
        max_age=timedelta(0),
        max_age_raw="0",
    )
    assert record is None
    assert "disables reuse" in note
    assert rec.run_id in note
    out = cli_runner.invoke(cli, [*_fake_evidence_args(), "--max-age", "0"])
    assert out.exit_code == 1, out.output
    assert "disables reuse" in out.stderr
    assert "Reused evidence" not in out.stdout


def test_parse_max_age():
    assert _parse_max_age("24h") == timedelta(hours=24)
    assert _parse_max_age("7d") == timedelta(days=7)
    assert _parse_max_age("90m") == timedelta(minutes=90)
    assert _parse_max_age("60") == timedelta(seconds=60)
    assert _parse_max_age("0") == timedelta(0)
    with pytest.raises(ValueError):
        _parse_max_age("bogus")
    with pytest.raises(ValueError):
        _parse_max_age("-1h")
    with pytest.raises(ValueError):
        _parse_max_age("999999999999d")


@pytest.mark.parametrize(
    "action", [DecisionAction.LIFT, DecisionAction.REOPEN, DecisionAction.EMIT]
)
def test_newer_decision_falls_back_for_lift_reopen_emit(action):
    """Lift, reopen and emit after the scan fall back, like approve."""
    rec = RunRecord.from_result(
        _fake_result(),
        run_id="run-1",
        adapter="fakeadapter",
        recorded_at="2026-06-01T00:00:00+00:00",
    )
    event = DecisionEvent(
        recommendation_id="r1",
        actor="reviewer",
        recorded_at="2026-06-02T00:00:00+00:00",
        action=action,
        new_state=RecommendationState.PROPOSED,
        reason="changed my mind",
    )
    latest = {
        "col_a": Recommendation(
            id="r1",
            adapter="fakeadapter",
            table="t1",
            column="col_a",
            schema_fingerprint="fp",
            generation=1,
            state=RecommendationState.PROPOSED,
            run_id="run-1",
            events=[event],
        )
    }
    note = _newer_human_decision_note(latest, rec, {"col_a"})
    assert note is not None and f"{action.value} decision by reviewer" in note


def test_missing_evidence_falls_back(tmp_path: Path, monkeypatch, cli_runner, _fake_adapter):
    """A run whose evidence step never saved falls back (no stored evidence)."""
    monkeypatch.chdir(tmp_path)
    _write(tmp_path / "dataprune.yml", FAKE_CONFIG)
    rec = RunRecord.from_result(
        _fake_result(),
        run_id="run-fake-1",
        adapter="fakeadapter",
        evidence_fingerprint=_fake_fingerprint(),
    )
    store = SqliteStore(tmp_path / "dataprune.db")
    try:
        store.record_run(rec)
    finally:
        store.close()
    out = cli_runner.invoke(cli, _fake_evidence_args())
    assert out.exit_code == 1, out.output
    assert "has evidence pending" in out.stderr
    assert "Reused evidence" not in out.stdout


def test_older_version_with_evidence_falls_back(
    tmp_path: Path, monkeypatch, cli_runner, _fake_adapter
):
    """A record with an older version never reuses, even with stored evidence present."""
    monkeypatch.chdir(tmp_path)
    _write(tmp_path / "dataprune.yml", FAKE_CONFIG)
    rec = RunRecord.from_result(
        _fake_result(),
        run_id="run-fake-1",
        adapter="fakeadapter",
        evidence_fingerprint=_fake_fingerprint(),
    )
    store = SqliteStore(tmp_path / "dataprune.db")
    try:
        stored = store.record_run(rec)
        store.save_evidence(stored)
    finally:
        store.close()
    # Rewrite the stored payload as an older version: version wins over present evidence.
    import gzip as _gzip
    import sqlite3 as _sqlite3

    conn = _sqlite3.connect(tmp_path / "dataprune.db")
    try:
        row = conn.execute(
            "SELECT record_gzip FROM scan_runs WHERE seq = ?", (stored.seq,)
        ).fetchone()
        assert row is not None
        payload = json.loads(_gzip.decompress(row[0]).decode("utf-8"))
        payload["record_version"] = 0
        payload["dataprune_version"] = None
        blob = _gzip.compress(
            json.dumps(payload, sort_keys=True).encode("utf-8"), compresslevel=6, mtime=0
        )
        conn.execute(
            "UPDATE scan_runs SET record_gzip = ?, record_version = 0,"
            " dataprune_version = NULL WHERE seq = ?",
            (blob, stored.seq),
        )
        conn.commit()
    finally:
        conn.close()
    out = cli_runner.invoke(cli, _fake_evidence_args())
    assert out.exit_code == 1, out.output
    assert "older record version" in out.stderr


def test_no_store_configured_falls_back_to_fresh(
    tmp_path: Path, monkeypatch, cli_runner, _fake_adapter
):
    """No store configured: evidence notes it and falls back to a fresh scan."""
    monkeypatch.chdir(tmp_path)
    _write(tmp_path / "dataprune.yml", "adapter: {type: fakeadapter}\ntable: t1\n")
    out = cli_runner.invoke(cli, _fake_evidence_args())
    assert out.exit_code == 1, out.output
    assert "no store configured" in out.stderr


def test_store_opened_read_only(tmp_path: Path, monkeypatch, cli_runner):
    """Reuse opens the store read-only."""
    from dataprune.cli.app import open_sqlite_services as real_open

    _scan(tmp_path, monkeypatch, cli_runner)

    def _spy_open(path, *, read_only=False, **kwargs):
        assert read_only is True, "reuse must open the store read-only"
        return real_open(path, read_only=read_only, **kwargs)

    monkeypatch.setattr(cli_module, "open_sqlite_services", _spy_open)
    out = cli_runner.invoke(cli, ["evidence", "--table", "synthetic_wide_table"])
    assert out.exit_code == 0, out.output
    assert "Reused evidence" in out.stdout


def test_store_list_error_fails_closed(tmp_path: Path, monkeypatch, cli_runner):
    """A store that cannot be listed refuses instead of dropping holds."""
    from dataprune.storage.sqlite_decisions import SqliteDecisionTx

    _scan(tmp_path, monkeypatch, cli_runner)

    def _boom(self, *args, **kwargs):
        raise RuntimeError("listing failed")

    monkeypatch.setattr(SqliteDecisionTx, "recommendations", _boom)
    out = cli_runner.invoke(cli, ["evidence", "--table", "synthetic_wide_table"])
    assert out.exit_code == 1, out.stderr
    assert "Traceback" not in out.stderr
    assert (
        "could not read decisions for table 'synthetic_wide_table': "
        "RuntimeError: listing failed" in out.stderr
    )


def test_store_list_busy_error_keeps_existing_line(tmp_path: Path, monkeypatch, cli_runner):
    """A busy store in the live-hold read keeps the existing line, not store_read."""
    from dataprune.storage.contracts import StoreBusyError
    from dataprune.storage.sqlite_decisions import SqliteDecisionTx

    _scan(tmp_path, monkeypatch, cli_runner)

    def _boom(self, *args, **kwargs):
        raise StoreBusyError("store is busy")

    monkeypatch.setattr(SqliteDecisionTx, "recommendations", _boom)
    out = cli_runner.invoke(cli, ["evidence", "--table", "synthetic_wide_table"])
    assert out.exit_code == 1, out.stderr
    assert "Store at dataprune.db could not be read: store is busy" in out.stderr
    assert "could not read decisions" not in out.stderr


def test_store_list_unavailable_error_keeps_existing_line(tmp_path: Path, monkeypatch, cli_runner):
    """An unavailable store in the live-hold read keeps the existing line."""
    from dataprune.storage.contracts import StoreUnavailableError
    from dataprune.storage.sqlite_decisions import SqliteDecisionTx

    _scan(tmp_path, monkeypatch, cli_runner)

    def _boom(self, *args, **kwargs):
        raise StoreUnavailableError("disk I/O error")

    monkeypatch.setattr(SqliteDecisionTx, "recommendations", _boom)
    out = cli_runner.invoke(cli, ["evidence", "--table", "synthetic_wide_table"])
    assert out.exit_code == 1, out.stderr
    assert "Store at dataprune.db could not be read: disk I/O error" in out.stderr
    assert "could not read decisions" not in out.stderr


def test_io_error_on_run_read_falls_back_to_fresh_scan(tmp_path: Path, monkeypatch, cli_runner):
    """An I/O error while reading a run falls back to a fresh scan, never reused evidence."""
    from dataprune.storage.contracts import StoreUnavailableError
    from dataprune.storage.sqlite_backend import SqliteBackend

    _scan(tmp_path, monkeypatch, cli_runner)

    def _boom(self, *args, **kwargs):
        raise StoreUnavailableError("disk I/O error")

    monkeypatch.setattr(SqliteBackend, "latest_run", _boom)
    out = cli_runner.invoke(cli, ["evidence", "--table", "synthetic_wide_table"])
    assert out.exit_code == 0, out.output
    assert "could not be read (disk I/O error)" in out.stderr
    assert "Reused evidence" not in out.stdout


def test_snowflake_fake_card_parity(monkeypatch, tmp_path):
    db, sch = "DATAPRUNE_DEMO", "DEMO"
    fqn = f"{db}.{sch}.WIDE_EVENTS"
    key = f"{db}\x1f{sch}\x1fWIDE_EVENTS"
    scenario = {
        "tables": {
            key: {
                "type": "BASE TABLE",
                "columns": [["A", "TEXT"], ["B", "NUMBER"]],
                "created_days_ago": 400,
            }
        },
        "access_history": [
            {
                "days_ago": 5.0,
                "query_id": "q1",
                "base": [
                    {
                        "objectDomain": "TABLE",
                        "objectId": 7,
                        "objectName": fqn,
                        "columns": [{"columnName": "A", "columnId": 1}],
                    }
                ],
            }
        ],
        "dependencies": [],
        "views": {db: []},
    }
    scenario_path = tmp_path / "scenario.json"
    scenario_path.write_text(json.dumps(scenario), encoding="utf-8")
    monkeypatch.setenv("FAKE_SF_SCENARIO", str(scenario_path))
    monkeypatch.delenv("FAKE_SF_SHOW_STRICT", raising=False)
    monkeypatch.setenv("FAKE_SF_LOG", str(tmp_path / "sql.log"))
    adapter = SnowflakeAdapter(table_name=fqn, connection=snowflake_semantic_fake.connect())
    config = DataPruneConfig(table=fqn, adapter={"type": "snowflake"})
    config.usage_guard.max_queries = 2
    config.usage_guard.window_days = 30
    config.recency_guard.min_age_days = 0
    config.lineage_guard.enabled = False
    config.critical_guard.protected_columns = []
    config.critical_guard.protected_patterns = []
    config.pii_guard.enabled = False
    config.cleanup_list_guard.enabled = False
    config.circuit_breaker.max_prune_fraction = 1.0
    pipeline = DataPrunePipeline(
        usage_provider=adapter,
        schema_provider=adapter,
        lineage_provider=adapter,
        owner_provider=None,
        keep_alive_provider=None,
        cleanup_list_provider=adapter,
        config=config,
    )
    result = pipeline.run(fqn)
    assert [c.column.name for c in result.evidence_cards] == ["B", "A"]
    rec = RunRecord.from_result(result, run_id="run-sf", adapter="snowflake")
    store = SqliteStore(tmp_path / "dataprune.db")
    try:
        stored_run = store.record_run(rec)
        store.save_evidence(stored_run)
        latest = store.latest_run("snowflake", fqn)
        assert latest is not None
        evidence = store.evidence_for_run(latest)
    finally:
        store.close()
    assert evidence is not None
    rebuilt = pipeline_result_from_record(latest.record, evidence.payload)
    assert [c.to_dict() for c in rebuilt.evidence_cards] == [
        c.to_dict() for c in result.evidence_cards
    ]
    assert generate_markdown_report(rebuilt) == generate_markdown_report(result)


def _snowflake_scenario(tmp_path: Path) -> Path:
    db, sch = "DATAPRUNE_DEMO", "DEMO"
    fqn = f"{db}.{sch}.WIDE_EVENTS"
    key = f"{db}\x1f{sch}\x1fWIDE_EVENTS"
    scenario = {
        "tables": {
            key: {
                "type": "BASE TABLE",
                "columns": [["A", "TEXT"], ["B", "NUMBER"]],
                "created_days_ago": 400,
            }
        },
        "access_history": [
            {
                "days_ago": 5.0,
                "query_id": "q1",
                "base": [
                    {
                        "objectDomain": "TABLE",
                        "objectId": 7,
                        "objectName": fqn,
                        "columns": [{"columnName": "A", "columnId": 1}],
                    }
                ],
            }
        ],
        "dependencies": [],
        "views": {db: []},
    }
    scenario_path = tmp_path / "scenario.json"
    scenario_path.write_text(json.dumps(scenario), encoding="utf-8")
    return scenario_path


def test_snowflake_reuse_issues_no_sql_and_canonical(monkeypatch, tmp_path, cli_runner):
    """Reuse over the Snowflake fake: no SQL, no construction, canonical match.

    The scan is set up at pipeline level (injected fake connection, no
    driver); the reuse is a real CLI call with every adapter factory
    raising, and the SQL log must not grow.
    """
    from dataprune.cli.config import apply_lineage_guard_default

    monkeypatch.chdir(tmp_path)
    scenario_path = _snowflake_scenario(tmp_path)
    monkeypatch.setenv("FAKE_SF_SCENARIO", str(scenario_path))
    monkeypatch.delenv("FAKE_SF_SHOW_STRICT", raising=False)
    log_path = tmp_path / "sql.log"
    monkeypatch.setenv("FAKE_SF_LOG", str(log_path))
    _write(
        tmp_path / "dataprune.yml",
        """\
adapter: {type: snowflake}
table: DATAPRUNE_DEMO.DEMO.WIDE_EVENTS
usage_guard:
  max_queries: 2
  window_days: 30
recency_guard:
  min_age_days: 0
lineage_guard:
  enabled: false
pii_guard:
  enabled: false
cleanup_list_guard:
  enabled: false
circuit_breaker:
  enabled: true
  max_prune_fraction: 1.0
store:
  path: dataprune.db
""",
    )
    cfg = DataPruneConfig.from_yaml(tmp_path / "dataprune.yml")
    cfg.critical_guard.protected_columns = []
    cfg.critical_guard.protected_patterns = []
    cfg, _, _, _ = apply_lineage_guard_default(cfg, "snowflake")
    options = {"database": "DATAPRUNE_DEMO", "schema": "DEMO"}
    fingerprint = compute_evidence_fingerprint(
        adapter="snowflake",
        table="DATAPRUNE_DEMO.DEMO.WIDE_EVENTS",
        adapter_options=options,
        config_values=evidence_config_values(cfg.to_dict()),
    )
    adapter = SnowflakeAdapter(
        table_name="DATAPRUNE_DEMO.DEMO.WIDE_EVENTS",
        connection=snowflake_semantic_fake.connect(),
    )
    pipeline = DataPrunePipeline(
        usage_provider=adapter,
        schema_provider=adapter,
        lineage_provider=adapter,
        owner_provider=None,
        keep_alive_provider=None,
        cleanup_list_provider=adapter,
        config=cfg,
    )
    result = pipeline.run("DATAPRUNE_DEMO.DEMO.WIDE_EVENTS")
    rec = RunRecord.from_result(
        result,
        run_id="run-sf",
        adapter="snowflake",
        evidence_fingerprint=fingerprint,
    )
    store = SqliteStore(tmp_path / "dataprune.db")
    try:
        stored = store.record_run(rec)
        store.save_evidence(stored)
    finally:
        store.close()
    # Reuse must never construct the adapter: raise on every factory.
    monkeypatch.setattr(
        SnowflakeAdapter,
        "from_options",
        classmethod(
            lambda cls, *a, **k: (_ for _ in ()).throw(AssertionError("from_options called"))
        ),
    )
    monkeypatch.setattr(
        SnowflakeAdapter,
        "from_cli",
        classmethod(lambda cls, *a, **k: (_ for _ in ()).throw(AssertionError("from_cli called"))),
    )
    logged_before = log_path.read_bytes() if log_path.exists() else b""
    out = cli_runner.invoke(
        cli,
        [
            "evidence",
            "--table",
            "wide_events",
            "--adapter",
            "snowflake",
            "--adapter-option",
            "database=DATAPRUNE_DEMO",
            "--adapter-option",
            "schema=DEMO",
        ],
    )
    assert out.exit_code == 0, out.output
    assert "Reused evidence" in out.stdout
    assert log_path.read_bytes() == logged_before, "reuse must issue zero SQL"


def test_dbt_lineage_unset_reuses(tmp_path: Path, monkeypatch, cli_runner):
    """A dbt config leaving lineage_guard unset reuses (fingerprint parity)."""
    monkeypatch.chdir(tmp_path)
    manifest = {
        "metadata": {"dbt_schema_version": "https://schemas.getdbt.com/dbt/manifest/v12.json"},
        "nodes": {
            "model.test.orders": {
                "unique_id": "model.test.orders",
                "name": "orders",
                "resource_type": "model",
                "columns": {"old_col": {"name": "old_col"}, "other_col": {"name": "other_col"}},
                "depends_on": {"nodes": []},
                "compiled_code": "select old_col, other_col from upstream",
            },
        },
        "child_map": {},
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    _write(
        tmp_path / "dataprune.yml",
        """\
adapter: {type: dbt}
table: orders
circuit_breaker:
  enabled: true
  max_prune_fraction: 0.5
store:
  path: dataprune.db
""",
    )
    scanned = cli_runner.invoke(
        cli, ["scan", "--no-notify", "--adapter-option", "manifest=manifest.json"]
    )
    assert scanned.exit_code == 0, scanned.output
    out = cli_runner.invoke(
        cli,
        [
            "evidence",
            "--table",
            "orders",
            "--adapter",
            "dbt",
            "--adapter-option",
            "manifest=manifest.json",
        ],
    )
    assert out.exit_code == 0, out.output
    assert "Reused evidence" in out.stdout
    assert "does not match" not in out.stderr


def test_malformed_stored_failures_are_not_reused(
    tmp_path: Path, monkeypatch, cli_runner, _fake_adapter
):
    """A run whose stored failures are malformed is unreadable, never reused."""
    monkeypatch.chdir(tmp_path)
    _write(tmp_path / "dataprune.yml", FAKE_CONFIG)
    rec = RunRecord.from_result(
        _fake_result(),
        run_id="run-fake-1",
        adapter="fakeadapter",
        evidence_fingerprint=_fake_fingerprint(),
    )
    store = SqliteStore(tmp_path / "dataprune.db")
    try:
        stored = store.record_run(rec)
        store.save_evidence(stored)
    finally:
        store.close()
    # Rewrite the stored failures as a malformed list.
    import gzip as _gzip
    import sqlite3 as _sqlite3

    conn = _sqlite3.connect(tmp_path / "dataprune.db")
    try:
        row = conn.execute(
            "SELECT record_gzip FROM scan_runs WHERE seq = ?", (stored.seq,)
        ).fetchone()
        assert row is not None
        payload = json.loads(_gzip.decompress(row[0]).decode("utf-8"))
        payload["data_source_failures"] = [{"check": 5}]
        blob = _gzip.compress(
            json.dumps(payload, sort_keys=True).encode("utf-8"), compresslevel=6, mtime=0
        )
        conn.execute("UPDATE scan_runs SET record_gzip = ? WHERE seq = ?", (blob, stored.seq))
        conn.commit()
    finally:
        conn.close()
    out = cli_runner.invoke(cli, _fake_evidence_args())
    assert out.exit_code == 1, out.output
    assert "Reused evidence" not in out.stdout
    assert "stored run record is corrupt" in out.stderr


def test_malformed_stored_failures_fall_back_to_fresh_scan(tmp_path: Path, monkeypatch, cli_runner):
    """Malformed stored failures fall back to a fresh scan, with no traceback."""
    _scan(tmp_path, monkeypatch, cli_runner)
    import gzip as _gzip
    import sqlite3 as _sqlite3

    conn = _sqlite3.connect(tmp_path / "dataprune.db")
    try:
        row = conn.execute("SELECT record_gzip, seq FROM scan_runs").fetchone()
        assert row is not None
        payload = json.loads(_gzip.decompress(row[0]).decode("utf-8"))
        payload["data_source_failures"] = "usage outage"
        blob = _gzip.compress(
            json.dumps(payload, sort_keys=True).encode("utf-8"), compresslevel=6, mtime=0
        )
        conn.execute("UPDATE scan_runs SET record_gzip = ? WHERE seq = ?", (blob, row[1]))
        conn.commit()
    finally:
        conn.close()
    out = cli_runner.invoke(cli, ["evidence", "--table", "synthetic_wide_table"])
    assert_ok(out)
    assert "Reused evidence" not in out.stdout
    assert "stored run record is corrupt" in out.stderr
    assert "running a fresh scan" in out.stderr


def test_future_run_is_not_reused(tmp_path: Path, monkeypatch, cli_runner, _fake_adapter):
    """A run recorded an hour ahead is refused, never read as fresh."""
    monkeypatch.chdir(tmp_path)
    _write(tmp_path / "dataprune.yml", FAKE_CONFIG)
    ahead = (datetime.now(UTC) + timedelta(hours=1)).isoformat()
    _write_fake_record(tmp_path, recorded_at=ahead)
    out = cli_runner.invoke(cli, [*_fake_evidence_args(), "--max-age", "1m"])
    assert out.exit_code == 1, out.output
    assert "Reused evidence" not in out.stdout
    assert "in the future" in out.stderr


def test_run_within_future_tolerance_is_reused(tmp_path: Path, monkeypatch, cli_runner):
    """A run 2 minutes ahead still reuses, with the header just now."""
    monkeypatch.chdir(tmp_path)
    _write(tmp_path / "dataprune.yml", FAKE_CONFIG)
    ahead = (datetime.now(UTC) + timedelta(minutes=2)).isoformat()
    _write_fake_record(tmp_path, recorded_at=ahead)
    out = cli_runner.invoke(cli, [*_fake_evidence_args(), "--max-age", "1m"])
    assert out.exit_code == 0, out.output
    assert "Reused evidence" in out.stdout
    assert "(just now)" in out.stdout


def test_run_from_another_build_is_not_reused(
    tmp_path: Path, monkeypatch, cli_runner, _fake_adapter
):
    """A run fingerprinted by another build never reuses here."""
    monkeypatch.chdir(tmp_path)
    _write(tmp_path / "dataprune.yml", FAKE_CONFIG)
    monkeypatch.setattr(dataprune, "build_id", lambda *a, **k: "build-a", raising=False)
    _write_fake_record(tmp_path)
    monkeypatch.setattr(dataprune, "build_id", lambda *a, **k: "build-b", raising=False)
    out = cli_runner.invoke(cli, [*_fake_evidence_args(), "--max-age", "1m"])
    assert_refused(out, message="does not match the current adapter, config, and adapter options")
    assert "Reused evidence" not in out.stdout


def test_unknown_build_refuses_with_its_reason(
    tmp_path: Path, monkeypatch, cli_runner, _fake_adapter
):
    """A build that cannot identify its code refuses reuse and names why."""
    monkeypatch.chdir(tmp_path)
    _write(tmp_path / "dataprune.yml", FAKE_CONFIG)
    monkeypatch.setattr(dataprune, "build_id", lambda *a, **k: None, raising=False)
    _write_fake_record(tmp_path)
    out = cli_runner.invoke(cli, [*_fake_evidence_args(), "--max-age", "1m"])
    assert_refused(out, message="this DataPrune build cannot identify its code")
    assert "Reused evidence" not in out.stdout


def test_plugin_byte_change_changes_fingerprint(tmp_path: Path, monkeypatch) -> None:
    """One changed byte in a plugin adapter's code changes the fingerprint."""
    fingerprints = []
    for top, value in (("fp_plugin_a", "VALUE = 1\n"), ("fp_plugin_b", "VALUE = 2\n")):
        site = tmp_path / top
        pkg = site / top
        pkg.mkdir(parents=True)
        (pkg / "__init__.py").write_text("", encoding="utf-8")
        (pkg / "adapter.py").write_text(
            f"class FpPluginAdapter:\n    pass\n{value}", encoding="utf-8"
        )
        monkeypatch.syspath_prepend(str(site))
        module = importlib.import_module(f"{top}.adapter")
        monkeypatch.setitem(ADAPTER_REGISTRY, "plugtest", module.FpPluginAdapter)
        cfg = DataPruneConfig(adapter={"type": "plugtest"}, table="t1")
        fingerprints.append(
            compute_evidence_fingerprint(
                adapter="plugtest",
                table="t1",
                adapter_options={},
                config_values=evidence_config_values(cfg.to_dict()),
            )
        )
    assert fingerprints[0] != fingerprints[1]


def test_unknown_adapter_code_refuses_naming_adapter(tmp_path: Path, monkeypatch, cli_runner):
    """An adapter whose code cannot be identified refuses reuse and names it."""
    monkeypatch.chdir(tmp_path)
    _write(tmp_path / "dataprune.yml", FAKE_CONFIG)

    class _GhostAdapter:
        pass

    _GhostAdapter.__module__ = "no_such_plug_module_xyz"
    monkeypatch.setitem(ADAPTER_REGISTRY, "fakeadapter", _GhostAdapter)
    _write_fake_record(tmp_path)
    out = cli_runner.invoke(cli, [*_fake_evidence_args(), "--max-age", "1m"])
    assert_refused(out, message="the 'fakeadapter' adapter's code cannot be identified")
    assert "Reused evidence" not in out.stdout
