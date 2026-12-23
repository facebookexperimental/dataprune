# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Differential transcripts for the scan steps: stdout, stderr, exit code, report, export.

Each case runs one or more scans through the CLI and compares the
whole transcript against a golden file under
``tests/fixtures/differential/scan/``. Temp paths, run ids and
timestamps are normalized before comparison, so a pure refactor
that changes no behavior keeps every golden byte-identical. Every
case runs at one fixed instant (``_PINNED_NOW``), so ages, expiry
dates and report dates do not move with the calendar; to capture
goldens for a new case on a known-good tree, run with
``SCAN_DIFFERENTIAL_UPDATE_GOLDENS=1``; that mode writes the goldens
instead of comparing them.
"""

from __future__ import annotations

import os
import re
from contextlib import suppress
from datetime import UTC, date, datetime
from pathlib import Path

import pytest
from hostile_scan_adapter import HostileAdapter
from strict_cli_runner import StrictCliRunner

from dataprune.adapters import ADAPTER_REGISTRY
from dataprune.adapters.protocols import (
    ColumnAge,
    ColumnReport,
    Known,
    RecencyCheckpoint,
    SchemaColumn,
    Unknown,
)
from dataprune.cli.app import cli, open_sqlite_services
from dataprune.core.models import ColumnMetadata, EvidenceCard, Verdict
from dataprune.core.pipeline import DataPrunePipeline
from dataprune.core.runs import RunRecord
from dataprune.services.recommendations import RecommendationService
from dataprune.storage.contracts import StorageError

GOLDENS = Path(__file__).resolve().parent.parent / "fixtures" / "differential" / "scan"
ADAPTER = "scan_diff_probe"
RUN_ID = "scan-diff-run-1"
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}(?:T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?)?")
# Run ids (32 hex) and digests (64 hex): the digest binds the record
# to the tmp-dir config path, so it changes with every temp dir.
_HASH_RE = re.compile(r"\b[0-9a-f]{32,}\b")


class _BadCheckpoint:
    """Checkpoint answer with a string where a column set belongs."""

    columns = "cold"
    checkpoint_ds = "2020-01-01"
    warning = None
    status = "ok"
    max_ds = None


class _ProbeAdapter:
    adapter_api_version = 1
    emit_dialect = "duckdb"
    schema_mode = "ok"
    usage_mode = "ok"
    checkpoint_mode = "ok"
    relation_mode = "ok"
    warnings_mode = "ok"
    latency_mode = "ok"
    canonical_mode = "ok"

    def __init__(self, table_name: str = ""):
        self.table_name = table_name
        self._scan_context_seen = False

    @classmethod
    def from_options(cls, options, table_name: str = ""):
        return cls(table_name)

    def set_scan_context(self, context):
        # The scan context carries the canonicalization mapping:
        # before this call (the dedupe pass) the hook is identity, so
        # the scan reaches run_table under the configured spelling,
        # and only run_table sees the canonical one.
        if type(self).canonical_mode == "lower":
            self._scan_context_seen = True

    def canonical_table(self, table):
        if type(self).canonical_mode == "lower" and self._scan_context_seen:
            return table.lower()
        return table

    @property
    def usage_latency_note(self):
        if type(self).latency_mode == "raise":
            raise RuntimeError("latency service down")
        return None

    def get_all_columns(self, table):
        if type(self).schema_mode == "raise":
            raise RuntimeError("schema backend down")
        return [
            SchemaColumn("cold", Known("native"), Known("VARCHAR")),
            SchemaColumn("hot", Known("native"), Known("VARCHAR")),
        ]

    def get_column_usage(self, table, window_days):
        if type(self).usage_mode == "raise":
            raise RuntimeError("usage backend down")
        return [
            ColumnReport("cold", table, Known(0), Known(date(2020, 1, 1)), Known("VARCHAR")),
            ColumnReport("hot", table, Known(100), Known(date(2020, 1, 1)), Known("VARCHAR")),
        ]

    def get_recency_checkpoint_columns(self, table, min_age_days):
        if type(self).checkpoint_mode == "raise":
            raise RuntimeError("checkpoint backend down")
        if type(self).checkpoint_mode == "malformed":
            return _BadCheckpoint()
        return RecencyCheckpoint(
            columns=Known({"cold": Known(ColumnAge(True))}),
            checkpoint_as_of=Known(date(2020, 1, 1)),
            max_as_of=Known(date(2020, 6, 1)),
        )

    def get_relation_name(self, table):
        if type(self).relation_mode == "raise":
            raise RuntimeError("relation lookup down")
        return Unknown("no relation reported for this table")

    def get_downstream_consumers(self, table, column):
        return Known([])

    def is_on_cleanup_list(self, table, column):
        return Known(False)

    def get_schema_warnings(self):
        if type(self).warnings_mode == "raise":
            raise RuntimeError("warning service down")
        return {}


# Every case runs at this instant: ages are days from the probe's
# fixed 2020 dates, expiry dates are days from today, and report
# dates are today, so all of them move with the calendar unless the
# clock is pinned to an absolute instant. Noon UTC keeps the pinned
# local date the same in every timezone a lane may run under.
_PINNED_NOW = datetime(2026, 12, 4, 12, 0, 0, tzinfo=UTC)


@pytest.fixture(autouse=True)
def _pinned_clock(monkeypatch: pytest.MonkeyPatch):
    """Run the case at ``_PINNED_NOW`` in every dataprune module.

    A fixed-instant variant of the repo's ``frozen_clock`` fixture:
    that fixture pins the real clock read once, so ages still move
    from one calendar day to the next. This one pins an absolute
    instant, and primes the builtin adapters first because they are
    imported lazily during a scan and would otherwise keep the real
    clock. Every product module's ``date``/``datetime`` binding is
    frozen, bar the one module that only type-checks dates and reads
    no clock, including modules loaded lazily and second copies
    reachable as attributes of a parent package.
    """
    import sys
    import types
    from datetime import date as _real_date
    from datetime import datetime as _real_datetime

    from dataprune.adapters import _ensure_builtins_registered

    # Prime here so the pin does not depend on the autouse registry fixture running first.
    _ensure_builtins_registered()
    pinned = _PINNED_NOW

    class _FrozenMeta(type):
        """isinstance checks against the frozen classes behave like the real ones.

        The fixture replaces each module's ``date``/``datetime`` binding with
        a subclass, so a plain subclass would make ``isinstance`` return
        False for real date values (a parent is not an instance of its
        subclass). Delegate both checks to the real types instead.
        """

        def __instancecheck__(cls, instance):
            return isinstance(instance, cls._real)

        def __subclasscheck__(cls, subclass):
            return issubclass(subclass, cls._real)

    class _FrozenDate(_real_date, metaclass=_FrozenMeta):
        _real = _real_date

        def __new__(cls, *args, **kwargs):
            # Construction yields an exact real date, as it does without
            # the pin: a typed adapter date is checked with
            # ``type(value) is date``, which a subclass instance fails.
            # The inherited ``fromisoformat``/``fromordinal`` family
            # builds through ``__new__``, so they stay exact too; only
            # ``today`` differs from the real class.
            return _real_date(*args, **kwargs)

        @classmethod
        def today(cls):
            return pinned.date()

    class _FrozenDatetime(_real_datetime, metaclass=_FrozenMeta):
        _real = _real_datetime

        @classmethod
        def now(cls, tz=None):
            if tz is None:
                return pinned.replace(tzinfo=None)
            return pinned.astimezone(tz)

    modules: set[types.ModuleType] = set()
    for module in list(sys.modules.values()):
        if module is None:
            continue
        if not getattr(module, "__name__", "").startswith("dataprune"):
            continue
        modules.add(module)
        for value in vars(module).values():
            if isinstance(value, types.ModuleType) and value.__name__.startswith("dataprune"):
                modules.add(value)
    for module in modules:
        # adapter_values reads no clock: its ``date`` is only the exact
        # type a typed adapter date is checked against, so rebinding it
        # would reject every real date a recorded adapter reports.
        if module.__name__ != "dataprune.core.adapter_values" and (
            getattr(module, "date", None) is _real_date
        ):
            monkeypatch.setattr(module, "date", _FrozenDate)
        if getattr(module, "datetime", None) is _real_datetime:
            monkeypatch.setattr(module, "datetime", _FrozenDatetime)
    return pinned


@pytest.fixture
def probe_adapter(monkeypatch):
    monkeypatch.setitem(ADAPTER_REGISTRY, ADAPTER, _ProbeAdapter)
    yield
    for mode in (
        "schema_mode",
        "usage_mode",
        "checkpoint_mode",
        "relation_mode",
        "warnings_mode",
        "latency_mode",
        "canonical_mode",
    ):
        setattr(_ProbeAdapter, mode, "ok")


def _normalize(text: str, tmp_path: Path) -> str:
    root = Path(__file__).resolve().parent.parent.parent
    text = text.replace(str(tmp_path), "<TMP>").replace(str(root), "<ROOT>")
    text = _HASH_RE.sub("<HASH>", text)
    return _DATE_RE.sub("<DATE>", text)


class _Case:
    """One transcript: scan invocations, reports and the runs export."""

    def __init__(self, tmp_path: Path, runner: StrictCliRunner):
        self._tmp = tmp_path
        self._runner = runner
        self._sections: list[str] = []

    def _add(self, label: str, result) -> None:
        # Stream text is compared line by line, stripped: Rich
        # versions pad table titles differently, and that padding
        # is the renderer's, not the scan's. Reports and exports
        # keep their exact bytes.
        stdout = "\n".join(
            line.strip() for line in _normalize(result.stdout, self._tmp).splitlines()
        )
        stderr = "\n".join(
            line.strip() for line in _normalize(result.stderr, self._tmp).splitlines()
        )
        body = (
            f"=== {label} exit={result.exit_code} ===\n"
            f"--- stdout ---\n{stdout}\n"
            f"--- stderr ---\n{stderr}\n"
        )
        self._sections.append(body)

    def invoke(self, label: str, argv: list[str], report: Path | None = None) -> object:
        result = self._runner.invoke(cli, argv)
        self._add(label, result)
        if report is not None:
            text = report.read_text() if report.exists() else "<absent>"
            self._sections.append(f"--- {label} report ---\n{_normalize(text, self._tmp)}")
        return result

    def scan(self, label: str, args: list[str], report: Path | None = None) -> object:
        return self.invoke(label, ["scan", *args], report)

    def export(self, label: str, store: Path, extra: list[str] | None = None) -> object:
        result = self._runner.invoke(cli, ["runs", "export", "--store", str(store), *(extra or [])])
        self._add(label, result)
        return result

    def text(self) -> str:
        return "\n".join(self._sections).rstrip("\n") + "\n"


def _check(case: _Case, name: str) -> None:
    golden = GOLDENS / f"{name}.golden.txt"
    if os.environ.get("SCAN_DIFFERENTIAL_UPDATE_GOLDENS") == "1":
        golden.parent.mkdir(parents=True, exist_ok=True)
        golden.write_text(case.text())
        return
    assert golden.exists(), (
        f"golden {golden} missing; capture with SCAN_DIFFERENTIAL_UPDATE_GOLDENS=1"
    )
    assert case.text() == golden.read_text(), f"transcript for {name} differs from its golden"


def _config(directory: Path, adapter: str, extra: str = "") -> Path:
    path = directory / "cfg.yml"
    path.write_text(
        f"adapter: {{type: {adapter}}}\n"
        "circuit_breaker: {max_prune_fraction: 1.0}\n"
        "lineage_guard: {enabled: true}\n"
        "cleanup_list_guard: {enabled: true}\n"
        f"{extra}"
    )
    return path


def _scan_args(cfg: Path, store: Path, *extra: str) -> list[str]:
    return ["--config", str(cfg), "--store", str(store), "--no-notify", *extra]


def test_duckdb_demo_single_table(tmp_path, monkeypatch, cli_runner) -> None:
    monkeypatch.chdir(tmp_path)
    cfg = _config(tmp_path, "duckdb", "table: synthetic_wide_table\n")
    store = tmp_path / "store.db"
    report = tmp_path / "report.md"
    case = _Case(tmp_path, cli_runner)
    result = case.scan(
        "scan",
        _scan_args(cfg, store, "--table", "synthetic_wide_table", "--output", str(report)),
        report,
    )
    assert result.exit_code == 0, result.output
    case.export("export", store)
    _check(case, "duckdb_single")


def test_probe_multi_table(tmp_path, monkeypatch, cli_runner, probe_adapter) -> None:
    monkeypatch.chdir(tmp_path)
    cfg = _config(tmp_path, ADAPTER, "tables:\n  - name: orders\n  - name: customers\n")
    store = tmp_path / "store.db"
    report = tmp_path / "report.md"
    case = _Case(tmp_path, cli_runner)
    result = case.scan("scan", _scan_args(cfg, store, "--output", str(report)), report)
    assert result.exit_code == 0, result.output
    case.export("export", store)
    _check(case, "probe_multi")


def test_probe_column_filter(tmp_path, monkeypatch, cli_runner, probe_adapter) -> None:
    # The column filter reaches run_table through `evidence --fresh`,
    # which runs a fresh read-only scan for one column's card.
    monkeypatch.chdir(tmp_path)
    cfg = _config(tmp_path, ADAPTER, "table: orders\n")
    store = tmp_path / "store.db"
    case = _Case(tmp_path, cli_runner)
    result = case.invoke(
        "evidence",
        [
            "evidence",
            "--table",
            "orders",
            "--config",
            str(cfg),
            "--store",
            str(store),
            "--fresh",
            "--column",
            "cold",
        ],
    )
    assert result.exit_code == 0, result.output
    assert not store.exists()
    _check(case, "probe_column_filter")


def test_probe_read_only(tmp_path, monkeypatch, cli_runner, probe_adapter) -> None:
    # Read-only mode reaches scan_tables through `evidence --fresh`:
    # the store is read, never written, and the save is skipped.
    monkeypatch.chdir(tmp_path)
    cfg = _config(tmp_path, ADAPTER, "table: orders\n")
    store = tmp_path / "store.db"
    case = _Case(tmp_path, cli_runner)
    result = case.invoke(
        "evidence",
        [
            "evidence",
            "--table",
            "orders",
            "--config",
            str(cfg),
            "--store",
            str(store),
            "--fresh",
        ],
    )
    assert result.exit_code == 0, result.output
    assert not store.exists()
    _check(case, "probe_read_only")


def test_probe_run_id_done_skips_second_scan(
    tmp_path, monkeypatch, cli_runner, probe_adapter
) -> None:
    monkeypatch.chdir(tmp_path)
    cfg = _config(tmp_path, ADAPTER, "table: orders\n")
    store = tmp_path / "store.db"
    report = tmp_path / "report.md"
    case = _Case(tmp_path, cli_runner)
    args = _scan_args(cfg, store, "--run-id", RUN_ID, "--output", str(report))
    first = case.scan("scan-1", args, report)
    assert first.exit_code == 0, first.output
    second = case.scan("scan-2", args, report)
    assert second.exit_code == 0, second.output
    case.export("export", store, ["--run-id", RUN_ID])
    _check(case, "probe_run_id_done")


def _fail_apply_once(monkeypatch) -> None:
    original = RecommendationService.apply_proposals
    calls = {"n": 0}

    def _failing_once(self, *args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("proposals store down")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(RecommendationService, "apply_proposals", _failing_once)


def test_probe_run_id_resume_applies_without_rescan(
    tmp_path, monkeypatch, cli_runner, probe_adapter
) -> None:
    monkeypatch.chdir(tmp_path)
    cfg = _config(tmp_path, ADAPTER, "table: orders\n")
    store = tmp_path / "store.db"
    report = tmp_path / "report.md"
    case = _Case(tmp_path, cli_runner)
    args = _scan_args(cfg, store, "--run-id", RUN_ID, "--output", str(report))
    _fail_apply_once(monkeypatch)
    first = case.scan("scan-1", args, report)
    assert first.exit_code == 1, first.output

    def _raising(self, table, clock=None):
        raise RuntimeError("warehouse read on resume")

    monkeypatch.setattr(DataPrunePipeline, "run", _raising)
    second = case.scan("scan-2", args, report)
    assert second.exit_code == 0, second.output
    case.export("export", store, ["--run-id", RUN_ID])
    _check(case, "probe_run_id_resume")


def test_probe_run_id_skip_when_newer_run_stands(
    tmp_path, monkeypatch, cli_runner, probe_adapter
) -> None:
    monkeypatch.chdir(tmp_path)
    cfg = _config(tmp_path, ADAPTER, "table: orders\n")
    store = tmp_path / "store.db"
    report = tmp_path / "report.md"
    case = _Case(tmp_path, cli_runner)
    args = _scan_args(cfg, store, "--run-id", RUN_ID, "--output", str(report))
    _fail_apply_once(monkeypatch)
    first = case.scan("scan-1", args, report)
    assert first.exit_code == 1, first.output
    services = open_sqlite_services(store)
    try:
        card = EvidenceCard(
            column=ColumnMetadata("cold", "orders", 0, "2020-01-01", "VARCHAR"),
            verdict=Verdict.PRUNE,
        )
        second_attempt = services.runs.record_run(
            RunRecord(
                run_id=RUN_ID,
                recorded_at="2026-09-10T00:00:00+00:00",
                table="orders",
                adapter=ADAPTER,
                prunable=["cold"],
                evidence_cards=[card],
                total_columns=2,
            )
        )
    finally:
        services.close()
    other = case.scan(
        "scan-2",
        _scan_args(cfg, store, "--run-id", "scan-diff-run-2", "--output", str(report)),
        report,
    )
    assert other.exit_code == 0, other.output
    services = open_sqlite_services(store)
    try:
        assert services.runs.save_evidence(second_attempt) == "superseded"
    finally:
        services.close()

    def _raising(self, table, clock=None):
        raise RuntimeError("warehouse read on skip")

    monkeypatch.setattr(DataPrunePipeline, "run", _raising)
    retry = case.scan("scan-3", args, report)
    assert retry.exit_code == 0, retry.output
    assert "a newer run stands" in retry.output
    case.export("export", store, ["--run-id", RUN_ID])
    _check(case, "probe_run_id_skip")


def test_probe_schema_raise(tmp_path, monkeypatch, cli_runner, probe_adapter) -> None:
    monkeypatch.chdir(tmp_path)
    _ProbeAdapter.schema_mode = "raise"
    cfg = _config(tmp_path, ADAPTER, "table: orders\n")
    store = tmp_path / "store.db"
    report = tmp_path / "report.md"
    case = _Case(tmp_path, cli_runner)
    result = case.scan("scan", _scan_args(cfg, store, "--output", str(report)), report)
    assert result.exit_code == 1, result.output
    case.export("export", store)
    _check(case, "probe_schema_raise")


def test_probe_usage_raise(tmp_path, monkeypatch, cli_runner, probe_adapter) -> None:
    monkeypatch.chdir(tmp_path)
    _ProbeAdapter.usage_mode = "raise"
    cfg = _config(tmp_path, ADAPTER, "table: orders\n")
    store = tmp_path / "store.db"
    report = tmp_path / "report.md"
    case = _Case(tmp_path, cli_runner)
    result = case.scan("scan", _scan_args(cfg, store, "--output", str(report)), report)
    assert result.exit_code == 1, result.output
    case.export("export", store)
    _check(case, "probe_usage_raise")


def test_probe_relation_raise(tmp_path, monkeypatch, cli_runner, probe_adapter) -> None:
    monkeypatch.chdir(tmp_path)
    _ProbeAdapter.relation_mode = "raise"
    cfg = _config(tmp_path, ADAPTER, "table: orders\n")
    store = tmp_path / "store.db"
    report = tmp_path / "report.md"
    case = _Case(tmp_path, cli_runner)
    result = case.scan("scan", _scan_args(cfg, store, "--output", str(report)), report)
    assert result.exit_code == 1, result.output
    case.export("export", store)
    _check(case, "probe_relation_raise")


def test_probe_checkpoint_malformed(tmp_path, monkeypatch, cli_runner, probe_adapter) -> None:
    monkeypatch.chdir(tmp_path)
    _ProbeAdapter.checkpoint_mode = "malformed"
    cfg = _config(tmp_path, ADAPTER, "table: orders\n")
    store = tmp_path / "store.db"
    report = tmp_path / "report.md"
    case = _Case(tmp_path, cli_runner)
    result = case.scan("scan", _scan_args(cfg, store, "--output", str(report)), report)
    assert result.exit_code == 1, result.output
    case.export("export", store)
    _check(case, "probe_checkpoint_malformed")


def test_probe_canonical_store_listing_failure(
    tmp_path, monkeypatch, cli_runner, probe_adapter
) -> None:
    """A store-listing failure after canonicalization likewise names the canonical table."""
    monkeypatch.chdir(tmp_path)
    _ProbeAdapter.canonical_mode = "lower"
    cfg = _config(tmp_path, ADAPTER, "table: DEMO_T\n")
    store = tmp_path / "store.db"
    report = tmp_path / "report.md"

    def _listing(self, **kwargs):
        raise StorageError("store unreadable")

    monkeypatch.setattr(RecommendationService, "list", _listing)
    monkeypatch.setattr(
        RecommendationService, "recommendation_tables", lambda self, adapter: ["demo_t"]
    )
    case = _Case(tmp_path, cli_runner)
    result = case.scan("scan", _scan_args(cfg, store, "--output", str(report)), report)
    assert result.exit_code == 1, result.output
    case.export("export", store)
    _check(case, "probe_canonical_store_listing_failure")


def test_probe_provider_warnings_raise(tmp_path, monkeypatch, cli_runner, probe_adapter) -> None:
    monkeypatch.chdir(tmp_path)
    _ProbeAdapter.warnings_mode = "raise"
    cfg = _config(tmp_path, ADAPTER, "table: orders\n")
    store = tmp_path / "store.db"
    report = tmp_path / "report.md"
    case = _Case(tmp_path, cli_runner)
    result = case.scan("scan", _scan_args(cfg, store, "--output", str(report)), report)
    assert result.exit_code == 0, result.output
    case.export("export", store)
    _check(case, "probe_provider_warnings_raise")


def test_probe_latency_raise(tmp_path, monkeypatch, cli_runner, probe_adapter) -> None:
    monkeypatch.chdir(tmp_path)
    _ProbeAdapter.latency_mode = "raise"
    cfg = _config(tmp_path, ADAPTER, "table: orders\n")
    store = tmp_path / "store.db"
    report = tmp_path / "report.md"
    case = _Case(tmp_path, cli_runner)
    result = case.scan("scan", _scan_args(cfg, store, "--output", str(report)), report)
    assert result.exit_code == 0, result.output
    case.export("export", store)
    _check(case, "probe_latency_raise")


def test_hostile_names(tmp_path, monkeypatch, cli_runner) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOSTILE_TABLE", "evil\u202etable")
    monkeypatch.setenv("HOSTILE_COLUMN", "evil\u202ecol")
    monkeypatch.setitem(ADAPTER_REGISTRY, "hostile", HostileAdapter)
    cfg = tmp_path / "cfg.yml"
    cfg.write_text("adapter: {type: hostile}\ncircuit_breaker: {max_prune_fraction: 1.0}\n")
    store = tmp_path / "store.db"
    report = tmp_path / "report.md"
    case = _Case(tmp_path, cli_runner)
    result = case.scan(
        "scan",
        [
            "--table",
            "evil\u202etable",
            "--config",
            str(cfg),
            "--store",
            str(store),
            "--no-notify",
            "--output",
            str(report),
        ],
        report,
    )
    assert result.exit_code == 0, result.output
    case.export("export", store)
    _check(case, "hostile_names")


_SHIFT_SITECUSTOMIZE = '''\
"""Shift the real clock before anything imports dataprune.

Loaded by the clock-shift guard through ``sitecustomize``: it moves
every ``datetime``/``date``/``time`` read that does not go through
the fixed pin, so a case whose output changes under the shift is
reading the real clock through a path the pin misses. The shift is
relative to the pinned instant, not the wall clock, so the child
run is reproducible on any calendar day.
"""

import os as _os
import time as _time
from datetime import date as _real_date
from datetime import datetime as _real_datetime
from datetime import timedelta, timezone as _timezone

_SHIFT = timedelta(days=int(_os.environ.get("SCAN_CLOCK_SHIFT_DAYS", "0")))
_SHIFTED_NOW = _real_datetime(2026, 12, 4, 12, 0, 0, tzinfo=_timezone.utc) + _SHIFT


class _ShiftedDate(_real_date):
    @classmethod
    def today(cls):
        return _SHIFTED_NOW.date()


class _ShiftedDatetime(_real_datetime):
    @classmethod
    def now(cls, tz=None):
        if tz is None:
            return _SHIFTED_NOW.replace(tzinfo=None)
        return _SHIFTED_NOW.astimezone(tz)


import datetime as _dt_module

_dt_module.date = _ShiftedDate
_dt_module.datetime = _ShiftedDatetime
_SHIFTED_TS = _SHIFTED_NOW.timestamp()
_time.time = lambda: _SHIFTED_TS
_real_localtime = _time.localtime
_real_gmtime = _time.gmtime
_time.localtime = lambda secs=None: _real_localtime(_SHIFTED_TS if secs is None else secs)
_time.gmtime = lambda secs=None: _real_gmtime(_SHIFTED_TS if secs is None else secs)
_marker = _os.environ.get("SCAN_CLOCK_SHIFT_MARKER")
if _marker:
    with open(_marker, "w", encoding="utf-8") as _f:
        _f.write(f"shifted {int(_os.environ.get('SCAN_CLOCK_SHIFT_DAYS', '0'))}")
'''


def _expected_child_case_count() -> int:
    """Cases the clock-shift child run must execute, counted in the parent.

    Every test in this module except the guard itself, expanded for
    parametrization: a parametrized case counts once per parameter set,
    so the count tracks the child's collected items, not its functions.
    """
    count = 0
    for name, value in globals().items():
        if not name.startswith("test_") or name == "test_clock_shift_guard":
            continue
        if not callable(value):
            continue
        sets = 1
        for mark in getattr(value, "pytestmark", []):
            if mark.name != "parametrize":
                continue
            argvalues = mark.args[1] if len(mark.args) > 1 else mark.kwargs.get("argvalues", [])
            with suppress(TypeError):
                sets *= len(argvalues)
        count += sets
    return count


@pytest.mark.parametrize("shift_days", [1, 40])
def test_clock_shift_guard(tmp_path, shift_days) -> None:
    """A shifted underlying clock must not move any golden.

    The child pytest run shifts the real ``datetime``/``date``/``time``
    sources before importing dataprune; the fixed pin must absorb the
    shift completely, so every case is byte-identical to its golden.
    The child excludes this guard itself (it would recurse) and never
    captures goldens. The marker proves the shift actually loaded:
    without it a silently unshifted run would pass vacuously. The
    child's summary must report every non-guard case passed and none
    skipped: a child that skipped every case would otherwise pass
    with the same exit code.
    """
    expected = _expected_child_case_count()
    import subprocess
    import sys

    root = Path(__file__).resolve().parent.parent.parent
    site_dir = tmp_path / "shifted_site"
    site_dir.mkdir()
    (site_dir / "sitecustomize.py").write_text(_SHIFT_SITECUSTOMIZE)
    marker = tmp_path / "shifted.marker"
    env = dict(os.environ)
    env.pop("SCAN_DIFFERENTIAL_UPDATE_GOLDENS", None)
    env["SCAN_CLOCK_SHIFT_DAYS"] = str(shift_days)
    env["SCAN_CLOCK_SHIFT_MARKER"] = str(marker)
    env["PYTHONPATH"] = str(site_dir) + os.pathsep + env.get("PYTHONPATH", "")
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "tests/services/test_scan_differential.py",
            "-q",
            "-p",
            "no:cacheprovider",
            "-o",
            "addopts=",
            "-k",
            "not clock_shift_guard",
            "--basetemp",
            str(tmp_path / "inner"),
        ],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert marker.exists(), "shift sitecustomize did not load in the child run"
    summary = next(
        (
            line
            for line in reversed(result.stdout.splitlines())
            if ("passed" in line or "skipped" in line) and " in " in line
        ),
        "",
    )
    assert summary, (
        "child run reported no summary, so no case ran: "
        + result.stdout[-3000:]
        + result.stderr[-3000:]
    )
    passed_match = re.search(r"(\d+) passed", summary)
    skipped_match = re.search(r"(\d+) skipped", summary)
    passed = int(passed_match.group(1)) if passed_match else 0
    skipped = int(skipped_match.group(1)) if skipped_match else 0
    assert passed == expected, (
        f"child run passed {passed} of {expected} cases: " + result.stdout[-3000:]
    )
    assert skipped == 0, f"child run skipped {skipped} cases: " + result.stdout[-3000:]
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-3000:]
