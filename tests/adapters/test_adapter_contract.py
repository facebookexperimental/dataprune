# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Shared adapter contract suite: the same boundary checks against every adapter.

Each case builds an adapter from recorded or deterministic data and names
the columns its source has no evidence for. Every registered adapter must
have a case: test_every_registered_adapter_has_a_contract_case fails CI
for one that does not. Cases never reach a live backend: subprocess and
network calls fail the test. Registration-time signature checks and the pipeline's per-table
shape refusal live in test_adapter_contract_checks.py; this suite checks
what an adapter instance returns.

Run on its own with ``pytest tests/adapters/test_adapter_contract.py``.
"""

from __future__ import annotations

import socket
import subprocess
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

import pytest
from databricks_canned import fixture_rows as databricks_fixture_rows
from databricks_canned import inventory_handler as databricks_inventory_handler
from databricks_canned import make_adapter as make_databricks_adapter
from helpers import FIXTURES_DIR
from snowflake_canned import FQN as SNOWFLAKE_FQN
from snowflake_canned import TABLE as SNOWFLAKE_TABLE
from snowflake_canned import FakeScript
from snowflake_canned import make_adapter as make_snowflake_adapter
from toy_adapter import ToyAdapter

from dataprune.adapters import ADAPTER_REGISTRY
from dataprune.adapters._contract import (
    AdapterApiVersionError,
    AdapterContractError,
    LineageUnavailableError,
    LineageUndeterminableError,
    provides_protocol,
    validate_columns_result,
    validate_usage_result,
)
from dataprune.adapters.databricks.statements import RECENCY_SQL as DATABRICKS_RECENCY_SQL
from dataprune.adapters.dbt_adapter import DbtAdapter
from dataprune.adapters.duckdb_adapter import DuckDBAdapter
from dataprune.adapters.options import AdapterOptionsError
from dataprune.adapters.protocols import (
    CleanupListCoverageProvider,
    CleanupListProvider,
    CleanupListVersionProvider,
    ColumnAge,
    DescribedAdapter,
    Failed,
    KeepAliveCheckProvider,
    KeepAliveProvider,
    Known,
    LineageProvider,
    OwnerContactProvider,
    OwnerProvider,
    OwnerWarningsProvider,
    RecencyCheckpoint,
    RecencyCheckpointProvider,
    SchemaWarningsProvider,
    UsageAsOfProvider,
)
from dataprune.core import adapter_values
from dataprune.core.config import DataPruneConfig
from dataprune.core.pipeline import DataPrunePipeline, _declared_capabilities_of
from dataprune.core.runs import RunRecord

FIXTURES = FIXTURES_DIR
DBT_MANIFEST = FIXTURES / "dbt_manifest.json"
DBT_TABLE = "model.jaffle_shop.stg_orders"
WINDOW_DAYS = 30
# The recorded Databricks demo table was ~3.6 days old: at 3 days every
# column is proven old, so each provider's positive path is exercised.
RECENCY_MIN_AGE_DAYS = 3


@dataclass(frozen=True)
class ContractCase:
    name: str
    make: Callable[[], Any]
    table: str
    # Columns the source has no query count / creation date for: the
    # adapter must report them as unknown, never as 0 or a guessed date.
    unknown_usage: frozenset[str] = frozenset()
    unknown_created: frozenset[str] = frozenset()
    # False when the source cannot measure usage for the table at all:
    # the adapter must return [] (fail closed), never rows of zeros.
    expects_usage: bool = True
    # Columns the recency checkpoint proves older than RECENCY_MIN_AGE_DAYS;
    # empty for an adapter without a checkpoint.
    proven_old: frozenset[str] = frozenset()
    # Distinguishes several cases for one adapter in test ids.
    variant: str = ""


_DBT_COLUMNS = frozenset({"order_id", "customer_id", "amount", "status"})
_DATABRICKS_TABLE = "main.demo.wide_events"


def _databricks_recorded(sql: str, _params: dict[str, Any]) -> list[tuple[Any, ...]] | None:
    # Exact template: the lineage view queries share fragments with it.
    return databricks_fixture_rows("recency-demo.json") if sql == DATABRICKS_RECENCY_SQL else None


def _databricks_recency_fails(sql: str, _params: dict[str, Any]) -> None:
    if sql == DATABRICKS_RECENCY_SQL:
        raise RuntimeError("canned recency failure")


def _make_databricks(on_sql: Any = _databricks_recorded, **inventory: Any) -> Any:
    handler = databricks_inventory_handler(on_sql=on_sql, **inventory)
    return make_databricks_adapter(handler, table_name=_DATABRICKS_TABLE)[0]


_DATABRICKS_COLUMNS = frozenset({"user_id", "event_name", "Mixed_Case"})
_SNOWFLAKE_COLUMNS = frozenset({"A", "B", "C"})


CASES = [
    ContractCase(
        name="duckdb",
        make=lambda: DuckDBAdapter(table_name="contract_table", num_columns=12, seed=7),
        table="contract_table",
    ),
    ContractCase(
        # dbt artifacts carry no query log and no creation dates.
        name="dbt",
        make=lambda: DbtAdapter(manifest_path=str(DBT_MANIFEST), table_name=DBT_TABLE),
        table=DBT_TABLE,
        unknown_usage=_DBT_COLUMNS,
        unknown_created=_DBT_COLUMNS,
    ),
    ContractCase(
        name="toy",
        make=lambda: ToyAdapter(table_name="toy_table"),
        table="toy_table",
        unknown_usage=frozenset({"mystery_col"}),
    ),
    ContractCase(
        # System tables give explicit zeros; no per-column creation date.
        name="databricks",
        make=_make_databricks,
        table=_DATABRICKS_TABLE,
        unknown_created=_DATABRICKS_COLUMNS,
        proven_old=_DATABRICKS_COLUMNS,
    ),
    ContractCase(
        # No read events in the window: a latency gap and a never-read
        # table look the same, so usage is unknown for every column.
        name="databricks",
        variant="no-read-events",
        make=lambda: _make_databricks(
            read_events=databricks_fixture_rows("read-events-none.json")[0]
        ),
        table=_DATABRICKS_TABLE,
        unknown_usage=_DATABRICKS_COLUMNS,
        unknown_created=_DATABRICKS_COLUMNS,
        proven_old=_DATABRICKS_COLUMNS,
        expects_usage=False,
    ),
    ContractCase(
        # The age query fails: no column may read as proven old.
        name="databricks",
        variant="recency-query-failed",
        make=lambda: _make_databricks(on_sql=_databricks_recency_fails),
        table=_DATABRICKS_TABLE,
        unknown_created=_DATABRICKS_COLUMNS,
    ),
    ContractCase(
        # Query history reads A once; information_schema has no column dates.
        name="snowflake",
        make=lambda: make_snowflake_adapter(FakeScript(usage_agg_rows=[(SNOWFLAKE_FQN, "A", 1)])),
        table=SNOWFLAKE_TABLE,
        unknown_created=_SNOWFLAKE_COLUMNS,
        proven_old=_SNOWFLAKE_COLUMNS,
    ),
    ContractCase(
        # Not in ACCOUNT_USAGE.TABLES (shared, or newer than the usage
        # latency): the access history is incomplete, so usage is unknown.
        name="snowflake",
        variant="not-in-account-usage",
        make=lambda: make_snowflake_adapter(
            FakeScript(usage_agg_rows=[(SNOWFLAKE_FQN, "A", 1)], in_account_usage=False)
        ),
        table=SNOWFLAKE_TABLE,
        unknown_usage=_SNOWFLAKE_COLUMNS,
        unknown_created=_SNOWFLAKE_COLUMNS,
        proven_old=_SNOWFLAKE_COLUMNS,
        expects_usage=False,
    ),
]


@pytest.fixture(autouse=True)
def _no_live_backend(monkeypatch):
    """Fail any case that shells out or opens a connection instead of using recorded data.

    Attempts are recorded and checked after the test, so an adapter that
    swallows the refusal (a broad ``except``) still fails.
    """
    attempts: list[str] = []

    def refuse(*args, **kwargs):
        attempts.append(repr(args[:2]))
        raise AssertionError("contract cases must not reach a live backend")

    monkeypatch.setattr(subprocess, "Popen", refuse)
    monkeypatch.setattr(socket.socket, "connect", refuse)
    yield
    assert not attempts, f"contract case reached a live backend: {attempts}"


def _ids(case: ContractCase) -> str:
    return f"{case.name}-{case.variant}" if case.variant else case.name


# ---------------------------------------------------------------------------
# Checks. Plain functions so the negative tests below can prove each one
# fails on a nonconforming adapter.
# ---------------------------------------------------------------------------


def check_required_shapes(case: ContractCase) -> None:
    adapter = case.make()
    columns = validate_columns_result(case.name, case.table, adapter.get_all_columns(case.table))
    usage = validate_usage_result(
        case.name,
        case.table,
        adapter_values.usage_rows(adapter.get_column_usage(case.table, WINDOW_DAYS), case.name),
    )
    # Empty case data would pass every check without exercising it.
    assert columns, "case data must yield at least one schema column"
    assert all(
        adapter_values.schema_kind(column.kind) is None
        or isinstance(adapter_values.schema_kind(column.kind), str)
        for column in columns
    )
    if case.expects_usage:
        assert usage, "case data must yield at least one usage row"
    else:
        assert usage == [], f"usage is unknown for this case, but rows came back: {usage}"


def check_case_builds_registered_class(case: ContractCase) -> None:
    if case.name in ADAPTER_REGISTRY:
        built = type(case.make())
        assert built is ADAPTER_REGISTRY[case.name], (
            f"case {case.name!r} builds {built.__name__}, "
            f"but {case.name!r} is registered as {ADAPTER_REGISTRY[case.name].__name__}"
        )


def check_unknown_stays_unknown(case: ContractCase) -> None:
    adapter = case.make()
    schema = {col.name for col in adapter.get_all_columns(case.table)}
    # A misspelled unknown name would otherwise pass silently.
    strays = (case.unknown_usage | case.unknown_created) - schema
    assert not strays, f"unknown names that are not schema columns: {sorted(strays)}"
    rows = {
        row.name: row
        for row in adapter_values.usage_rows(
            adapter.get_column_usage(case.table, WINDOW_DAYS), case.name
        )
    }
    # A column absent from the usage result is already unknown.
    fabricated_usage = {
        name: rows[name].query_count
        for name in case.unknown_usage & rows.keys()
        if rows[name].query_count is not None
    }
    fabricated_dates = {
        name: rows[name].created_date
        for name in case.unknown_created & rows.keys()
        if rows[name].created_date != ""
    }
    assert not fabricated_usage, f"unknown usage reported as a count: {fabricated_usage}"
    assert not fabricated_dates, f"unknown creation date reported as a date: {fabricated_dates}"


def _provider_if(adapter: Any, protocol: Any) -> Any:
    """Wire an optional provider the way the scan does: by protocol, else None."""
    if not provides_protocol(adapter, protocol):
        return None
    # The pipeline wraps lineage, team and cleanup; keep-alive wraps
    # where its adapter fallback is wired.
    return adapter_values.KeepAliveView(adapter) if protocol is KeepAliveProvider else adapter


# Capability -> the protocol that wires it (None: carried by the schema).
_GUARDED_CAPABILITIES: dict[str, Any] = {
    "lineage": LineageProvider,
    "keep_alive": KeepAliveProvider,
    "cleanup_list": CleanupListProvider,
    "column_kind": None,
}


def check_absent_capabilities_not_passed(case: ContractCase) -> None:
    adapter = case.make()
    config = DataPruneConfig(table=case.table, adapter={"type": case.name})
    # Off by default: with it off, a wired lineage provider is never called.
    config.lineage_guard.enabled = True
    pipeline = DataPrunePipeline(
        usage_provider=adapter,
        schema_provider=adapter,
        lineage_provider=_provider_if(adapter, LineageProvider),
        owner_provider=_provider_if(adapter, OwnerProvider),
        keep_alive_provider=_provider_if(adapter, KeepAliveProvider),
        cleanup_list_provider=_provider_if(adapter, CleanupListProvider),
        config=config,
    )
    record = RunRecord.from_result(pipeline.run(case.table), run_id="contract", adapter=case.name)
    declared = _declared_capabilities_of(adapter) or {}
    for capability, protocol in _GUARDED_CAPABILITIES.items():
        declared_absent = declared.get(capability) is False
        unwired = protocol is not None and not provides_protocol(adapter, protocol)
        if declared_absent:
            assert capability in record.not_applicable, (
                f"{capability} is declared absent but does not read NOT APPLICABLE"
            )
        elif unwired:
            assert capability in record.not_evaluated + record.not_applicable, (
                f"{capability} has no provider but was evaluated"
            )


def _is_str_dict(value: Any) -> bool:
    return isinstance(value, dict) and all(
        isinstance(k, str) and isinstance(v, str) for k, v in value.items()
    )


def _is_str_list(value: Any) -> bool:
    return isinstance(value, list) and all(isinstance(item, str) for item in value)


def _is_optional_str(value: Any) -> bool:
    return value is None or isinstance(value, str)


def _is_optional_nonblank_str(value: Any) -> bool:
    return value is None or (isinstance(value, str) and bool(value.strip()))


def _check_column_hooks(adapter: Any, table: str, column: str) -> None:
    if provides_protocol(adapter, LineageProvider):
        for hook in ("get_downstream_consumers", "get_non_blocking_consumers"):
            fn = getattr(adapter_values.LineageView(adapter), hook, None)
            if fn is None:
                continue
            try:
                consumers = fn(table, column)
            except LineageUndeterminableError:
                # A by-design gap. A plain LineageUnavailableError means the
                # backend failed, which in a hermetic case is missing data.
                continue
            assert _is_str_list(consumers), f"{hook}({column!r}) returned {consumers!r}"
    if provides_protocol(adapter, OwnerProvider):
        owner = adapter_values.OwnerView(adapter).resolve_owner(table, column)
        assert _is_optional_str(owner), f"resolve_owner({column!r}) returned {owner!r}"
    if provides_protocol(adapter, OwnerContactProvider):
        contact = adapter_values.OwnerContactView(adapter).resolve_owner_contact(table, column)
        assert _is_optional_str(contact), f"resolve_owner_contact({column!r}) returned {contact!r}"
    if provides_protocol(adapter, KeepAliveCheckProvider):
        held = adapter_values.KeepAliveView(adapter).is_keep_alive(table, column)
        assert isinstance(held, bool), f"is_keep_alive({column!r}) returned {held!r}"
    if provides_protocol(adapter, KeepAliveProvider):
        tags = adapter_values.KeepAliveView(adapter).get_keep_alive_tags(table, column)
        assert isinstance(tags, list), f"get_keep_alive_tags({column!r}) returned {tags!r}"
    if provides_protocol(adapter, CleanupListProvider):
        listed = adapter_values.CleanupView(adapter).is_on_cleanup_list(table, column)
        assert isinstance(listed, bool), f"is_on_cleanup_list({column!r}) returned {listed!r}"
    if provides_protocol(adapter, CleanupListVersionProvider):
        version = adapter_values.CleanupView(adapter).get_cleanup_list_version(table, column)
        assert _is_optional_str(version), (
            f"get_cleanup_list_version({column!r}) returned {version!r}"
        )


def _check_table_hooks(adapter: Any, table: str) -> None:
    if provides_protocol(adapter, SchemaWarningsProvider):
        warnings = adapter.get_schema_warnings()
        assert _is_str_dict(warnings), f"get_schema_warnings() returned {warnings!r}"
        artifact_hook = getattr(adapter, "get_artifact_warnings", None)
        if artifact_hook is not None:
            artifact = artifact_hook(table)
            assert _is_str_dict(artifact), f"get_artifact_warnings() returned {artifact!r}"
    if provides_protocol(adapter, OwnerWarningsProvider):
        owners = adapter.get_owner_warnings()
        assert _is_str_dict(owners), f"get_owner_warnings() returned {owners!r}"
    if provides_protocol(adapter, DescribedAdapter):
        described = adapter.describe()
        assert isinstance(described, dict), f"describe() returned {described!r}"
    if provides_protocol(adapter, RecencyCheckpointProvider):
        checkpoint = adapter_values.checkpoint(
            adapter.get_recency_checkpoint_columns(table, RECENCY_MIN_AGE_DAYS), "contract", table
        )
        assert isinstance(checkpoint.columns, set), checkpoint.columns
        assert all(isinstance(c, str) for c in checkpoint.columns), checkpoint.columns
        assert checkpoint.status is None or isinstance(checkpoint.status, str), checkpoint.status
        for field in ("checkpoint_as_of", "warning", "max_as_of"):
            assert _is_optional_str(getattr(checkpoint, field)), (field, checkpoint)
    relation_hook = getattr(adapter, "get_relation_name", None)
    if relation_hook is not None:
        relation = adapter_values.relation(relation_hook(table))
        assert _is_optional_str(relation), f"get_relation_name() returned {relation!r}"
    if provides_protocol(adapter, UsageAsOfProvider):
        as_of = adapter_values.fetch_usage_as_of(adapter, table, "contract")
        assert _is_optional_str(as_of), f"usage_as_of() returned {as_of!r}"
    if provides_protocol(adapter, CleanupListCoverageProvider):
        covered = adapter_values.CleanupView(adapter).covers_table(table)
        assert isinstance(covered, bool), f"covers_table() returned {covered!r}"
    review_hook = getattr(adapter, "usage_review_reason", None)
    if review_hook is not None:
        reason = review_hook(table)
        assert _is_optional_nonblank_str(reason), f"usage_review_reason returned {reason!r}"
    static_hook = getattr(adapter, "usage_is_static_lineage_only", None)
    if static_hook is not None:
        static = static_hook()
        assert isinstance(static, bool), f"usage_is_static_lineage_only() returned {static!r}"


def check_recency_proves_only_expected_columns(case: ContractCase) -> None:
    """Age is proven only through the checkpoint, so it must not over-claim.

    An exact match catches a checkpoint that claims every column old when
    its query fails, as well as one that proves a column outside the schema.
    """
    adapter = case.make()
    if not provides_protocol(adapter, RecencyCheckpointProvider):
        assert not case.proven_old, "proven_old is set, but the adapter has no checkpoint"
        return
    schema = {col.name for col in adapter.get_all_columns(case.table)}
    proven = adapter_values.checkpoint(
        adapter.get_recency_checkpoint_columns(case.table, RECENCY_MIN_AGE_DAYS),
        case.name,
        case.table,
    ).columns
    assert proven <= schema, f"checkpoint proves non-schema columns: {sorted(proven - schema)}"
    assert proven == case.proven_old, (
        f"checkpoint proves {sorted(proven)}, expected {sorted(case.proven_old)}"
    )


def check_optional_providers_return_documented_shapes(case: ContractCase) -> None:
    """A present optional method is implemented: it returns its documented shape.

    An adapter without a capability omits the method or declares the
    capability false; a placeholder that raises or returns the wrong
    shape is a stub, not a provider. Every column is probed, so a
    method that answers only for some columns fails too.
    """
    adapter = case.make()
    for column in adapter.get_all_columns(case.table):
        _check_column_hooks(adapter, case.table, column.name)
    _check_table_hooks(adapter, case.table)


# Hook -> the provider core probes it on. Without that provider, core
# never calls the hook, so defining it alone is a silent no-op.
_COMPANION_PROVIDERS: dict[str, Any] = {
    "get_artifact_warnings": SchemaWarningsProvider,
    "get_non_blocking_consumers": LineageProvider,
    "get_cleanup_list_version": CleanupListProvider,
}


def check_hooks_have_their_companion_provider(case: ContractCase) -> None:
    adapter = case.make()
    orphans = sorted(
        f"{hook} needs {provider.__name__}"
        for hook, provider in _COMPANION_PROVIDERS.items()
        if callable(getattr(adapter, hook, None)) and not provides_protocol(adapter, provider)
    )
    assert not orphans, f"hooks core never calls: {orphans}"


# ---------------------------------------------------------------------------
# The suite, run against every adapter.
# ---------------------------------------------------------------------------


def test_every_registered_adapter_has_a_contract_case():
    # Only in-tree adapters need cases here: third-party adapters
    # carry their own cases.
    in_tree = {
        name
        for name, cls in ADAPTER_REGISTRY.items()
        if cls.__module__.startswith("dataprune.adapters.")
    }
    missing = sorted(in_tree - {case.name for case in CASES})
    assert not missing, f"add a ContractCase for: {missing}"


@pytest.mark.parametrize("case", CASES, ids=_ids)
def test_case_builds_the_registered_adapter_class(case):
    check_case_builds_registered_class(case)


@pytest.mark.parametrize("case", CASES, ids=_ids)
def test_required_providers_return_declared_shapes(case):
    check_required_shapes(case)


@pytest.mark.parametrize("case", CASES, ids=_ids)
def test_unknown_evidence_stays_unknown(case):
    check_unknown_stays_unknown(case)


@pytest.mark.parametrize("case", CASES, ids=_ids)
def test_absent_optional_capabilities_never_pass(case):
    check_absent_capabilities_not_passed(case)


@pytest.mark.parametrize("case", CASES, ids=_ids)
def test_optional_providers_return_documented_shapes(case):
    check_optional_providers_return_documented_shapes(case)


@pytest.mark.parametrize("case", CASES, ids=_ids)
def test_recency_proves_only_expected_columns(case):
    check_recency_proves_only_expected_columns(case)


@pytest.mark.parametrize("case", CASES, ids=_ids)
def test_optional_hooks_have_their_companion_provider(case):
    check_hooks_have_their_companion_provider(case)


# ---------------------------------------------------------------------------
# The suite rejects nonconforming adapters.
# ---------------------------------------------------------------------------


class _NameListColumnsToy(ToyAdapter):
    def get_all_columns(self, table):
        return [col.name for col in super().get_all_columns(table)]


class _ZeroForUnknownToy(ToyAdapter):
    def get_column_usage(self, table, window_days):
        return [
            replace(
                row,
                query_count=row.query_count if isinstance(row.query_count, Known) else Known(0),
            )
            for row in super().get_column_usage(table, window_days)
        ]


class _StubCleanupListToy(ToyAdapter):
    def is_on_cleanup_list(self, table, column):
        raise NotImplementedError


class _BlankReviewReasonToy(ToyAdapter):
    def usage_review_reason(self, table):
        return "  "


class _EmptyUsageToy(ToyAdapter):
    def get_column_usage(self, table, window_days):
        return []


class _OneColumnLineageToy(ToyAdapter):
    def get_downstream_consumers(self, table, column):
        return Known([]) if column == "old_unused" else Known(None)


class _FailingLineageToy(ToyAdapter):
    def get_downstream_consumers(self, table, column):
        return Failed("backend failed")


class _GhostCheckpointToy(ToyAdapter):
    def get_recency_checkpoint_columns(self, table, min_age_days):
        return RecencyCheckpoint(
            Known({name: Known(ColumnAge(True)) for name in ("old_unused", "ghost_col")})
        )


class _NoLineageToy(ToyAdapter):
    get_downstream_consumers = None  # Not a LineageProvider.


class _OrphanArtifactWarningsToy(ToyAdapter):
    get_schema_warnings = None  # Not a SchemaWarningsProvider.

    def get_artifact_warnings(self, table):
        return {}


def _toy_case(cls: type[ToyAdapter]) -> ContractCase:
    return ContractCase(
        name="toy",
        make=lambda: cls(table_name="toy_table"),
        table="toy_table",
        unknown_usage=frozenset({"mystery_col"}),
    )


def test_suite_rejects_wrong_return_shape():
    with pytest.raises(AdapterContractError, match="list\\[SchemaColumn\\]"):
        check_required_shapes(_toy_case(_NameListColumnsToy))


def test_suite_rejects_fabricated_zero_usage():
    with pytest.raises(AssertionError, match="mystery_col"):
        check_unknown_stays_unknown(_toy_case(_ZeroForUnknownToy))


def test_suite_rejects_rows_when_usage_is_unknown():
    case = ContractCase(
        name="toy",
        make=lambda: _ZeroForUnknownToy(table_name="toy_table"),
        table="toy_table",
        expects_usage=False,
    )
    with pytest.raises(AssertionError, match="usage is unknown for this case"):
        check_required_shapes(case)


def test_suite_rejects_unknown_name_outside_schema():
    case = ContractCase(
        name="toy",
        make=lambda: ToyAdapter(table_name="toy_table"),
        table="toy_table",
        unknown_usage=frozenset({"mystery_colm"}),
    )
    with pytest.raises(AssertionError, match="mystery_colm"):
        check_unknown_stays_unknown(case)


def test_suite_rejects_stub_optional_provider():
    with pytest.raises(NotImplementedError):
        check_optional_providers_return_documented_shapes(_toy_case(_StubCleanupListToy))


def test_suite_rejects_blank_usage_review_reason():
    with pytest.raises(AssertionError, match="usage_review_reason"):
        check_optional_providers_return_documented_shapes(_toy_case(_BlankReviewReasonToy))


def test_suite_rejects_empty_case_data():
    with pytest.raises(AssertionError, match="at least one usage row"):
        check_required_shapes(_toy_case(_EmptyUsageToy))


def test_suite_rejects_case_building_another_class():
    case = ContractCase(name="duckdb", make=lambda: ToyAdapter("t"), table="t")
    with pytest.raises(AssertionError, match="registered as DuckDBAdapter"):
        check_case_builds_registered_class(case)


def test_suite_rejects_provider_answering_only_some_columns():
    with pytest.raises(AssertionError, match="get_downstream_consumers"):
        check_optional_providers_return_documented_shapes(_toy_case(_OneColumnLineageToy))


def test_suite_rejects_lineage_backend_failure():
    with pytest.raises(LineageUnavailableError, match="backend failed"):
        check_optional_providers_return_documented_shapes(_toy_case(_FailingLineageToy))


def test_suite_rejects_checkpoint_proving_non_schema_column():
    with pytest.raises(AssertionError, match="ghost_col"):
        check_recency_proves_only_expected_columns(_toy_case(_GhostCheckpointToy))


def test_unwired_lineage_reads_not_evaluated():
    check_absent_capabilities_not_passed(_toy_case(_NoLineageToy))


def test_suite_rejects_hook_without_its_companion_provider():
    with pytest.raises(AssertionError, match="get_artifact_warnings needs SchemaWarningsProvider"):
        check_hooks_have_their_companion_provider(_toy_case(_OrphanArtifactWarningsToy))


def test_adapter_contract_family_parents():
    """Contract errors share the product base, not ValueError.

    The option error is untouched: it stays a ValueError, and its
    stable import still works.
    """
    from dataprune.errors import DataPruneError

    assert issubclass(AdapterApiVersionError, DataPruneError)
    assert issubclass(AdapterContractError, DataPruneError)
    assert not issubclass(AdapterApiVersionError, ValueError)
    assert not issubclass(AdapterContractError, ValueError)
    assert issubclass(AdapterOptionsError, ValueError)
