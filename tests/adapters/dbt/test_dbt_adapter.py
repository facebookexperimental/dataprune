# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""dbt adapter — manifest-only, sqlglot out of scope, usage unknown."""

from __future__ import annotations

import json
from datetime import date

import pytest
from helpers import fixture_path

from dataprune.adapters._contract import validate_usage_result
from dataprune.adapters.dbt_adapter import DbtAdapter, DbtArtifactError, DbtNodeNotFoundError
from dataprune.adapters.protocols import (
    NOT_REPORTED,
    AmbiguousTableError,
    Failed,
    Known,
    ManifestRequiredError,
    Unknown,
)
from dataprune.core.adapter_values import usage_rows

FIXTURE = fixture_path("dbt_manifest.json")


def test_identifier_pattern_cache_stays_bounded():
    """Matching many distinct names never grows the pattern cache past its bound."""
    from dataprune.adapters import dbt_adapter

    dbt_adapter._identifier_pattern.cache_clear()
    for index in range(5000):
        dbt_adapter._mentions_identifier("select 1 as x", f"col_{index}")
    assert dbt_adapter._identifier_pattern.cache_info().currsize <= 4096


def _adapter_from_fixture(**kwargs) -> DbtAdapter:
    return DbtAdapter(manifest_path=FIXTURE, **kwargs)


def _manifest_with_version(version_url: str) -> dict:
    data = json.loads(FIXTURE.read_text())
    data["metadata"]["dbt_schema_version"] = version_url
    return data


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# SchemaProvider
# ---------------------------------------------------------------------------


def test_get_all_columns_returns_catalog_or_documented():
    adapter = _adapter_from_fixture()
    cols = adapter.get_all_columns("stg_orders")
    # from manifest fixture: order_id, customer_id, amount, status
    assert {c.name for c in cols} == {"order_id", "customer_id", "amount", "status"}


def test_get_all_columns_accepts_unique_id():
    adapter = _adapter_from_fixture()
    assert {c.name for c in adapter.get_all_columns("model.jaffle_shop.stg_orders")} == {
        "order_id",
        "customer_id",
        "amount",
        "status",
    }


# ---------------------------------------------------------------------------
# UsageProvider — must be UNKNOWN, not zero
# ---------------------------------------------------------------------------


def test_usage_is_unknown_not_zero():
    adapter = _adapter_from_fixture()
    usage = adapter.get_column_usage("stg_orders", window_days=30)

    assert all(isinstance(m.query_count, Unknown) for m in usage)
    # And table name preserved
    assert all(m.table == "stg_orders" for m in usage)


def test_usage_does_not_fabricate_created_date():
    adapter = _adapter_from_fixture()
    usage = adapter.get_column_usage("stg_orders", 30)

    assert all(col.created_on is NOT_REPORTED for col in usage)


def test_window_days_ignored():
    adapter = _adapter_from_fixture()
    one = {m.name: m.query_count for m in adapter.get_column_usage("stg_orders", 1)}
    thirty = {m.name: m.query_count for m in adapter.get_column_usage("stg_orders", 30)}
    assert one == thirty


def test_proven_age_from_catalog_last_modified(tmp_path):
    # Build minimal manifest + catalog where catalog has last_modified
    manifest = {
        "metadata": {"dbt_schema_version": "https://schemas.getdbt.com/dbt/manifest/v12.json"},
        "nodes": {
            "model.test.orders": {
                "unique_id": "model.test.orders",
                "name": "orders",
                "resource_type": "model",
                "columns": {"amount": {"name": "amount"}},
                "depends_on": {"nodes": []},
                "compiled_code": "select 1 as amount",
            },
        },
        "child_map": {},
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))

    catalog = {
        "metadata": {"dbt_schema_version": "https://schemas.getdbt.com/dbt/catalog/v1.json"},
        "nodes": {
            "model.test.orders": {
                "columns": {"amount": {"type": "DECIMAL", "index": 1}},
                "stats": {"last_modified": {"value": "2024-06-01 08:00UTC", "include": True}},
            },
        },
    }
    catalog_path = tmp_path / "catalog.json"
    catalog_path.write_text(json.dumps(catalog))

    adapter = DbtAdapter(manifest_path=manifest_path, catalog_path=catalog_path)
    usage = adapter.get_column_usage("orders", 30)
    assert len(usage) == 1
    col = usage[0]
    assert col.created_on is NOT_REPORTED
    assert isinstance(col.proven_age, Known)
    assert col.proven_age.value.ge_days > 0
    assert col.proven_age.value.as_of == date(2024, 6, 1)
    assert type(col.proven_age.value.as_of) is date


def test_implausible_catalog_date_read_as_unknown_with_warning(tmp_path):
    # A 1900-01-01 last_modified is a placeholder, not a 46k-day proof:
    # the adapter reads it as unknown age with a scan warning instead
    # of failing the table on a proven age above the cap.
    manifest = {
        "metadata": {"dbt_schema_version": "https://schemas.getdbt.com/dbt/manifest/v12.json"},
        "nodes": {
            "model.test.orders": {
                "unique_id": "model.test.orders",
                "name": "orders",
                "resource_type": "model",
                "columns": {"amount": {"name": "amount"}},
                "depends_on": {"nodes": []},
                "compiled_code": "select 1 as amount",
            },
        },
        "child_map": {},
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))

    catalog = {
        "metadata": {"dbt_schema_version": "https://schemas.getdbt.com/dbt/catalog/v1.json"},
        "nodes": {
            "model.test.orders": {
                "columns": {"amount": {"type": "DECIMAL", "index": 1}},
                "stats": {"last_modified": {"value": "1900-01-01 08:00UTC", "include": True}},
            },
        },
    }
    catalog_path = tmp_path / "catalog.json"
    catalog_path.write_text(json.dumps(catalog))

    adapter = DbtAdapter(manifest_path=manifest_path, catalog_path=catalog_path)
    usage = adapter.get_column_usage("orders", 30)
    assert len(usage) == 1
    col = usage[0]
    assert col.proven_age is NOT_REPORTED
    warnings = adapter.get_schema_warnings()
    assert any("1900-01-01" in msg and "unknown" in msg for msg in warnings.values())
    # The usage still validates: the table does not fail.
    mapped = usage_rows(usage, "dbt")
    assert validate_usage_result("dbt", "orders", mapped) == mapped


def test_epoch_zero_catalog_date_read_as_unknown(tmp_path):
    # Epoch 0 is the classic unknown sentinel, not ~20782 days of proof.
    manifest = {
        "metadata": {"dbt_schema_version": "https://schemas.getdbt.com/dbt/manifest/v12.json"},
        "nodes": {
            "model.test.orders": {
                "unique_id": "model.test.orders",
                "name": "orders",
                "resource_type": "model",
                "columns": {"amount": {"name": "amount"}},
                "depends_on": {"nodes": []},
                "compiled_code": "select 1 as amount",
            },
        },
        "child_map": {},
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    catalog = {
        "metadata": {"dbt_schema_version": "https://schemas.getdbt.com/dbt/catalog/v1.json"},
        "nodes": {
            "model.test.orders": {
                "columns": {"amount": {"type": "DECIMAL", "index": 1}},
                "stats": {"last_modified": {"value": "1970-01-01 00:00UTC", "include": True}},
            },
        },
    }
    catalog_path = tmp_path / "catalog.json"
    catalog_path.write_text(json.dumps(catalog))
    adapter = DbtAdapter(manifest_path=manifest_path, catalog_path=catalog_path)
    (col,) = adapter.get_column_usage("orders", 30)
    assert col.proven_age is NOT_REPORTED
    assert any(
        "1970-01-01" in msg and "unknown" in msg for msg in adapter.get_schema_warnings().values()
    )


def test_just_after_floor_catalog_date_proves_age(tmp_path):
    # 1990-01-02 is past the floor: it proves age like any normal date.
    manifest = {
        "metadata": {"dbt_schema_version": "https://schemas.getdbt.com/dbt/manifest/v12.json"},
        "nodes": {
            "model.test.orders": {
                "unique_id": "model.test.orders",
                "name": "orders",
                "resource_type": "model",
                "columns": {"amount": {"name": "amount"}},
                "depends_on": {"nodes": []},
                "compiled_code": "select 1 as amount",
            },
        },
        "child_map": {},
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    catalog = {
        "metadata": {"dbt_schema_version": "https://schemas.getdbt.com/dbt/catalog/v1.json"},
        "nodes": {
            "model.test.orders": {
                "columns": {"amount": {"type": "DECIMAL", "index": 1}},
                "stats": {"last_modified": {"value": "1990-01-02 08:00UTC", "include": True}},
            },
        },
    }
    catalog_path = tmp_path / "catalog.json"
    catalog_path.write_text(json.dumps(catalog))
    adapter = DbtAdapter(manifest_path=manifest_path, catalog_path=catalog_path)
    (col,) = adapter.get_column_usage("orders", 30)
    assert isinstance(col.proven_age, Known) and col.proven_age.value.ge_days > 0
    assert col.proven_age.value.as_of == date(1990, 1, 2)


# ---------------------------------------------------------------------------
# LineageProvider — static lineage from manifest
# ---------------------------------------------------------------------------


def test_downstream_consumers_via_child_map():
    adapter = _adapter_from_fixture()
    # stg_orders -> orders (orders references amount as order_amount via token match)
    consumers = adapter.get_downstream_consumers("stg_orders", "amount").value
    assert "model.jaffle_shop.orders" in consumers


def test_lineage_unknown_for_nonexistent_column():
    adapter = _adapter_from_fixture()
    assert isinstance(adapter.get_downstream_consumers("stg_orders", "no_such_column"), Unknown)


def test_lineage_unknown_for_unknown_table():
    adapter = _adapter_from_fixture()
    result = adapter.get_downstream_consumers("no_such_table", "order_id")
    assert isinstance(result, Failed)
    assert "cannot determine lineage" in result.error


def _star_adapter(tmp_path, sql: str) -> DbtAdapter:
    data = json.loads(FIXTURE.read_text())
    node = data["nodes"]["model.jaffle_shop.customer_summary"]
    node["compiled_code"] = sql
    node["columns"] = {}
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(data))
    return DbtAdapter(manifest_path=path)


def test_manifest_node_with_lone_surrogate_is_refused(tmp_path):
    data = json.loads(FIXTURE.read_text())
    node = data["nodes"]["model.jaffle_shop.customer_summary"]
    node["name"] = "bad\udcffname"
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(data))
    with pytest.raises(DbtArtifactError, match="lone surrogate"):
        DbtAdapter(manifest_path=path)


def test_select_star_counts_as_consumer_for_every_column(tmp_path):
    adapter = _star_adapter(tmp_path, 'select * from "analytics"."orders"')
    for column in ("order_id", "customer_id", "order_amount", "status"):
        assert (
            "model.jaffle_shop.customer_summary"
            in adapter.get_downstream_consumers("model.jaffle_shop.orders", column).value
        )


def test_select_qualified_star_counts_as_consumer(tmp_path):
    adapter = _star_adapter(tmp_path, 'select t.* from "analytics"."orders" t')
    assert (
        "model.jaffle_shop.customer_summary"
        in adapter.get_downstream_consumers("model.jaffle_shop.orders", "order_id").value
    )


def test_select_star_from_other_alias_does_not_count(tmp_path):
    adapter = _star_adapter(
        tmp_path,
        'select s.* from "analytics"."stg_orders" s '
        'join "analytics"."orders" o on s.order_id = o.order_id',
    )
    # customer_id appears nowhere in the SQL; only the other alias expands.
    assert adapter.get_downstream_consumers("model.jaffle_shop.orders", "customer_id").value == []


def test_count_star_does_not_count_as_reading_columns(tmp_path):
    adapter = _star_adapter(tmp_path, 'select count(*) from "analytics"."orders"')
    assert adapter.get_downstream_consumers("model.jaffle_shop.orders", "order_id").value == []


def test_select_star_except_fails_closed(tmp_path):
    adapter = _star_adapter(tmp_path, 'select * except (customer_id) from "analytics"."orders"')
    for column in ("order_id", "customer_id"):
        assert isinstance(
            adapter.get_downstream_consumers("model.jaffle_shop.orders", column), Unknown
        )


def test_dbt_adapter_has_no_owner_or_cleanup_list_provider(tmp_path):
    from dataprune.adapters._contract import provides_protocol
    from dataprune.adapters.protocols import CleanupListProvider, OwnerProvider

    adapter = _adapter_from_fixture()
    assert not provides_protocol(adapter, OwnerProvider)
    assert not provides_protocol(adapter, CleanupListProvider)
    assert adapter.declared_capabilities.get("cleanup_list") is False
    assert adapter.declared_capabilities.get("owner") is False


# ---------------------------------------------------------------------------
# Version handling — must fail with clear message, not KeyError
# ---------------------------------------------------------------------------


def test_unsupported_record_version_fails_clearly(tmp_path):
    manifest = _manifest_with_version("https://schemas.getdbt.com/dbt/manifest/v9.json")
    p = tmp_path / "manifest.json"
    p.write_text(json.dumps(manifest))

    with pytest.raises(DbtArtifactError) as exc:
        DbtAdapter(manifest_path=p)

    msg = str(exc.value).lower()
    assert "unsupported" in msg
    assert "v9" in msg
    # Must mention supported versions, not just KeyError
    assert "supported" in msg
    # Ensure not a raw KeyError
    assert "keyerror" not in msg


def test_missing_metadata_does_not_raise_keyerror(tmp_path):
    manifest = {
        "nodes": {
            "model.test.a": {
                "unique_id": "model.test.a",
                "name": "a",
                "resource_type": "model",
                "columns": {"x": {"name": "x"}},
                "depends_on": {"nodes": []},
            },
        },
    }
    p = tmp_path / "manifest.json"
    p.write_text(json.dumps(manifest))

    # Should not raise KeyError when metadata missing — either succeeds or raises
    # DbtArtifactError with clear message, but never KeyError
    try:
        adapter = DbtAdapter(manifest_path=p)
        # If it succeeds, it should still work
        assert [c.name for c in adapter.get_all_columns("a")] == ["x"]
    except DbtArtifactError as exc:
        assert "KeyError" not in type(exc).__name__
        assert "keyerror" not in str(exc.value).lower()
    except KeyError as exc:
        pytest.fail(f"Should not raise KeyError, got {exc!r}")


def test_truncated_manifest_is_error_not_empty_project(tmp_path):
    p = tmp_path / "manifest.json"
    p.write_text('{"nodes": {"model.unit.orders": {')

    with pytest.raises(DbtArtifactError) as exc:
        DbtAdapter(manifest_path=p)
    assert "not valid JSON" in str(exc.value)


def test_missing_manifest_fails_at_construction(tmp_path):
    with pytest.raises(DbtArtifactError) as exc:
        DbtAdapter(manifest_path=tmp_path / "nope" / "manifest.json")
    assert "not found" in str(exc.value).lower()


def test_missing_manifest_error_names_adapter_option_flag(tmp_path):
    """A missing manifest names `--adapter-option manifest=`, not the removed flag."""
    # Pins the `--adapter-option manifest=` wording.
    with pytest.raises(DbtArtifactError) as exc:
        DbtAdapter(manifest_path=tmp_path / "nope" / "manifest.json")
    assert "--adapter-option manifest=" in str(exc.value)
    assert "adapter.project_dir" in str(exc.value)
    assert "--adapter-option project_dir=DIR" in str(exc.value)
    assert "dbt.project_dir" not in str(exc.value)


def _relation_manifest() -> dict:
    def node(uid: str, name: str, resource_type: str, config: dict) -> dict:
        return {
            "unique_id": uid,
            "name": name,
            "resource_type": resource_type,
            "package_name": "demo",
            "schema": "analytics",
            "database": "prod",
            "alias": name,
            "columns": {"cold": {"name": "cold"}},
            "depends_on": {"nodes": []},
            "compiled_code": "select 1 as cold",
            "config": config,
        }

    return {
        "metadata": {"dbt_schema_version": "https://schemas.getdbt.com/dbt/manifest/v12.json"},
        "nodes": {
            "model.demo.orders": node("model.demo.orders", "orders", "model", {}),
            "model.demo.staging": node(
                "model.demo.staging", "staging", "model", {"materialized": "ephemeral"}
            ),
            "analysis.demo.report": node("analysis.demo.report", "report", "analysis", {}),
        },
        "child_map": {},
    }


def test_relation_name_is_none_for_ephemeral_model_and_analysis(tmp_path):
    """Ephemeral models and analyses are never built, so they have no relation."""
    adapter = DbtAdapter(manifest_path=_write_manifest(tmp_path, _relation_manifest()))
    assert isinstance(adapter.get_relation_name("model.demo.staging"), Unknown)
    assert isinstance(adapter.get_relation_name("analysis.demo.report"), Unknown)
    assert adapter.get_relation_name("model.demo.orders") == Known("prod.analytics.orders")


def test_artifact_warnings_name_missing_relation_for_ephemeral(tmp_path):
    """Scanning an ephemeral model records why it has no warehouse relation."""
    adapter = DbtAdapter(manifest_path=_write_manifest(tmp_path, _relation_manifest()))
    warnings = adapter.get_artifact_warnings("model.demo.staging")
    assert "dbt_no_relation" in warnings
    assert "no warehouse relation" in warnings["dbt_no_relation"]
    assert "dbt_no_relation" not in adapter.get_artifact_warnings("model.demo.orders")


def test_emit_refusal_refuses_ddl_for_never_in_catalog_record():
    """A stored never-in-catalog warning refuses DDL even with a relation set."""
    from types import SimpleNamespace

    record = SimpleNamespace(
        table="model.demo.orders",
        relation_name="prod.analytics.orders",
        warnings={"dbt_never_in_catalog": "never appears in catalog.json"},
    )
    refusal = DbtAdapter.emit_refusal(record, "ddl")
    assert refusal is not None
    assert "ephemeral" in refusal.lower()
    assert "no warehouse relation" in refusal.lower()


def test_emit_refusal_refuses_ddl_for_analysis_table():
    """An analysis table refuses DDL whatever relation the record holds."""
    from types import SimpleNamespace

    record = SimpleNamespace(
        table="analysis.demo.report",
        relation_name="prod.analytics.report",
        warnings={},
    )
    refusal = DbtAdapter.emit_refusal(record, "ddl")
    assert refusal is not None
    assert "no warehouse relation" in refusal.lower()


def _prefix_record(table: str, relation: str, manifest=None):
    from types import SimpleNamespace

    return SimpleNamespace(
        table=table,
        relation_name=relation,
        warnings={},
        adapter_data={"manifest": str(manifest)} if manifest is not None else {},
    )


def _ephemeral_manifest(tmp_path, *, materialized: str = "ephemeral"):
    proj = tmp_path / "proj"
    (proj / "target").mkdir(parents=True)
    data = _single_node_manifest()
    data["nodes"] = {
        "model.demo.eph": {
            "unique_id": "model.demo.eph",
            "name": "eph",
            "resource_type": "model",
            "package_name": "demo",
            "schema": "analytics",
            "database": "prod",
            "alias": "eph",
            "columns": {"hot": {"name": "hot"}},
            "depends_on": {"nodes": []},
            "compiled_code": "select 1 as hot",
            "config": {"materialized": materialized},
        }
    }
    return proj, _write_manifest(proj / "target", data)


def test_emit_refusal_refuses_prefix_ephemeral_record_via_default_manifest(tmp_path, monkeypatch):
    """A pre-fix record for an ephemeral model refuses via the default manifest."""
    proj, _manifest = _ephemeral_manifest(tmp_path)
    monkeypatch.chdir(proj)
    refusal = DbtAdapter.emit_refusal(
        _prefix_record("model.demo.eph", "prod.analytics.eph"), "ddl", {}
    )
    assert refusal is not None
    assert "no warehouse relation" in refusal.lower()


def test_emit_refusal_refuses_prefix_ephemeral_record_via_context_manifest(tmp_path, monkeypatch):
    """A manifest named in the emit context identifies a never-built model."""
    proj, manifest = _ephemeral_manifest(tmp_path)
    monkeypatch.chdir(tmp_path)
    refusal = DbtAdapter.emit_refusal(
        _prefix_record("model.demo.eph", "prod.analytics.eph"),
        "ddl",
        {"manifest": str(manifest)},
    )
    assert refusal is not None
    assert "no warehouse relation" in refusal.lower()
    assert proj.name == "proj"


def test_emit_refusal_allows_prefix_record_for_built_model(tmp_path, monkeypatch):
    """A pre-fix record for a built model still emits."""
    proj, _manifest = _ephemeral_manifest(tmp_path, materialized="table")
    monkeypatch.chdir(proj)
    refusal = DbtAdapter.emit_refusal(
        _prefix_record("model.demo.eph", "prod.analytics.eph"), "ddl", {}
    )
    assert refusal is None


def test_emit_refusal_prefix_record_without_manifest_refuses(tmp_path, monkeypatch):
    """With no manifest to consult, a record with a relation refuses DDL."""
    monkeypatch.chdir(tmp_path)
    refusal = DbtAdapter.emit_refusal(
        _prefix_record("model.demo.eph", "prod.analytics.eph"), "ddl", {}
    )
    assert refusal is not None
    assert "no manifest is available to confirm dbt builds it" in refusal
    assert "does not record the manifest it was scanned with" in refusal
    assert "Re-scan the table with this version from the project directory" in refusal
    assert "adapter.manifest" in refusal
    assert "--adapter-option" not in refusal
    record = _prefix_record("model.demo.eph", "prod.analytics.eph")
    assert DbtAdapter.emit_refusal(record, "cleanup-list", {}) is None
    assert DbtAdapter.emit_refusal(record, "markdown", {}) is None


def test_emit_refusal_prefix_record_with_unreadable_manifest_refuses(tmp_path, monkeypatch):
    """An unreadable default manifest refuses, naming the path and the error."""
    proj = tmp_path / "proj"
    (proj / "target").mkdir(parents=True)
    (proj / "target" / "manifest.json").write_text("{not json")
    monkeypatch.chdir(proj)
    refusal = DbtAdapter.emit_refusal(
        _prefix_record("model.demo.eph", "prod.analytics.eph"), "ddl", {}
    )
    assert refusal is not None
    assert "cannot read the dbt manifest at target/manifest.json" in refusal
    assert "not valid JSON" in refusal
    assert "dbt docs generate" in refusal


def test_emit_refusal_every_available_manifest_must_confirm(tmp_path, monkeypatch):
    """Recorded and working-directory manifests are both consulted."""
    proj, _default = _ephemeral_manifest(tmp_path / "here", materialized="table")
    _other, recorded = _ephemeral_manifest(tmp_path / "recorded", materialized="ephemeral")
    monkeypatch.chdir(proj)
    refusal = DbtAdapter.emit_refusal(
        _prefix_record("model.demo.eph", "prod.analytics.eph", recorded), "ddl", {}
    )
    assert refusal is not None
    assert "no warehouse relation" in refusal.lower()

    proj, _default = _ephemeral_manifest(tmp_path / "here-ephemeral", materialized="ephemeral")
    _other, recorded = _ephemeral_manifest(tmp_path / "recorded-table", materialized="table")
    monkeypatch.chdir(proj)
    refusal = DbtAdapter.emit_refusal(
        _prefix_record("model.demo.eph", "prod.analytics.eph", recorded), "ddl", {}
    )
    assert refusal is not None
    assert "no warehouse relation" in refusal.lower()


def _manifest_without_the_node(tmp_path, *, materialized="table"):
    proj, manifest = _ephemeral_manifest(tmp_path, materialized=materialized)
    data = json.loads(manifest.read_text())
    data["nodes"] = {"model.demo.other": data["nodes"]["model.demo.eph"]}
    manifest.write_text(json.dumps(data))
    return proj, manifest


def test_emit_refusal_checks_manifests_in_candidate_order(tmp_path, monkeypatch):
    """Config is checked first, then the recorded manifest, then the default."""
    _configured_proj, configured = _manifest_without_the_node(tmp_path / "configured")
    _recorded_proj, recorded = _ephemeral_manifest(tmp_path / "recorded", materialized="ephemeral")
    proj, _default = _ephemeral_manifest(tmp_path / "here", materialized="table")
    monkeypatch.chdir(proj)
    refusal = DbtAdapter.emit_refusal(
        _prefix_record("model.demo.eph", "prod.analytics.eph", recorded),
        "ddl",
        {"manifest": str(configured)},
    )
    assert refusal is not None
    assert f"not in the configured manifest at {configured}" in refusal

    _configured_proj, configured = _ephemeral_manifest(
        tmp_path / "configured-table", materialized="table"
    )
    _recorded_proj, recorded = _manifest_without_the_node(tmp_path / "recorded-missing")
    proj, _default = _ephemeral_manifest(tmp_path / "here-ephemeral", materialized="ephemeral")
    monkeypatch.chdir(proj)
    refusal = DbtAdapter.emit_refusal(
        _prefix_record("model.demo.eph", "prod.analytics.eph", recorded),
        "ddl",
        {"manifest": str(configured)},
    )
    assert refusal is not None
    assert f"not in the recorded manifest at {recorded}" in refusal


def _rework_manifest(manifest, *, project_name=None, nodes=None):
    data = json.loads(manifest.read_text())
    if project_name is not None:
        data["metadata"]["project_name"] = project_name
    if nodes is not None:
        data["nodes"] = nodes(data["nodes"])
    manifest.write_text(json.dumps(data))
    return manifest


def _finance_nodes(_nodes):
    return {
        "model.finance.orders": {
            "unique_id": "model.finance.orders",
            "name": "orders",
            "resource_type": "model",
            "package_name": "finance",
            "columns": {"cold": {"name": "cold"}},
            "depends_on": {"nodes": []},
            "compiled_code": "select 1 as cold",
            "config": {"materialized": "table"},
        }
    }


def test_emit_refusal_skips_another_projects_cwd_manifest(tmp_path, monkeypatch):
    """A cwd manifest naming another project, with no demo nodes, is skipped."""
    _other, recorded = _ephemeral_manifest(tmp_path / "recorded", materialized="table")
    proj, manifest = _ephemeral_manifest(tmp_path / "here", materialized="table")
    _rework_manifest(manifest, project_name="finance", nodes=_finance_nodes)
    monkeypatch.chdir(proj)
    assert (
        DbtAdapter.emit_refusal(
            _prefix_record("model.demo.eph", "prod.analytics.eph", recorded), "ddl", {}
        )
        is None
    )


def test_emit_refusal_project_name_makes_a_manifest_same_project(tmp_path, monkeypatch):
    """A manifest naming the package refuses when it lacks the node."""
    _other, recorded = _ephemeral_manifest(tmp_path / "recorded", materialized="table")
    proj, manifest = _ephemeral_manifest(tmp_path / "here", materialized="table")
    _rework_manifest(manifest, project_name="demo", nodes=_finance_nodes)
    monkeypatch.chdir(proj)
    refusal = DbtAdapter.emit_refusal(
        _prefix_record("model.demo.eph", "prod.analytics.eph", recorded), "ddl", {}
    )
    assert refusal is not None
    assert f"not in the working directory's manifest at {manifest}" in refusal


def test_emit_refusal_same_package_without_project_name_refuses(tmp_path, monkeypatch):
    """A same-package manifest the node was renamed away from refuses."""
    _other, recorded = _ephemeral_manifest(tmp_path / "recorded", materialized="table")
    proj, manifest = _manifest_without_the_node(tmp_path / "here")
    monkeypatch.chdir(proj)
    refusal = DbtAdapter.emit_refusal(
        _prefix_record("model.demo.eph", "prod.analytics.eph", recorded), "ddl", {}
    )
    assert refusal is not None
    assert f"not in the working directory's manifest at {manifest}" in refusal


def test_emit_refusal_installed_package_node_counts_as_same_project(tmp_path, monkeypatch):
    """Control: node presence places an installed package in the root manifest."""
    _proj, manifest = _ephemeral_manifest(tmp_path / "recorded", materialized="table")

    def installed(nodes):
        node = dict(nodes["model.demo.eph"])
        node.update(unique_id="model.dbt_utils.x", name="x", package_name="dbt_utils", alias="x")
        return {**nodes, "model.dbt_utils.x": node}

    _rework_manifest(manifest, project_name="demo", nodes=installed)
    monkeypatch.chdir(tmp_path)
    assert (
        DbtAdapter.emit_refusal(
            _prefix_record("model.dbt_utils.x", "prod.analytics.x", manifest), "ddl", {}
        )
        is None
    )


def test_emit_refusal_only_another_projects_cwd_manifest_names_it(tmp_path, monkeypatch):
    """The another-project message fires for the working directory alone."""
    proj, manifest = _ephemeral_manifest(tmp_path / "here", materialized="table")
    _rework_manifest(manifest, project_name="finance", nodes=_finance_nodes)
    monkeypatch.chdir(proj)
    refusal = DbtAdapter.emit_refusal(
        _prefix_record("model.demo.eph", "prod.analytics.eph"), "ddl", {}
    )
    assert refusal == (
        "Cannot emit DDL for dbt table model.demo.eph: no manifest from its dbt "
        f"project (package demo) is available: the manifests at {manifest} "
        "belong to another project. Emit from this project's directory, or "
        "set adapter.manifest in the config to its manifest."
    )


def test_emit_refusal_recorded_manifest_counts_whatever_its_project(tmp_path, monkeypatch):
    """A recorded another-project manifest lacking the node refuses."""
    _proj, recorded = _ephemeral_manifest(tmp_path / "recorded", materialized="table")
    _rework_manifest(recorded, project_name="finance", nodes=_finance_nodes)
    proj, _default = _ephemeral_manifest(tmp_path / "here", materialized="table")
    monkeypatch.chdir(proj)
    refusal = DbtAdapter.emit_refusal(
        _prefix_record("model.demo.eph", "prod.analytics.eph", recorded), "ddl", {}
    )
    assert refusal is not None
    assert f"not in the recorded manifest at {recorded}" in refusal


def test_emit_refusal_configured_manifest_counts_whatever_its_project(tmp_path, monkeypatch):
    """A configured another-project manifest lacking the node refuses."""
    _proj, configured = _ephemeral_manifest(tmp_path / "configured", materialized="table")
    _rework_manifest(configured, project_name="finance", nodes=_finance_nodes)
    proj, _default = _ephemeral_manifest(tmp_path / "here", materialized="table")
    monkeypatch.chdir(proj)
    refusal = DbtAdapter.emit_refusal(
        _prefix_record("model.demo.eph", "prod.analytics.eph"),
        "ddl",
        {"manifest": str(configured)},
    )
    assert refusal is not None
    assert f"not in the configured manifest at {configured}" in refusal


def test_emit_refusal_reads_one_manifest_file_once(tmp_path, monkeypatch):
    """Control: config, recorded and default spellings of one file read it once."""
    proj, manifest = _ephemeral_manifest(tmp_path, materialized="table")
    link = tmp_path / "recorded.json"
    link.symlink_to(manifest)
    calls = []
    original = DbtAdapter._manifest_nodes

    def counting(cls, manifest_option, project_dir):
        calls.append(manifest_option)
        return original(manifest_option, project_dir)

    monkeypatch.setattr(DbtAdapter, "_manifest_nodes", classmethod(counting))
    monkeypatch.chdir(proj)
    assert (
        DbtAdapter.emit_refusal(
            _prefix_record("model.demo.eph", "prod.analytics.eph", link),
            "ddl",
            {"manifest": str(manifest)},
        )
        is None
    )
    assert calls == [str(manifest)]


def test_emit_refusal_unreadable_cwd_manifest_refuses_despite_recorded(tmp_path, monkeypatch):
    """A half-written current manifest must not pass on the recorded one."""
    _other, recorded = _ephemeral_manifest(tmp_path / "recorded", materialized="table")
    proj = tmp_path / "proj"
    (proj / "target").mkdir(parents=True)
    (proj / "target" / "manifest.json").write_text("{not json")
    monkeypatch.chdir(proj)
    refusal = DbtAdapter.emit_refusal(
        _prefix_record("model.demo.eph", "prod.analytics.eph", recorded), "ddl", {}
    )
    assert refusal is not None
    assert "cannot read the dbt manifest at target/manifest.json" in refusal
    assert "not valid JSON" in refusal


def test_emit_refusal_unreadable_recorded_manifest_refuses_despite_cwd(tmp_path, monkeypatch):
    """A present but unreadable recorded manifest refuses, naming that path."""
    recorded = tmp_path / "recorded.json"
    recorded.write_text("{not json")
    _configured_proj, configured = _ephemeral_manifest(
        tmp_path / "configured", materialized="table"
    )
    proj, _default = _ephemeral_manifest(tmp_path / "here", materialized="table")
    monkeypatch.chdir(proj)
    refusal = DbtAdapter.emit_refusal(
        _prefix_record("model.demo.eph", "prod.analytics.eph", recorded),
        "ddl",
        {"manifest": str(configured)},
    )
    assert refusal is not None
    assert f"cannot read the dbt manifest at {recorded}" in refusal
    assert "not valid JSON" in refusal


def test_run_record_data_keeps_a_symlinked_manifest_component(tmp_path):
    """The recorded path is absolute without following the target symlink."""
    build = tmp_path / "builds" / "1"
    build.mkdir(parents=True)
    _write_manifest(build, _relation_manifest())
    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "target").symlink_to(build)
    adapter = DbtAdapter(manifest_path=proj / "target" / "manifest.json")
    assert adapter.run_record_data("model.demo.orders") == {
        "manifest": str(proj / "target" / "manifest.json"),
        "ddl_names": "no_catalog",
    }


def test_emit_refusal_missing_project_dir_manifest_refuses(tmp_path, monkeypatch):
    """A configured project directory with no manifest refuses, never falls back."""
    _other, recorded = _ephemeral_manifest(tmp_path / "recorded", materialized="table")
    monkeypatch.chdir(tmp_path)
    refusal = DbtAdapter.emit_refusal(
        _prefix_record("model.demo.eph", "prod.analytics.eph", recorded),
        "ddl",
        {"project_dir": str(tmp_path / "gone")},
    )
    assert refusal is not None
    assert str(tmp_path / "gone" / "target" / "manifest.json") in refusal
    assert "file not found" in refusal


def test_emit_refusal_recorded_analysis_refuses_as_never_built(tmp_path, monkeypatch):
    """A node the recorded manifest calls an analysis has no relation to alter."""
    _proj, manifest = _ephemeral_manifest(tmp_path / "recorded", materialized="table")
    data = json.loads(manifest.read_text())
    data["nodes"]["model.demo.eph"]["resource_type"] = "analysis"
    manifest.write_text(json.dumps(data))
    monkeypatch.chdir(tmp_path)
    refusal = DbtAdapter.emit_refusal(
        _prefix_record("model.demo.eph", "prod.analytics.eph", manifest), "ddl", {}
    )
    assert refusal is not None
    assert "ephemeral models and analyses have no warehouse relation" in refusal


def test_emit_refusal_escapes_the_table_and_manifest_path(tmp_path, monkeypatch):
    """A hostile table or recorded path cannot break out of the refusal."""
    monkeypatch.chdir(tmp_path)
    refusal = DbtAdapter.emit_refusal(
        _prefix_record("model.demo.evil\nDROP TABLE users", "prod.analytics.eph"), "ddl", {}
    )
    assert refusal is not None
    assert "\n" not in refusal
    refusal = DbtAdapter.emit_refusal(
        _prefix_record(
            "model.demo.eph", "prod.analytics.eph", tmp_path / "evil\x1b[1m" / "manifest.json"
        ),
        "ddl",
        {},
    )
    assert refusal is not None
    assert "\x1b" not in refusal
    assert "is gone" in refusal


def test_offline_source_note_names_default_manifest(tmp_path, monkeypatch):
    """The offline source note names the working-directory default manifest."""
    from dataprune.adapters._accessors import adapter_offline_source_note

    proj = tmp_path / "proj"
    (proj / "target").mkdir(parents=True)
    _stale_manifest(proj / "target")
    monkeypatch.chdir(proj)
    note = DbtAdapter.offline_source_note({})
    assert note is not None
    assert "target/manifest.json" in note
    assert "working directory" in note
    assert "adapter.manifest" in note
    assert adapter_offline_source_note("dbt", {}) == note
    assert DbtAdapter.offline_source_note({"manifest": "elsewhere.json"}) is None
    assert DbtAdapter.offline_source_note({"project_dir": "elsewhere"}) is None
    monkeypatch.chdir(tmp_path)
    assert DbtAdapter.offline_source_note({}) is None


def test_offline_source_note_rejects_non_string_answer(monkeypatch):
    """A non-string offline source note is a contract error, never a crash."""
    from dataprune.adapters._accessors import adapter_offline_source_note
    from dataprune.adapters._contract import AdapterContractError

    monkeypatch.setattr(DbtAdapter, "offline_source_note", classmethod(lambda cls, options: 42))
    with pytest.raises(AdapterContractError):
        adapter_offline_source_note("dbt", {})


def test_source_generated_at_reads_manifest_then_mtime(tmp_path, monkeypatch):
    """Parseable metadata wins; otherwise the file mtime; no manifest is None."""
    import os

    from dataprune.adapters._accessors import adapter_source_generated_at

    proj = tmp_path / "proj"
    manifest = proj / "target" / "manifest.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(json.dumps({"metadata": {"generated_at": "2026-01-02T03:04:05Z"}}))
    assert DbtAdapter.source_generated_at({"manifest": str(manifest)}) == "2026-01-02T03:04:05Z"
    assert adapter_source_generated_at("dbt", {"project_dir": str(proj)}) == "2026-01-02T03:04:05Z"
    manifest.write_text(json.dumps({"metadata": {"generated_at": "junk"}}))
    os.utime(manifest, (1_700_000_000, 1_700_000_000))
    assert DbtAdapter.source_generated_at({"manifest": str(manifest)}) == (
        "2023-11-14T22:13:20+00:00"
    )
    monkeypatch.chdir(proj)
    assert DbtAdapter.source_generated_at({}) == "2023-11-14T22:13:20+00:00"
    assert DbtAdapter.source_generated_at({"manifest": str(tmp_path / "gone.json")}) is None
    monkeypatch.chdir(tmp_path)
    assert DbtAdapter.source_generated_at({}) is None


def test_source_generated_at_accessor_contract(monkeypatch):
    """Absent is None; malformed and raising hooks are contract errors."""
    from dataprune.adapters._accessors import adapter_source_generated_at
    from dataprune.adapters._contract import AdapterContractError

    assert adapter_source_generated_at("no-such-adapter", {}) is None
    assert adapter_source_generated_at("duckdb", {}) is None
    monkeypatch.setattr(DbtAdapter, "source_generated_at", classmethod(lambda cls, options: 42))
    with pytest.raises(AdapterContractError, match="source_generated_at"):
        adapter_source_generated_at("dbt", {})

    def raising(cls, options):
        raise RuntimeError("no clock")

    monkeypatch.setattr(DbtAdapter, "source_generated_at", classmethod(raising))
    with pytest.raises(
        AdapterContractError, match="hook 'source_generated_at' raised RuntimeError: no clock"
    ):
        adapter_source_generated_at("dbt", {})


def test_relation_absent_reports_never_built_records():
    """A record carrying the no-relation warning reports its relation absent by design."""
    from types import SimpleNamespace

    from dataprune.adapters._accessors import adapter_relation_absent

    never_built = SimpleNamespace(warnings={"dbt_no_relation": "no warehouse relation"})
    built = SimpleNamespace(warnings={})
    assert DbtAdapter.relation_absent(never_built) is True
    assert DbtAdapter.relation_absent(built) is False
    assert adapter_relation_absent("dbt", never_built) is True
    assert adapter_relation_absent("dbt", built) is False
    assert adapter_relation_absent("no-such-adapter", never_built) is False


def test_emit_refusal_allows_ddl_for_built_model_with_relation(tmp_path):
    """A built model with a relation and no such warning still emits."""
    manifest = _write_manifest(tmp_path, _relation_manifest())
    record = _prefix_record("model.demo.orders", "prod.analytics.orders", manifest)
    assert DbtAdapter.emit_refusal(record, "ddl") is None


def test_catalog_missing_when_explicitly_configured_is_error(tmp_path):
    manifest = _manifest_with_version("https://schemas.getdbt.com/dbt/manifest/v12.json")
    m_path = tmp_path / "manifest.json"
    m_path.write_text(json.dumps(manifest))

    with pytest.raises(DbtArtifactError) as exc:
        DbtAdapter(manifest_path=m_path, catalog_path=tmp_path / "absent.json")
    assert "absent.json" in str(exc.value)


def _adapter_with_catalog(case_dir, catalog_obj):
    case_dir.mkdir(parents=True, exist_ok=True)
    manifest = _manifest_with_version("https://schemas.getdbt.com/dbt/manifest/v12.json")
    m_path = case_dir / "manifest.json"
    m_path.write_text(json.dumps(manifest))
    c_path = case_dir / "catalog.json"
    c_path.write_text(json.dumps(catalog_obj))
    return DbtAdapter(manifest_path=m_path, catalog_path=c_path)


def test_manifest_passed_as_catalog_is_rejected(tmp_path):
    manifest = _manifest_with_version("https://schemas.getdbt.com/dbt/manifest/v12.json")
    m_path = tmp_path / "manifest.json"
    m_path.write_text(json.dumps(manifest))
    with pytest.raises(DbtArtifactError) as exc:
        DbtAdapter(manifest_path=m_path, catalog_path=m_path)
    assert "does not look like a dbt catalog" in str(exc.value)


def test_catalog_nodes_must_be_a_dict(tmp_path):
    version = {"dbt_schema_version": "https://schemas.getdbt.com/dbt/catalog/v1.json"}
    for name, catalog_obj in [
        ("list", {"metadata": version, "nodes": ["model.test.a"], "sources": {}}),
        ("absent", {"metadata": version}),
    ]:
        with pytest.raises(DbtArtifactError) as exc:
            _adapter_with_catalog(tmp_path / name, catalog_obj)
        assert "no top-level 'nodes'" in str(exc.value)


def test_catalog_errors_do_not_fall_back(tmp_path):
    adapter = _adapter_with_catalog(
        tmp_path / "empty",
        {
            "metadata": {"dbt_schema_version": "https://schemas.getdbt.com/dbt/catalog/v1.json"},
            "nodes": {},
            "sources": {},
            "errors": ["catalog load failed"],
        },
    )
    with pytest.raises(DbtArtifactError) as exc:
        adapter.get_all_columns("stg_orders")
    assert "errors" in str(exc.value)

    other = _adapter_with_catalog(
        tmp_path / "partial",
        {
            "metadata": {"dbt_schema_version": "https://schemas.getdbt.com/dbt/catalog/v1.json"},
            "nodes": {"model.test.other": {"columns": {"a": {"type": "INT", "index": 1}}}},
            "sources": {},
            "errors": ["catalog load failed"],
        },
    )
    with pytest.raises(DbtArtifactError, match="no entry in catalog.json"):
        other.get_all_columns("stg_orders")


# ---------------------------------------------------------------------------
# CLI wiring — manifest flag
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Artifact metadata — generated_at and invocation ids
# ---------------------------------------------------------------------------


def _write_artifacts(tmp_path, manifest_meta, catalog_meta=None):
    manifest = dict(_manifest_with_version("https://schemas.getdbt.com/dbt/manifest/v12.json"))
    manifest["metadata"] = {**manifest["metadata"], **manifest_meta}
    m_path = tmp_path / "manifest.json"
    m_path.write_text(json.dumps(manifest))
    kwargs = {"manifest_path": m_path}
    if catalog_meta is not None:
        c_path = tmp_path / "catalog.json"
        metadata = {
            "dbt_schema_version": "https://schemas.getdbt.com/dbt/catalog/v1.json",
            **catalog_meta,
        }
        c_path.write_text(json.dumps({"metadata": metadata, "nodes": {}, "sources": {}}))
        kwargs["catalog_path"] = c_path
    return DbtAdapter(**kwargs)


def test_describe_exposes_generated_at_and_invocation_ids(tmp_path):
    adapter = _write_artifacts(
        tmp_path,
        {"generated_at": "2026-10-20T12:00:00.000000Z", "invocation_id": "aaa"},
        {"invocation_id": "bbb"},
    )
    described = adapter.describe()
    assert described["manifest_generated_at"] == "2026-10-20T12:00:00.000000Z"
    assert described["manifest_invocation_id"] == "aaa"
    assert described["catalog_invocation_id"] == "bbb"


def test_artifact_warnings_for_missing_or_empty_catalog(tmp_path):
    # Separate dirs: a sibling catalog.json would otherwise leak across cases.
    same_dir = tmp_path / "same"
    same_dir.mkdir()
    same = _write_artifacts(same_dir, {"invocation_id": "aaa"}, {"invocation_id": "aaa"})
    # The fixture catalog is empty, so only the empty-catalog warning fires.
    assert list(same.get_artifact_warnings()) == ["dbt_empty_catalog"]
    manifest_dir = tmp_path / "manifest_only"
    manifest_dir.mkdir()
    manifest_only = _write_artifacts(manifest_dir, {"invocation_id": "aaa"})
    assert list(manifest_only.get_artifact_warnings()) == ["dbt_no_catalog"]
    neither_dir = tmp_path / "neither"
    neither_dir.mkdir()
    neither = _write_artifacts(neither_dir, {})
    assert list(neither.get_artifact_warnings()) == ["dbt_no_catalog"]
    assert neither.describe()["manifest_generated_at"] is None


def test_artifact_warnings_flag_missing_catalog(tmp_path):
    adapter = _write_artifacts(tmp_path, {})
    warnings = adapter.get_artifact_warnings()
    assert "undocumented columns are not scanned" in warnings["dbt_no_catalog"]


def test_artifact_warnings_flag_empty_catalog(tmp_path):
    adapter = _write_artifacts(tmp_path, {}, {})
    warnings = adapter.get_artifact_warnings()
    assert "catalog.json is empty" in warnings["dbt_empty_catalog"]


def test_artifact_warnings_flag_invocation_mismatch(tmp_path):
    adapter = _write_artifacts(tmp_path, {"invocation_id": "aaa"}, {"invocation_id": "bbb"})
    warnings = adapter.get_artifact_warnings()
    # The fixture catalog is empty, so both warnings fire.
    assert list(warnings) == ["dbt_empty_catalog", "dbt_artifacts"]
    assert "manifest=aaa" in warnings["dbt_artifacts"]
    assert "catalog=bbb" in warnings["dbt_artifacts"]
    assert "may be stale" in warnings["dbt_artifacts"]


def _stg_orders_scan_args(*extra):
    return [
        "scan",
        "--adapter",
        "dbt",
        "--table",
        "model.jaffle_shop.stg_orders",
        "--adapter-option",
        f"manifest={FIXTURE}",
        "--no-notify",
        *extra,
    ]


def _scan_stg_orders(cli_runner, *extra):
    from dataprune.cli.app import cli

    return cli_runner.invoke(cli, _stg_orders_scan_args(*extra))


def test_artifact_warnings_hook_returning_none_fails_the_scan(tmp_path, monkeypatch, cli_runner):
    monkeypatch.chdir(tmp_path)
    from dataprune.cli.app import cli

    monkeypatch.setattr(DbtAdapter, "get_artifact_warnings", lambda self, table=None: None)
    # Invoke the fixture runner directly: the stream guard reads .stderr only off cli_runner.invoke.
    result = cli_runner.invoke(cli, _stg_orders_scan_args())
    assert result.exit_code == 1, result.stdout + result.stderr
    assert "get_artifact_warnings" in result.stderr


def test_artifact_warnings_runtime_error_is_recorded_on_the_report(
    tmp_path, monkeypatch, cli_runner, caplog
):
    def broken(self, table=None):
        raise ZeroDivisionError("division by zero")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(DbtAdapter, "get_artifact_warnings", broken)
    report = tmp_path / "report.md"
    result = _scan_stg_orders(cli_runner, "-o", str(report))
    assert result.exit_code == 0, result.output
    text = report.read_text()
    assert "artifact_warnings_error" in text
    assert "Failed to retrieve adapter artifact warnings: division by zero" in text
    assert "Failed to retrieve adapter artifact warnings: division by zero" in caplog.text


def test_artifact_warnings_runtime_error_is_recorded_on_the_tracked_run(
    tmp_path, monkeypatch, cli_runner
):
    from dataprune.cli.app import cli

    def broken(self, table=None):
        raise ZeroDivisionError("division by zero")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(DbtAdapter, "get_artifact_warnings", broken)
    store = tmp_path / "rec.db"
    result = _scan_stg_orders(cli_runner, "--store", str(store))
    assert result.exit_code == 0, result.output
    track = tmp_path / "runs.jsonl"
    exported = cli_runner.invoke(
        cli, ["runs", "export", "--latest", "--store", str(store), "--output", str(track)]
    )
    assert exported.exit_code == 0, exported.output
    record = json.loads(track.read_text().strip().splitlines()[-1])
    assert record["warnings"]["artifact_warnings_error"] == (
        "Failed to retrieve adapter artifact warnings: division by zero"
    )


# ---------------------------------------------------------------------------
# Canonical table identity — alias and node ID share one key (the node ID)
# ---------------------------------------------------------------------------


def _single_node_manifest() -> dict:
    return {
        "metadata": {"dbt_schema_version": "https://schemas.getdbt.com/dbt/manifest/v12.json"},
        "nodes": {
            "model.demo.orders": {
                "unique_id": "model.demo.orders",
                "name": "orders",
                "resource_type": "model",
                "package_name": "demo",
                "schema": "analytics",
                "database": "prod",
                "alias": "orders",
                "columns": {"cold": {"name": "cold"}},
                "depends_on": {"nodes": []},
                "compiled_code": "select 1 as cold",
            }
        },
        "child_map": {},
    }


def _ambiguous_manifest() -> dict:
    data = _single_node_manifest()
    data["nodes"]["model.other.orders"] = {
        "unique_id": "model.other.orders",
        "name": "orders",
        "resource_type": "model",
        "package_name": "other",
        "schema": "analytics",
        "database": "prod",
        "alias": "orders",
        "columns": {"cold": {"name": "cold"}},
        "depends_on": {"nodes": []},
        "compiled_code": "select 1 as cold",
    }
    return data


def _write_manifest(tmp_path, data: dict):
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(data))
    return path


def test_canonical_table_maps_alias_to_node_id(tmp_path):
    adapter = DbtAdapter(manifest_path=_write_manifest(tmp_path, _single_node_manifest()))
    assert adapter.canonical_table("orders") == "model.demo.orders"
    assert adapter.canonical_table("demo.orders") == "model.demo.orders"
    assert adapter.canonical_table("analytics.orders") == "model.demo.orders"
    assert adapter.canonical_table("model.demo.orders") == "model.demo.orders"


def test_canonical_table_refuses_ambiguous_alias(tmp_path):
    adapter = DbtAdapter(manifest_path=_write_manifest(tmp_path, _ambiguous_manifest()))
    with pytest.raises(AmbiguousTableError) as excinfo:
        adapter.canonical_table("orders")
    assert "model.demo.orders" in str(excinfo.value)
    assert "model.other.orders" in str(excinfo.value)


def test_canonical_table_offline_maps_alias_with_manifest(tmp_path):
    path = _write_manifest(tmp_path, _single_node_manifest())
    assert DbtAdapter.canonical_table_offline("orders", {"manifest": str(path)}) == (
        "model.demo.orders"
    )


def test_canonical_table_offline_node_id_needs_no_manifest():
    assert DbtAdapter.canonical_table_offline("model.demo.orders", {}) == "model.demo.orders"


def _stale_manifest(tmp_path):
    data = _single_node_manifest()
    data["nodes"] = {
        "model.demo.fct_orders": {
            "unique_id": "model.demo.fct_orders",
            "name": "fct_orders",
            "resource_type": "model",
            "package_name": "demo",
            "schema": "analytics",
            "database": "prod",
            "alias": "orders",
            "columns": {"cold": {"name": "cold"}},
            "depends_on": {"nodes": []},
            "compiled_code": "select 1 as cold",
        }
    }
    return _write_manifest(tmp_path, data)


def test_other_adapter_keys_are_not_stale_dbt_nodes(tmp_path):
    """A three-part key from another adapter never reads as a stale dbt node."""
    options = {"manifest": str(_stale_manifest(tmp_path))}
    assert DbtAdapter.stale_table_replacement("test.sales.orders", options) == (False, None, ())
    assert DbtAdapter.stale_table_replacement("unit.demo.orders", options) == (False, None, ())
    assert DbtAdapter.stale_table_replacement("metric.demo.orders", options) == (False, None, ())


def test_renamed_model_is_stale_with_replacement(tmp_path):
    """A renamed model node ID is stale and names its replacement."""
    options = {"manifest": str(_stale_manifest(tmp_path))}
    is_stale, replacement, _candidates = DbtAdapter.stale_table_replacement(
        "model.demo.orders", options
    )
    assert is_stale is True
    assert replacement == "model.demo.fct_orders"


def test_renamed_project_model_is_stale(tmp_path):
    """A node ID from a renamed project is stale, with no automatic replacement."""
    options = {"manifest": str(_stale_manifest(tmp_path))}
    is_stale, replacement, candidates = DbtAdapter.stale_table_replacement(
        "model.other_pkg.orders", options
    )
    assert is_stale is True
    assert replacement is None
    assert candidates == ("model.demo.fct_orders",)


def test_foreign_package_key_is_stale_without_replacement(tmp_path):
    """Another adapter's key with a dbt-like prefix never auto-moves."""
    options = {"manifest": str(_stale_manifest(tmp_path))}
    is_stale, replacement, candidates = DbtAdapter.stale_table_replacement(
        "analysis.sales.orders", options
    )
    assert is_stale is True
    assert replacement is None
    assert candidates == ("model.demo.fct_orders",)


def test_absent_versioned_model_is_stale(tmp_path):
    """A versioned model ID absent from the manifest is stale, with no replacement."""
    options = {"manifest": str(_stale_manifest(tmp_path))}
    is_stale, replacement, _candidates = DbtAdapter.stale_table_replacement(
        "model.demo.orders.v2", options
    )
    assert is_stale is True
    assert replacement is None


def _versioned_manifest(tmp_path):
    def node(uid: str, name: str, alias: str) -> dict:
        return {
            "unique_id": uid,
            "name": name,
            "resource_type": "model",
            "package_name": "demo",
            "schema": "analytics",
            "database": "prod",
            "alias": alias,
            "columns": {"email": {"name": "email"}},
            "depends_on": {"nodes": []},
            "compiled_code": "select 1 as email",
        }

    data = _single_node_manifest()
    data["nodes"] = {
        "model.demo.orders": node("model.demo.orders", "orders", "orders"),
        "model.demo.orders.v2": node("model.demo.orders.v2", "orders", "orders_v2"),
        "model.demo.customers.v1": node("model.demo.customers.v1", "customers", "customers_v1"),
    }
    return _write_manifest(tmp_path, data)


def test_versioned_stale_id_single_candidate_is_replacement(tmp_path):
    """A removed version's hold names its only same-name model as replacement."""
    options = {"manifest": str(_write_manifest(tmp_path, _single_node_manifest()))}
    is_stale, replacement, _candidates = DbtAdapter.stale_table_replacement(
        "model.demo.orders.v1", options
    )
    assert is_stale is True
    assert replacement == "model.demo.orders"


def test_versioned_stale_id_never_replaced_across_packages(tmp_path):
    """A versioned hold lists other packages' models but never moves to one."""
    data = _single_node_manifest()
    data["nodes"] = {
        "model.demo.customers": {
            "unique_id": "model.demo.customers",
            "name": "customers",
            "resource_type": "model",
            "package_name": "demo",
            "schema": "analytics",
            "database": "prod",
            "alias": "customers",
            "columns": {"cold": {"name": "cold"}},
            "depends_on": {"nodes": []},
            "compiled_code": "select 1 as cold",
        },
        "model.finance.orders": {
            "unique_id": "model.finance.orders",
            "name": "orders",
            "resource_type": "model",
            "package_name": "finance",
            "schema": "analytics",
            "database": "prod",
            "alias": "orders",
            "columns": {"cold": {"name": "cold"}},
            "depends_on": {"nodes": []},
            "compiled_code": "select 1 as cold",
        },
    }
    options = {"manifest": str(_write_manifest(tmp_path, data))}
    is_stale, replacement, candidates = DbtAdapter.stale_table_replacement(
        "model.demo.orders.v1", options
    )
    assert is_stale is True
    assert replacement is None
    assert candidates == ("model.finance.orders",)
    # The unversioned alias replacement across packages is unchanged:
    # an alias names the warehouse relation.
    is_stale, replacement, _candidates = DbtAdapter.stale_table_replacement(
        "model.demo.orders", options
    )
    assert is_stale is True
    assert replacement == "model.finance.orders"


def test_versioned_stale_id_lists_name_candidates(tmp_path):
    """Several same-name models list as candidates with no replacement guessed."""
    options = {"manifest": str(_versioned_manifest(tmp_path))}
    is_stale, replacement, candidates = DbtAdapter.stale_table_replacement(
        "model.demo.orders.v1", options
    )
    assert is_stale is True
    assert replacement is None
    assert set(candidates) == {"model.demo.orders", "model.demo.orders.v2"}


def test_versioned_stale_id_from_foreign_package_lists_candidates(tmp_path):
    """A foreign package's versioned ID is stale with candidates, never auto-moved."""
    options = {"manifest": str(_versioned_manifest(tmp_path))}
    is_stale, replacement, candidates = DbtAdapter.stale_table_replacement(
        "model.other.orders.v2", options
    )
    assert is_stale is True
    assert replacement is None
    assert set(candidates) == {"model.demo.orders", "model.demo.orders.v2"}


def test_dotted_version_stale_id_is_stale(tmp_path):
    """A dotted version ID absent from the manifest is stale."""
    options = {"manifest": str(_versioned_manifest(tmp_path))}
    is_stale, replacement, _candidates = DbtAdapter.stale_table_replacement(
        "model.demo.orders.v1.5", options
    )
    assert is_stale is True
    assert replacement is None


def test_stale_match_name_uses_model_name_for_versioned_ids():
    """Stale relevance compares versioned IDs by model name, not version."""
    from dataprune.adapters._accessors import adapter_stale_match_name

    assert DbtAdapter.stale_match_name("model.demo.orders.v1") == "orders"
    assert DbtAdapter.stale_match_name("model.demo.orders.v1.5") == "orders"
    assert DbtAdapter.stale_match_name("model.demo.orders") == "orders"
    assert DbtAdapter.stale_match_name("test.sales.orders") == "orders"
    assert adapter_stale_match_name("dbt", "model.demo.orders.v1") == "orders"
    assert adapter_stale_match_name("no-such-adapter", "model.demo.orders.v1") is None


def test_canonical_table_offline_keeps_other_node_id_shapes():
    """Offline canonicalization still passes any node-ID shape through."""
    assert DbtAdapter.canonical_table_offline("test.sales.orders", {}) == "test.sales.orders"


def test_instance_stale_lookups_iterate_nodes_once(tmp_path):
    """Many stale lookups on one instance build the index in a single pass."""

    class CountingDict(dict):
        iterations = 0

        def __iter__(self):
            CountingDict.iterations += 1
            return super().__iter__()

        def items(self):
            CountingDict.iterations += 1
            return super().items()

        def values(self):
            CountingDict.iterations += 1
            return super().values()

        def keys(self):
            CountingDict.iterations += 1
            return super().keys()

    adapter = DbtAdapter(manifest_path=_stale_manifest(tmp_path))
    adapter._nodes = CountingDict(adapter._nodes)
    for index in range(500):
        adapter.scan_stale_table_replacement(f"model.other.k{index}")
    assert CountingDict.iterations <= 1


def test_class_stale_lookups_build_index_once(tmp_path, monkeypatch):
    """Repeated class stale checks against one manifest build one index."""
    from dataprune.adapters import dbt_adapter

    builds = []
    real_build = dbt_adapter._build_stale_index

    def counting_build(nodes):
        builds.append(1)
        return real_build(nodes)

    monkeypatch.setattr(dbt_adapter, "_build_stale_index", counting_build)
    options = {"manifest": str(_stale_manifest(tmp_path))}
    for index in range(50):
        DbtAdapter.stale_table_replacement(f"model.other.k{index}", options)
    assert len(builds) == 1


def test_stale_index_rereads_rewritten_manifest(tmp_path):
    """A manifest rewritten in place is re-indexed, never served stale."""
    import os

    path = _stale_manifest(tmp_path)
    options = {"manifest": str(path)}
    assert DbtAdapter.stale_table_replacement("model.demo.orders", options)[1] == (
        "model.demo.fct_orders"
    )
    data = json.loads(path.read_text())
    node = data["nodes"].pop("model.demo.fct_orders")
    node["unique_id"] = "model.demo.renamed_orders"
    node["name"] = "renamed_orders"
    data["nodes"]["model.demo.renamed_orders"] = node
    path.write_text(json.dumps(data))
    stat = path.stat()
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
    assert DbtAdapter.stale_table_replacement("model.demo.orders", options)[1] == (
        "model.demo.renamed_orders"
    )


def test_stale_answers_match_brute_force(tmp_path):
    """Indexed stale answers equal a brute-force scan of the nodes."""
    import random

    from dataprune.adapters import dbt_adapter

    def node(uid: str, name: str, alias: str, package: str, rtype: str = "model") -> dict:
        return {
            "unique_id": uid,
            "name": name,
            "resource_type": rtype,
            "package_name": package,
            "schema": "analytics",
            "database": "prod",
            "alias": alias,
            "columns": {"cold": {"name": "cold"}},
            "depends_on": {"nodes": []},
            "compiled_code": "select 1 as cold",
        }

    data = _single_node_manifest()
    data["nodes"] = {
        "model.demo.fct_orders": node("model.demo.fct_orders", "fct_orders", "orders", "demo"),
        "model.demo.orders.v2": node("model.demo.orders.v2", "orders", "orders_v2", "demo"),
        "model.finance.orders": node("model.finance.orders", "orders", "orders", "finance"),
        "seed.demo.raw_orders": node(
            "seed.demo.raw_orders", "raw_orders", "orders", "demo", "seed"
        ),
        "analysis.demo.report": node(
            "analysis.demo.report", "report", "report", "demo", "analysis"
        ),
    }
    path = _write_manifest(tmp_path, data)
    adapter = DbtAdapter(manifest_path=path)
    nodes = adapter._nodes

    def expected_answer(table: str, node_map: dict):
        """The stale rule restated over the raw node dicts, as claimants.

        A node claims the stale key by name when it is eligible, in
        the key's package, and named the tail; by alias when it is
        eligible and the only node of any kind whose alias-or-name
        is the tail. The replacement is the single distinct
        claimant, else none.
        """
        if not dbt_adapter._is_holdable_node_id(table):
            return (False, None, ())
        if table in node_map:
            return (False, None, ())
        columnar = [
            (uid, n)
            for uid, n in node_map.items()
            if str(n.get("resource_type") or "").lower() in dbt_adapter.COLUMNAR_RESOURCE_TYPES
        ]
        key_kind = table.split(".")[0]

        def eligible(uid: str) -> bool:
            kind = uid.split(".")[0]
            if key_kind == "source":
                return kind == "source"
            return kind in ("model", "seed", "snapshot")

        if dbt_adapter._is_versioned_model_id(table):
            parts = table.split(".")
            model = parts[2].lower()
            tail = ".".join(parts[3:]).lower()
            here = parts[1].lower()
            candidates = tuple(
                sorted(uid for uid, n in columnar if str(n.get("name") or "").lower() == model)
            )
            named_here = [
                uid
                for uid, n in columnar
                if str(n.get("name") or "").lower() == model
                and uid.split(".")[1].lower() == here
                and eligible(uid)
            ]
            versioned_here = [uid for uid in named_here if uid.lower().endswith(f".{tail}")]
            claimants = versioned_here if len(versioned_here) == 1 else named_here
        else:
            tail = table.split(".")[-1].lower()
            here = table.split(".")[1].lower()
            named = [uid for uid, n in columnar if str(n.get("name") or "").lower() == tail]
            aliased = [
                uid
                for uid, n in columnar
                if str(n.get("alias") or n.get("name") or "").lower() == tail
            ]
            candidates = tuple(sorted(set(named) | set(aliased)))
            name_claims = [
                uid for uid in named if uid.split(".")[1].lower() == here and eligible(uid)
            ]
            alias_claims = aliased if len(aliased) == 1 and eligible(aliased[0]) else []
            claimants = list(set(name_claims) | set(alias_claims))
        replacement = claimants[0] if len(claimants) == 1 else None
        packages = {
            str(n.get("package_name") or "").lower()
            for n in node_map.values()
            if str(n.get("package_name") or "").strip()
        } | {uid.split(".")[1].lower() for uid in node_map if len(uid.split(".")) >= 2}
        if table.split(".")[1].lower() not in packages:
            replacement = None
        return (True, replacement, candidates)

    keys = [
        "model.demo.fct_orders",
        "model.demo.orders",
        "model.demo.orders.v1",
        "model.demo.orders.v2",
        "model.demo.orders.v1.5",
        "model.finance.orders.v1",
        "model.other.orders",
        "analysis.sales.orders",
        "seed.demo.gone",
        "test.sales.orders",
        "orders",
        "source.demo.src.orders",
        "model.demo.report",
    ]
    options = {"manifest": str(path)}
    for key in keys:
        expected = expected_answer(key, nodes)
        assert adapter.scan_stale_table_replacement(key) == expected, key
        assert DbtAdapter.stale_table_replacement(key, options) == expected, key

    rng = random.Random(20261214)
    kinds = ["model", "model", "model", "seed", "snapshot", "source", "analysis"]
    corpus_packages = ["demo", "other"]
    corpus_names = ["orders", "fct_orders", "raw_orders", "customers"]
    corpus_aliases = ["orders", "fct_orders", "orders_snap", ""]
    for _ in range(60):
        corpus: dict[str, dict] = {}
        for _ in range(rng.randint(2, 6)):
            kind = rng.choice(kinds)
            package = rng.choice(corpus_packages)
            name = rng.choice(corpus_names)
            stem = name
            suffix = 2
            if kind == "source":
                uid = f"source.{package}.{rng.choice(['raw', 'ext'])}.{stem}"
                while uid in corpus:
                    stem = f"{name}_{suffix}"
                    suffix += 1
                    uid = f"source.{package}.{rng.choice(['raw', 'ext'])}.{stem}"
            else:
                uid = f"{kind}.{package}.{stem}"
                while uid in corpus:
                    stem = f"{name}_{suffix}"
                    suffix += 1
                    uid = f"{kind}.{package}.{stem}"
            corpus[uid] = node(uid, name, rng.choice(corpus_aliases), package, kind)
        seen_packages = sorted({uid.split(".")[1] for uid in corpus})
        corpus_keys = list(corpus)
        for package in seen_packages + ["finance"]:
            corpus_keys += [
                f"model.{package}.orders",
                f"seed.{package}.orders",
                f"model.{package}.orders.v9",
                f"source.{package}.raw.orders",
                f"model.{package}.gone",
            ]
        for key in corpus_keys:
            expected = expected_answer(key, corpus)
            assert dbt_adapter._stale_replacement_for_nodes(key, corpus) == expected, (
                key,
                sorted(corpus),
            )


def test_offline_stale_hook_without_manifest_raises():
    """The class stale hook still needs a manifest for a holdable node ID."""
    with pytest.raises(ManifestRequiredError, match="manifest"):
        DbtAdapter.stale_table_replacement("model.demo.orders", {})


def test_canonical_table_offline_reuses_one_manifest_load(tmp_path, monkeypatch):
    """Repeated offline canonicalization loads the manifest once, not per spelling."""
    from dataprune.adapters import dbt_adapter

    loads = []
    real_load = dbt_adapter._load_json

    def counting_load(path, kind):
        if kind == "manifest":
            loads.append(str(path))
        return real_load(path, kind)

    monkeypatch.setattr(dbt_adapter, "_load_json", counting_load)
    options = {"manifest": str(_stale_manifest(tmp_path))}
    for index in range(50):
        with pytest.raises(DbtNodeNotFoundError):
            DbtAdapter.canonical_table_offline(f"missing_{index}", options)
    assert len(loads) == 1


def test_stale_checks_reuse_one_manifest_load(tmp_path, monkeypatch):
    """Repeated stale checks read the manifest nodes once."""
    from dataprune.adapters import dbt_adapter

    loads = []
    real_load = dbt_adapter._load_json

    def counting_load(path, kind):
        if kind == "manifest":
            loads.append(str(path))
        return real_load(path, kind)

    monkeypatch.setattr(dbt_adapter, "_load_json", counting_load)
    options = {"manifest": str(_stale_manifest(tmp_path))}
    for index in range(20):
        DbtAdapter.stale_table_replacement(f"model.demo.gone{index}", options)
    assert len(loads) == 1


def test_resolve_miss_does_not_iterate_nodes(tmp_path):
    """A resolution miss answers from the alias index, never by scanning nodes."""

    class CountingDict(dict):
        iterations = 0

        def __iter__(self):
            CountingDict.iterations += 1
            return super().__iter__()

    adapter = DbtAdapter(manifest_path=_write_manifest(tmp_path, _single_node_manifest()))
    adapter._nodes = CountingDict(adapter._nodes)
    if hasattr(adapter, "_known_names_sample"):
        adapter._known_names_sample = None
    with pytest.raises(DbtNodeNotFoundError):
        adapter.canonical_table("no_such_table")
    assert CountingDict.iterations == 0


def test_canonical_table_offline_rereads_rewritten_manifest(tmp_path):
    """A manifest rewritten in place is re-read, never served stale from cache."""
    import os

    path = _stale_manifest(tmp_path)
    options = {"manifest": str(path)}
    assert DbtAdapter.canonical_table_offline("orders", options) == "model.demo.fct_orders"
    data = json.loads(path.read_text())
    data["nodes"]["model.demo.customers"] = {
        "unique_id": "model.demo.customers",
        "name": "customers",
        "resource_type": "model",
        "package_name": "demo",
        "schema": "analytics",
        "database": "prod",
        "alias": "customers",
        "columns": {"cold": {"name": "cold"}},
        "depends_on": {"nodes": []},
        "compiled_code": "select 1 as cold",
    }
    path.write_text(json.dumps(data))
    stat = path.stat()
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
    assert DbtAdapter.canonical_table_offline("customers", options) == "model.demo.customers"


def test_offline_stale_hook_shortcut_needs_no_manifest():
    """A spelling no hold can name is not stale, manifest or not."""
    assert DbtAdapter.stale_table_replacement("orders", {}) == (False, None, ())
    assert DbtAdapter.stale_table_replacement("test.sales.orders", {}) == (False, None, ())


def test_offline_hooks_use_default_target_manifest(tmp_path, monkeypatch):
    """Offline hooks resolve through target/manifest.json when no option names one."""
    proj = tmp_path / "proj"
    (proj / "target").mkdir(parents=True)
    manifest = _stale_manifest(proj / "target")
    monkeypatch.chdir(proj)
    assert DbtAdapter.canonical_table_offline("orders", {}) == "model.demo.fct_orders"
    assert "orders" in DbtAdapter.table_aliases_offline("model.demo.fct_orders", {})
    is_stale, replacement, _candidates = DbtAdapter.stale_table_replacement("model.demo.orders", {})
    assert is_stale is True
    assert replacement == "model.demo.fct_orders"
    assert manifest.name == "manifest.json"


def test_offline_hooks_without_any_manifest_still_require_one(tmp_path, monkeypatch):
    """With no manifest anywhere, the offline hooks still require one."""
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ManifestRequiredError, match="manifest"):
        DbtAdapter.canonical_table_offline("orders", {})
    with pytest.raises(ManifestRequiredError, match="manifest"):
        DbtAdapter.stale_table_replacement("model.demo.orders", {})


def test_canonical_table_offline_alias_without_manifest_refuses():
    # A missing manifest is its own error type, so callers can
    # tell "needs a manifest" from other artifact failures.
    with pytest.raises(ManifestRequiredError, match="manifest"):
        DbtAdapter.canonical_table_offline("orders", {})


def test_canonical_table_offline_unknown_table_refuses(tmp_path):
    path = _write_manifest(tmp_path, _single_node_manifest())
    with pytest.raises(DbtNodeNotFoundError):
        DbtAdapter.canonical_table_offline("no_such_table", {"manifest": str(path)})


def test_table_aliases_lists_aliases_for_node_id(tmp_path):
    adapter = DbtAdapter(manifest_path=_write_manifest(tmp_path, _single_node_manifest()))
    assert adapter.table_aliases("model.demo.orders") == [
        "analytics.orders",
        "demo.orders",
        "orders",
        "prod.analytics.orders",
    ]
    assert adapter.table_aliases("orders") == []


def test_keep_alive_tag_matcher_matches_only_the_node_id():
    match = DbtAdapter.keep_alive_tag_matcher({})
    assert match("model.demo.orders", "cold", "model.demo.orders", "cold")
    assert not match("orders", "cold", "model.demo.orders", "cold")
    assert not match("demo.orders", "cold", "model.demo.orders", "cold")
    assert not match("model.demo.orders", "cold", "orders", "cold")
    assert not match("demo.orders", "cold", "model.other.orders", "cold")
    assert not match("analytics.orders", "cold", "model.demo.orders", "cold")
    assert not match("prod.analytics.orders", "cold", "model.demo.orders", "cold")
    assert not match("MODEL.DEMO.ORDERS", "cold", "model.demo.orders", "cold")
    assert not match("orders", "hot", "model.demo.orders", "cold")


def test_keep_alive_tag_matcher_removal_is_exact_only():
    remove = DbtAdapter.keep_alive_tag_matcher({}, for_removal=True)
    assert remove("model.demo.orders", "cold", "model.demo.orders", "cold")
    assert remove("orders", "cold", "orders", "cold")
    assert not remove("orders", "cold", "model.demo.orders", "cold")
    assert not remove("model.demo.orders", "cold", "orders", "cold")


def test_relation_for_node_matches_the_adapter(tmp_path):
    """The shared rule covers triples, fallbacks, and quoted parts."""
    from dataprune.adapters.dbt_adapter import _relation_for_node

    cases = [
        {"database": "prod", "schema": "analytics", "alias": "orders"},
        {"relation_name": '"my.db"."analytics"."orders"'},
        {"database": "my.db", "schema": "analytics", "alias": 'a""b'},
        {"database": "prod", "schema": "analytics", "identifier": "orders_id"},
    ]
    for index, fields in enumerate(cases):
        node = {
            "unique_id": "model.demo.orders",
            "name": "orders",
            "resource_type": "model",
            "columns": {"cold": {"name": "cold"}},
            "depends_on": {"nodes": []},
            "compiled_code": "select 1 as cold",
            **fields,
        }
        case = tmp_path / str(index)
        case.mkdir()
        path = case / "manifest.json"
        path.write_text(
            json.dumps(
                {
                    "metadata": {
                        "dbt_schema_version": "https://schemas.getdbt.com/dbt/manifest/v12.json"
                    },
                    "nodes": {"model.demo.orders": node},
                    "child_map": {},
                }
            )
        )
        adapter = DbtAdapter(manifest_path=path)
        assert _relation_for_node(node) == adapter.get_relation_name("model.demo.orders").value
