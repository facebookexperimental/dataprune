# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""One table-identity error contract for input and stored spellings."""

from __future__ import annotations

import json

import pytest

from dataprune.adapters import ADAPTER_REGISTRY
from dataprune.adapters._contract import AdapterContractError
from dataprune.adapters.protocols import AdapterError, AmbiguousTableError, ManifestRequiredError
from dataprune.core.table_identity import probe_table, resolve_table

ERRORS = {
    "ambiguous": AmbiguousTableError("two tables", candidates=("a.t", "b.t")),
    "unclassifiable": ManifestRequiredError("manifest needed"),
    "value": ValueError("not mine"),
    "adapter": AdapterError("cannot place"),
}


def _register(monkeypatch, outcome):
    class Fake:
        @classmethod
        def canonical_table_offline(cls, table, options=None):
            if isinstance(outcome, BaseException):
                raise outcome
            return outcome

        @classmethod
        def stale_table_replacement(cls, table, options=None):
            return {
                "stale": (True, "new.t", ("new.t",)),
                "stale-many": (True, None, ("a.t", "b.t")),
                "gone": (True, None, ()),
            }.get(table, (False, None, ()))

        @classmethod
        def quoted_identifier_refusal(cls, table):
            return "bad quotes" if table == "bad" else None

    monkeypatch.setitem(ADAPTER_REGISTRY, "identityfake", Fake)


@pytest.mark.parametrize(
    ("name", "status"),
    [
        ("ambiguous", "ambiguous"),
        ("unclassifiable", "unclassifiable"),
        ("value", "other"),
        ("adapter", "other"),
    ],
)
def test_error_roles(monkeypatch, name, status):
    """Probe returns each status; input re-raises the same exception."""
    error = ERRORS[name]
    _register(monkeypatch, error)
    result = probe_table("identityfake", "t")
    assert (result.status, result.key, result.claimed, result.error) == (
        status,
        None,
        False,
        error,
    )
    assert result.reason == str(error)
    assert result.candidates == (("a.t", "b.t") if name == "ambiguous" else ())
    with pytest.raises(type(error)) as raised:
        resolve_table("identityfake", "t")
    assert raised.value is error


def test_keys_stale_grammar_contract_and_instance(monkeypatch):
    """Keys, stale answers, grammar, contract errors and instance preference."""
    _register(monkeypatch, "canon.t")
    assert probe_table("identityfake", "canon.t").status == "canonical"
    old = resolve_table("identityfake", "t")
    assert (old.status, old.key, old.claimed) == ("old", "canon.t", True)
    assert probe_table("identityfake", "stale", check_stale=True).key == "new.t"
    many = probe_table("identityfake", "stale-many", check_stale=True)
    assert (many.status, many.candidates) == ("stale_ambiguous", ("a.t", "b.t"))
    assert probe_table("identityfake", "gone", check_stale=True).status == "unmappable"
    bad = probe_table("identityfake", "bad", grammar=True)
    assert (bad.status, bad.reason, bad.claimed) == ("malformed", "bad quotes", False)

    class Instance:
        def canonical_table(self, table):
            return "instance.t"

    assert probe_table("identityfake", "t", adapter_instance=Instance()).key == "instance.t"
    _register(monkeypatch, RuntimeError("boom"))
    with pytest.raises(AdapterContractError, match="boom"):
        probe_table("identityfake", "t")
    with pytest.raises(AdapterContractError, match="boom"):
        resolve_table("identityfake", "t")


def test_builtin_adapters(tmp_path, monkeypatch):
    """Built-ins resolve through the same probe."""
    for name in (
        "SNOWFLAKE_DATABASE",
        "SNOWFLAKE_SCHEMA",
        "DATABRICKS_CATALOG",
        "DATABRICKS_SCHEMA",
    ):
        monkeypatch.delenv(name, raising=False)
    manifest = tmp_path / "manifest.json"
    uid = "model.demo.orders"
    manifest.write_text(
        json.dumps(
            {
                "metadata": {
                    "dbt_schema_version": "https://schemas.getdbt.com/dbt/manifest/v12.json"
                },
                "nodes": {
                    uid: {
                        "unique_id": uid,
                        "name": "orders",
                        "resource_type": "model",
                        "package_name": "demo",
                        "database": "prod",
                        "schema": "analytics",
                        "alias": "orders",
                        "columns": {"cold": {"name": "cold"}},
                        "depends_on": {"nodes": []},
                        "compiled_code": "select 1 as cold",
                    }
                },
                "child_map": {},
            }
        )
    )
    options = {"manifest": str(manifest)}
    assert [
        probe_table("dbt", x, options).key for x in ("orders", "prod.analytics.orders", uid)
    ] == [uid] * 3
    assert probe_table("snowflake", "tbl", {"database": "db", "schema": "sch"}).key == "DB.SCH.TBL"
    assert probe_table("snowflake", "tbl", {}).status == "other"
    assert (
        probe_table("databricks", "tbl", {"database": "cat", "schema": "sch"}).key == "cat.sch.tbl"
    )
    assert probe_table("databricks", "6.orders", {}).status == "other"
    duck = probe_table("duckdb", "t")
    assert (duck.status, duck.key, duck.claimed) == ("canonical", "t", False)


def test_stale_manifest_and_no_adapter_grammar(monkeypatch):
    """Stale manifest needs information; no adapter has no grammar."""
    from dataprune.core.keep_alive.holds import RekeyNeedsInformationError
    from dataprune.core.table_identity import grammar_refusal

    class Fake:
        @classmethod
        def stale_table_replacement(cls, table, options=None):
            raise ManifestRequiredError("manifest needed")

    monkeypatch.setitem(ADAPTER_REGISTRY, "identitystale", Fake)
    with pytest.raises(RekeyNeedsInformationError, match="manifest needed"):
        probe_table("identitystale", "t", check_stale=True)
    assert grammar_refusal(None, "bad") is None


def test_declining_instance_hook_is_other_not_old():
    """An instance hook answering None placed nothing: ``other``, no key, not claimed."""
    from dataprune.core.table_identity import probe_table, resolve_table

    class Declines:
        def canonical_table(self, table):
            return None

    probed = probe_table("duckdb", "t", adapter_instance=Declines())
    assert (probed.status, probed.key, probed.claimed, probed.error) == ("other", None, False, None)
    assert probed.reason == "the adapter's canonical_table hook declined to place it"
    resolved = resolve_table("duckdb", "t", adapter_instance=Declines())
    assert (resolved.status, resolved.key) == ("other", None)


def test_rekey_needs_information_error_is_a_typed_internal_error() -> None:
    """A rekey information gap is an internal error, never ValueError."""
    from dataprune.core.keep_alive.holds import RekeyNeedsInformationError
    from dataprune.errors import DataPruneError

    assert issubclass(RekeyNeedsInformationError, DataPruneError)
    assert not issubclass(RekeyNeedsInformationError, ValueError)
