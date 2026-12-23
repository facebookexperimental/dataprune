# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""The generic adapter data a scan records on its run."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest
from pydantic import SecretStr
from store_harness import SqliteStore

from dataprune.adapters._contract import AdapterContractError, validate_adapter_hooks
from dataprune.adapters.dbt_adapter import DbtAdapter
from dataprune.adapters.duckdb_adapter import DuckDBAdapter
from dataprune.adapters.snowflake import SnowflakeAdapter
from dataprune.cli.app import cli
from dataprune.core.runs import RunRecord

TABLE = "model.demo.orders"


def _accessor() -> Any:
    from dataprune.adapters._accessors import adapter_run_record_data

    return adapter_run_record_data


def _recorded(data: Any) -> Any:
    class _Adapter:
        def run_record_data(self, table: str) -> Any:
            return data

    return _accessor()(_Adapter(), TABLE)


def _record(**overrides: Any) -> RunRecord:
    fields: dict[str, Any] = {
        "run_id": "run1",
        "recorded_at": "2026-09-10T00:00:00+00:00",
        "table": TABLE,
        "adapter": "dbt",
    }
    fields.update(overrides)
    return RunRecord(**fields)


def _manifest(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "metadata": {
                    "dbt_schema_version": "https://schemas.getdbt.com/dbt/manifest/v12.json"
                },
                "nodes": {
                    TABLE: {
                        "unique_id": TABLE,
                        "name": "orders",
                        "resource_type": "model",
                        "package_name": "demo",
                        "database": "prod",
                        "schema": "analytics",
                        "alias": "orders",
                        "columns": {"cold": {"name": "cold"}},
                        "depends_on": {"nodes": []},
                        "compiled_code": "select 1 as cold",
                        "config": {"materialized": "table"},
                    }
                },
                "child_map": {},
            }
        )
    )
    return path


def test_run_record_round_trips_adapter_data() -> None:
    record = _record(adapter_data={"manifest": "/project/target/manifest.json"})
    assert record.to_dict()["adapter_data"] == {"manifest": "/project/target/manifest.json"}
    assert RunRecord.from_dict(record.to_dict()) == record


def test_adapter_data_scalars_round_trip_through_the_hook_and_the_record() -> None:
    seen: list[str] = []
    facts: dict[str, Any] = {
        "manifest": "/project/target/manifest.json",
        "flat": True,
        "entries": 3,
        "ratio": 1.5,
        "covers": None,
    }

    class _Adapter:
        def run_record_data(self, table: str) -> dict[str, Any]:
            seen.append(table)
            return facts

    recorded = _accessor()(_Adapter(), TABLE)
    assert seen == [TABLE]
    assert recorded == facts
    # A bool is itself, never the int it equals.
    assert type(recorded["flat"]) is bool
    assert type(recorded["entries"]) is int
    record = _record(adapter_data=recorded)
    loaded = RunRecord.from_dict(json.loads(json.dumps(record.to_dict())))
    assert loaded.adapter_data == facts
    assert type(loaded.adapter_data["flat"]) is bool
    assert type(loaded.adapter_data["entries"]) is int
    assert type(loaded.adapter_data["ratio"]) is float
    assert loaded.adapter_data["covers"] is None


def test_run_record_without_adapter_data_reads_empty() -> None:
    data = _record().to_dict()
    data.pop("adapter_data", None)
    assert RunRecord.from_dict(data).adapter_data == {}


def test_export_without_adapter_data_still_loads() -> None:
    data = _record().to_dict()
    data.pop("adapter_data", None)
    # An export is one JSON object per line.
    assert RunRecord.from_dict(json.loads(json.dumps(data))).adapter_data == {}


@pytest.mark.parametrize(
    "value",
    [
        "/project/target/manifest.json",
        ["manifest"],
        {42: "/project/target/manifest.json"},
    ],
)
def test_malformed_adapter_data_refuses_the_record(value: Any) -> None:
    data = _record().to_dict()
    data["adapter_data"] = value
    with pytest.raises(TypeError, match="adapter_data"):
        RunRecord.from_dict(data)


@pytest.mark.parametrize(
    "value",
    [
        {"fact": {"nested": 1}},
        {"fact": [1]},
        {"fact": float("inf")},
        {"fact": float("nan")},
        {f"fact_{index}": "x" for index in range(9)},
        {"k" * 65: "x"},
        {"manifest": "v" * 4097},
        {"api_token": "do-not-record-this"},
    ],
)
def test_reader_refuses_adapter_data_the_hook_would_refuse(value: Any) -> None:
    data = _record().to_dict()
    data["adapter_data"] = value
    with pytest.raises(TypeError, match="adapter_data") as excinfo:
        RunRecord.from_dict(data)
    assert "do-not-record-this" not in str(excinfo.value)


def test_accessor_defaults_to_empty_without_a_hook_or_an_answer() -> None:
    class _Declines:
        def run_record_data(self, table: str) -> None:
            return None

    assert _accessor()(object(), TABLE) == {}
    assert _accessor()(_Declines(), TABLE) == {}


def test_accessor_returns_a_copy_of_the_adapter_data() -> None:
    data = {"manifest": "/project/target/manifest.json"}

    class _Adapter:
        def run_record_data(self, table: str) -> dict[str, str]:
            return data

    recorded = _accessor()(_Adapter(), TABLE)
    assert recorded == data
    recorded["manifest"] = "/elsewhere/manifest.json"
    assert data == {"manifest": "/project/target/manifest.json"}


def test_accessor_allows_adapter_data_at_the_size_caps() -> None:
    data = {f"fact_{index}": "x" for index in range(7)}
    data["k" * 64] = "v" * 4096

    class _Adapter:
        def run_record_data(self, table: str) -> dict[str, str]:
            return data

    assert _accessor()(_Adapter(), TABLE) == data


@pytest.mark.parametrize("key", ["api_token", "password", "signing_key", "client_secret"])
def test_accessor_refuses_a_secret_named_key(key: str) -> None:
    class _Adapter:
        def run_record_data(self, table: str) -> dict[str, str]:
            return {key: "do-not-record-this"}

    with pytest.raises(AdapterContractError) as excinfo:
        _accessor()(_Adapter(), TABLE)
    assert key not in str(excinfo.value)
    assert "do-not-record-this" not in str(excinfo.value)


def test_accessor_refuses_a_secret_value() -> None:
    class _Adapter:
        def run_record_data(self, table: str) -> dict[str, Any]:
            return {"manifest": SecretStr("do-not-record-this")}

    with pytest.raises(AdapterContractError) as excinfo:
        _accessor()(_Adapter(), TABLE)
    assert "do-not-record-this" not in str(excinfo.value)


def test_accessor_refuses_a_url_with_a_password_naming_no_key_or_value() -> None:
    value = "postgresql://user:do-not-record-this@host/db"
    with pytest.raises(AdapterContractError) as excinfo:
        _recorded({"warehouse_location": value})
    assert "warehouse_location" not in str(excinfo.value)
    assert value not in str(excinfo.value)
    assert "do-not-record-this" not in str(excinfo.value)


@pytest.mark.parametrize(
    "value",
    [
        "https://host/x?token=do-not-record-this",
        "https://host/x?page=2&password=do-not-record-this",
        "https://host/x?TOKEN=do-not-record-this",
        "https://host/x?signing_key=do-not-record-this",
        "https://host/x?%74oken=do-not-record-this",
        "https://host/x?token=",
        "https://user:@host/db",
    ],
)
def test_accessor_refuses_a_url_carrying_credentials(value: str) -> None:
    with pytest.raises(AdapterContractError) as excinfo:
        _recorded({"warehouse_location": value})
    assert "warehouse_location" not in str(excinfo.value)
    assert "do-not-record-this" not in str(excinfo.value)


@pytest.mark.parametrize(
    "value",
    [
        # A URL nested in scheme prefixes: the authority sits in the path.
        "jdbc:postgresql://svc:do-not-record-this@db:5432/prod",
        "jdbc:mysql://svc:do-not-record-this@db:3306/prod",
        "jdbc:mysql:loadbalance://svc:do-not-record-this@h1,h2/prod",
        "jdbc:postgresql://db:5432/prod?user=svc&password=do-not-record-this",
        "jdbc:snowflake://acct.snowflakecomputing.com/?user=svc&password=do-not-record-this",
        # Driver property lists after ";" or ":".
        "jdbc:sqlserver://db:1433;databaseName=prod;user=svc;password=do-not-record-this;",
        "jdbc:db2://db:50000/prod:user=svc;password=do-not-record-this;",
        "jdbc:databricks://adb.net:443/default;transportMode=http;AuthMech=3;UID=token;"
        "PWD=do-not-record-this",
        "Driver={ODBC};Server=db;UID=svc;PWD=do-not-record-this",
        "DefaultEndpointsProtocol=https;AccountName=acct;AccountKey=do-not-record-this;"
        "EndpointSuffix=core.windows.net",
        # Oracle's user/password@ after the scheme prefixes, empty password too.
        "jdbc:oracle:thin:scott/do-not-record-this@db:1521:orcl",
        "jdbc:oracle:thin:scott/do-not-record-this@//db:1521/svc",
        "jdbc:oracle:thin:scott/@db:1521:orcl",
        # A userinfo with no scheme, a password holding a colon, an empty user.
        "svc:do-not-record-this@db:5432/prod",
        "svc:do-not:record-this@db:5432/prod",
        "redis://:do-not-record-this@host:6379/0",
        # A credential URL inside another URL, and after an address scheme.
        "https://host/x?next=https://svc:do-not-record-this@other/x",
        "sip:alice:do-not-record-this@example.com",
        # Secret parameters in a fragment and in signed or keyed URLs.
        "https://host/x#access_token=do-not-record-this",
        "https://acct.blob.core.windows.net/c/b?sv=2022-11-02&sig=do-not-record-this",
        "https://bucket.s3.amazonaws.com/k?X-Amz-Signature=do-not-record-this",
        "https://maps.example.com/x?key=do-not-record-this",
        "https://host/x?apikey=do-not-record-this",
        "https://host/x?X-API-Key=do-not-record-this",
        "https://host/x?auth=do-not-record-this",
        # Exact names after normalization: "pass_word" is "password".
        "https://host/x?pass_word=do-not-record-this",
        "https://host/x?pw=do-not-record-this",
        # libpq keyword DSNs: whitespace-separated, quoted values, spaces around "=".
        "host=db user=svc password=do-not-record-this dbname=prod",
        "host=db user=svc password='do-not-record-this' dbname=prod",
        "host = db   user = svc   password = 'do-not-record-this'",
        "host=db user=svc pw=do-not-record-this",
        "user=svc;sslpassword=do-not-record-this",
        # ADO.NET, and a bare unambiguous password property.
        "Server=db;User Id=svc;Password=do-not-record-this;",
        "password=do-not-record-this",
        "pwd=do-not-record-this",
        # Azure Event Hubs / Service Bus and IoT Hub strings, a Databricks
        # personal access token, a SAS property.
        "Endpoint=sb://ns.servicebus.windows.net/;SharedAccessKeyName=RootManageSharedAccessKey;"
        "SharedAccessKey=do-not-record-this",
        "HostName=hub.azure-devices.net;SharedAccessKeyName=iothubowner;"
        "SharedAccessKey=do-not-record-this",
        "host=adb.net;personal_access_token=do-not-record-this",
        "server=db;sas=do-not-record-this",
        # A ";" list of two or more pairs is a connection string once a
        # pair names a secret, whatever its other keys.
        "SharedAccessKey=do-not-record-this;Foo=bar",
        # Bearer tokens, JWTs and SAS in a URL or a connection string.
        "https://host/x?jwt=do-not-record-this",
        "https://host/x#bearer=do-not-record-this",
        "https://host/x?sas=do-not-record-this",
        "host=db;bearer=do-not-record-this",
        "server=db;jwt=do-not-record-this",
    ],
)
def test_accessor_refuses_a_connection_string_carrying_credentials(value: str) -> None:
    with pytest.raises(AdapterContractError) as excinfo:
        _recorded({"warehouse_location": value})
    assert "warehouse_location" not in str(excinfo.value)
    assert "do-not-record-this" not in str(excinfo.value)
    assert "record-this" not in str(excinfo.value)


def test_accessor_refuses_a_credential_url_the_parser_cannot_read() -> None:
    # The URL parser rejects this authority and its message echoes it;
    # the contract error must name no part of the value.
    value = "https://ho\u2100st/x?token=do-not-record-this"
    with pytest.raises(AdapterContractError) as excinfo:
        _recorded({"warehouse_location": value})
    assert "warehouse_location" not in str(excinfo.value)
    assert "ho\u2100st" not in str(excinfo.value)
    assert "do-not-record-this" not in str(excinfo.value)


@pytest.mark.parametrize(
    "value",
    [
        "ssh://git@host/repo",
        "ssh://git@host:22/repo",
        "https://host/path",
        "https://host/token/target/manifest.json",
        "https://host/x?monkey=1&next=token",
        "https://[::1]:8080/x",
        "/project/token/target/manifest.json",
        "jdbc:postgresql://db:5432/prod",
        "jdbc:sqlserver://db:1433;databaseName=prod;integratedSecurity=true;encrypt=true",
        "jdbc:databricks://host:443/default;transportMode=http;ssl=1;AuthMech=11;Auth_Flow=2",
        "jdbc:hive2://host:10000/default;transportMode=http;httpPath=cliservice",
        "jdbc:oracle:thin:@//db:1521/svc",
        "jdbc:oracle:thin:@db:1521:orcl",
        "mongodb://db/?authSource=admin&authMechanism=SCRAM-SHA-256",
        "https://host/x?keyword=a&signatureVersion=4",
        "owner@example.com",
        "mailto:owner@example.com",
        "sip:alice@example.com",
        "git@github.com:org/repo.git",
        "/home/bob@corp/target/manifest.json",
        "C:\\Users\\bob@corp\\target\\manifest.json",
        "https://registry.example.com/pkg/-/pkg@1.2.3",
        "https://host/page#section=2",
        # Plain name=value strings are not connection strings: a secret
        # word in a name, or a URL-only name, refuses nothing here.
        "partition_key=ds",
        "token_count=12",
        "key=tables",
        "mode=token",
        "owner=team-data",
        "secret=no",
        "auth=sso",
        "sig=v2",
        "sort_key=ds;secret_count=3",
        "status=ok;rows=12",
        # The short "pass" and "pw" do not make a connection string alone.
        "pass=true",
        "pw=1",
        "key=tables;mode=fast",
        # key and auth name a method inside a connection string.
        "Driver={ODBC};Server=db;Auth=Kerberos;Key=table_id",
        "jwt=enabled",
        # A connection string with no secret property.
        "user=svc",
        "host=db port=5432 dbname=prod",
        "Endpoint=sb://ns.servicebus.windows.net/;EntityPath=hub",
    ],
)
def test_accessor_allows_a_string_without_credentials(value: str) -> None:
    assert _recorded({"warehouse_location": value}) == {"warehouse_location": value}


@pytest.mark.parametrize(
    "value",
    [
        "postgresql://user:do-not-record-this@host/db",
        "https://host/x?token=do-not-record-this",
        "jdbc:postgresql://svc:do-not-record-this@db:5432/prod",
        "jdbc:sqlserver://db:1433;user=svc;password=do-not-record-this",
        2**63,
        -(2**63) - 1,
    ],
)
def test_reader_refuses_credential_urls_and_out_of_range_integers(value: Any) -> None:
    data = _record().to_dict()
    data["adapter_data"] = {"warehouse_location": value}
    with pytest.raises(TypeError, match="adapter_data") as excinfo:
        RunRecord.from_dict(data)
    assert "warehouse_location" not in str(excinfo.value)
    assert str(value) not in str(excinfo.value)


@pytest.mark.parametrize("value", [2**63, -(2**63) - 1, 10**100])
def test_accessor_refuses_an_integer_outside_the_signed_64_bit_range(value: int) -> None:
    with pytest.raises(AdapterContractError) as excinfo:
        _recorded({"entries": value})
    assert "entries" not in str(excinfo.value)


def test_signed_64_bit_bounds_and_a_bool_round_trip() -> None:
    facts = {"high": 2**63 - 1, "low": -(2**63), "flat": True}
    recorded = _recorded(facts)
    assert recorded == facts
    loaded = RunRecord.from_dict(json.loads(json.dumps(_record(adapter_data=recorded).to_dict())))
    assert loaded.adapter_data == facts
    assert type(loaded.adapter_data["high"]) is int
    assert type(loaded.adapter_data["low"]) is int
    assert type(loaded.adapter_data["flat"]) is bool


@pytest.mark.parametrize(
    "data",
    [
        {f"fact_{index}": "x" for index in range(9)},
        {"k" * 65: "x"},
        {"manifest": "v" * 4097},
    ],
)
def test_accessor_refuses_oversize_adapter_data(data: dict[str, str]) -> None:
    class _Adapter:
        def run_record_data(self, table: str) -> dict[str, str]:
            return data

    with pytest.raises(AdapterContractError):
        _accessor()(_Adapter(), TABLE)


@pytest.mark.parametrize(
    "data",
    [
        "/project/target/manifest.json",
        [("manifest", "/project/target/manifest.json")],
        {42: "/project/target/manifest.json"},
    ],
)
def test_accessor_refuses_malformed_adapter_data(data: Any) -> None:
    class _Adapter:
        def run_record_data(self, table: str) -> Any:
            return data

    with pytest.raises(AdapterContractError):
        _accessor()(_Adapter(), TABLE)


@pytest.mark.parametrize(
    "data",
    [
        {"fact": {"nested": 1}},
        {"fact": [1]},
        {"fact": (1,)},
        {"fact": float("inf")},
        {"fact": float("nan")},
    ],
)
def test_accessor_refuses_nested_and_non_finite_adapter_data(data: Any) -> None:
    class _Adapter:
        def run_record_data(self, table: str) -> Any:
            return data

    with pytest.raises(AdapterContractError):
        _accessor()(_Adapter(), TABLE)


def test_run_record_data_must_be_an_instance_method() -> None:
    class _BadHook:
        @classmethod
        def run_record_data(cls, table: str) -> None:
            return None

    with pytest.raises(AdapterContractError, match="must be a plain instance method"):
        validate_adapter_hooks("bad", _BadHook)


def test_dbt_records_the_absolute_manifest_path(tmp_path: Path, monkeypatch) -> None:
    manifest = _manifest(tmp_path / "project" / "target" / "manifest.json")
    monkeypatch.chdir(tmp_path)
    adapter = DbtAdapter(manifest_path=Path("project/target/manifest.json"))
    assert _accessor()(adapter, TABLE) == {"manifest": str(manifest), "ddl_names": "no_catalog"}


def test_adapters_without_the_hook_record_no_adapter_data() -> None:
    assert _accessor()(DuckDBAdapter(table_name="t"), "t") == {}
    assert _accessor()(SnowflakeAdapter(table_name="t"), "t") == {}


def test_dbt_scan_records_the_manifest_it_used(tmp_path: Path, monkeypatch, cli_runner) -> None:
    manifest = _manifest(tmp_path / "project" / "target" / "manifest.json")
    store_path = tmp_path / "rec.db"
    monkeypatch.chdir(tmp_path / "project")
    result = cli_runner.invoke(
        cli,
        [
            "scan",
            "--adapter",
            "dbt",
            "--table",
            TABLE,
            "--adapter-option",
            f"manifest={manifest}",
            "--no-notify",
            "--store",
            str(store_path),
        ],
    )
    assert result.exit_code == 0, result.output
    store = SqliteStore(store_path, read_only=True)
    try:
        stored = store.latest_run("dbt", TABLE)
        assert stored is not None
        assert stored.record.adapter_data == {"manifest": str(manifest), "ddl_names": "no_catalog"}
    finally:
        store.close()


def test_duckdb_scan_records_no_adapter_data(tmp_path: Path, monkeypatch, cli_runner) -> None:
    store_path = tmp_path / "rec.db"
    monkeypatch.chdir(tmp_path)
    result = cli_runner.invoke(
        cli,
        [
            "scan",
            "--adapter",
            "duckdb",
            "--no-notify",
            "--max-prune-fraction",
            "0.5",
            "--store",
            str(store_path),
        ],
    )
    assert result.exit_code == 0, result.output
    store = SqliteStore(store_path, read_only=True)
    try:
        stored = store.latest_run("duckdb", "synthetic_wide_table")
        assert stored is not None
        assert stored.record.adapter_data == {}
    finally:
        store.close()


def test_scan_records_the_adapter_data_for_its_table(
    tmp_path: Path, monkeypatch, cli_runner
) -> None:
    monkeypatch.setattr(
        DuckDBAdapter,
        "run_record_data",
        lambda self, table: {"table_seen": table, "flat": True, "covers": None},
        raising=False,
    )
    store_path = tmp_path / "rec.db"
    monkeypatch.chdir(tmp_path)
    result = cli_runner.invoke(
        cli,
        [
            "scan",
            "--adapter",
            "duckdb",
            "--no-notify",
            "--max-prune-fraction",
            "0.5",
            "--store",
            str(store_path),
        ],
    )
    assert result.exit_code == 0, result.output
    store = SqliteStore(store_path, read_only=True)
    try:
        stored = store.latest_run("duckdb", "synthetic_wide_table")
        assert stored is not None
        assert stored.record.adapter_data == {
            "table_seen": "synthetic_wide_table",
            "flat": True,
            "covers": None,
        }
        assert type(stored.record.adapter_data["flat"]) is bool
        assert stored.record.record_version == 4
    finally:
        store.close()
    conn = sqlite3.connect(store_path)
    try:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 6
        assert conn.execute("SELECT evidence_version FROM scan_evidence").fetchone()[0] == 2
    finally:
        conn.close()


def test_secret_adapter_data_fails_the_scan_table_cleanly(
    tmp_path: Path, monkeypatch, cli_runner
) -> None:
    monkeypatch.setattr(
        DuckDBAdapter,
        "run_record_data",
        lambda self, table: {"api_token": "do-not-record-this"},
        raising=False,
    )
    store_path = tmp_path / "rec.db"
    monkeypatch.chdir(tmp_path)
    result = cli_runner.invoke(
        cli,
        [
            "scan",
            "--adapter",
            "duckdb",
            "--no-notify",
            "--max-prune-fraction",
            "0.5",
            "--store",
            str(store_path),
        ],
    )
    assert result.exit_code == 1, result.output
    assert "run_record_data" in result.stderr
    assert "do-not-record-this" not in result.stdout + result.stderr
    assert "Traceback" not in result.stdout + result.stderr


def test_raising_adapter_data_hook_fails_the_scan_table_cleanly(
    tmp_path: Path, monkeypatch, cli_runner
) -> None:
    def _raising(self, table):
        raise RuntimeError("source boom")

    monkeypatch.setattr(DuckDBAdapter, "run_record_data", _raising, raising=False)
    store_path = tmp_path / "rec.db"
    monkeypatch.chdir(tmp_path)
    result = cli_runner.invoke(
        cli,
        [
            "scan",
            "--adapter",
            "duckdb",
            "--no-notify",
            "--max-prune-fraction",
            "0.5",
            "--store",
            str(store_path),
        ],
    )
    assert result.exit_code == 1, result.output
    failures = [
        line
        for line in result.stderr.splitlines()
        if "hook 'run_record_data' raised RuntimeError: source boom" in line
    ]
    assert len(failures) == 1, result.output
    assert "Traceback" not in result.stdout + result.stderr
