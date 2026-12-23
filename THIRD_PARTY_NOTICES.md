# Third-party notices

DataPrune is licensed under the MIT licence (see
[LICENSE](LICENSE)). It depends on the third-party packages below;
each remains under its own licence. Licence names and project
links are taken from the installed distributions' metadata.

## Runtime dependencies

| Package | Licence | Project |
|---|---|---|
| click | BSD-3-Clause | https://github.com/pallets/click |
| duckdb | MIT | https://github.com/duckdb/duckdb-python |
| pydantic | MIT | https://github.com/pydantic/pydantic |
| PyYAML | MIT | https://github.com/yaml/pyyaml |
| rich | MIT | https://github.com/Textualize/rich |
| sqlglot | MIT | https://github.com/tobymao/sqlglot |

## Optional extras

Installed only with the named extra
(`pip install -e ".[<extra>]"` from a checkout).

### `snowflake`

| Package | Licence | Project |
|---|---|---|
| snowflake-connector-python | Apache-2.0 | https://github.com/snowflakedb/snowflake-connector-python |

### `databricks`

| Package | Licence | Project |
|---|---|---|
| databricks-sdk | Apache-2.0 | https://databricks-sdk-py.readthedocs.io |
| databricks-sql-connector | Apache-2.0 | https://github.com/databricks/databricks-sql-python |

### `notify`

| Package | Licence | Project |
|---|---|---|
| requests | Apache-2.0 | https://github.com/psf/requests |

The `dbt` extra installs no third-party packages: the dbt adapter
reads dbt artifacts with the Python standard library.

Development tools (the `dev` extra) are not runtime dependencies
and are not listed here.
