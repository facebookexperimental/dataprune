# Minimal adapter example

`myduckdb_adapter.py` is the adapter from the README's "Scan your
own table" section, verbatim: it reads a DuckDB file, with schema
from `information_schema` and usage from a `query_log` table. It
implements the two required providers (`get_all_columns` and
`get_column_usage`) and registers under the `dataprune.adapters`
entry-point group as `myduckdb`.

Install it alongside DataPrune, then scan:

```bash
pip install -e .  # from this directory, with DataPrune installed
dataprune scan --adapter myduckdb --table orders --adapter-option path=warehouse.duckdb --no-notify
```

For the full contract — optional providers, capabilities, hooks,
and error semantics — see
[docs/adapter-protocol.md](../../docs/adapter-protocol.md).
