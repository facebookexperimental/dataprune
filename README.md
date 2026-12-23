# DataPrune — Automated Column Lifecycle Management

[![CI](https://github.com/facebookexperimental/dataprune/actions/workflows/ci.yml/badge.svg)](https://github.com/facebookexperimental/dataprune/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://github.com/facebookexperimental/dataprune/blob/main/LICENSE)

DataPrune identifies unused, stale, and safe-to-prune columns in wide tables. Composable guards decide what to recommend, and human approval gates what gets emitted. It never deletes anything: it produces removal instructions for a human to run. It runs against DuckDB (demo), dbt artifacts, Snowflake, Databricks, or any warehouse with a custom adapter.

New to DataPrune? The [user guide](https://github.com/facebookexperimental/dataprune/blob/main/docs/user-guide.md) walks from install through a first scan, evidence review, and approved removal.

**Who it is for.** Data and analytics engineers who maintain wide warehouse tables in dbt, Snowflake, or Databricks and want evidence before dropping columns.

**Status.** Alpha (0.1.0), pre-release. The CLI, config, and store format may change before 1.0; see [docs/versioning.md](https://github.com/facebookexperimental/dataprune/blob/main/docs/versioning.md).

**Supported interfaces.** DataPrune is a CLI, with a library surface for adapter and notifier authors. The supported interfaces are the CLI (its commands, options, and exit codes), the imports listed as stable for those authors, and the documented JSON outputs (`runs export`, `removal-report --json`, and `config show --format json`). `dataprune.services`, `dataprune.core` beyond the listed imports, and the wording of text output are internal; see [Supported interfaces](https://github.com/facebookexperimental/dataprune/blob/main/docs/versioning.md#supported-interfaces).

**Supported platforms.** Linux and macOS with Python 3.11 to 3.14; CI tests Linux only. Windows is not supported.

**Getting help.** Open a [GitHub issue](https://github.com/facebookexperimental/dataprune/issues) for bugs and questions. For security reports, follow [SECURITY.md](https://github.com/facebookexperimental/dataprune/blob/main/SECURITY.md) instead of filing a public issue.

**Third-party licences.** DataPrune's runtime dependencies and their licences are listed in [THIRD_PARTY_NOTICES.md](https://github.com/facebookexperimental/dataprune/blob/main/THIRD_PARTY_NOTICES.md).

## Quick Start

From a checkout on Linux or macOS, with Python 3.11+ (Windows is not supported; CI tests Linux only):

```bash
# Create and activate an isolated environment
python3 -m venv .venv && source .venv/bin/activate
# Install the core (includes the DuckDB demo path)
pip install -e .
# Optional adapter extras
pip install -e ".[dbt]"
pip install -e ".[snowflake]"
pip install -e ".[databricks]"
# Slack and Google Chat notifiers (requests)
pip install -e ".[notify]"
# Development tools
pip install -c constraints/dev.txt -e ".[dev]"
```

Run the full lifecycle against the DuckDB demo:

```bash
# Demo scan; the example config already sets the 0.50 halt threshold (the flag overrides the config value, whose built-in default is 0.2)
dataprune scan --adapter duckdb --config dataprune.yml.example --no-notify --max-prune-fraction 0.5 --store .dataprune/dataprune.db
# Show the evidence cards for the table
dataprune evidence --table synthetic_wide_table --store .dataprune/dataprune.db
# Approve one column for removal
dataprune approve --table synthetic_wide_table --column attr_blrjljt_old_443 --reason "unused column" --store .dataprune/dataprune.db
# Reject another column
dataprune reject --table synthetic_wide_table --column attr_dfqopse_deprecated_389 --reason "check with owner" --store .dataprune/dataprune.db
# Return the rejected column to review
dataprune reopen --table synthetic_wide_table --column attr_dfqopse_deprecated_389 --reason "owner confirmed unused" --store .dataprune/dataprune.db
# Show the decision history for the approved column
dataprune history --table synthetic_wide_table --column attr_blrjljt_old_443 --store .dataprune/dataprune.db
# Emit removal instructions for approved columns
dataprune emit --format ddl --store .dataprune/dataprune.db
# Print the read-only removal checklist
dataprune checklist --store .dataprune/dataprune.db
# List stored runs
dataprune runs list --store .dataprune/dataprune.db
# Export stored runs as JSONL
dataprune runs export --store .dataprune/dataprune.db --output runs.jsonl
# Protect a column from pruning (a hold in the store)
dataprune hold add --table synthetic_wide_table --column attr_dxql_old_150 --reason "needed for report" --store .dataprune/dataprune.db
# Show the decision history for the protected column
dataprune history --table synthetic_wide_table --column attr_dxql_old_150 --store .dataprune/dataprune.db
# End the hold
dataprune hold remove --table synthetic_wide_table --column attr_dxql_old_150 --reason "no longer needed" --store .dataprune/dataprune.db
# Re-key holds recorded under old table spellings (preview first with --dry-run)
dataprune hold rekey --adapter <adapter> --store .dataprune/dataprune.db --dry-run
# Show the effective configuration
dataprune config show --config dataprune.yml.example
# List available adapters
dataprune list-adapters
```

The demo table is synthetic: never apply its output to a real table.

Decisions, holds, and the store are documented in [docs/review-workflow.md](https://github.com/facebookexperimental/dataprune/blob/main/docs/review-workflow.md) and [docs/store.md](https://github.com/facebookexperimental/dataprune/blob/main/docs/store.md). For other adapters, use the sample configs: dbt — `dataprune scan --adapter dbt --config examples/dbt.yml --table model.jaffle_shop.orders --adapter-option manifest=target/manifest.json --no-notify`; Snowflake — `dataprune scan --adapter snowflake --config examples/snowflake.yml --table DATABASE.SCHEMA.TABLE --no-notify` (see [docs/snowflake.md](https://github.com/facebookexperimental/dataprune/blob/main/docs/snowflake.md)); Databricks — `dataprune scan --adapter databricks --config examples/databricks.yml --table CATALOG.SCHEMA.TABLE --no-notify` (see [docs/databricks.md](https://github.com/facebookexperimental/dataprune/blob/main/docs/databricks.md)).

## Development

Create a development environment in its own folder, with the dev dependencies only, and run every check below in it:

```bash
python3 -m venv .venv-dev && source .venv-dev/bin/activate
pip install -c constraints/dev.txt -e ".[dev]"
pre-commit install
```

Do not reuse a Quick Start environment that has the adapter extras installed for the checks: run them in the dev-only environment above. The type checker checks the package against the Python 3.11 floor, and on Python 3.12 the extras resolve NumPy stubs (pulled in by the Databricks extra) that use 3.12 grammar, the `type` statement, which a 3.11 target cannot parse, so `mypy` fails inside those stubs for reasons unrelated to this code. CI type-checks the dev-only environment on Python 3.11 and 3.12, and also type-checks with the adapter and notify extras installed on Python 3.11, where the resolved stubs parse under the 3.11 target; that extras leg checks the adapter code against the installed driver types instead of missing-import placeholders.

```bash
poe lint          # ruff check
poe format        # ruff format
poe typecheck     # mypy
poe test          # pytest
poe test-cov      # pytest with coverage
poe smoke         # --help, list-adapters, demo scans
poe docs          # regenerate docs/configuration.md
poe check         # lint, format, typecheck, tests, docs checks
poe ci            # check plus packaging, pre-commit, smoke
```

CI (`.github/workflows/ci.yml`) runs on pushes to `main`/`master`, on every pull request, and on manual dispatch, with lint, typecheck, pre-commit, public-artifact, and docs jobs, plus:

- `typecheck` job: mypy in the dev-only environment on 3.11 and 3.12, plus an extras leg on 3.11 with the adapter and notify extras installed
- `test` matrix (3.11, 3.12, 3.13, 3.14): `pytest --cov` plus a CLI smoke test
- `test-adapter-extras` job: the suite on 3.12 with the `snowflake` and `databricks` extras installed
- `test-lowest` job: the suite on 3.11 with the lowest supported dependency versions
- `test-root` job: the suite on 3.12 as root in a Linux user namespace (`unshare -r`), where the tests that need file permission bits to bite skip

Releases follow the policy in [docs/versioning.md](https://github.com/facebookexperimental/dataprune/blob/main/docs/versioning.md); user-visible changes are recorded in [CHANGELOG.md](https://github.com/facebookexperimental/dataprune/blob/main/CHANGELOG.md). All docs are indexed in [docs/README.md](https://github.com/facebookexperimental/dataprune/blob/main/docs/README.md).

## Scan your own table

The DuckDB adapter is synthetic demo data only: it builds a fake 500-column table in memory and never reads your warehouse. To scan a real table, use the dbt, Snowflake, or Databricks adapter (see the sample configs in `examples/`), or write an adapter plugin.

**Adapter plugin:** implement the two required providers against your warehouse and register the class under the `dataprune.adapters` entry-point group. This minimal example reads a DuckDB file — schema from `information_schema`, usage from a `query_log` table:

```python
import duckdb

from dataprune.adapters.protocols import ColumnReport, Known, SchemaColumn


class MyDuckDBAdapter:
    adapter_api_version = 1
    display_name = "My DuckDB"
    declared_capabilities = {"column_kind": False}  # no native/derived distinction

    def __init__(self, table_name="", path="warehouse.duckdb"):
        self.table_name = table_name
        self.path = path
        self.con = duckdb.connect(path, read_only=True)

    @classmethod
    def from_options(cls, options, table_name=""):
        return cls(table_name=table_name, path=options.get("path", "warehouse.duckdb"))

    def get_all_columns(self, table):
        rows = self.con.execute(
            "SELECT column_name, data_type FROM information_schema.columns "
            "WHERE table_name = ? ORDER BY ordinal_position",
            [table],
        ).fetchall()
        return [SchemaColumn(name=row[0], data_type=Known(row[1])) for row in rows]

    def get_column_usage(self, table, window_days):
        # Substring matching is a simplification; parse the SQL for
        # production use. Omitting created_on means unknown age, so
        # the recency guard keeps every column until you return real
        # creation dates.
        counts = {c.name: 0 for c in self.get_all_columns(table)}
        for (sql,) in self.con.execute("SELECT query_text FROM query_log").fetchall():
            for c in counts:
                if c in sql:
                    counts[c] += 1
        return [
            ColumnReport(
                name=c,
                table=table,
                query_count=Known(n),
            )
            for c, n in counts.items()
        ]
```

```toml
# your distribution's pyproject.toml
[project.entry-points."dataprune.adapters"]
myduckdb = "my_package.module:MyDuckDBAdapter"
```

```bash
pip install -e .  # your distribution, exposing the entry point
dataprune scan --adapter myduckdb --table orders --adapter-option path=warehouse.duckdb --no-notify
```

The same adapter ships as an installable distribution in
[`examples/plugin/`](https://github.com/facebookexperimental/dataprune/blob/main/examples/plugin/README.md): install it there
and scan with `--adapter myduckdb`.

For the full contract — optional providers, capabilities, hooks, and error semantics — see [docs/adapter-protocol.md](https://github.com/facebookexperimental/dataprune/blob/main/docs/adapter-protocol.md).

## Architecture

```mermaid
flowchart LR
    Adapter --> Discover --> Validate["Validate (guards)"] --> Evidence["Evidence (cards)"] --> Notify --> Record
```

Validate runs the guards in order: keep_alive → cleanup_list → column_kind → usage → recency → lineage → critical → pii. The circuit breaker runs separately and halts a run if too much would be pruned. After Record, a human reviews the recommendations; `emit` then produces removal instructions. DataPrune never deletes anything.

## Project Structure

```
dataprune/                # repo root
├── src/dataprune/        # python package
│   ├── cli/              # command layer: Click wiring + composition
│   ├── core/             # pipeline: guards, config, emit, evidence
│   ├── services/         # decision services, beside core/
│   ├── storage/          # storage contracts + implementations
│   ├── notifiers/        # notifier protocol + built-in notifiers
│   └── adapters/         # provider protocols + built-in adapters
├── tests/                # pytest suite (+ fixtures/)
├── scripts/              # code generators, checks, and helpers
├── examples/             # sample configs (dbt, Snowflake)
├── docs/                 # user and contributor docs
├── .github/              # workflows (ci.yml), templates, CODEOWNERS
├── dataprune.yml.example # example config
├── pyproject.toml        # deps + tool configs + poe tasks
├── .pre-commit-config.yaml # ruff + mypy hooks
├── CHANGELOG.md          # user-visible changes, newest first
├── CONTRIBUTORS.md       # contributor list
├── LICENSE               # MIT license
├── MANIFEST.in           # sdist contents (docs, examples, .github; tests pruned)
└── CONTRIBUTING.md       # contributor guide
```

## Configuration

DataPrune is configured with a YAML file. Copy `dataprune.yml.example` and tune the guard thresholds:

```yaml
usage_guard:
  max_queries: 2        # prune if queried ≤ N times in window
  window_days: 30
```

Every key is documented in [the configuration reference](https://github.com/facebookexperimental/dataprune/blob/main/docs/configuration.md), generated from the config models so it cannot drift from the code. Unknown keys at any level are rejected at load time, except inside the `adapter:` block: its extra keys are adapter options, checked when the adapter is resolved, with a did-you-mean hint.

The `adapter:` block names the adapter, its connection profile, and non-secret option overrides, keyed like `--adapter-option`:

```yaml
adapter:
  type: snowflake
  connection: prod  # a profile in the adapter's native profile file
  warehouse: COMPUTE_WH  # non-secret option overrides
```

Options resolve flag → environment → config block → connection profile. `--adapter` overrides `type`, but if the block is typed for another adapter and also sets `connection` or option keys, the command refuses. Secrets never go in the file: set them in the environment or the connection profile. Every environment variable the product reads is in the [environment reference](https://github.com/facebookexperimental/dataprune/blob/main/docs/environment.md).

Only `approve`, `reject`, `hold add`, `hold remove`, `hold list`, and `hold rekey` take `--adapter-option database=/schema=/connection=` and the adapter's offline options (dbt `manifest=`, `project_dir=`; Databricks `catalog=`); they resolve options the same way scan does. `hold import` takes only `database=`, `schema=` and `connection=`, plus any matcher input an entry's adapter declares (no built-in adapter declares one), and refuses any other option (exit 2). `reopen` resolves the environment / config-block / profile layers for canonicalization when `--adapter` is given, but takes no flag. `emit` and `checklist` read no options or profiles. `evidence` takes `--adapter-option` and resolves options the same way for its fingerprint. Relative paths in the `adapter:` block resolve against the working directory.

### Store resolution

Every command that takes a store resolves it the same way:

| Priority | Source |
|---|---|
| 1 | Flag: `--store PATH` |
| 2 | Environment: `DATAPRUNE_STORE=PATH` |
| 3 | Config: `store.path` |
| 4 | Default (per command) |

Decisions record their actor from `--actor`, else `DATAPRUNE_ACTOR`, else the OS login, else `unknown`.

An empty or blank flag or env value means unset. Defaults when nothing resolves: scan and evidence use no store (a scan records nothing, but reads hold and reject decisions read-only from `./dataprune.db` when that file exists; an empty file holds none, and one it cannot read refuses the scan); `approve`, `reject`, `hold add`, `hold remove`, `hold list`, `hold rekey`, `hold import`, `reopen`, `history`, `runs list`, and `runs export` use `./dataprune.db`; emit and checklist refuse with no store. A flagless scan writes its recommendations into the resolved store, including with `--no-notify`; a flagless emit proceeds when a store resolves and records EMIT. See [the review workflow](https://github.com/facebookexperimental/dataprune/blob/main/docs/review-workflow.md) for the full precedence table and per-command behavior, and [the store](https://github.com/facebookexperimental/dataprune/blob/main/docs/store.md) for `runs list` / `runs export`.

If you pass no `--config`, the CLI loads `./dataprune.yml` if present, else `./dataprune.yml.example` if present, else built-in defaults. From a checkout the example config auto-loads (179 prunable on the demo). Outside a checkout (no config file) the defaults apply: the demo halts at the 0.2 threshold, or gives 208 prunable with `--max-prune-fraction 0.5`.

## Protocol Interfaces

Think of an adapter as a driver. DataPrune knows how to do the job but cannot talk to your warehouse; the adapter does that. Two providers are required — `SchemaProvider` and `UsageProvider` — and everything else is optional, probed per use and degrading gracefully when absent (see `docs/adapter-protocol.md`). With only the two providers, the cleanup_list and lineage guards land NOT EVALUATED and emit refuses. An adapter can declare capabilities it lacks via `declared_capabilities` so those guards render NOT APPLICABLE instead and emit proceeds with a warning.

Where an adapter lives decides whether it ships:

| Adapter | In the public wheel? |
|---|---|
| `duckdb`, `dbt`, `snowflake`, `databricks` (shipped with DataPrune) | yes |
| Yours, in your own codebase (entry point in your distribution) | no |

Evidence an adapter returns is a `SourceValue[T]` — `Known[T]`, `Unknown`, or `Failed`, all from `dataprune.adapters.protocols`: `Known(value)` when the source answered, `Unknown(reason)` when it has no answer and nothing failed, and `Failed(error, code=None)` when reading that value failed. Reasons and errors are non-blank, dates are `date`, not `datetime`, and a raw value in place of a source value is a contract error. A whole-call failure raises instead. `known_or_unknown(value, reason)` maps only `None` to `Unknown`, so `""` stays `Known("")`; `NOT_REPORTED` is `Unknown("not reported by the adapter")`.

```python
@dataclass
class SchemaColumn:
    name: str
    kind: SourceValue[str] = NOT_REPORTED
    data_type: SourceValue[str] = NOT_REPORTED


@dataclass(frozen=True, slots=True)
class ProvenAge:
    ge_days: int
    as_of: date


@dataclass(frozen=True, slots=True)
class ColumnReport:
    name: str
    table: str
    query_count: SourceValue[int]  # Unknown/Failed means unknown, never zero
    created_on: SourceValue[date] = NOT_REPORTED
    data_type: SourceValue[str] = NOT_REPORTED  # deprecated and unused
    proven_age: SourceValue[ProvenAge] = NOT_REPORTED


class UsageProvider(Protocol):
    def get_column_usage(self, table: str, window_days: int) -> list[ColumnReport]: ...


class SchemaProvider(Protocol):
    def get_all_columns(self, table: str) -> list[SchemaColumn]: ...


class LineageProvider(Protocol):
    def get_downstream_consumers(self, table: str, column: str) -> SourceValue[list[str]]: ...


class OwnerProvider(Protocol):
    def resolve_owner(self, table: str, column: str) -> SourceValue[str]: ...


class KeepAliveProvider(Protocol):
    def is_keep_alive(self, table: str, column: str) -> SourceValue[bool]: ...
    def get_keep_alive_tags(self, table: str, column: str) -> SourceValue[list[Any]]: ...


class CleanupListProvider(Protocol):
    def is_on_cleanup_list(self, table: str, column: str) -> SourceValue[bool]: ...


class CleanupListVersionProvider(Protocol):
    def get_cleanup_list_version(self, table: str, column: str) -> SourceValue[str]: ...
```

## Adding a New Adapter

```python
from typing import Any

from dataprune.adapters.protocols import ColumnReport, SchemaColumn, SourceValue


class MyWarehouseAdapter:
    adapter_api_version = 1

    # Required: Schema + Usage.
    def get_all_columns(self, table: str) -> list[SchemaColumn]: ...
    def get_column_usage(self, table: str, window_days: int) -> list[ColumnReport]: ...

    # Optional: implement what your warehouse supports.
    def get_downstream_consumers(self, table: str, column: str) -> SourceValue[list[str]]: ...
    def resolve_owner(self, table: str, column: str) -> SourceValue[str]: ...
    def is_keep_alive(self, table: str, column: str) -> SourceValue[bool]: ...
    def get_keep_alive_tags(self, table: str, column: str) -> SourceValue[list[Any]]: ...
    def is_on_cleanup_list(self, table: str, column: str) -> SourceValue[bool]: ...
    # A list adapter should also expose cleanup_list_path plus a cleanup_snippet_data
    # hook, keep scan-time shape facts in adapter_data, and refuse unsafe shapes.
    # Optional: version hook, decides nothing.
    def get_cleanup_list_version(self, table: str, column: str) -> SourceValue[str]: ...



# Register via entry point in your distribution's pyproject.toml:
# [project.entry-points."dataprune.adapters"]
# mywarehouse = "my_package.module:MyWarehouseAdapter"
# Your class must set adapter_api_version = 1 (see docs/adapter-protocol.md);
# mismatched plugins are skipped with a warning and never run.
```

In this repo, a built-in adapter needs the same class plus four steps:

1. Add it to the built-in tables in `src/dataprune/adapters/__init__.py` — one `_BUILTIN_ADAPTERS` entry mapping the name to its `(module, class)` pair, and the name in `RESERVED_BUILTIN_ADAPTER_NAMES` (plus a `_LAZY_EXPORTS` entry if `from dataprune.adapters import MyWarehouseAdapter` should work). Built-ins register lazily on first lookup, so nothing imports the adapter eagerly:

```python
_BUILTIN_ADAPTERS = {
    # ... existing entries ...
    "mywarehouse": ("dataprune.adapters.my_adapter", "MyWarehouseAdapter"),
}
```

2. Declare it under `[project.entry-points."dataprune.adapters"]` in `pyproject.toml`, with the same name and class:

```toml
mywarehouse = "dataprune.adapters.my_adapter:MyWarehouseAdapter"
```

The built-in table and the entry points must match; a test enforces it. If the adapter needs a driver, declare it as an optional extra and import it lazily, so importing the adapter stays safe offline.

3. Add a `ContractCase` for it in `tests/adapters/test_adapter_contract.py`, built from recorded or deterministic data. CI fails for a registered adapter without one.

4. Update the lists that name the built-ins: `tests/repo/test_thin_adapter_boundary.py`, `tests/adapters/test_registry_priming.py`, and the public-artifact assertion in `.github/workflows/ci.yml`.

If your warehouse lacks a capability entirely, say so explicitly with a `declared_capabilities` mapping:

```python
declared_capabilities = {"column_kind": False, "lineage": False, "cleanup_list": False}
```

Guards for a declared-missing capability render NOT APPLICABLE and emit proceeds with a warning, instead of NOT EVALUATED (which refuses emit). Only these names are known: `usage`, `schema`, `column_kind`, `lineage`, `owner`, `keep_alive`, `cleanup_list`; unknown names raise.

A scan needs a table: pass `--table`, set `table:`/`tables:` in config, or have the adapter declare `default_tables`. Without one, the scan refuses instead of guessing a target.

```bash
dataprune scan --adapter mywarehouse --config my-config.yml --table orders
```

## Evidence Output

The approval workflow (approve / reject / hold / reopen / emit) is documented in [docs/review-workflow.md](https://github.com/facebookexperimental/dataprune/blob/main/docs/review-workflow.md); the run record and store schemas are in [docs/store.md](https://github.com/facebookexperimental/dataprune/blob/main/docs/store.md).

A scan produces a funnel (counts at each stage), per-column evidence cards (verdict, query count, age, owner, downstream consumers, per-guard reason), a console report, and a markdown report. `dataprune evidence --table TABLE` prints the cards for one table; by default it reuses the newest scan's stored evidence instead of scanning again, and `--fresh` forces a fresh read-only scan. `dataprune removal-report` counts recommended columns by where they stand (removed, emitted and still present, emitted but not rescanned, approved, undecided, held, or kept); `--json` for dashboards (see [docs/review-workflow.md](https://github.com/facebookexperimental/dataprune/blob/main/docs/review-workflow.md), Removal report). `dataprune runs list` shows stored runs, and `dataprune runs export` writes run records as JSONL (see [docs/store.md](https://github.com/facebookexperimental/dataprune/blob/main/docs/store.md), Inspecting runs).

Example funnel (sample config, DuckDB demo):

| Stage | Count |
|---|---|
| discovered | 500 |
| keep_alive_passed | 488 |
| cleanup_list_passed | 488 |
| column_kind_not_applicable | 488 |
| usage_passed | 307 |
| recency_passed | 215 |
| lineage_passed | 188 |
| critical_passed | 186 |
| pii_passed | 179 |
| final_prunable | 179 |

## Exit codes

Every command follows one rule: **2** when the command line or
config must change, **1** when the inputs were valid but data,
environment, or state prevented the action. Errors and warnings
go to stderr; report output stays on stdout. `emit` prints only
the generated DDL or cleanup list to stdout; refusals go to
stderr with exit 1, and any statements that passed are still
printed. The `Store:` line
names the store a command used: it prints on stdout for human
reports (decisions, history, `runs list`, `scan`, `evidence`),
while machine output keeps it off stdout (`runs export` sends
it to stderr, and `checklist` and `emit` send it to stderr
unless the store came from `--store`, when they print none).

| Exit code | Meaning |
|---|---|
| 0 | Success. |
| 1 | Valid inputs, but the action could not happen: a data-source failure, a busy, read-only, or unreadable store, a record not found in the store, a policy or state refusal (an illegal decision transition, a refused emit or checklist, `hold remove` with no live keep decision, or a `rekey` conflict), or a refused `hold import`. A `scan` also exits 1 when a table fails, including a table spelling the adapter cannot resolve. |
| 2 | The command line or config must change: an unknown flag, option, adapter, or config key, a bad value format (including an unparsable `--expires-at` or `--adapter-option`), an ambiguous table spelling, or a spelling that names another adapter's table, refused before work, a missing required store (for `approve`, `reject`, `hold add`, `hold remove`, `hold list`, `hold rekey`, `hold import`, `reopen`, `history`, `emit`, `checklist`, and `runs`), a missing, unparsable, or unreadable config file, or a notification config that cannot build a notifier. |
| 3 | (`scan` only) A notification failed to deliver. Results are on disk and the run record carries the notify error. |
| 4 | Scan halted by the circuit breaker: too large a share would be pruned. It prints `Scan halted due to circuit breaker` and records `halted: true`; when a halt coincides with a persistence failure, the persistence summary still prints and the exit stays 4. |
| 130 | Interrupted (Ctrl-C). |

An unexpected error that no command maps to a specific refusal
prints one line on stderr (`Error: <type>: <message>`) and exits
1. Set `DATAPRUNE_DEBUG` to `1`, `true`, `yes`, or `on` to print
the traceback after that line; the exit code stays 1.

Per command, in short: `scan` and `evidence` (on a fresh scan) follow the scan rows above; `evidence` exits 0 when it reuses stored evidence and never exits 3, since it never notifies. `approve`, `reject`, `hold add`, `hold remove`, `hold rekey`, and `reopen` exit 2 for a missing store or an ambiguous spelling and 1 for a state refusal or an unreadable store. `hold list` exits 2 for a missing store or an ambiguous spelling and 1 for a refusal; `hold import` exits 2 for a missing store and 1 for a refusal. `emit` and `checklist` exit 2 for a missing store and 1 when they refuse. `history` and `runs` exit 2 for a missing store. `config show` exits 2 for an invalid config. `list-adapters` exits 2 for an unknown adapter name. A capability the adapter declares absent (NOT APPLICABLE) still exits 0; see [docs/adapter-protocol.md](https://github.com/facebookexperimental/dataprune/blob/main/docs/adapter-protocol.md) (Data-source failures).

## Testing

```bash
# Install dev deps (includes pytest, ruff, mypy, poe)
pip install -c constraints/dev.txt -e ".[dev]"

# poe tasks (poe test, poe check, poe ci) are listed in Development above.

# Direct pytest
pytest -v
pytest tests/core/guards/test_guards.py -v
pytest tests/core/test_pipeline.py -v -k end_to_end
pytest tests/ -v --cov=dataprune --cov-report=term-missing

# Lint & typecheck (in the development environment above)
ruff check .
ruff format --check src/ tests/ scripts/
mypy src/dataprune scripts --ignore-missing-imports --show-error-codes
```

## Contributors

- Teena Rutia (@trutia) — original author
- Damian Cruz Fernandez (@Damian1724) — maintainer
- Bao Phan (@Bao2803) — maintainer
- James Knowles (@jknowles3) — maintainer
- Harshavardhan Reddy Bommireddy (@harshabhvr248) — maintainer
- Soumya Telkala (@stelkala)

See [CONTRIBUTORS.md](https://github.com/facebookexperimental/dataprune/blob/main/CONTRIBUTORS.md) for full list.

## License

MIT
