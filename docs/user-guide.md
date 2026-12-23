# [DataPrune] External User Guide: Setup and Workflows

## Get Started

DataPrune helps you find database columns you can safely remove and prove it before you touch anything.

Think of DataPrune as a linter for your database. You point it at a dbt (data build tool) project, and it checks every column against a set of safety guards and produces a report showing which columns look unused, why they were flagged, and what removal would look like. You review the evidence, decide what to approve, and run the change yourself through your normal process.

This guide takes you from install to your first approved removal on the bundled DuckDB sample, then through a scan of your own dbt project. The sample runs entirely on your machine, with no warehouse account and no production data.

### See What DataPrune Finds (and Why It Never Deletes)

DataPrune reads metadata and catalog information, not your table data, to build evidence for every column: usage counts where the source provides them, column age, downstream dependencies, and any protection tags. It then runs each column through safety guards for usage, recency, lineage, and protected columns. A column becomes a removal candidate only when the required evidence is known and every guard passes; unknown usage, age, or lineage is never treated as "unused," so the column is kept or sent for review instead.

![DataPrune pipeline: discover, validate with guards, review evidence, notify, human decision, and track](images/pipeline-overview.svg)

DataPrune returns two outputs:

1. The funnel report
2. The evidence card

#### The Funnel Report

The funnel report shows how many columns DataPrune discovered, how many each guard filtered out, and how many remain as candidates.

#### The Evidence Card

The evidence card explains one column at a time: usage count, downstream readers, which guards passed or failed, and the final verdict. If the evidence is incomplete (for example, usage is unknown), DataPrune marks the column for review instead of recommending removal.

**DataPrune never deletes a column, drops a table, or executes
Data Definition Language (DDL).** That is deliberate. Metadata
cannot see every business reason a column might still matter, so
**a human always makes the final call**. You approve, reject, or
protect a column with a hold and an expiry date. Only after you
approve a column will DataPrune generate the removal DDL. Even
then, it outputs the statement for you to review and run yourself.

### Choose Your Warehouse

| Path | Use it when | Status |
| --- | --- | --- |
| dbt project | You want to scan a real project from its `manifest.json` and `catalog.json` | Supported |
| DuckDB sample | You want to learn the workflow locally with synthetic data, no warehouse account needed | Sample: for evaluation and training only |
| Snowflake or Databricks | You want usage evidence from the warehouse's own query history | Supported: see [snowflake.md](snowflake.md) and [databricks.md](databricks.md) |
| BigQuery or another warehouse | You need a shipped adapter for that warehouse | Not shipped yet: [build an adapter](#build-an-adapter-for-your-warehouse) |

### Check Requirements and Permissions

Before you install, confirm your environment can run DataPrune and that DataPrune can read the metadata it needs.

#### You Need

- **Python 3.11 or later**. Confirm with `python --version` (or `python3 --version`) on the command line.
- **Linux or macOS**. Linux and macOS are supported; CI tests Linux only. Windows is not supported.
- **A dbt project** (or use the bundled DuckDB sample to try it out).
- **Generated dbt artifacts** for your project: `manifest.json` is required and `catalog.json` is strongly recommended. Generate them with `dbt docs generate`.
- **Read-only access only**. DataPrune reads metadata and catalog information. It never needs write, delete, or schema-change permissions, and it does not scan your table data, so a scan stays cheap however large your tables are.

#### What DataPrune Can and Cannot See from dbt Artifacts

dbt artifacts are a snapshot of your project, not a query log. That shapes what a scan can conclude:

- **Usage is unknown, not zero**. dbt records no query history, so DataPrune reports usage as *unknown* rather than unused. It will never treat an unknown column as safe to remove on usage evidence alone.
- **`catalog.json` is the authority on which columns exist**. The manifest only lists columns someone documented, which is a subset. Without `catalog.json`, DataPrune can only evaluate documented columns.
- **Protected columns are still protected**. Columns matching your critical or PII patterns are kept or sent for review even when other evidence is missing.

If you are scanning a real warehouse through your own adapter instead of dbt, your adapter needs the same read-only guarantee: metadata and catalog access only, no write permissions.

### Install DataPrune

DataPrune is not published to PyPI yet, so install it from a checkout of the repository, in a virtual environment so it stays separate from your other Python projects.

1. Clone the repository, then create and activate a virtual environment:

   ```bash
   git clone https://github.com/facebookexperimental/dataprune.git
   cd dataprune
   python3 -m venv .venv
   source .venv/bin/activate
   ```

2. Install DataPrune with the dbt extra:

   ```bash
   python -m pip install --upgrade pip
   pip install -e ".[dbt]"
   ```

   The DuckDB sample is included with DataPrune, so no additional setup is required to run it. If you only want to try the sample, `pip install -e .` is sufficient.

3. Verify the installation:

   ```bash
   dataprune list-adapters
   ```

   You should see the registered adapters, including `duckdb` and `dbt`. If you see `command not found`, confirm your virtual environment is activated and run the install command again.

### Start with the DuckDB Sample

Before connecting DataPrune to a real warehouse, start with DuckDB. DuckDB comes with DataPrune and generates a synthetic wide table, so you can learn the full workflow locally without setting up warehouse credentials, installing dbt, or using a production dataset.

This sample demonstrates how DataPrune:

- Discovers columns
- Applies safety guards
- Builds a funnel report and evidence cards
- Records approval, rejection, and hold decisions
- Generates removal DDL without executing it

Run these commands from the root of your checkout:

```bash
# Confirm that the DuckDB and dbt adapters are registered
dataprune list-adapters

# Scan the sample, save the report, and record the results in a store
# (--no-notify: creates the report and records without sending notifications)
dataprune scan \
  --adapter duckdb \
  --config dataprune.yml.example \
  --no-notify \
  --max-prune-fraction 0.5 \
  --output demo-report.md \
  --store .dataprune/dataprune.db

# View the complete report
less demo-report.md

# View one column's evidence card
grep -A16 "^### contact_email " demo-report.md
```

### Run a Scan on Your dbt Project in Under 30 Minutes

The 30 minutes assumes your dbt project already builds and that you start with one model or source. Generating dbt artifacts on a large project can take longer.

Now scan one model or source from your own dbt project. Start with a single table so you can inspect the result before scanning the full project. Run these commands from the root of your dbt project:

```bash
# Generate the dbt artifacts DataPrune reads
dbt docs generate

# Confirm that both artifacts exist
ls target/manifest.json target/catalog.json
```

1. Copy `examples/dbt.yml` from your DataPrune checkout to a file named `dataprune.yml` in your dbt project's root directory, then add a `table` line:

   ```yaml
   adapter:
     type: dbt
   table: replace_with_your_model_or_source_name
   ```

2. Replace the `table` value with a model, seed, snapshot, or source name for your project. If that name is not unique, use its package-qualified name or full dbt `unique_id`.

```bash
# Generate a report and record the results without sending notifications
dataprune scan \
  --config dataprune.yml \
  --adapter-option manifest=target/manifest.json \
  --no-notify \
  --output dataprune-report.md \
  --store .dataprune/dataprune.db

# Confirm that the report was created
ls -lh dataprune-report.md
```

#### Understand the Scan's Flags

| Flag | Purpose |
| --- | --- |
| `--adapter <name>` | Selects the platform DataPrune scans, such as `duckdb` for the sample or `dbt` for a dbt project. Defaults to `adapter.type` in the config. |
| `--config <file>` | Loads guard thresholds, protected columns, and other scan settings from the specified YAML file. |
| `--adapter-option manifest=<file>` | Points the dbt adapter at `manifest.json`. DataPrune reads `catalog.json` from the same directory; pass `--adapter-option catalog=<file>` if it lives elsewhere. |
| `--no-notify` | Produces the report without sending notifications. |
| `--max-prune-fraction <fraction>` | Sets the maximum share of columns DataPrune can flag before it stops the scan. For example, 0.5 means 50%. The sample uses 0.5 because many synthetic columns are intentionally unused; use 0.1–0.3 in production. |
| `--output <file>` | Saves the funnel report and evidence cards. |
| `--store <file>` | Records the scan, its evidence, and its recommendations in a SQLite store, for decisions and later DDL generation. |

DataPrune should display the manifest schema version and number of nodes it found, then show the scan funnel. **It writes the detailed evidence to `dataprune-report.md`.**

See [Check Requirements and Permissions](#check-requirements-and-permissions) for what dbt artifacts can and cannot show.

### Read the Evidence Report from Your Scan

Open the report generated by your dbt project scan.

```bash
# View the report
less dataprune-report.md

# List the report sections
grep "^## " dataprune-report.md

# Find one column's detailed evidence card
grep -A20 "^### replace_with_column_name " dataprune-report.md
```

#### Begin with the Funnel

Open the Funnel section near the top of `dataprune-report.md`, or display it directly:

```bash
# Show the Funnel section from the report
grep -A20 "^## Funnel" dataprune-report.md
```

1. **Understand each row.** Each row shows how many columns remained after a pipeline stage or safety guard. Compare one row with the next to see how many columns that guard filtered out.
2. **Interpret unchanged counts.** If a count does not change, that guard removed no columns, or it did not evaluate them. Check **Guard Warnings** and the individual evidence cards before drawing a conclusion.
3. **Stop if the scan halted.** If the report says **HALTED**, the circuit breaker stopped the scan because too many columns appeared removable. DataPrune will not produce removal recommendations from that scan.

#### Compare Columns Marked Prunable, Needs Review, and Kept

DataPrune assigns every evaluated column one of three verdicts.

| Verdict | Meaning | Action Items |
| --- | --- | --- |
| Prunable | The column passed every evaluated guard and is a candidate for removal. | Review the evidence card, then approve or reject the recommendation. This verdict does not mean you should remove the column immediately. |
| Needs Review | DataPrune could not make a safe recommendation because evidence was incomplete or a guard requires human review. | Gather the missing evidence or ask the owning team for more context before making a decision. |
| Kept | At least one guard stopped the column from continuing toward removal. | No action is required. Review the evidence card only if you expected the column to be removable. |

### Approve, Reject, or Protect a Recommendation

The approval lifecycle is easiest to learn on the DuckDB sample, which produces prunable columns. A dbt-only scan usually produces none, because dbt artifacts do not contain query history and DataPrune treats usage as unknown rather than unused. Connect a real usage source before expecting removal candidates from your own project.

#### Confirm the Scan Saved Recommendations

Your scan must have recorded its recommendations in a store. If you used the commands in this guide, your scan and your decisions are recorded in `.dataprune/dataprune.db`. If your scan did not use a store, re-run it with `--store`:

```bash
dataprune scan \
  --config dataprune.yml \
  --no-notify \
  --store .dataprune/dataprune.db
```

Add the adapter-specific flags you used originally, such as `--adapter-option manifest=target/manifest.json` for dbt.

#### Approve a column for removal

Approve only after you have reviewed the column's evidence card and confirmed that it should be removed.

```bash
dataprune approve \
  --table <table> \
  --column <column> \
  --reason "Owner confirmed this column is unused" \
  --store .dataprune/dataprune.db
```

Approval makes the column eligible for removal instructions. It does not generate or execute DDL.

#### Reject a recommendation

Reject a column when the recommendation is incorrect or the column must remain available.

```bash
dataprune reject \
  --table <table> \
  --column <column> \
  --reason "Still used by an offline process" \
  --store .dataprune/dataprune.db
```

A rejected column will not be included when DataPrune generates removal instructions. A rejection expires after 30 days by default, after which the column re-enters review in case the evidence changed. Set a different date with `--expires-at YYYY-MM-DD`, or reject permanently with `--no-expiry`.

#### Protect a column temporarily

Use a hold when a column must remain available for a known period,
such as an active report or migration.

```bash
dataprune hold add \
  --table <table> \
  --column <column> \
  --reason "Required for the quarterly report" \
  --expires-at <YYYY-MM-DD> \
  --store .dataprune/dataprune.db

dataprune hold list --store .dataprune/dataprune.db
```

The hold records an audited decision in the store: actor, recorded
time, reason, and expiry. After the expiry date, DataPrune can
evaluate the column again. For a permanent exemption, add the
column to the protected-column configuration instead.

#### What DataPrune records

Every decision requires a reason. DataPrune records the following in the store:

- The reviewer (`--actor`, else `DATAPRUNE_ACTOR`, else your OS login)
- The action you took
- Your reason
- Time of the decision
- The previous and new recommendation states

Show a column's full decision history with `dataprune history --table <table> --column <column> --store .dataprune/dataprune.db`.

#### Generate removal instructions

After approving the columns you want to remove, follow [Run the DDL Yourself](#run-the-ddl-yourself-dataprune-never-executes-it) to generate the removal statements.

### Set Your Guards, Thresholds, and Outputs

DataPrune reads its settings from `dataprune.yml`, the file you created for your dbt scan. Start with that file and change only the settings you need. For every accepted key, type, and default, see the generated reference in [configuration.md](configuration.md). Unknown or misspelled keys fail when the config loads, so configuration errors are visible instead of silent. `dataprune config show --config dataprune.yml` prints the effective configuration and where each value came from.

```bash
dataprune scan \
  --config dataprune.yml \
  --adapter-option manifest=target/manifest.json \
  --no-notify
```

### Set Your Lookback Window and Guard Thresholds

The usage and recency guards decide whether a column is old enough and quiet enough to continue toward removal. The defaults in `dataprune.yml.example` are a good starting point:

```yaml
usage_guard:
  max_queries: 2
  window_days: 30

recency_guard:
  min_age_days: 90
```

**`usage_guard.max_queries`** (default 2): maximum number of queries in the window for a column to remain a removal candidate.

**`usage_guard.window_days`** (default 30): usage lookback window in days, from 1 to 30.

**`recency_guard.min_age_days`** (default 90): minimum column age. Columns younger than this are kept. Unknown age also fails closed.

**`circuit_breaker.max_prune_fraction`** (default 0.2; the sample uses 0.5): maximum share of a table that can be flagged before DataPrune halts the scan. Use 0.1–0.3 for production tables.

Start with the defaults. Loosen or tighten them only after you inspect the first evidence report and understand why columns were kept.

### Protect Columns from Being Flagged

Use critical guard settings to keep columns out of removal recommendations, even if usage and age evidence look unused.

```yaml
critical_guard:
  protected_columns: [user_id, account_id, id]
  protected_patterns: [".*_id$", ".*pii.*", ".*password.*", ".*secret.*"]
```

**`critical_guard.protected_columns`**: exact column names that must never be recommended for removal.

**`critical_guard.protected_patterns`**: regular-expression patterns for protected column families, such as identifiers, passwords, secrets, and PII-related columns.

**Holds**: temporary protection for a specific column until a date
you set. Use a hold when a report, migration, or business process
still needs the column for a limited time.

Columns matching PII patterns (`pii_guard.patterns`) are sent to review rather than being treated as normal removal candidates.

### Choose Where to Save Results

Choose output locations before you run production scans. Keep generated files out of source control unless your team intentionally reviews them there.

- **Evidence report** (`--output dataprune-report.md`): funnel, prunable list, review list, and evidence cards.
- **Store** (`--store .dataprune/dataprune.db` or `store.path` in config): one SQLite file holding the run records, per-column evidence, and recommendations with their decision history. `dataprune runs list` and `dataprune runs export` read the stored runs.
-  **Hold file** (a JSON file you manage): the import and export
  format for holds. `dataprune hold import <file>` records its
  entries as audited holds; `dataprune hold list --format json`
  writes it back.
- **Notification target** (`notification.type`): stdout, Slack, or Google Chat. Email notification is not implemented yet.

```yaml
store:
  path: .dataprune/dataprune.db

notification:
  type: stdout
```

To send Slack or Google Chat notifications instead of stdout, install the webhook support first with `pip install -e ".[notify]"`, then set `notification.type` to `slack` or `gchat` and `notification.webhook_url_env` to the name of the environment variable that holds the webhook URL. Treat webhook URLs as secrets: keep them in the environment, and don't commit a real one to source control.

### See All Settings

For every accepted key, type, and default, use the generated reference in [configuration.md](configuration.md). That file is generated from the config models, so it stays aligned with the code. If you change a config model while contributing, regenerate the reference with `poe docs` and commit the updated file.

## Run the DDL Yourself (DataPrune Never Executes It)

DataPrune generates removal instructions only. It does not execute DDL against your warehouse. Generate the instructions after you approve at least one recommendation.

```bash
dataprune emit \
  --format ddl \
  --store .dataprune/dataprune.db
```

Emit reads the latest run recorded in the store and the decisions recorded against it. Add `--table <table>` when the store holds more than one table. `dataprune checklist --store .dataprune/dataprune.db` prints the review checklist for the same stored record without recording anything; emit itself prints only the DDL or cleanup list, not the checklist.

Only approved columns emit. Rejected, pending, and held columns
are withheld, each named in a comment. If the scan halted, the run
is ambiguous, or required checks were not evaluated, DataPrune
refuses to emit removal instructions.

### Review Before You Execute

1. Confirm each statement targets the expected database, schema, table, and column.
2. Confirm every column was approved (`dataprune history`).
3. Check downstream owners one last time if the evidence card showed warnings or unavailable lineage.
4. Run the statements through your team's normal schema-change process, migration tool, or warehouse console.
5. Record the completed change using your team's existing change process.

## Schedule Recurring Scans in CI

Run DataPrune on a schedule so new stale columns are flagged before they accumulate. A scheduled scan should generate a report and update the store, but it should not approve or remove anything automatically.

```yaml
name: dataprune-scan

on:
  schedule:
    - cron: "0 6 * * 1"
  workflow_dispatch:

jobs:
  scan:
    runs-on: ubuntu-latest

    steps:
      - name: Check out the dbt project
        uses: actions/checkout@v4

      - name: Set up Python
        uses: actions/setup-python@v5
        with:
          python-version: "3.11"

      - name: Install tools
        run: |
          pip install "dataprune[dbt] @ git+https://github.com/facebookexperimental/dataprune.git" dbt-core dbt-duckdb

      - name: Generate dbt artifacts
        run: |
          if [ -f packages.yml ]; then dbt deps; fi
          dbt docs generate

      - name: Restore DataPrune state
        uses: actions/cache@v4
        with:
          path: .dataprune
          key: dataprune-state-${{ github.ref }}-${{ github.run_id }}
          restore-keys: |
            dataprune-state-${{ github.ref }}-

      - name: Run DataPrune
        run: |
          mkdir -p .dataprune
          dataprune scan \
            --config dataprune.yml \
            --adapter-option manifest=target/manifest.json \
            --output dataprune-report.md \
            --store .dataprune/dataprune.db

      - name: Upload report
        if: always()
        uses: actions/upload-artifact@v4
        with:
          name: dataprune-report
          path: dataprune-report.md
```

Persist `.dataprune/` between runs, or run on a persistent or self-hosted runner. If the store is recreated every run, prior approvals and rejections are lost and the same columns will be proposed again.

Re-running a scan does not reset columns that have already been decided when the same store is reused.

## Estimate Your Cost: Metadata Queries Only

DataPrune never scans table data. With dbt, it reads the local `manifest.json` and `catalog.json` files, so the scan adds no warehouse queries beyond `dbt docs generate`. With a custom adapter, cost depends on the catalog, usage, and lineage sources it queries. Start with a scan of one table to see what it accesses.

## Fix Common Scan Problems

### Exit Codes

| Exit Code | Meaning |
| --- | --- |
| 0 | Success. A scan completed and every check ran. |
| 1 | The inputs were valid, but the action could not happen: a data-source failure, a failed table, or a store or state refusal. Affected columns stay kept or not evaluated, and the error output names the checks and how to retry. |
| 2 | The command line or config must change: an invalid flag, option, or config value. Read the message, fix the command, and rerun. |
| 3 | Notifications failed, but the scan results are valid. |
| 4 | The circuit breaker halted the scan: too large a share of the table would be pruned. |
| 130 | Interrupted (Ctrl-C). |

The README's [exit codes](../README.md#exit-codes) section gives the per-command detail.

### Match Your Symptom

| Symptom | What it means | What to do |
| --- | --- | --- |
| Unknown adapter | The adapter name is misspelled, not installed, or failed validation | Run `dataprune list-adapters`. Check the spelling, install the adapter if needed, and review any discovery warning for a version mismatch or missing required provider. |
| 0 columns discovered | DataPrune resolved the wrong table, or `catalog.json` is missing | Run `dbt docs generate`, confirm `target/manifest.json` and `target/catalog.json` exist, and use a package-qualified model name or full dbt `unique_id` if the table name is ambiguous. |
| Scan reports HALTED | More columns looked removable than the circuit-breaker limit allows | Do not execute anything. Inspect the report and verify the usage evidence. **Raise `--max-prune-fraction` only if the result is expected.** |
| No columns marked PRUNE after a dbt scan | dbt artifacts contain no query history, so usage is unknown | Treat the report as discovery and lineage validation. Connect a real usage source before expecting removal candidates. |
| Config fails to load | A config key is misspelled or unsupported | Correct the YAML against [configuration.md](configuration.md). DataPrune rejects unknown keys instead of silently ignoring them. |
| Notification failed | The Slack or Google Chat webhook is missing, invalid, or unreachable | Check `notification.type`, `notification.webhook_url_env`, and that the environment variable it names is set, confirm `dataprune[notify]` is installed, then rerun. Your scan report is still valid. |
| Permission denied | The adapter cannot read the catalog, metadata, or artifact files it needs | Grant read-only metadata access and confirm the artifact paths are readable. DataPrune never needs write or DDL permissions. |
| Scan refuses: "The Snowflake clock reads …" or "The Databricks clock reads …" (or "… clock could not be read") | This machine's clock and the warehouse's differ by more than 15 minutes, so ages and windows would be wrong, and the scan refuses before reading evidence. "Could not be read" means the warehouse returned no usable time. | Sync this machine's clock with network time and rerun. |

## Build an Adapter for Your Warehouse

If DataPrune does not ship an adapter for your warehouse, you can write one by implementing the adapter protocol. An adapter teaches DataPrune how to read evidence from your warehouse; the core pipeline never imports warehouse-specific code.

At minimum, your adapter must provide:

- **Schema**: the authoritative list of columns in a table
- **Usage**: usage evidence for those columns

Lineage, team, keep-alive, and column-kind evidence are optional and improve the quality of the results. Only implement an optional capability when your warehouse can supply it honestly: missing evidence must remain `Unknown` (or `Failed` when reading it failed), never be reported as zero or empty. `Known([])` lineage, for example, means "no downstream consumers," not "lineage unavailable."

To make your adapter discoverable:

1. **Declare `adapter_api_version`** on the adapter class, set to the current `ADAPTER_API_VERSION`.
2. **Package the adapter as its own distribution and register it** under the `dataprune.adapters` entry point:

   ```toml
   [project.entry-points."dataprune.adapters"]
   mywarehouse = "my_plugin.module:MyAdapter"
   ```

For the protocol definitions, see [adapter-protocol.md](adapter-protocol.md). For the contribution steps, see "Follow the Adapter Protocol" in [CONTRIBUTING.md](../CONTRIBUTING.md).

## Get Help and File Issues

Use this guide in this order:

1. For setup or scan errors, check [Fix Common Scan Problems](#fix-common-scan-problems).
2. For configuration keys and defaults, see [See All Settings](#see-all-settings).
3. For bugs or missing warehouse support, [open a GitHub issue](https://github.com/facebookexperimental/dataprune/issues) with your command, config details, the full error output, and your DataPrune version (run `dataprune --version` to get it).

Do not include credentials, webhook URLs, private table data, or production secrets in an issue.

For security vulnerabilities, do not file a public issue. Report them through Meta's bug bounty program: [https://bugbounty.meta.com/](https://bugbounty.meta.com/). See [SECURITY.md](../SECURITY.md).
