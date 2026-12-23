# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0]

Initial public release.

- `scan` finds prunable columns across wide tables, through
  adapters for DuckDB (demo), dbt artifacts, Snowflake, and
  Databricks. Adapters and notifiers plug in through
  the `dataprune.adapters` and `dataprune.notifiers`
  entry-point groups, so third-party plugins register the
  same way.

- Guards fail closed: usage, recency, lineage, column kind,
  critical, PII, keep-alive (the store's holds first, with
  the adapter's keep-alive provider as the fallback) and the
  cleanup list check each candidate, and a circuit breaker
  halts a run that would prune too large a share at once.
  Unknown is never treated as unused:
  missing, partial, or failed evidence keeps the column,
  and some cases route to human review.

- Evidence cards record what each check saw; `evidence`
  prints a table's cards. The console and markdown reports
  show them per table, and `runs`, `history`, and
  `removal-report` inspect runs, decision history, and
  where each recommended column stands.

- `approve`, `reject`, and `reopen` record human decisions;
  `checklist` lists a stored scan's columns awaiting approval
  and its approved columns awaiting removal, and `emit` prints
  removal DDL only for decisions that still hold.

- A hold protects a column from pruning until it is removed
  or expires, through `dataprune hold`: `add` records one,
  `remove` ends one, `list` shows the live ones, `rekey`
  moves them after a rename, and `import` loads them from a
  hold file (what `hold list --format json` writes), all
  audited in the store. A scan judges hold and rejection
  expiry on the scan's own clock.

- One SQLite store (`dataprune.db`) is the durable audit
  trail: it records runs, evidence, recommendations and
  decisions, and `emit` records EMIT events for the columns
  it emits. `emit` and `checklist` need the store: each
  refuses with no store.

- Warehouse names are escaped at every output, and `--output`
  refuses to overwrite the store and its journal, WAL and
  shared-memory files, the default store, the loaded config
  file, a file an adapter option names (for `scan`), or an
  existing SQLite database, recognised by its content.
  Notifiers report scan results to stdout, Slack, or Google
  Chat (`--no-notify` skips them). An empty or blank flag or
  environment value means unset. `config show` prints the
  effective configuration.

- See `docs/versioning.md` for what's stable and how
  versions move: the CLI, the stable adapter and notifier
  imports, and the documented JSON outputs.
