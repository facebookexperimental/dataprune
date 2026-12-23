# Documentation index

Every document in this directory, grouped by who reads it. Each entry
says what the document is for; start there, not by browsing filenames.

## For users

- [user-guide.md](user-guide.md) — start here: setup, a first scan, running
  the DDL yourself, scheduled scans, cost, and troubleshooting.
- [configuration.md](configuration.md) — the generated reference for
  every `dataprune.yml` key.
- [environment.md](environment.md) — every environment variable the
  product reads, and how each one resolves.
- [review-workflow.md](review-workflow.md) — scan proposes, humans
  decide, emit prints removals: the approval workflow, exit codes,
  and store precedence.
- [store.md](store.md) — the SQLite store: run records, decisions,
  and `runs list` / `runs export`.
- [versioning.md](versioning.md) — the package release line, the
  supported interfaces, and the adapter contract version.

## For adapter authors

- [adapter-protocol.md](adapter-protocol.md) — the v1 adapter
  contract: the two required providers, optional providers,
  capabilities, hooks, and error semantics.
- [adapter-inventory.md](adapter-inventory.md) — every call core
  makes against an adapter object, with its caller.
- [dbt.md](dbt.md) — the dbt adapter: artifact lineage, usage,
  and how child reads attribute to columns.
- [databricks.md](databricks.md) — the Databricks adapter:
  connection, auth, and usage gates.
- [snowflake.md](snowflake.md) — the Snowflake adapter: usage,
  privileges, and latency.
- [output-safety.md](output-safety.md) — how names your adapter
  returns are printed safely in terminals, chat, and Markdown.

## For contributors

- [project-rules.md](project-rules.md) — the canonical rules for
  humans and coding agents working in this repo.
- [code-style.md](code-style.md) — code says what it does; comments
  say only what code cannot say.
- [glossary.md](glossary.md) — one word per concept; a new name
  must match the glossary.

## Examples

Runnable configs live in `examples/` (`dbt.yml`, `snowflake.yml`,
`databricks.yml`), and a minimal installable adapter distribution
lives in [`examples/plugin/`](../examples/plugin/README.md). The worked plugin and notifier
examples are in the README's "Scan your own table" section and in
[adapter-protocol.md](adapter-protocol.md).
