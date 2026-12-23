# Adapter call inventory

Every call core makes against an adapter object: caller symbol, declared
protocol, semantics. Callers are given as `module::function` (methods as
`Class.method`). Core reads most optional capabilities directly from the
stable protocols in `dataprune.adapters.protocols` — no private attributes. The
exceptions are the name-read hooks below, which core reads with
`getattr` because they are optional additions, not protocols. Each
call site owns its hook's failure handling: evidence hooks return
source values, a failing read records a data-source failure (or
fails closed), and a raw or malformed answer is a contract error
handled at its site — a failed table, a recorded failure, unknown,
or the documented absent behavior, as `docs/adapter-protocol.md`
lists per site — never a silently converted decisive value. For a hook
that feeds a verdict, a guard, or an emit decision, no `adapter_*`
accessor coerces an error into a value or truthiness into a bool
(the accessors that still coerce serve display hooks only; see the
rule in `docs/adapter-protocol.md`). The accessors named below are
internal, in the private `dataprune.adapters._accessors`; the stable
imports are the table in `docs/adapter-protocol.md`. Keep this file in sync by grepping the call sites;
symbols survive refactors, line numbers do not. Hook stability is
in `docs/adapter-protocol.md` under Experimental
(`EXPERIMENTAL_HOOKS`).

## Required (base protocols)

| Caller | Call | Declared in | Semantics |
|---|---|---|---|
| `src/dataprune/core/pipeline.py::DataPrunePipeline.discover` | `schema_provider.get_all_columns(table)` → `list[SchemaColumn]` | `SchemaProvider` | Authoritative column list; kind rides the `SchemaColumn` as a `SourceValue[str]` (default `NOT_REPORTED`); usage-only names are excluded downstream; kind guard allows all, recorded not-applicable, when the adapter declares `column_kind: False` |
| `src/dataprune/core/pipeline.py::DataPrunePipeline.discover` | `usage_provider.get_column_usage(table, window_days)` → `list[ColumnReport]` | `UsageProvider` | One `ColumnReport` per reported column; an `Unknown` or `Failed` `query_count`, like a column with no row, is unknown, never zero |

## Optional (capability protocols, absence degrades gracefully)

| Caller | Call | Declared in | Absent behavior |
|---|---|---|---|
| `src/dataprune/core/pipeline.py::DataPrunePipeline._resolve_owner_teams` | `owner_provider.resolve_owner(table, column)` → `SourceValue[str]` | `OwnerProvider` | Team from config, else "unknown (not in config)" |
| `src/dataprune/core/pipeline.py::DataPrunePipeline._run_guards` | `lineage_provider.get_downstream_consumers(table, column)` → `SourceValue[list[str]]` | `LineageProvider` | Populates the downstream map used by evidence; the guard call decides pass/fail |
| `src/dataprune/core/guards/lineage.py::LineageGuard.run` | `lineage_provider.get_downstream_consumers(table, column)` → `SourceValue[list[str]]` | `LineageProvider` | Decision-bearing: consumers block the column; `Unknown` and `Failed` fail closed, and adapters raise no lineage exceptions |
| `src/dataprune/core/guards/keep_alive.py::KeepAliveGuard.run` | `is_keep_alive(table, column)` / `get_keep_alive_tags(table, column)` (adapter fallback → `SourceValue[bool]` / `SourceValue[list]`) | `KeepAliveProvider` | Warns, allows all (no recorded intent); provider errors fail closed (keep) |
| `src/dataprune/core/guards/keep_alive.py::KeepAliveGuard.run` | `get_lock_state()` → `(degraded, reason)` | `KeepAliveLockState` | Providers without cross-process locking omit it; no warning, never an error |
| `src/dataprune/core/guards/cleanup_list.py::CleanupListGuard.run` | `is_on_cleanup_list(table, column)` → `SourceValue[bool]` / `get_cleanup_list_version(table, column)` → `SourceValue[str]` | `CleanupListProvider` + `CleanupListVersionProvider` | Guard no-op (unless `columns` given); a membership error fails closed (skip), while a failed version lookup warns only and decides nothing — the membership verdict stands |
| `src/dataprune/core/pipeline.py::DataPrunePipeline.discover` | `usage_provider.get_recency_checkpoint_columns(table, min_age)` → `RecencyCheckpoint` (`columns: SourceValue[Mapping[str, SourceValue[ColumnAge]]]`, `checkpoint_as_of` and `max_as_of: SourceValue[date]`) | `RecencyCheckpointProvider` + `RecencyCheckpoint` | No checkpoint proof; a usage row's `proven_age` and exact ages stand |
| `src/dataprune/core/pipeline.py::DataPrunePipeline.discover` | `usage_provider.usage_as_of(table)` → `SourceValue[date]` | `UsageAsOfProvider` (experimental) | No usage date from the provider; a raise, a raw or malformed answer, and `Unknown` or `Failed` also read as unknown, and the checkpoint `max_as_of` may fill it |
| `src/dataprune/core/pipeline.py::DataPrunePipeline._resolve_owner_teams` | `owner_provider.get_owner_warnings()` → `dict[str, str]` | `OwnerWarningsProvider` (experimental) | No owner-health warnings; scan continues |
| `src/dataprune/cli/commands/scan.py::scan_tables` | `adapter_instance.describe()` → `dict[str, Any]` | `DescribedAdapter` | No source summary printed |
| `src/dataprune/services/scan.py::run_table`, `src/dataprune/services/scan.py::_report_pending_schema_warnings` | `adapter_instance.get_schema_warnings()` → `dict[str, str]` | `SchemaWarningsProvider` | No post-resolution warnings printed |
| `src/dataprune/services/scan.py::run_table` | `resolve_owner_contact(table, column)` → `SourceValue[str]` | `OwnerContactProvider` (experimental) | Console shows team only; never persisted either way |
| `src/dataprune/core/guards/cleanup_list.py::CleanupListGuard.run` | `covers_table(table)` → `SourceValue[bool]` / `coverage_warning(table)` | `CleanupListCoverageProvider` (experimental) | Both methods absent: no coverage answer, so the guard cannot tell "no list covers this table" from "column not in the list". Exactly one defined is refused at registration, and when a pipeline is built from an unregistered instance |

## Optional hooks probed by name

These are not protocols: core reads them with `getattr`, and absence
means the default behavior in the last column. See
`docs/adapter-protocol.md` for the contract behind each one.

| Caller | Hook | Absent behavior |
|---|---|---|
| `src/dataprune/core/pipeline.py::DataPrunePipeline.discover` | `schema_provider.get_relation_name(table)` → `SourceValue[str]` | No warehouse relation recorded; emit falls back to the scan table (dbt node-id tables without one refuse instead) |
| `src/dataprune/core/guards/keep_alive.py::KeepAliveGuard.run` | `keep_alive_provider.get_keep_alive_tags(table, column)` (adapter fallback → `SourceValue[list]`) | No tags fetched; the provider reads as tagless (a provider error still fails closed) |
| `src/dataprune/cli/app.py::build_adapter` | `adapter_instance.close()` | No cleanup call; the adapter ends without a close |
| `src/dataprune/cli/commands/scan.py::scan_tables` (`close_adapter`) | `adapter_instance.close()` | No cleanup call; the scan ends without closing the adapter |
| `src/dataprune/core/pipeline.py::DataPrunePipeline.build_guard_context` | `usage_provider.usage_is_static_lineage_only()` | Classic fail-closed usage handling (no static-lineage REVIEW routing) |
| `src/dataprune/core/pipeline.py::DataPrunePipeline._usage_review_probe` | `usage_provider.usage_review_reason(table)` | Survivors stay prunable (no REVIEW routing); the usage guard reads the reason from the validate context |
| `src/dataprune/core/guards/lineage.py::LineageGuard.run` | `lineage_provider.get_non_blocking_consumers(table, column)` → `SourceValue[list[str]]` | No informational-only consumers listed on the card |
| `src/dataprune/services/scan.py::run_table` (only on `SchemaWarningsProvider` adapters) | `adapter_instance.get_artifact_warnings(table)` | No artifact warnings merged into the result warnings; a hook that cannot take `(table)` fails registration, a malformed result fails the scan, and an error inside the hook is recorded as `artifact_warnings_error` |
| `src/dataprune/services/scan.py::_build_run_record_for_save` (via `adapter_run_record_data`) | `adapter_instance.run_record_data(table)` (experimental) | No adapter data recorded on the run (`{}`); a foreign raise, or a malformed, secret-bearing, or oversize answer, fails the scan table as a contract error |
| `src/dataprune/core/pipeline.py::DataPrunePipeline.build_run_record`, `src/dataprune/core/guards/cleanup_list.py::CleanupListGuard.run` | `cleanup_list_provider.cleanup_list_path` (attribute; `config_path` is the fallback name for the scheduled-verdict source label only — the run record reads `cleanup_list_path` alone) | No cleanup path recorded on the run record; scheduled verdicts fall back to the generic "cleanup config" source |
| `src/dataprune/core/pipeline.py::DataPrunePipeline._declared_capabilities` | `declared_capabilities` (attribute, read via `vars()`, never `getattr`) | No explicit declarations; the direct member probe stands |
| `src/dataprune/cli/commands/list_adapters.py::_adapter_list_row` | `adapter_cls.driver_available` | No "(driver not installed: ...)" suffix on the list-adapters row |
| `src/dataprune/cli/commands/list_adapters.py::_adapter_list_row` | `adapter_cls.driver_extra` | Same; the suffix requires both a callable `driver_available` and a non-empty `driver_extra`, and renders a DataPrune requirement as the checkout install form, any other name-plus-extras requirement as an index install, and anything else shell-quoted as one argument |
| `src/dataprune/cli/commands/scan.py::_dedupe_scan_tables` | `adapter_instance.canonical_table(table)` | Falls back to `src/dataprune/core/table_identity.py::probe_table` |
| `src/dataprune/cli/commands/scan.py::print_scan_header` | `adapter_instance.usage_latency_note` | No usage-latency note in the scan header or result warnings |
| `src/dataprune/core/table_identity.py::probe_table` | `adapter_cls.canonical_table_offline(table, options)` | Table unchanged |
| `src/dataprune/core/keep_alive/holds.py::source_time_for_adapter` (via `adapter_source_generated_at`) | `adapter_cls.source_generated_at(options)` | Absent, `None`, malformed or raising reads as unknown; a relation-only stale item then gets update advice before its preview mapping |
| `src/dataprune/core/keep_alive/holds.py::tag_matcher_for_adapter` | `adapter_cls.keep_alive_tag_matcher(options, for_removal)` | None (exact key matching) |
| `src/dataprune/core/table_identity.py::grammar_refusal` (via `adapter_quoted_identifier_refusal`) | `adapter_cls.quoted_identifier_refusal(table)` | No grammar refusal; stored spellings keep the old-spelling rules alone. A malformed or raising hook fails closed |
| `src/dataprune/services/scan.py::run_table` | `adapter_cls.scan_warning_key(warning)` | Warning not recorded |
| `src/dataprune/cli/commands/scan.py::scan_tables` | `adapter_cls.scan_source_lines(described)` | No source lines printed |
| `src/dataprune/cli/config.py::apply_lineage_guard_default` | `adapter_cls.lineage_guard_default` (attribute) | Lineage guard stays at its configured default |
| `src/dataprune/cli/commands/scan.py::scan_tables` | `adapter_cls.display_name` (attribute, via `adapter_display_name`) | Registry name used in messages |
| `src/dataprune/core/emit/__init__.py::emit` / `src/dataprune/core/emit/ddl.py::emit_ddl` | `adapter_cls.emit_dialect` (attribute) | `"duckdb"` for a registered adapter without the hook; an unregistered adapter refuses |
| `src/dataprune/core/emit/ddl.py::emit_ddl` | `adapter_cls.emit_header_notes(record)` | No header notes |
| `src/dataprune/core/emit/cleanup.py::emit_cleanup_list` | `adapter_cls.emit_header_notes(record)` | No header notes |
| `src/dataprune/cli/commands/scan.py::print_scan_header`, `src/dataprune/cli/commands/scan.py::scan_tables` | `adapter_cls.synthetic_data` (attribute, via `adapter_synthetic_data`) | `False` (real data); no synthetic label |
| `src/dataprune/core/emit/markdown.py::emit_markdown` | `adapter_cls.synthetic_data` (attribute, via `adapter_synthetic_data`) | `False` (real data); no synthetic banner |
| `src/dataprune/core/emit/gating.py::_emit_refusal` (via `refusal_explanation`; called by `emit_ddl`, `emit_cleanup_list`, `emit_markdown`) | `adapter_cls.emit_refusal(record, fmt, context)` | Emission proceeds; any non-`None` result refuses |
| `src/dataprune/core/emit/ddl.py::emit_ddl` (via `adapter_ddl_target`; mirrored by `src/dataprune/core/emit/refusal.py::refusal_explanation`) | `adapter_cls.ddl_target(record, dialect)` (experimental) | Core's default: the record's relation with the `emit_dialect` attribute; a string result refuses; a malformed result refuses with the contract error |
| `src/dataprune/core/emit/cleanup.py::_cleanup_snippet_data` | `adapter_cls.cleanup_snippet_data(record, columns)` | A record that names no cleanup list prints the flat `{"index": [...]}` payload; a record that names one refuses rather than guessing a shape or inventing a table-qualified payload. The adapter keeps scan-time shape facts in `adapter_data` and refuses its own unsafe shapes in `emit_refusal`. A non-dict result refuses |

## Option resolution and connection profiles

| Caller | Call | Declared in | Semantics |
|---|---|---|---|
| `src/dataprune/cli/config.py::resolve_adapter_options`, `src/dataprune/cli/config.py::offline_options_for` | `adapter_cls.option_specs` (attribute) | Class attribute | Every option the adapter reads: key, environment variables, profile key, and whether it may be set as a flag or in config; absent means the adapter block overlaid by `--adapter-option` pairs |
| `src/dataprune/cli/config.py::_profile_reader` | `adapter_cls.read_connection_profile(name)` → `ConnectionProfile` | Classmethod | The named entry from the platform's native profile file, values keyed by option key; a missing profile raises naming the file and the known profile names; naming a profile for an adapter without this hook is refused |

## Scan context and connection reporting

| Caller | Call | Declared in | Semantics |
|---|---|---|---|
| `src/dataprune/cli/commands/scan.py::scan_tables` (via `adapter_describe_connection`) | `adapter_instance.describe_connection()` → `ConnectionReport \| None` | Instance method | What the scan names about its connection: display name, profile, and the options the adapter used; absent means no connection line |
| `src/dataprune/cli/commands/scan.py::hand_scan_context_to_adapter` | `adapter_instance.set_scan_context(context)` | Instance method | The resolved scan facts as a `ScanContext` (`tables`, `usage_window_days`, `min_age_days`, `lineage_enabled`, `now`, `today` — the scan's clock), once per scan, before the first per-table call; a raising hook refuses the scan with one line |

## Construction and discovery

| Caller | Call | Declared in | Semantics |
|---|---|---|---|
| `src/dataprune/cli/app.py::build_adapter` | `adapter_cls.from_options(options=resolved, table_name=first_table)` | `OptionsConstructible` | Preferred path; `options` is the resolved mapping: a `ResolvedOptions` (flag → env → config block → profile) for adapters that declare `option_specs`; otherwise the adapter block overlaid by `--adapter-option` pairs |
| `src/dataprune/cli/app.py::build_adapter` | `adapter_cls.from_cli(table_name=first_table)` when the signature accepts `table_name` (or `**kwargs`), else `adapter_cls.from_cli()` | `CliConstructible` | Production defaults with degradation warnings. The signature decides the call shape; a `TypeError` raised inside construction is a construction failure (exit 1), never retried with different arguments |
| `src/dataprune/cli/app.py::build_adapter` | `adapter_cls(table_name=first_table)` when the signature accepts `table_name` (or `**kwargs`), else `adapter_cls()` | Convention | Last resort for plain constructors, with the same signature rule and no retry |
| `src/dataprune/adapters/discovery.py::register_discovered_adapters` | `dataprune.adapters` entry-point group, `module:Class` | `ENTRY_POINT_GROUP` | Version- and required-provider-checked; unloadable/mismatched/missing-required/colliding skipped with warning; same-class re-registration silent; the `duckdb`/`dbt`/`snowflake`/`databricks` built-ins are also declared in `pyproject.toml`. Runs in the CLI group callback, so every command (scan, approve, emit, checklist, hold, list-adapters) sees plugins |

Provider wiring (`src/dataprune/cli/commands/scan.py::_build_scan_pipeline`) passes each slot through
`provider_or_none(obj, Protocol)` (`src/dataprune/cli/commands/scan.py::provider_or_none`): present →
wired as-is, absent → `None` (unwired posture: warn, allow all), raising →
guard fails closed. The two postures must not collapse.

Guards receive providers and derived facts through the validate context
(`src/dataprune/core/pipeline.py::DataPrunePipeline.validate`): `lineage_provider`,
`keep_alive_provider`, `cleanup_list_provider`, `adapter_name`,
`kind_by_name`, `recency_checkpoint`, capability declarations.
Guards never touch adapter privates.

## Pending decisions (TBD, not decided here)

Package versioning is decided; see `docs/versioning.md`.

- Conformance-kit API and location.

The shared adapter contract suite is `tests/adapters/test_adapter_contract.py`;
every registered adapter must have a case in it.
