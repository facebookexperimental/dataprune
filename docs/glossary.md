# Glossary

One word per concept. When a new name is needed, it must match this
table; do not introduce a synonym for a concept that already has a word.

| Term | Meaning | Not |
|---|---|---|
| adapter | Warehouse integration implementing the providers; an adapter plugin registers by entry point | connector |
| adapter option | Named setting an adapter reads: `--adapter-option key=value`, an env var, a config key, or a profile entry | flag |
| adapter data | Non-secret per-table facts an adapter attaches to a run record (`run_record_data`, stored as `adapter_data`), opaque to core | — |
| usage as-of | Newest date a table's usage counts include (`UsageAsOfProvider.usage_as_of`); unknown when the adapter does not report one | usage date |
| experimental hook | Hook or capability protocol in `EXPERIMENTAL_HOOKS`: it may change or disappear in a 0.x minor release without an adapter API version bump | — |
| connection profile | Named entry in an adapter's native profile file holding connection settings | connection |
| provider | Read-only adapter capability protocol (`…Provider`) | source, client |
| guard / check | Guard: per-column funnel rule (`…Guard`, `<name>_guard`). Check: one guard's evaluation of one column | — |
| circuit breaker | Run-level halt above `max_prune_fraction` | guard |
| run / run record | Run: one scan invocation (`run_id`, shared by its tables). Run record: one table's outcome (`RunRecord`, a `scan_runs` row, a `runs export` line) | tracking record |
| step / stage | Step: save step `run`, `evidence`, `recommendations`. Stage: discover, validate, evidence, notify, record | track |
| evidence (payload) | A run record's cards, funnel stages, kept list | sidecar |
| verdict | Scan outcome per column: PRUNE, KEEP, REVIEW, ALREADY_SCHEDULED | decision |
| recommendation | Stored per-column item; scans propose it; state PROPOSED, APPROVED, REJECTED, EMITTED | proposal |
| decision / decision event | Human action (approve, reject, hold add, hold remove, reopen); every history entry is a decision event | verdict |
| reason | The human's why (`--reason`, `reason`) | justification |
| hold | Audited request to keep a column whatever its usage, recorded in the store (`hold add`, ended by `hold remove`) | snooze |
| owner | Who a hold is held for (`--owner`); the operator stays the audited actor | actor |
| held / kept | Held: the state of a column a live hold protects, and the removal-report bucket for it. Kept: rejected (snoozed) columns, and lapsed holds awaiting the next scan | — |
| route / destination | Route: config entry naming where a team's columns go (`notification.routes`, `notification.default_route`). Destination: where one team's columns land within a notification type, such as a webhook or an on-call rotation's task queue | channel |
| hold file | A JSON file in hold-file format 2: the import format `hold import` reads and the export format `hold list --format json` writes | store |
| rejection | "Not now" decision with an expiry | hold |
| kept on request / withheld | Kept by a live hold or a live rejection in a scan / left out of emit for any reason; only the hold case is held | — |
| cleanup list | Columns already scheduled for removal | cleanup config, already cleaned |
| emit | Produce removal instructions and record `emit` | deletion instructions |
| environment variable | A setting read from the process environment; see the [environment reference](environment.md) for every variable the product reads | — |
| store | The SQLite file (`--store`, `store.path`, `DATAPRUNE_STORE`); code: `RunLog`, `RunQuery`, `RunRecorder`, `DecisionRepo`, `SqliteBackend` | database, approval store |
| known | The source answered, and the value is a fact (`Known`); see [source values](adapter-protocol.md#source-values) | present |
| unknown | The source has no answer and nothing failed (`Unknown`); evidence a guard needs keeps the column and usually records no [data-source failure](adapter-protocol.md#data-source-failures), but some sites (protection values, non-blocking consumers) record a provider error, so the check can be [not evaluated](adapter-protocol.md#data-source-failures) | missing |
| failed | Reading the value failed (`Failed`); evidence a guard needs keeps the column. Where the site records a [data-source failure](adapter-protocol.md#data-source-failures), the check is also [not evaluated](adapter-protocol.md#data-source-failures) and the scan exits 1 unless a circuit-breaker halt takes precedence; other sites read it as unknown or warn only | error |
| fingerprint | Content hash for change detection | hash |
| acknowledge | Record an emit with one unevaluated guard | accept |
| owner team | Team owning a table or column (`owner_team`) | owning team, team |
| `…_at` | Instants: `created_at`, `recorded_at`, `expires_at` | timestamp |
| `table_name`, `column_name` | Store spelling of `table`, `column` (reserved words); the only allowed store/model difference | — |
| Type suffixes | `…Service`, `…Repo`/`RunLog`/`RunQuery`, `…Backend`, `…Provider`, `…Guard`/`…GuardConfig`, `…Error` | `…Store` in type names |
