# The store

One SQLite store holds everything a scan produces: run records,
per-table evidence, recommendations, and the decision audit trail. The
review workflow that consumes them is in
[review-workflow.md](review-workflow.md).

```bash
dataprune scan --adapter duckdb --no-notify --store dataprune.db
```

Or in config (`store.path`, `store.type: sqlite` — the only backend).
Every command that takes a store
resolves it the same way — flag (`--store`), then
`DATAPRUNE_STORE`, then `store.path` from the config, then that
command's default; decisions record their actor from
`--actor`, else `DATAPRUNE_ACTOR`, else the OS login, else `unknown`;
see the precedence table in
[review-workflow.md](review-workflow.md). For every environment
variable the product reads, see the
[environment reference](environment.md). A scan with no resolved
store records nothing. A scan with no store resolved reads
hold and reject decisions from `./dataprune.db` when it
exists, read-only, and records nothing to it; an empty file
holds none, and an unreadable default store refuses the scan.
The decision commands (`approve`, `reject`, `hold add`, `hold
remove`, `reopen`), `hold list`, `hold rekey`, `hold import`,
`history`, and `runs` default to `dataprune.db`; emit and
checklist refuse with no store. Holds live in the store.

## Runs

A scan records one run record per table, in three steps: record the
run row, save that table's latest evidence, refresh the
recommendations. The run row and the evidence each commit in their
own transaction; the recommendations step commits the proposals
first and the step status second. Each step's status is the newest `run_steps` row
for that run and step — no row means `pending` (`saved`, `skipped`,
`failed`, `superseded` otherwise). The recommendations step commits
the proposals before the step row, so a crash between the two leaves
the proposals saved and the step `pending`: readers refuse the
unfinished run until a fresh scan completes a run for the table,
rather than acting on proposals whose save never finished.
A rescan under one run id appends the next
attempt for that run key. A failed step means later steps are not
attempted for that table; earlier steps stay saved; other tables
continue; the scan exits 1 naming the table and the missing step.
Steps skipped by design record `skipped`, not failed: a crash run
writes only its run row, a usage-source failure skips recommendations. A
crashed run still leaves a record with `error` and `failed_stage`,
so "ran and found 0" is distinguishable from "died partway".

When two scans of the same table interleave, the newest run wins:
an older run's late evidence or recommendations step records
`superseded`. The evidence step is not resumable from stored data
(a run read back from the store carries no cards), so a run whose
evidence step is pending, failed, or superseded can only be
finished by a fresh scan. The recommendations step stays resumable from
the stored record plus the stored cards.

`scan --run-id <id>` names one scan job across retries. A retry
with the same id decides a per-table plan before any warehouse
read: done (the refresh ledger already has the
(`run_id`, adapter, table) key — the table is skipped as already
recorded), resume (the evidence step saved and bound to the run —
proposals apply from the stored cards to the stored attempt,
with no warehouse reads), skip (the attempt's evidence step was
superseded by a newer run — a newer run stands), or a fresh scan.
Resume requires the stored attempt's verdict inputs to match
the current scan: its evidence fingerprint (code build,
adapter code, DataPrune version, adapter, table,
verdict-affecting config, and adapter options) and its record
version must match. Any code change invalidates reuse. On a
mismatch the table
scans fresh, and the output notes that inputs changed; a
resume notes that stored evidence is being reused. A newer
record version refuses with an upgrade line before any
comparison; undecodable stored evidence rescans with a note.
A recommendations step skipped for a usage-source failure
rescans: the resume would skip again. A run id that belongs to
another adapter, or to a table set missing a stored table, or
is malformed, is a usage error (exit 2); a stored set that is a
subset of the requested set retries fine. A done table whose
step row never landed gets it appended to the attempt that
refreshed. A resume re-sends only when the run's newest notify
step failed (a `--no-notify` original records `skipped`, not
failure, so its resume does not notify). Every send outcome is
recorded as a notify step on the attempt it belongs to, so a
successful re-send stops later resumes and the next scan from
sending those columns again. `--run-id` without a
store is a usage error. The refresh ledger is keyed by
(`run_id`, adapter, table): each attempt applies at most
once, and the newest attempt's results stand. A retry of a
finished job skips tables already recorded. When copies of
one job run at once, the newest attempt's results stand.

Readers treat an unfinished run explicitly: `emit` and `checklist`
refuse when the selected run's recommendations are not saved, naming the
run id and the missing step (remedy: scan again). `evidence` reuses
stored evidence only when the latest run's evidence step saved.

Fields of a run record:

| Field | Meaning |
|---|---|
| `run_id` | Run identifier; shared across tables in a multi-table scan |
| `recorded_at` | When the run happened (UTC ISO) |
| `table` | Table scanned |
| `adapter` | Adapter name |
| `record_version` | Record version (4) |
| `funnel` | Stage name → column count at each guard stage |
| `prunable` | Columns with verdict PRUNE |
| `total_columns` | Total columns discovered |
| `kept_on_request` | Columns kept on request by a hold or rejection, with hold source and expiry |
| `needs_review` | Columns routed to human review |
| `already_scheduled` | Columns already on a cleanup list (never emitted) |
| `already_scheduled_sources` | Per-column source (list path or "manual list") |
| `halted` / `halt_reason` | Whether the circuit breaker halted the run, and why |
| `warnings` | Guard warnings, keyed by guard |
| `not_evaluated` | Guards that did not evaluate; `emit` refuses these |
| `not_applicable` | Guards that did not check: no capability to check, or the circuit breaker disabled in config; `emit` proceeds with a WARNING naming them |
| `evaluated_per_column` | Per-column, per-guard evaluated flags |
| `error` / `failed_stage` | Crash record: what failed, and at which stage |
| `relation_name` | Warehouse relation (`database.schema.table`) when the adapter resolves one |
| `source_digest` | Digest of the warehouse source the scan read (`sha256:<hex>`, from the resolved values of the options the adapter flags as source-identifying; no raw value is stored). With the relation, it is the physical place an approval binds to. `null` when the adapter declares no source identity, or the record carries none |
| `adapter_data` | Non-secret facts the adapter attached at scan time through `run_record_data(table)`, opaque to core: a mapping of string keys to JSON scalars (string, bool, an integer in the signed 64-bit range, finite float, or null), at most 8 entries with 64-character keys and 4096-character string values. Non-secret only: no secret-named keys, no `SecretStr` values, and no URL or connection string carrying credentials (a password in any userinfo, including `jdbc:postgresql://user:password@host`, a bare `user:password@host` and Oracle's `user/password@host` after a scheme prefix such as `jdbc:oracle:thin:`, a secret-named parameter in a URL query or fragment, or a secret-named property in a connection string, as [the adapter protocol](adapter-protocol.md) defines them, or an authority that cannot be read); a record carrying any of these, or an integer outside that range, is refused on read. Core stores it unchanged and never reads its keys; the adapter's offline hooks read it back from the record. `{}` when the adapter records none |
| `cleanup_list_path` | Configured cleanup-list path the scan was run with, recorded only when the cleanup guard evaluated; `emit` names it in cleanup-list output, and the adapter that named the list supplies the snippet (any scan-time shape facts are its own, in `adapter_data`). A record that names a list whose adapter supplies no snippet refuses; a record that names no list prints the flat `index` |
| `usage_as_of` | Newest usage partition (ds) the usage counts came from; null for adapters without a usage partition |
| `checkpoint_max_as_of` | Newest usage partition (ds) the recency checkpoint observed; null for adapters without a usage partition |
| `evidence_fingerprint` | Hash of the verdict-determining inputs (DataPrune version, adapter, table, verdict-affecting config, adapter options hashed; no option value is stored). `evidence` reuses the record only when the fingerprint matches the current invocation; `scan --run-id` resumes stored evidence only on a match, and scans fresh on a mismatch |
| `dataprune_version` | DataPrune version that wrote the record; reuse names it in the fallback note when it differs from the running build |
| `synthetic_data` | Whether the adapter declared synthetic (generated) data, so reused evidence keeps the synthetic label |
| `candidate_commit` | Commit the scan proposed against |
| `no_refresh_columns` | Columns whose verdict must not refresh from this scan (data-source failures, incomplete keep-alive checks) |
| `data_source_failures` | Checks that could not run because their source failed, one entry per (check, table): `check`, `table`, `columns` (sample of 10), `column_count`, `cause`, `cause_count` |

### Stable and informational fields

`runs export` writes the stored record plus the run's latest
notify outcome, so every field above is present on every exported
line, with `notify_error` and `notify_undelivered` added from the
run's newest notify step (a successful re-send shows `null` and
`[]` instead of the original failure). Exported lines still parse
as run records: the parser accepts the two keys and drops them.
Only some of them are a contract; [How `runs export`
evolves](versioning.md#how-runs-export-evolves) says what that
means.

The stable fields are what the scan found, its outcome, and its
provenance: `run_id`, `recorded_at`, `table`, `adapter`,
`record_version`, `funnel`, `prunable`, `total_columns`,
`kept_on_request`, `needs_review`, `already_scheduled`,
`already_scheduled_sources`, `halted`, `halt_reason`, `warnings`,
`not_evaluated`, `not_applicable`, `error`, `failed_stage`,
`notify_error`, `relation_name`, `usage_as_of`,
`checkpoint_max_as_of`, `dataprune_version`, `synthetic_data`,
`candidate_commit`, and `data_source_failures`. A
`kept_on_request` entry carries `name` and `source`, plus
`expires_at` when the hold expires; a `data_source_failures` entry
carries the keys its row above names.

The rest are informational: `evaluated_per_column`,
`notify_undelivered`, `source_digest`, `adapter_data`,
`cleanup_list_path`, `evidence_fingerprint`, and
`no_refresh_columns`. DataPrune
compares, resumes from, and gates on these, and `adapter_data`
belongs to the adapter that wrote it, so their shape and values
may change. Read them for diagnosis, never as an interface.

Run records carry version 4. Stores from earlier builds
(schema v4 and older) are refused at open, so their records
never read.

## Stored evidence

A scan persists its per-column evidence cards — verdict, per-guard
reasons, query count, age inputs, type, lineage consumers,
hold state, owner team — plus the funnel stages (first 20
column names each) and the kept list, in the store as the table's
latest evidence, bound to the run that wrote it. The payload
carries `evidence_version` 2, checked exactly on read. The column owner
is not persisted (it can be person-shaped; renderers show the
owner team). Only the latest evidence per table is kept. A reader
verifies that the stored evidence belongs to the run it serves: an
older run's evidence never serves a newer run. A missing or corrupt
stored evidence row makes `evidence` fall back to a fresh scan
with a note. A payload written by a newer DataPrune is neither
missing nor corrupt: it is a cache miss — `evidence` notes the
upgrade and scans fresh, and `scan --run-id` rescans the table
with a note.

`evidence` reuses the newest scan's stored evidence when it is a
clean scan whose verdict inputs still match (DataPrune version,
adapter, table, verdict-affecting config, adapter options) and it
is within `--max-age` (default `24h`); pass `--fresh` for a fresh
read-only scan. Only the newest run for a table is ever reused: a
crash, halt, data-source failure, version mismatch, or fingerprint
mismatch falls back to a fresh scan with a one-line stderr note.
A newer record version is the exception: readers refuse with an
upgrade line rather than falling back.
Live store decisions still apply (a hold or rejection after the
scan keeps its column; any other newer decision falls back).
`evidence` never
writes to the store.

## Store schema

The store carries one schema, stamped at creation with
`PRAGMA application_id = 0x4450524E` (ASCII "DPRN") and
`PRAGMA user_version = 6`. A store without the stamp, or stamped with
version 4 or older, was created before the first release and is
refused, for writing and for reading: it is never migrated. The
message says decisions recorded in it (holds, approvals and
rejections) do not carry over, and how to list its holds and
rejections using the earlier build and re-add them after
re-scanning: each hold with `dataprune hold add --table <table>
--column <column> --adapter <adapter> --reason '<reason>'
[--expires-at <expiry>] --store <path>`, and each rejection with
`dataprune reject --table <table> --column <column> --adapter
<adapter> --reason '<reason>' [--expires-at <expiry>] --store
<path>`.
A store
stamped by a newer DataPrune is refused with a message naming its
schema version. Do not hand-edit either stamp.

A v5 store upgrades to v6 in place on its first write:
under the write lock, in one transaction with the write, the
version re-checks, the `owner` column lands on
`decision_events`, and `PRAGMA user_version` moves to 6; a
writable open alone writes nothing; the first write upgrades a
v5 store to v6; earlier builds then refuse it; copy the store
first to keep a v5 copy. A read-only open of a v5 store
neither migrates nor refuses: it reads the owner as unset.

A store connection waits for a lock before reporting the store
busy. The wait resolves `DATAPRUNE_STORE_BUSY_TIMEOUT` (seconds) →
`store.busy_timeout_seconds` in the config → 30 s. An empty or blank
env value means "not set"; any other value must be between 0.1 and
3600, and anything else is an error rather than a silent default.
0.1 s is a policy floor, not a truncation point: SQLite would
truncate only a sub-millisecond wait to zero. `history` and `runs`
given `--store` or `DATAPRUNE_STORE` do not read `dataprune.yml`,
so for them the env var is the only override; a store resolved
from the config honors the config's value.

Busy is classified by type, not by driver: the backend converts
its driver's lock errors to `StoreBusyError` at its boundary, and
core recognizes only that type. Core never inspects driver error
codes or messages, so a raw driver error from other code reads as
an ordinary failure, never as a busy store.

Tables:

| Table | Columns |
|---|---|
| `recommendations` | `id`, `adapter`, `table_name`, `column_name`, `schema_fingerprint`, `generation`, `run_id`, `candidate_commit`, `created_at`, `last_seen_run_id`, `scan_verdict`, `scan_verdict_blockers`, `scan_scheduled_source`, `relation_name`, `source_digest` (the physical place the decisions were given for); `version` (decision-event count); unique on (`adapter`, `table_name`, `column_name`, `schema_fingerprint`, `generation`) |
| `decision_events` | `seq`, `recommendation_id`, `actor`, `recorded_at`, `action`, `reason`, `prev_state`, `new_state`, `expires_at`, `force`, `request_id`, `request_hash` (paired; unique partial index on `request_id` where not null), `origin` (`human`, `scan`, `expiry`, `rekey`), `carried_from_seq` (root event seq for a carried decision), `owner` (who a hold is held for; NULL means the actor) |
| `column_presence` | `adapter`, `table_name`, `column_name`, `absent_since_run_id` |
| `store_meta` | `key`, `value` |
| `scan_runs` | `seq`, `run_id`, `adapter`, `table_name`, `attempt`, `recorded_at`, `record_version`, `dataprune_version`, `evidence_fingerprint`, `outcome`, `error`, `failed_stage`, `data_source_failure_count`, `total_columns`, `prunable_count`, `needs_review_count`, `record_gzip`; unique on (`run_id`, `adapter`, `table_name`, `attempt`) |
| `run_steps` | `id`, `run_seq`, `step` (`evidence`, `recommendations`, `notify`), `status` (`saved`, `skipped`, `failed`, `superseded`), `recorded_at`, `error`, `columns_json` (notify step's still-owed columns); a step's status is its newest row |
| `recommendations_refreshed` | `run_id`, `adapter`, `table_name`, `run_seq`, `recorded_at`; primary key (`run_id`, `adapter`, `table_name`) |
| `scan_evidence` | `adapter`, `table_name`, `run_seq`, `evidence_version`, `evidence_gzip` |
| `unevaluated_acknowledgements` | `id`, `guard`, `reason`, `actor`, `recorded_at`, `run_id`, `adapter`, `table_name`, `columns_json`, `max_decision_seq` |

Foreign keys are enforced on every connection and checked at
commit; CHECK constraints refuse values the schema does not allow
(unknown actions, states, or origins; blank names; flags outside
0 and 1). A write that breaks either fails with
`StoreIntegrityError` and changes nothing.

## Stable stored forms

These forms are stable and stay unchanged by any refactor: stores,
hold files, and approvals key on them, so changing one is an
explicit breaking stored-format change, never a side effect.

Canonical table keys, by built-in adapter:

- **DuckDB:** the table spelling exactly as given. No case,
  quoting, or qualification change.
- **Snowflake:** `database.schema.table`, with the resolved
  database and schema filling missing parts. An unquoted part
  upper-folds; a double-quoted part keeps its spelling, with `""`
  read as one quote. A part matching `[A-Z_][A-Z0-9_$]*` is stored
  bare; any other part is double-quoted, with an internal quote
  doubled: `DB.SCH."Mixed Case"`.
- **Databricks:** `catalog.schema.table`, with the resolved
  catalog and schema filling missing parts. Backtick quoting is
  removed (a doubled backtick reads as one), every part is
  lowercased, and the parts join with dots without requoting. A
  part may not contain a period.
- **dbt:** the manifest `unique_id`, exactly as the manifest keys
  it. Another spelling resolves case-insensitively through the
  manifest alias index when it is unambiguous. Offline, a node-ID-shaped spelling (a known lowercase
  resource type and at least two more dotted parts) passes through
  verbatim without a manifest; any other spelling needs one.

The hold file is a JSON file in hold-file format 2, the
import and export format: the reserved
`"__format__": 2` marker, and every other key is
`"<len(table)>.<table>.<column>"`, where the length is the table's
length in characters, in ASCII decimal with no sign, spaces, or
leading zeros. A structured entry's stable fields are `tag`,
`reason`, `expires_at`, `actor`, `created_at` and
`adapter`. `adapter` appears only when an adapter was recorded for
the entry. See "Hold-file format" in
[review-workflow.md](review-workflow.md).

A recommendation id is `rec_` plus the first 16 hex characters of
the SHA-256 of five parts joined with `|`: adapter, table, column,
schema fingerprint, and the generation in decimal. Each part first
escapes `\` as `\\` and then `|` as `\|`, and the joined string is
encoded as UTF-8. A rekey moves a row under its new table with the
id that table gives it, so every stored id follows the rule.

A hold's owner lives on its `keep_alive` event, in schema v6. It is
set only on a hold. A carried hold keeps the owner it carries; any
other hold stores it only when it differs from the actor, so an equal
owner stores NULL. The effective owner is the stored owner, else a
carried hold's original actor, else the actor. The column is the last
one on `decision_events`, so a fresh v6 store and a v5 store upgraded
in place read the same.

A schema fingerprint hashes the table's full column inventory,
column name to its data type as the schema reports it (never a
usage-row type). A missing type reads as `""`; any other
type is stripped and lowercased. When every name has no surrounding
whitespace, colon, or newline, and no normalized type has a newline,
the serialization is the `name:type` lines sorted as whole strings
and joined with newlines. Otherwise it is a `v2` line followed by
the entries sorted as (name, type) pairs, each framed as
`<name UTF-8 byte length>:<name>:<type UTF-8 byte length>:<type>`,
joined with newlines. Either way the fingerprint is the full
SHA-256 hex digest of the UTF-8 serialization. An adapter that
reports no types gives a stable names-only fingerprint, so a
column missing from one scan's usage never reads as a schema
change.

## Inspecting runs

```bash
dataprune runs list --table synthetic_wide_table
dataprune runs list --table synthetic_wide_table --limit 5
dataprune runs export --table synthetic_wide_table --latest --output latest-run.jsonl
dataprune runs export --table synthetic_wide_table --run-id <run-id>
```

`runs list` shows runs newest first (`-t/--table`, `-n/--limit`,
default 20) with per-step statuses `run=… evidence=…
recommendations=…`. `runs export` writes JSONL oldest first, so the
last line is the latest run (`--table`, `--run-id`, `--latest`,
`-o/--output` written atomically when its directory is
writable). It refuses unfinished runs unless
`--include-unfinished`. Both default to `./dataprune.db` and never
modify the store.

## Multi-table scans

```yaml
tables:
  - name: synthetic_wide_table
  - name: other_table
```

- `tables` takes precedence over the single-table `table` shorthand.
  `--table` on the command line overrides both with a one-element list.
- One scan instance covers all tables, so every table in the run shares
  one `run_id`; each table is evaluated independently, and each gets its
  own run record.
- With `--output out/report.md` and more than one table, each table gets
  its own report: `out/report_synthetic_wide_table.md`,
  `out/report_other_table.md` (`{stem}_{table}{suffix}`). Without
  `--output`, no report is written.
- `emit` and `checklist` need `--table` when the store holds runs
  for more than one table (default: the latest run for the only table).

## Markdown report

`scan --output out/report.md` writes a markdown report with these
sections: Guard Warnings, Funnel, Kept on request, Prunable Columns, Needs
Review, Evidence Cards. Non-review evidence cards are capped:
`--max-cards N` (default 50) limits them; `--all-cards` includes every
one. The heading reads `Evidence Cards (all review + first 50 others)`
at the default. `--output` is also what `--max-cards` / `--all-cards`
attach to: without it, there is no report to cap.
