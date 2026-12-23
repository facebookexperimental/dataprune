# Review workflow

`scan` proposes; humans decide. DataPrune never deletes — it emits
removal instructions, and a human executes every drop.

`emit` requires a store: it prints instructions for
approved columns only. Pass `--store` to `scan` to
populate the store, approve with `approve`, then emit with the same
store.

Every command that takes a store resolves it the same way:

| Priority | Source |
|---|---|
| 1 | Flag: `--store PATH` |
| 2 | Environment: `DATAPRUNE_STORE=PATH` |
| 3 | Config: `store.path` |
| 4 | Default (per command, see below) |

An empty or blank flag or env value means unset. The config is the
explicit `--config`, else the auto-loaded `dataprune.yml` /
`dataprune.yml.example`, as scan loads it. Each command that uses a
non-flag value says where it came from (flag, environment, config,
or default): scan's header, the decision announce/success lines,
and a stderr line for emit/checklist. For every environment
variable the product reads, see the
[environment reference](environment.md).

Defaults when nothing resolves: scan and evidence use no store
(scan proposes nothing). A scan with no store resolved reads
hold and reject decisions from `./dataprune.db` when it
exists, read-only, and records nothing to it; an empty file
holds none, and an unreadable default store refuses the scan.
The decision commands and history
(`approve`, `reject`, `hold add`, `hold remove`, `reopen`,
`history`) and `runs list` / `runs export` use
`./dataprune.db`; so do `hold list`, `hold rekey`, and
`hold import`.

A flagless scan writes its recommendations into the
resolved store, including with `--no-notify`; a flagless emit
proceeds when a store resolves and records EMIT. Emit refuses
with no store; checklist refuses with no store.
Decisions are audit events: actor (`--actor`, else
`DATAPRUNE_ACTOR`, else the OS login, else `unknown`), recorded_at,
action, reason, and expiry when present.
See [store.md](store.md)
for the store schema and the run record.

Populate the store first:

```bash
dataprune scan --adapter duckdb --config dataprune.yml.example --no-notify \
  --store dataprune.db
```

The examples below use that store.

Column states: `PROPOSED` (awaiting decision), `APPROVED`, `REJECTED`,
`EMITTED` (instructions produced, nothing deleted). A hold
records state REJECTED; unlike a reject, it has
no default expiry, and it ends with
`dataprune hold remove`. A column with the
`ALREADY_SCHEDULED` verdict is already on a cleanup list: it is never
proposed, and emit lists it only as an `already scheduled by <source>`
comment.

## What a recommendation proves

A `PRUNE` verdict proves the column passed every guard on the
evidence the scan could gather: the column exists in the schema; its
query count in the usage window is at or below the configured
threshold (not UNKNOWN); it meets the recency (minimum age) check;
its kind is native (stored, not derived) — an unknown kind keeps the
column (fail closed), and where the adapter declares no kind
distinction the guard does not apply; it is not on the protected
list, and a PII-flagged name goes to REVIEW, not PRUNE; the lineage
source reports no downstream consumers (when the lineage guard is
on); no live hold stands, and no live rejection
withholds it; it is not already scheduled on a cleanup list; and
the run did not trip the circuit breaker.

With the lineage guard off (the default, except for dbt and Databricks
scans), lineage is NOT EVALUATED, and emit refuses until
`--acknowledge-unevaluated lineage`.

It does **not** prove: no dashboard or job uses the column outside
the logged surface; no `SELECT *` consumers exist; data-protection
review passed. `NOT EVALUATED` means the check did not run — not
"no risk". `NOT APPLICABLE` means the adapter declares no such
capability. Before executing any drop, verify with the owner team.
DataPrune never deletes.

## Approve, reject, reopen

```bash
dataprune approve --table synthetic_wide_table --column deleted_at \
  --reason "owner confirmed unused" --store dataprune.db

dataprune reject --table synthetic_wide_table --column currency \
  --reason "used by offline export" --expires-at <YYYY-MM-DD> --store dataprune.db

dataprune reopen --table synthetic_wide_table --column currency \
  --reason "contract ended" --store dataprune.db
```

- `approve` needs `--reason`. `--force` approves even when the scan verdict
  is KEEP or a live hold stands — it overrides the approval
  refusal only; emit still withholds held columns. No approval (including
  `--force`) can emit a column with the `ALREADY_SCHEDULED` verdict while
  it stays scheduled.
- `reject` is a snooze, not a verdict: the column re-enters review when
  the rejection expires. The default expiry is 30 days from now.
  `--expires-at` sets an explicit expiry (a future date); `--no-expiry` rejects
  permanently (the column never re-enters review on its own). A live
  rejection survives a schema change: the next scan carries it into the
  new generation (a rejection beneath a live hold carries
  too, and resumes when the hold lapses). A rejection for a column that
  was dropped and re-added does not carry — the re-added column starts
  fresh. An approval does not survive a schema change: the column
  returns to PROPOSED and must be re-approved.
- `reopen` undoes an approve / reject decision without deleting its audit
  event. A hold ends only when the reopen directly follows
  it; otherwise end the hold with `dataprune hold remove` (below).
- `--adapter` defaults to auto-resolve from the store.
- `approve`, `reject`, `hold add`, `hold remove`, `hold list`,
  and `hold rekey` take `--adapter-option
  database=/schema=/connection=` and offline options, and
  resolve options
  the same way scan does (flag → environment → config block →
  connection profile); adapters without offline hooks refuse them.
  `hold import` takes only `database=`, `schema=` and `connection=`,
  plus any matcher input an entry's adapter declares (no built-in
  adapter declares one), and refuses any other option (exit 2).
  `--adapter-option connection=` needs `--adapter`: without one there
  is no adapter to read the profile for, so it is refused as a usage
  error instead of being silently dropped.

### Schema changes reset approvals

An approval is bound to the table's physical place: the recorded
warehouse relation plus a digest of the warehouse source (never raw
connection values). A scan that sees a new schema fingerprint — any
schema change, even an unrelated column added or dropped — starts a
new generation: prior approvals reset to PROPOSED, so re-approve after the change before emit.
The reset is deliberate: an approval
was given against the old schema, and the scan cannot assume it
still holds. The same reset happens when a scan observes a different
place: a different warehouse relation, or a different warehouse
source behind the same relation (two accounts sharing one table
name). An approval given for one place never stands for another.
Emit refuses when the record's place differs from the approved
generation's place, and checklist refuses the same way instead of
listing the column as ready.

dbt records no source identity: the manifest names no account, so two
targets in separate accounts with identical database and schema names
produce the same relation and read as the same place. Keep them apart
with separate stores: one store per target, so an approval recorded
for one target never gates a drop on another.

Scans that alternate between two places open a new generation on
every scan: each return to a place is a place change from the previous
scan, so approvals reset each time even though the place was approved
before. Use one store per place when scanning more than one place, so
each store's latest generation stays on its own place.

### Expiry

One rule governs every date-only expiry: a date-only expiry `D` holds
through the end of that day everywhere (AoE: expires the next day at
12:00 UTC). It applies to reject expiries and holds in the
store alike — including the default
30-day rejection snooze. A datetime expiry ends exactly at its instant.
Expiry values are `YYYY-MM-DD`, or RFC 3339 datetimes with an
explicit offset (a trailing `Z`/`z` counts as UTC). A date-only
value may also carry a `Z`/`z` or offset suffix and still reads as
that date. Values normalize before storing.
`reject` and `hold add` reject an unparsable or past
`--expires-at` (usage error, exit 2). A blank `--expires-at` on
`reject` is likewise a usage error naming the flag, never a
permanent rejection; on `hold add` a blank value
still means no expiry (permanent). A hold
whose expiry is already in the past is refused: a hold that
has already expired protects nothing, so it is an error, not
a recorded hold.
An expired entry in an imported hold file is skipped instead (see
Holds below). Holds recorded with
a future expiry that later lapse still return to review as before.
Only string expiries parse: a boolean, number, or other non-string
expiry value in a hold file is unparsable, so the import refuses
naming the entry.

## Holds

Holds are the explicit intent mechanism: a protected column never
reaches the removal list. Holds live in the store: `add` records
one, `remove` ends one, `list` shows the live ones, `rekey` moves
them after a rename, and `import` records each entry of a reviewed
hold file in one transaction. Every hold is audited: actor,
recorded time, reason, and expiry when present. Scans, approve,
checklist and emit read holds from the store.

```bash
# Record a hold (actor, recorded_at, reason, optional expiry) in the store
dataprune hold add --table synthetic_wide_table --column tags \
  --reason "needed for Q2 audit report" --expires-at <YYYY-MM-DD> --store dataprune.db

# Hold a column for someone else: --owner names who the hold is for,
# while the operator stays the audited actor
dataprune hold add --table synthetic_wide_table --column tags \
  --reason "needed for Q2 audit report" --owner analytics --store dataprune.db

# End a live hold; the reason is audited
dataprune hold remove --table synthetic_wide_table --column tags \
  --reason "hold over" --store dataprune.db

# List the live holds in the store (read-only)
dataprune hold list --table synthetic_wide_table --store dataprune.db
dataprune hold list --store dataprune.db   # all tables

# Export the live holds: --format json writes the hold-file format
dataprune hold list --format json --store dataprune.db > holds.json

# Record each entry of a hold file as an audited hold, in one transaction
dataprune hold import holds.json --store dataprune.db

# Read the audit trail (read-only)
dataprune history --table synthetic_wide_table --column tags --store dataprune.db
```

- `hold add` records a hold so a column is protected from pruning:
  an audit event (actor, recorded_at, reason, optional expiry)
  moving it to REJECTED. `--owner` holds the column for someone
  else; the operator stays the audited actor. Without `--owner`,
  the hold reads as held for the actor.
- `hold remove` ends a live hold so a column returns to review: a
  LIFT event (actor, reason) ending the live hold in the store. The
  reason is audited. With no live keep decision, it prints
  `No live keep decision for <table>.<column> in <store>
  (<source>); nothing was lifted.` and exits 1.
- `hold list` prints every standing live hold on each column's
  latest generation: the governing hold first, then the others
  oldest first. One line per hold reads
  `table.column: owner X | expires D or no expiry | reason R |
  recorded T | adapter A`; with no live holds it prints
  `No live holds.` It never writes to the store. `--format json`
  writes the hold-file format, so the listing doubles as the
  export `hold import` reads.
- `hold import` records each entry of a hold file as an audited
  hold. Every entry is checked before anything records: the file
  must be hold-file format 2, each entry needs a reason and a
  canonical key, and an expiry that parses when one is given, and
  the column must already have a recommendation. Everything
  records in one store transaction. An identical standing live
  hold replays
  (`replayed (identical live hold stands)`), so re-importing
  records nothing; an expired entry is skipped. A key that is not
  the canonical spelling is refused, naming the spelling to use
  (other adapters and spellings word it differently; for
  example, for a DuckDB case variant:
  `<adapter>.<table>.<column>: Adapter <adapter> records this
  table as '<canonical>': use '<canonical>'.`); a column with no
  recommendation refuses with
  `<adapter>.<table>.<column>: no recommendation — scan first, or
  use the stored spelling`; a column already emitted refuses with
  `<adapter>.<table>.<column>: already emitted — reopen it before
  recording a hold`.
  A refused import prints `Refusing the hold import: <n> of <m>
  <entry|entries> refused, nothing was recorded.`, then every
  refused entry, records nothing, and exits 1.
  `--dry-run` runs every check and reports what would
  record, without writing anything.
  The summary names each entry's outcome (`recorded`, `replayed`,
  `skipped`) with totals.
- `hold rekey` moves holds recorded under old spellings to their
  canonical keys after a rename: `--from`/`--to` moves only the
  source's rows, and an explicit `--from` the store has no rows
  for is
  refused, naming the closest recorded spellings. The store
  re-keys its rows in one transaction: every planned move lands,
  or none does. A conflict refuses the whole run before any
  write; keys the run cannot place list with their `--from`/`--to`
  and never block. Preview the plan first with `--dry-run`,
  which opens the store read-only and never migrates it. See
  One key per table below.
- A shorter or past-dated hold never shortens a longer live one: the
  latest expiry among live holds wins (no expiry is longest). When a
  hold expires while an older rejection is still live, the rejection
  resumes until it expires; only then does the column re-enter review.
- `history` prints the current state plus every event (actor, time,
  action, reason, expiry when present, and the owner when one is
  set). It never writes to the store.

A hold file is also the reviewed-file workflow: keep holds in a
version-controlled file, review changes like any other change, and
load them after merge with `hold import` — by hand, or in CI before
the scan. `hold list --format json` writes the same format, so an
export round-trips through an import byte-identical.

Hold exit codes in short: 0 when the holds record (or replay, or the
dry run plans); 1 when valid inputs meet a refusal — an import
refusal, a `hold remove` with no live keep decision, or a `rekey`
conflict; 2 when the command line or config must change — an
unknown option, an ambiguous spelling, a missing store, or an
unknown config key. See the exit-code table in the
README (`## Exit codes`).

### One key per table: old spellings are refused

Each table has exactly one key per adapter (for dbt, the
node ID). A hold or decision recorded under another
spelling of a table — an alias, a schema- or
database-qualified form, or a case variant — is refused:
no reader ever treats it as a hold, and a run recorded
under an old spelling is refused too. The refusal names
the keys and prints one remedy line, carrying the `--store`
and `--config` the command ran with;
run it, then the same command succeeds. A name matching
more than one table is not a spelling at all: the refusal
lists the candidate canonical names instead, and the
operator picks one. A run under an old spelling needs a
re-scan under the canonical key, not a rekey; then re-run
with `--table <canonical>`.

A stored key whose quoted-identifier syntax the adapter
refuses — text after a closing quote, a misplaced quote,
or an unterminated quote — is refused the same way,
whatever table it names: it can match nothing, so no
reader ignores it. A key recorded for another adapter is
checked against that adapter's syntax and refused only
when it could still apply to the table being read. The
refusal names the key and the repair: re-record the hold
under the correct spelling, then remove the refused key,
or move it with an explicit `hold rekey --from` /
`--to` mapping.

Fix every old spelling with `hold rekey`, which
moves store rows in place instead of retiring
and re-recording them: every planned move lands in one
store transaction, or none does. Every
generation of a column moves together with its absence
marker. Approvals are never carried: they move as proposed, so
the column needs approving again; a hold under an
approval moves with it and stays live. Emitted rows move keeping
EMITTED, as recorded; a later scan re-proposes one it reads at
a different relation. When the canonical key has only a proposal (no decision
and no live hold), rekey carries the old row's standing decision
onto it (its hold, its rejection, or its approval and emission;
never an approval alone) and retires the old row, keeping its
history. An approval and emission carry only onto a row for the same
relation and source; otherwise only a live hold under them carries,
and the column needs approving and emitting again. Rekey records
the operator (`--actor`, else
`DATAPRUNE_ACTOR`, else the login) on every event it appends. A
target that holds a decision subsumes the old row
when it protects the column at
least as long: its live hold lasts at least as long as
the old row's live hold, and its rejection, including
one that resumes when a hold lapses, at least as long
as the old row's rejection (no expiry counts as
longest). An old row with neither is

subsumed by any target. Rekey retires the old row to
proposed, keeping its history; nothing is deleted. A row
rekey retired is left out of `removal-report`; a column
re-added under the old spelling after the decision is a
new proposal there, so it still lists as undecided; the
decision stands on the canonical row. A target holding a
different or shorter decision is a conflict: the whole plan
refuses before anything writes, printing `Nothing was
changed.`, exit 1. A row whose decision changed after the
plan was read rolls the whole transaction back, printing
`Nothing was changed.`, exit 1. Preview the plan first with
`--dry-run`.

Adapters that map spellings (dbt, Snowflake, Databricks)
move old and stale spellings and declared aliases under
`--table`, or every table with no `--table`;
`--from`/`--to` maps one spelling explicitly,
and `--to` must be canonical. Adapters that map none
(DuckDB) move case and quote variants of `--table`; a
qualified or partial spelling blocks with its exact
`--from S --to T` command, and a different qualifier
(`a.t` beside `b.t`) is a different table, left alone.
A `--table` whose spelling only matches the scans'
spelling in another case is refused, naming the recorded
spelling. With no `--table` and no `--from`, an unhooked
adapter plans nothing.

```bash
dataprune hold rekey --adapter <adapter> --table <canonical> --store <store> --config <config>
```

`--config` is an option of the subcommand, so it comes after `rekey`.

### Hold-file format

The hold file is a JSON object mapping one key per
(table, column) pair to a list of entries. The file
carries the reserved key `"__format__": 2`, and every
other key prefixes the table with its length, so the
table/column split is exact even when either side
contains a dot: `"<len(table)>.<table>.<column>"`. A
key means exactly its decoded pair, and nothing else,
so importing one pair's hold can never touch another
pair's.

Format 2 is the import and export format: `hold import`
records its entries as audited holds, and `hold list --format
json` writes it.

An empty object reads as empty: it holds nothing that
can be misread.

A malformed file refuses with `Hold file <f> is
malformed/corrupted — <cause>. Repair the file and re-run the
import.`: a missing `"__format__": 2` marker, a marker other
than the integer `2`, a key that does not strictly decode as a
codec key, a repeated key, a key over the length bound, or text
that is not valid JSON. An integer marker above `2` is newer
rather than malformed: the import refuses with an upgrade line
(`Hold file <f> was written by a newer DataPrune (hold-file
format <n>; this DataPrune reads format 2): upgrade DataPrune
to import it; the file is not corrupt.`). Hand-editing the
file
should keep the format 2 shape: one key per pair, with the
table length prefix.

A structured entry's stable fields are `tag`,
`reason`, `expires_at`, `actor`, `created_at`
and `adapter`. `adapter` appears only when an adapter
was recorded for the entry. The
codec, these fields, and the other identity forms in
stores are stable; see
[Stable stored forms](store.md#stable-stored-forms).

## Protecting a column

Three ways to keep a column out of the removal list — use the one
that fits:

- **Holds (explicit intent).** `hold add` records an audited
  hold in the store. Optional expiry; the longest live hold wins. End
  with `dataprune hold remove`. See Holds above.
- **Reject (snooze).** `reject` withholds the column until the
  rejection expires (default 30 days; `--expires-at` or `--no-expiry`
  for a custom or permanent snooze), then it re-enters review. A
  rejected column is not approved, so emit has nothing to emit for
  it until the rejection expires (or is reopened). See
  Approve, reject, reopen above.
- **Cleanup list.** A column already on the configured cleanup list
  is never proposed (`ALREADY_SCHEDULED`) — it is already handled
  elsewhere, so the scan leaves it alone. `cleanup_list_guard.columns`
  entries are `<table>.<column>`; bare column names work only in
  single-table configs.

A hold and a rejection stack: the hold wins while live; when it
lapses, a live rejection resumes until it expires. A hold or
rejection recorded with a future expiry that later lapses returns
the column to review.

## Emit and checklist

```bash
dataprune emit --format ddl --store dataprune.db

dataprune checklist --store dataprune.db
```

- `emit` reads a run record (see [store.md](store.md)) and
  prints removal instructions. The output reflects the
  protection state verified under the locks; the locks are
  released before printing, so a hold landing while the output
  prints is caught after printing: emit re-checks protection
  live once the output is written, and when a rendered column
  became held or unapproved it prints one stderr warning naming
  it, saying not to run those statements, and exits 1. Adding
  protection warns too when it can see the emission: `hold add`
  and `reopen` warn on stderr when the column already has an
  EMIT recorded for its current approval.
  To confirm printed output
  is still current before executing it, run `emit --include-emitted`,
  which re-checks holds and approvals and withholds anything now
  protected. With `>>` on a full disk, the last line may be partial,
  since append-mode files are never truncated back. `emit` and
  `checklist` read holds from the store: a live hold withholds.
  Every emitted DDL output and cleanup-list
  snippet carries a header comment with the record's run id and
  recorded_at, so an output printed from an older record names the older
  run. `--format` is required: `ddl` prints
  `ALTER TABLE ... DROP COLUMN ...`; `cleanup-list` prints a cleanup-list
  snippet naming the configured cleanup path from the record. The
  snippet's header lines and payload shape are adapter-defined and
  experimental in this release, and may change.
  `cleanup_list_guard.columns` entries are `<table>.<column>`; bare
  column names work only in single-table configs. Emit
  refuses DDL for records whose removal path is a cleanup list (DDL
  cannot remove such a column); the cleanup-list format is that
  removal path. For those records, `emit --format cleanup-list`
  refuses when no list covers the table. The adapter that named
  the list supplies the snippet and refuses its own unknown or
  unsafe shapes, from the scan-time facts it recorded on the
  record; a record that names a cleanup list whose adapter
  supplies no snippet refuses, since a flat entry applies to
  every table the list feeds and core never guesses a shape or
  invents a table-qualified payload. A record that names no
  cleanup list prints the flat `index`.
- DDL output safety: when emit writes DDL directly to a file
  or terminal (`emit … > plan.sql`), it ends with a completion
  line, `-- End of DataPrune DDL output: <N> statements.`,
  naming how many DROP lines were written. Such a file without
  that exact last line was cut short (emit was killed, or the
  disk filled): don't run it; reprint the statements with
  `emit --include-emitted`. Output through a pipe
  (`… | tee plan.sql`, `… | cat > plan.sql`) carries no
  completion line; the pipe keeps each statement whole instead
  (one atomic write per line, and a line past the pipe limit
  refuses before anything is recorded). A socket is refused
  outright, since a socket write can be cut mid-statement. To
  save the DDL, redirect it to a file
  (`emit --format ddl --store dataprune.db > plan.sql`).
- `--dialect` sets the SQL dialect for DDL quoting (for example `duckdb`,
  `presto`, `mysql`, `bigquery`); when omitted it is inferred from
  `record.adapter`.
- `--table` / `--run-id` select the table / run; `--table` is required
  when the store holds runs for more than one table. `--run-id` must be
  the latest run for the table.
- `emit` requires a store (`--store`, `DATAPRUNE_STORE`, or
  `store.path`): it gates PRUNE columns on approval and adds approved
  REVIEW columns. Unapproved columns are withheld. A live hold
  withholds its columns even if approved.
  Only proven scan evidence revokes an approval; unknown, failed,
  halted or breaker-withheld evidence leaves it standing, and emit
  withholds that column visibly until a scan proves its evidence.
- Already-EMITTED columns print only with `--include-emitted`
  (requires a resolved store); reprinting records no new EMIT events.
- Safety gates: a halted run emits nothing; a non-empty
  `not_evaluated` list refuses with the guard names; `not_applicable`
  guards emit with a visible WARNING naming them. `emit` emits
  only the latest run for the table: a `--run-id` that is not the
  latest is refused, naming the latest run. A run whose recommendations
  never saved is refused. Retry the scan with the same `--run-id` to
  finish it: tables whose evidence saved resume from the stored
  cards when the scan inputs still match (a changed config,
  option, or build rescans instead), tables already recorded are
  skipped, and the rest rescan. A record is refused when the store
  holds newer observations for a column it would emit; the
  refusal names the differing run. The force-override guidance is offered
  only when the record is at least as new as the store's KEEP
  verdict.
- `--acknowledge-unevaluated lineage --reason <why>` waives only the lineage
  gate: emit proceeds when lineage is the only unevaluated guard. Any
  other unevaluated guard still blocks, and lineage that was evaluated
  and came back unknown (a KEEP verdict) is not overridable by the flag.
  The acknowledgement — reason, actor, run, table, and covered columns —
  is recorded in the store's `unevaluated_acknowledgements` table
  and printed as a sanitized comment
  header in the emitted output, listing only the newly emitted columns;
  in the cleanup-list snippet the header sits after the two fixed leading
  lines (`# -*- coding: utf-8 -*-` and a fixed line declaring the format,
  carrying no user text) and the reason's encoding-cookie token is neutralized; the
  snippet's table, cleanup path, and every other interpolated header
  field have the token neutralized too. `checklist`
  reads the stored acknowledgement back (read-only) and shows it instead
  of the blocked line when together they cover every approved column,
  with one line per acknowledgement; an approved column no
  acknowledgement covers keeps the blocked line. A reopen voids earlier
  acknowledgements for that column: an acknowledgement counts only when
  it comes after the column's latest approval in the store's decision
  order.
  `--reason` is capped at 500 characters and must be
  valid UTF-8; `--reason` without the flag, the flag without a non-empty
  `--reason`, and any guard name other than `lineage` are usage errors,
  and a flag that waives nothing prints a one-line note. Without the flag,
  behavior is unchanged.
- `checklist` is read-only: it prints the review checklist for the
  record emit would act on, without recording anything; emit itself
  prints DDL or a cleanup list, not the checklist. It takes the
  same `--table` / `--run-id` selection.
  EMITTED means removal instructions were produced, not that
  anything was deleted. `removal-report` shows which
  emitted columns a later scan no longer found (see Removal report). With `--run-id` naming an older run and a store that
  saw a newer run, it renders the read-only checklist with a
  superseded banner instead of refusing; without `--run-id` a
  superseded record still refuses, as does `emit`.

## Removal report

`dataprune removal-report` shows where each recommended column stands,
through removal. It reads the store and never writes to it. Each
column counts once, in one bucket:

| Bucket | Meaning |
|---|---|
| removed | Emitted, then missing from a later scan. The date is the run that first found it missing. |
| emitted, still present | Emitted, and a later scan still found it. |
| emitted, not rescanned | Emitted, and no scan since the emit has seen the table's columns. A dropped table lands here: its scans fail before saving, so DataPrune never records its columns as missing. |
| approved, not emitted | Approved and waiting for `emit`. |
| undecided | Proposed for removal (scan verdict prune, review, or already scheduled), no decision yet. Columns the latest scan kept are not removal recommendations and are left out. |
| held | A live hold protects the column; it reports here in any state before emit, including after `approve --force` or a reopen that leaves an older hold standing. |
| kept | Rejected (snoozed) columns, and lapsed holds awaiting the next scan. |

The column's newest generation sets its bucket, with one exception:
a schema change re-proposes every column in the table (see Schema
changes reset approvals), so dropping one emitted column re-proposes
the others. A fresh re-proposal after an emit counts as emitted,
still present; the row's `state` shows `proposed`.

`--adapter` and `--table` narrow the report; `--since` and `--until`
(YYYY-MM-DD, UTC) keep columns that entered their bucket in that window. A
column whose bucket date the store does not record is left out when
either date is set. The text output prints the bucket counts, the
share of emitted columns removed, and one line per emitted column.
`--json` prints `{"counts": {...}, "rows": [...]}` on stdout, with
the store line on stderr, for dashboards and scripts. `counts` is
keyed by bucket (`removed`, `emitted_present`,
`emitted_not_rescanned`, `approved`, `undecided`, `held`, `kept`), with
every bucket present. A row carries `adapter`, `table`, `column`,
`bucket`, `state` (the newest recommendation's decision state),
`since` (the ISO time the column entered its bucket), `emitted_at`
(the emit standing for the row), and `absent_since_run_id` (the run
that first found the column missing). Rows are sorted by adapter,
table, and column. An unknown value is `null`, never an empty
string: `since` when the store does not record the bucket date,
`emitted_at` when no emit stands for the row, and
`absent_since_run_id` when no absence marker
stands. A missing store exits 2.

DataPrune does not run removals or record who ran one: "removed"
means a later scan no longer found the column.

## Evidence

```bash
dataprune evidence --table synthetic_wide_table --adapter duckdb
dataprune evidence --table synthetic_wide_table --adapter duckdb --column deleted_at
dataprune evidence --table synthetic_wide_table --adapter duckdb --fresh
dataprune evidence --table synthetic_wide_table --adapter duckdb --max-age 7d
```

`evidence` prints evidence cards for one table. By default it reuses
the newest scan's stored evidence: the scan persisted every card in
the store (see [store.md](store.md), Stored evidence), so
`evidence` renders those cards without touching the warehouse. Only the newest record
for the (adapter, table) is ever reused, and only when it is a clean
scan: a crash, halt, data-source failure, version mismatch, or
fingerprint mismatch falls back to a fresh read-only scan with a
one-line stderr note naming the run, instead of showing an older
record. `--fresh` forces a fresh read-only scan. `--max-age`
(default `24h`) also falls back when the newest scan is older than
the limit; `--max-age 0` disables reuse.

Reuse only matches a record whose verdict inputs still match: the
DataPrune version, the adapter, the table, the verdict-affecting
config (usage window, max queries, min age, lineage, breaker
settings, and the other guard settings, with adapter defaults
resolved the same way in both paths), and the adapter options (no
option value is stored, only a hash). It is read-only: the store
is read, never written. Reuse shows the
owner team only, never the live oncall person.
`--store` reads stored evidence and hold decisions from the store
(never written). Decisions made after the scan still apply: a live
hold or rejection flips its card to KEEP, with a warning
when live decisions changed cards. Any other human decision newer
than the scan (approve, reopen, emit, `hold remove`) has no
overlay, so `evidence` falls back to a fresh scan.
Tool-recorded events
(scan proposals, carried decisions, expiry notes) never count; a
decision recorded under any actor name, `system` included, does.
A stored hold that has
expired warns but never un-keeps a column.

The reuse header names the scan's run id, its time, and how long ago
it ran, plus the store read; the same
header goes to stderr, and the provenance repeats after the table.
Exit code: 0 when reusing stored evidence; when `evidence` falls
back to a fresh scan, the scan's exit codes apply (4 for a halt, 1
for a data-source failure or a failed table, 0 for a clean scan;
never 3, since evidence never notifies and never fails persistence).

Limitations: for adapters that declare `option_specs` (Snowflake,
Databricks), the fingerprint covers every non-secret resolved option
from any layer (flag, environment, config block, profile), so a
different account, role, or database scans fresh. Secrets and the
profile name are not hashed, so a rotated password, or another
profile with identical values, still reuses. For adapters without
`option_specs`, only the adapter block and `--adapter-option` values
are hashed. File contents are never hashed (a dbt manifest or
catalog is hashed by path only), so a rebuilt manifest reuses until
a rescan. A column added since the scan is not in the stored
evidence, so `--column` for it falls back to a fresh scan.

## Exit codes

See the exit-code table in the README (`## Exit codes`): 2 when
the command line or config must change, 4 for a
circuit-breaker halt, 1 when valid inputs meet a data,
environment, or state failure, 3 for a notification delivery
failure, 130 when interrupted.

## Notifications

The `notification` config selects how scan results are notified (see
[configuration.md](configuration.md)). Types: `stdout` (default), `slack`,
`gchat`.

- `slack` sends via an incoming webhook, `gchat` sends a Google
  Chat card; both read the URL from the environment variable
  named by `webhook_url_env` (the URL itself never goes in
  the config file). When the variable is unset, a scan that
  would notify fails with a notification config error naming
  the variable (exit 2).
  `gchat_action_url_base` sets the base URL
  for keep-alive action buttons in the card.
- `slack` and `gchat` need the `[notify]` extra (`requests`). Without
  it, a scan that would notify fails with a config error naming the
  extra (exit 2). Install it from a checkout with
  `pip install -e ".[notify]"`.
- With a store, a table notifies only when its scan flags a prunable
  or needs-review column the store has not already flagged (one an
  earlier scan kept counts as new)
  (`notify_on: new_recommendations`, the default), so a weekly or
  daily scan does not repeat the same columns. A halted run always
  notifies; a table with nothing new prints a note instead. Set
  `notify_on: every_scan` to notify on every scan. Without a store, every scan notifies.
  A column whose schema changed, whose table moved, or that comes
  back after being absent is re-proposed without a notification.
  A send that fails (exit 3) is sent again on the table's next scan,
  until it is delivered, even though its columns are no longer new;
  a `--no-notify` scan in between keeps it owed.
- `routes` sends each owner team's columns to its own destination.
  Each route names an `owner_team`, matched case-insensitively
  against the owner team on the evidence cards (a configured owner's
  `(config)` tag is ignored), a `type`, and that type's own settings,
  validated against the type's options model like the top-level
  block:

  ```yaml
  notification:
    type: slack                      # destination for unrouted columns
    webhook_url_env: DATAPRUNE_SLACK_WEBHOOK_URL
    routes:
      - owner_team: analytics
        type: slack
        webhook_url_env: ANALYTICS_SLACK_WEBHOOK_URL
      - owner_team: data-platform
        type: gchat
        webhook_url_env: PLATFORM_GCHAT_WEBHOOK_URL
  ```

  Each routed team gets one message per table with only its own
  prunable and needs-review columns (Slack builds a team-scoped
  message; other types receive the result narrowed to the team's
  columns). Columns of teams without a route, and columns with an
  unknown owner, go to the top-level destination with a line naming
  those teams, so none is dropped. A halted run, or one that flags
  nothing, sends only the whole table to the top-level destination:
  a halt means the scan's evidence is suspect, so no team route hears
  about its columns, not even its needs-review ones. With a store,
  those columns stay owed and go to their teams on the next scan that
  does not halt.
  Every destination is attempted; when any fails, the scan names
  each failure and exits 3, and the next scan sends again only to
  the destinations that failed. A destination none of whose columns
  is new or undelivered is skipped, so one team's new column does
  not resend another team's message. A route with an unknown type, invalid
  settings, or an unset variable fails before the scan starts.
  `default_route` gives every known owner team without a route of
  its own one destination, so teams need not be listed one by one.
  It takes a `type` and that type's settings, validated like a route.
  A team's own route still wins; columns with an unknown owner still
  go to the top-level destination:

  ```yaml
  notification:
    type: slack                      # unknown owners
    webhook_url_env: DATAPRUNE_SLACK_WEBHOOK_URL
    routes:
      - owner_team: analytics        # a team's own route wins
        type: slack
        webhook_url_env: ANALYTICS_SLACK_WEBHOOK_URL
    default_route:                   # every other known team
      type: slack
      webhook_url_env: TEAMS_SLACK_WEBHOOK_URL
  ```

  Each team on the default route still gets its own message, with
  only its own columns. Placeholder owners (`unknown_team`,
  `unknown_oncall`, `n/a`, `none`, `null`, `tbd`, `-`, in any case)
  count as unknown. When the cards spell one team several ways, its
  messages name it by its route's `owner_team`, else by the
  alphabetically first spelling, so column order and which columns
  are flagged never change the name. A notifier type that has no
  destination for a team (for example, a team with no on-call
  rotation) sends that team's columns to the top-level destination
  instead, with a line naming the team.
  Routing is by team only: no person is resolved or messaged. A
  plugin notifier type works as a route type the same way it works
  at the top level. A table's configured `owner_team` is only a
  fallback: when the adapter reports a column's owner, that owner is
  what a route matches. `slack` and `gchat` routes need the
  `[notify]` extra, like the top-level block.
- `--no-notify` skips notifications for that scan. With a store, the
  columns it would have notified about stay owed, so the next scan
  without the flag notifies about them.

Printed commands repeat paths exactly as you gave them, so run them from the directory the original command ran in. A refusal's printed rekey carries the options the run was given; with no `adapter.manifest`, pass `--adapter-option manifest=<path>`.
