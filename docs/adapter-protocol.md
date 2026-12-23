# Adapter protocol (v1)

Core pipeline code reaches adapters only through the adapter
boundary — the stable protocols and options, plus the private
modules that hold the registry, the contract checks and the hook
accessors — never a concrete adapter
(`tests/repo/test_layering.py` enforces this; `cli/app.py` is the
composition root). The command layer under
`src/dataprune/cli/commands/` reaches the store only through the
services bundle (`services/bundle.py`); the shared helpers read
through the narrow protocols in `src/dataprune/cli/protocols`.
An adapter is any class implementing the provider protocols its
backend supports. Full call inventory with caller symbols:
`docs/adapter-inventory.md`.

## Stable imports

These are the imports adapter and notifier authors
may rely on. Everything else is internal and may move without notice.
The keep-alive contract is internal in 0.1.0:
core's hold and adapter views implement it, and it is
not yet a plugin interface. Holds live in
the store; the hold file is the import and export format.
Storage contracts are internal in 0.1.0
too: they are implemented by the SQLite backend and are not yet a
plugin interface.

| Who | Import | Contents |
|---|---|---|
| Adapter authors | `dataprune.adapters.protocols` | source values `Known`, `Unknown`, `Failed`, `SourceValue`, `NOT_REPORTED`, `known_or_unknown`, `failed_from`; hook types `SchemaColumn`, `ColumnReport`, `ProvenAge`, `ColumnAge`, `RecencyCheckpoint`, `ScanContext`, `DdlTarget`, `KeepAliveTag`, `JSONScalar`; errors and version `AdapterError`, `AmbiguousTableError`, `ManifestRequiredError`, `AdapterContractError` (experimental), `ADAPTER_API_VERSION`, `EXPERIMENTAL_HOOKS`; protocols `AdapterProtocol`, `UsageProvider`, `SchemaProvider`, `LineageProvider`, `OwnerProvider`, `KeepAliveCheckProvider`, `KeepAliveProvider`, `CleanupListProvider`, `CleanupListVersionProvider`, `CleanupListCoverageProvider`, `RecencyCheckpointProvider`, `UsageAsOfProvider`, `OwnerContactProvider`, `SchemaWarningsProvider`, `DescribedAdapter`, `KeepAliveLockState`, `OwnerWarningsProvider`, `CliConstructible`, `OptionsConstructible` |
| | `dataprune.adapters` | the `AdapterError` re-export and the registry |
| | `dataprune.adapters.options` | `OptionSpec`, `ConnectionProfile`, `ResolvedOptions`, `ConnectionReport`, `ReportEntry`, `AdapterOptionsError`, `resolve_options` |
| | `dataprune.errors` | `DataPruneError` (experimental), the base of DataPrune's own internal errors |
| Notifiers (a registry, with discovery) | `dataprune.notifiers.protocol` | `BaseNotifier`, `NotifyError`, `NotifyNoTeamDestination`, `NOTIFIER_API_VERSION`, `PipelineResult`, `owner_team_by_column`; notify takes a read-only `PipelineResult`, whose fields and rules are under [The notify contract](#the-notify-contract) |

SQLite is the only storage backend today. The storage protocols exist
so tests can substitute fakes; a storage registry is a post-release item.

## API version

`ADAPTER_API_VERSION` (currently `1`) is the integer version of this
contract. Every adapter class sets `adapter_api_version` to the version it
implements. `register_adapter` refuses a missing or mismatched version, and
entry-point discovery skips such plugins with a warning, so a stale plugin
fails closed instead of running against a contract it was not built for.
Bump the symbol on any breaking change to the stable contract below.
The source-value types are part of that contract, so a change to
their shape or meaning bumps it too, and a stale plugin is refused
rather than misread.
Experimental hooks are the exception: they may change or disappear
in a 0.x minor release without a bump (see Experimental).
Registration also refuses any adapter missing a required method, or
whose required method is not callable or cannot take the documented
call (see `check_adapter_contract`). At scan time the pipeline rejects
a required provider return that is not `list[SchemaColumn]` / `list[ColumnReport]`
(only a `list` counts; tuples and generators fail the table)
and fails that table instead of scanning bad data. Optional methods
below are probed per use; their returns are not validated up front.

Package release numbering is separate from this integer and is decided in
`docs/versioning.md`; this document covers only the contract version.

## Source values

Evidence an adapter returns is a `SourceValue[T]` from
`dataprune.adapters.protocols`: `Known(value)` when the source
answered, `Unknown(reason)` when it has no answer and nothing
failed, or `Failed(error, code=None)` when reading that value
failed. Identity, declarations, diagnostics, display text, and
config stay plain, as each section below states. These types are
part of the stable contract `ADAPTER_API_VERSION` covers (see
[Experimental](#experimental) for the hooks that are not); the
stable stored keys and forms are in
[the store](store.md#stable-stored-forms).

`NOT_REPORTED` is `Unknown("not reported by the adapter")`, the
default for optional fields. `known_or_unknown(value, reason)` is
`Unknown(reason)` only when `value is None`, so `""` stays
`Known("")`; `failed_from(exc, code=None)` carries `str(exc)`.
Match on the three classes; truthiness raises, because it cannot
say which outcome arrived. Dates are `date`, never `datetime`;
reasons and errors are non-blank; a `Failed.code` is `None` or a
non-blank string other than `"ok"` and `"not applicable"`.

A whole-call failure still raises (see Errors below); `Failed` is
for a value the call could not read while the rest succeeded.
`Unknown` generally records no data-source failure, and a
fail-closed guard that needs the value keeps the column. The named
exceptions are below: protection values (keep-alive, cleanup
membership) treat `Unknown` like `Failed`, and non-blocking
consumers record a provider error for either. Where a value has
no failure channel (kind, a usage row's fields, checkpoint and
usage dates, contact), `Failed` reads like `Unknown`, with no
data-source failure.

A raw value where a source value belongs — a bare string, bool,
list, or `None` — is a contract error at that site; where the
site surfaces a message, it is `adapter <name>: <method> returned
<type> for <field>; expected a source value`. The table also
covers a malformed envelope (a blank reason or error, a reserved
code) and an inner value the site checks (a `datetime`, a wrong
type); an inner a site does not check is named in its row:

| Site | Outcome |
|---|---|
| `SchemaColumn.kind` and `data_type`; usage rows and their fields (any row that is not a `ColumnReport`; `[]` stays valid) | The table fails |
| Recency checkpoint: not a `RecencyCheckpoint` (`None` included), or a malformed `columns` outcome, map key or entry, `ColumnAge`, or `max_as_of` | A recency data-source failure; no proof applies |
| Recency checkpoint: `checkpoint_as_of` | The table fails |
| Relation (`get_relation_name`) | A `relation` data-source failure; the spelling probe reads it as unknown. `Known(None)` is the exception: no relation, no failure |
| Usage date (`usage_as_of`) | Read as unknown; it is display and record only |
| Lineage, cleanup membership | A per-column provider error (data-source failure); the column is kept |
| Non-blocking consumers | A per-column provider error (data-source failure); the verdict still rests on the main lineage call |
| Keep-alive fallback | A provider error in the scan guard, and the hold unreadable in protection reads; either way it fails closed, unless a live store decision already holds the column (see `KeepAliveProvider`) |
| Cleanup version | A provider error, warning only; the version is unknown. The `Known` inner is not type-checked |
| Cleanup coverage | Coverage not verified, with a warning; membership is still checked |
| Team (`resolve_owner`) | `unknown (owner lookup failed: <stem>)`, plus the warning. `Known(None)` and a blank `Known` take the config fallback instead |
| Contact (`resolve_owner_contact`) | The team alone. The `Known` inner is not type-checked |

## Required

### `get_all_columns(table: str) -> list[SchemaColumn]` (`SchemaProvider`)

Authoritative column list, with storage kind per column. The pipeline
treats this as ground truth: usage-only names are excluded, schema
columns missing from usage stay with unknown age. Must not raise for
an empty table — return `[]`. Names must be unique by exact match
(names differing only by case are distinct); a duplicate name is a
contract error and fails the table. Each `name` must be a `str`, and
`kind` is a `SourceValue[str]` defaulting to `NOT_REPORTED`; a raw
string or `None`, or a `Known` non-string, is a contract error.
`Known("native")` is stored and `Known("derived")` computed (the
text is stripped and lowercased, so a blank `Known` reads as
unknown, and an unrecognised kind fails closed). `Unknown` and
`Failed` both mean the source did not say — unknown, with no
data-source failure; an unknown kind keeps that column fail-closed.
An adapter with no native/derived distinction declares the
`column_kind` capability false instead of returning a kind per column;
then the column-kind guard allows all, recorded not-applicable.
Without that declaration, an unknown kind keeps its column, with
one warning per table naming the counts: a partial result just
names how many kinds are unknown; an all-unknown result advises
declaring the capability false, or, when the adapter declared it
true, points at the adapter's own warnings instead. There is no
absent provider for kind: kind rides the column list, and an
adapter that cannot distinguish kinds says so explicitly via the
capability declaration. Report `Known(type)` for a non-blank type,
`Unknown(reason)` when the source reports none (NULL, empty or
blank), and `Failed(error)` when the lookup failed, which records
a `schema_types` data-source failure. A blank `Known` reads as
unknown. `Unknown` must be durable: report it only when the source
never has the column's type, so every scan gives the same answer.
A lookup that failed this time, or a fallback listing without
types, is `Failed`, which leaves approvals as they are. An
`Unknown` after a `Known` changes the schema fingerprint and opens
a new generation.

### `get_column_usage(table: str, window_days: int) -> list[ColumnReport]` (`UsageProvider`)

One `ColumnReport` per observed column (fields under
`ColumnReport` contract below). Error semantics: raise on
backend failure — the scan finishes with usage unknown for every
column (the usage guard keeps them, fail closed) and records a
data-source failure (see below). An absent row is unknown usage,
never zero, so `[]` leaves every schema column unknown (the
Snowflake and Databricks unknown-usage gates return it, with a
schema warning); only an explicit `Known(0)` says no usage. Each row must name the scanned table in
`table` and name a column no earlier row named — a duplicate name is a
contract error and fails the table, never a last-row-wins overwrite.
Names are compared by exact match, and each `name` must be a `str`.
`query_count` is a required `SourceValue[int]`: a `Known` count must
be a non-negative integer (a boolean, float, string, or negative
value is a contract error), and `Unknown` or `Failed` is unknown,
never zero and no data-source failure. `created_on`
(`SourceValue[date]`), `data_type` (`SourceValue[str]`), and
`proven_age` (`SourceValue[ProvenAge]`) default to `NOT_REPORTED`;
a `Failed` one reads like `Unknown`. A `Known` `data_type` must be
a `str`. It is deprecated and ignored; report the type on
`SchemaColumn`. `ProvenAge(ge_days, as_of)` carries a lower bound and the
`date` that proved it together: `ge_days` must be a non-bool integer
from 0 to 36500 (100 years in days; a bool or a larger value is a
contract error). Boundary errors
truncate echoed values at about 80 characters with an ellipsis.
A timestamp before 1990-01-01 (epoch 0 and similar placeholders)
reads as unknown age, never proof: adapters map it to `Unknown`
rather than letting it prove a column old.

## Errors: fail with AdapterError

Raise `AdapterError` (import it as `from dataprune.adapters import
AdapterError`, or `from dataprune.adapters.protocols import
AdapterError`) for expected failures: an unknown table, missing
credentials, a backend that cannot be reached — a whole-call
failure raises, while a value one call could not read is `Failed`
(see Source values). A failure in the schema
provider fails the table (the CLI prints the message with no traceback);
any other exception also fails the table, but prints a traceback.
A failure in a provider a guard calls is caught by that
guard (or by the pipeline for usage / column kind / recency
checkpoint): the scan finishes, the affected columns stay kept /
not evaluated, and the failure is recorded as a data-source failure
(see below) so the scan exits 1 with an explanation. Never return
empty data to stand in for a failure, and never `Known` for a value
the source did not answer: an outage must not present live
columns as prunable.

Two `AdapterError` subclasses carry a more specific answer.
`AmbiguousTableError` is for a spelling that matches more than one
table, with the candidate canonical names in `candidates`: core
refuses and asks for the full name instead of guessing.
`ManifestRequiredError` is for an identity hook that needs a
manifest when none is given: a caller that only needs the spelling
set reads it as unclassifiable, and a caller that needs the
canonical name refuses, naming the manifest.

## Data-source failures

When a scan actually calls a source it is configured to use and that
call errors or times out, or returns `Failed` for a value that has
a data-source check — a provider exception, a permission denial,
a timeout, or a store that stays busy past its wait — the failure is
recorded as a `DataSourceFailure` (`check`, `table`, `columns`,
`cause`) on the scan result and the run record. The scan still
finishes; the affected columns stay kept / not evaluated. A scan with
any data-source failure exits 1 with a stderr summary naming the
checks, the tables, the column count, the cause, and how to retry.
A circuit-breaker halt exits 4 and takes precedence over the
data-source exit 1; a failed table or a persistence failure also
exits 1, with the summary still printed.

The record and the summary group failures by (check, table): one
entry per check+table, with `columns` a bounded sample (10), a total
`column_count`, the first `cause`, and a distinct `cause_count`. The
pipeline result carries the ungrouped per-column list — recommendation
writes need every failure column (below).

When the usage call fails, the scan writes NO recommendations for that
table: usage supplies the column types the fingerprint is built
from, so with usage unknown the fingerprint is not the table's, and
writing it would open a bogus generation and reset approvals.
Approvals stand; a clean rescan refreshes.

Not a failure (nothing is recorded): a capability the adapter
declares absent (`declared_capabilities` → the guard reports NOT
APPLICABLE), evidence that is unknown by design (a source that ran
and returned no rows, e.g. a dbt manifest+catalog-only usage source),
a provider that was never wired (no call was made), and a by-design
lineage gap the provider marks `Unknown` (below); the values whose
`Unknown` does record a provider error are named under Source
values.

Guard authors: every entry in a guard's `provider_errors` metadata is
a data-source failure, with one exception — a cleanup-list version
lookup failure is auxiliary (the check ran, the version is just
unknown), so only the primary `is_on_cleanup_list` failure is a
failure. Build the list with
`data_source_failures_from_provider_errors` in
`src/dataprune/core/guards/base.py` and put it in
`GuardResult.metadata["data_source_failures"]`; the pipeline collects
it into the scan result. Guards that do not call a provider (usage,
recency, column kind) do not record it: the pipeline records those
calls' failures in `discover()` itself. A guard that catches a
provider exception must still fail closed (keep the column) — the
failure record is in addition to, never a substitute for, keeping it.
The recommendations step passes every data-source-failure column,
and every other column whose evidence the scan did not prove, as
`no_refresh`, so a failed or unknown check never refreshes an
existing row's verdict (and never revokes an approval); new rows
still record the card verdict.

### Undeterminable: a by-design gap, not a failure

When the configured artifacts cannot determine the answer and NO
call failed, a lineage provider returns `Unknown(reason)`: a dbt
manifest without compiled SQL, a catalog missing an unbuilt child,
a column not in the catalog, a read log that truncates or does not
cover the table, a Databricks table in a Delta share. The lineage
guard keeps the column exactly as for an unavailable backend, but
records NO data-source failure, so the scan still exits 0.
`Failed(error)` — a backend that errored or timed out — stays a
failure. Adapters raise no lineage exceptions: the answer itself
says which case arrived, and only a positive `Unknown` opts a gap
out of the failure signal, so a provider that cannot tell a gap
from an outage returns `Failed` and stays loud. There is no
adapter-name branching: the guard distinguishes by the returned
value alone. A missing client for a configured source is NOT
undeterminable: in production it only comes from a failed client
init, which is a genuine failure and stays loud at the adapter.

A source that ran and returned no rows is `Unknown` when the
empty result means the artifacts cannot answer; it is `Failed`
when the empty result means the source's data is degraded. A cap
or limit that cuts the answer short is `Unknown` when no call
failed. Data the scan cannot trust stays a failure. The exact
rules — what counts as a cap, a degraded source, or untrustworthy
data — depend on the adapter's sources, so each adapter documents
its own alongside its implementation.

## Optional providers

Declare an evidence provider by implementing it; core reads the
members directly. Absent providers degrade; they never read as zero. The pipeline passes
`None` for a missing provider, and each guard handles that explicitly.
A member counts only when present in the instance dict or the class
MRO: `Protocol.register` virtual subclasses, metaclass-provided
members, and `__getattr__`-only members do not count, and a `None`
method disables the capability.

### `get_downstream_consumers(table: str, column: str) -> SourceValue[list[str]]` (`LineageProvider`)

Downstream consumer ids, as `Known` of a `list[str]` or a
`tuple[str]` (a tuple is converted to a list). Anything else inside
`Known` — a `str`, `bytes`, `dict`, `set`, a generator, or a
container with a non-`str` entry — is a provider error: the column
is kept and the failure recorded. Return `Known([])` only when the
source proves no consumers. A by-design gap is `Unknown(reason)`:
the column is kept, with no data-source failure (see Undeterminable
above). A backend that errored or timed out is `Failed(error)`: the
column is kept and a lineage data-source failure recorded — an
outage must never present live columns as prunable. Adapters raise
no lineage exceptions; any other raise is a provider error. The
lineage guard is off by default: disabled reads as NOT EVALUATED
and the column may continue; only an enabled guard
without a provider fails closed (columns are not candidates).
Unknown lineage is never recorded as `[]` (no consumers).
Exception: adapters that declare `lineage_guard_default` (dbt,
Databricks) turn the guard on unless explicitly set. dbt lineage requires
compiled manifests: a child whose only SQL is raw Jinja (no compiled
code) is unresolved — macros expand to column names that never appear
in raw code, so its reads cannot be determined. A Python model
without compiled code is unresolved the same way. In strict mode that
is `Unknown` ("needs compiled SQL — run
`dbt compile`"); manifests from a parse-only run are not enough.

Optional, probed by name: `get_non_blocking_consumers(table, column)
-> SourceValue[list[str]]`, informational-only consumers listed on
the card but never blocking (dbt test nodes). `Known` lists them
(a tuple or set, and non-string entries stringified, are accepted
too; any other inner is a provider error). `Unknown` and `Failed`
alike are a provider error — a data-source failure is recorded,
but the verdict is unchanged: it rests on the main call, so a
column with consumers stays kept and one without still passes.
Absent: none listed.

Optional: `lineage_consumer_label`, a class attribute naming the
consumer kind in the no-consumers reason when usage is
static-lineage-only (the dbt adapter declares `dbt model or
exposure`). Without it the reason names the neutral `downstream
consumer`. A label that is not a non-empty string is rejected at
registration.

### `resolve_owner(table: str, column: str) -> SourceValue[str]` (`OwnerProvider`)

The team artifact (rotation/team/group/org), never an individual.
`Known(team)` is shown as given; `Known(None)`, a blank `Known`,
and `Unknown` all take the config fallback (`<team> (config)`,
else `unknown (not in config)`), as does an absent provider —
the team is never guessed from row data. `Failed`, a raise, a raw
value, or a non-string non-`None` `Known` warns instead of failing
the scan: one warning names the affected columns, the card reads
`unknown (owner lookup failed: <cause>)`, the warning is in the
report and the run record, and notifications show the per-column
team text with its cause. No data-source failure is recorded.

### `is_keep_alive(table: str, column: str) -> SourceValue[bool]` + `get_keep_alive_tags(table, column) -> SourceValue[list]` (`KeepAliveProvider`)

The adapter's keep-alive fallback, read behind the store's holds.
`Known(True)` / `Known(False)` and
`Known(tags)` answer; a non-bool or non-list inside `Known` is a
provider failure. Protection fails closed, so `Unknown` maps like
`Failed`: a provider error, the column kept and a data-source
failure recorded in the scan, the hold unreadable in protection
reads (live-hold exception below). Tags may be plain strings
or structured
(dict / `KeepAliveTag` / attribute objects with the five keys `tag`,
`reason`, `expires_at`, `actor`, `created_at`); tags without expiry
are permanent, expired tags no longer protect. A tag without a `tag`
key still holds. Other keys are not read:
for dict tags the scan
warning names the unrecognized key while the tag still protects its
column; attribute objects cannot be enumerated, so nothing is
reported for them — plugin authors must use these names.
Absent: guard warns and allows all (no recorded intent to
protect). A present provider that raises, or returns `Unknown`,
`Failed`, or a raw value, fails closed instead: the error
propagates as a provider error, so the column is kept and the
guard is marked not evaluated — never swallowed into "no tags".
The exception is a live hold in the store, recorded
independently of the adapter: it answers the boolean without
consulting the adapter, and its tag stands alone when the adapter
tag read fails, so no provider error is recorded then and an
adapter outage cannot discard the decision tag.

A half implementation (`is_keep_alive` without `get_keep_alive_tags`)
is refused at registration: entry-point plugins are skipped with a
warning naming the adapter and the missing method, and direct
registration raises. An unregistered instance is refused when its
keep-alive fallback is wired. Presence is read the way the guard
reads it, on the class at registration and on the wired instance:
a method set on the instance counts there, `None` counts as absent,
and a metaclass-only method does not count. Implement both
keep-alive methods, or neither.

### `is_on_cleanup_list(table: str, column: str) -> SourceValue[bool]` (`CleanupListProvider`) + `get_cleanup_list_version(table, column) -> SourceValue[str]` (`CleanupListVersionProvider`)

Whether the column is already on the cleanup list. Only
`Known(True)` / `Known(False)` decides membership: a non-bool
inside `Known` is a provider failure, and protection fails closed,
so `Unknown` maps like `Failed` — a per-column provider error, a
cleanup-list data-source failure, and the column kept. Absent:
guard is a no-op (with a warning, unless `columns` are given);
nothing is marked on the cleanup list.

The version hook is optional and decides nothing: the guard calls it
only when the provider implements it, and the version only reaches
reason text. `Known(version)` names it (the inner is not
type-checked, so `Known(None)` leaves it unknown), `Unknown`
leaves the version unknown, and `Failed` is a provider error —
warning only,
never a data-source failure, and a confirmed hit stays scheduled.

Scoping: the cleanup list applies per table, never across tables. A
provider's un-scoped list covers only the tables it reports as covered;
table-scoped entries cover their own table, and a table with no entries
reports NOT APPLICABLE with a warning. Providers report coverage through
the experimental `CleanupListCoverageProvider` (see Optional
capabilities). Emit refuses DDL
for records whose removal path is a cleanup list (DDL cannot remove
such a column); the cleanup-list format is that removal path. For
those records, `emit --format cleanup-list` refuses when no list
covers the table. A column in
`cleanup_list_guard.columns` is still blocked on an uncovered table:
the manual list blocks whether or not any cleanup list covers the
table. A covered-table hit — from the provider or the manual list —
yields the `ALREADY_SCHEDULED` verdict (never KEEP, never prunable):
the store does not propose it, and emit lists it only as an
`already scheduled by <source>` comment. A manual hit is scheduled
unless the provider proves the table uncovered (then KEEP); when
coverage isn't provider-confirmed the source reads
`manual list; coverage not verified`. Uncovered-table manual
blocks stay KEEP.

### `get_recency_checkpoint_columns(table, min_age_days) -> RecencyCheckpoint` (`RecencyCheckpointProvider`)

Columns proven present at (latest − min_age_days), as the concrete
`RecencyCheckpoint(columns, checkpoint_as_of=NOT_REPORTED,
max_as_of=NOT_REPORTED)`. The outcome sits on `columns`, a
`SourceValue[Mapping[str, SourceValue[ColumnAge]]]`; the dates are
`SourceValue[date]` reported whatever the outcome (`Unknown` or
`Failed` reads as no date), so a failed checkpoint can still name
the newest date it saw in `max_as_of`. A whole-call failure still
raises, and is a recency data-source failure.

| `columns` | Meaning |
|---|---|
| `Known(map)` | The checkpoint ran; each entry below answers for its column. A refused proof is still `Known`, with no proven column and the refusal as that column's `Unknown` (the guard renders it "age unknown"), unless the column is known too recent. |
| `Unknown(reason)` | The checkpoint does not apply to this table. No data-source failure is recorded. The guard still treats the checkpoint as unavailable, so the columns are kept (or deferred to REVIEW under static-lineage routing), and no proven age applies. |
| `Failed(error, code)` | Data-source failure. The scan records a recency failure with `error` as its cause (`code`, when given, names the failure on the card), no proven age applies, and the scan exits 1. |

Per column in a `Known` map: `Known(ColumnAge(True))` proves age
≥ `min_age_days`; `Known(ColumnAge(False, note))` is too recent,
with the note in the reason when given; `Unknown(reason)` renders
"age unknown", with no data-source failure; `Failed(error)` also
renders age unknown and records a recency data-source failure for
that column. A column absent from the map is too recent, so an
adapter that cannot answer for a column says `Unknown` for it
rather than omitting it. An `Unknown` or `Failed` text may not
start with `too recent: ` — too recent is `Known(ColumnAge(False,
note))`. `ColumnAge.old_enough` is a bool and `note` a string or
`None`. When building the map, a proven column wins: a column the
checkpoint proves present carries `Known(ColumnAge(True))`, never
an unproven reason the same column also carries.

`code` is otherwise free-form: name what went wrong
(`checkpoint_query_failed`, `checkpoint_empty`), never `"ok"` or
`"not applicable"`. Never return a fabricated `Known` map: proven
entries for columns the checkpoint did not see would present
unknown age as proven.

In-tree: Snowflake and Databricks return `Known`, or
`Failed(code="checkpoint_query_failed")` when the age or table
lookup failed. A Snowflake window past ACCESS_HISTORY retention is
a refusal, not a failure: `Known` with the refusal as each
column's `Unknown`. No in-tree adapter returns `Unknown` for the
whole checkpoint.

## Optional capabilities

Capability protocols beyond the evidence providers, plus the
capability and usage-window declarations. Absence degrades as each
entry states; the member rules under Optional providers apply here
too. Experimental capabilities are named in `EXPERIMENTAL_HOOKS`.

### `usage_as_of(table: str) -> SourceValue[date]` (`UsageAsOfProvider`, experimental)

The newest date the usage counts for the table include, as
`Known(date)`; `Unknown` and `Failed` both read as no date. Core
calls it after the table's usage lookup and uses the answer only
for display and the run record, never for a verdict. A raise, a
raw value, or a malformed typed date reads as unknown too; the
recency checkpoint's `max_as_of` still fills an unknown date.
Experimental: this capability may change in a 0.x release.

### `resolve_owner_contact(table: str, column: str) -> SourceValue[str]` (`OwnerContactProvider`, experimental)

Who to reach now for the column's team, such as its current
on-call, for interactive console display only. It must never reach
cards, markdown, notifications, or the run record. `Known(contact)`
shows beside the team (an empty contact, or one that strips to
the team, shows the team alone); `Unknown`, `Failed`, a raw value, or a
failing lookup shows the team alone. Experimental: this capability
may change in a 0.x release.

### `covers_table(table) -> SourceValue[bool]` + `coverage_warning(table) -> str | None` (`CleanupListCoverageProvider`, experimental)

Both methods are required together, so the guard can tell "no list
covers this table" from "column not in the list". A half
implementation is refused at registration: entry-point plugins are
skipped with a warning naming the adapter and the missing method,
and direct registration raises. An unregistered instance wired into
a pipeline is refused when the pipeline is built, before any table
is scanned. Presence is read the way the guard reads it, on the
class at registration and on the wired instance: a method set on
the instance counts there, `None` counts as absent, and a
metaclass-only method does not count. Implement both methods, or
neither; both absent leaves coverage not verified. Only
`Known(True)` / `Known(False)`
decides coverage. `Unknown` and `Failed` alike leave coverage not
verified, with a coverage-check warning naming the reason or error,
as do a raise, a raw value, and a non-bool inside `Known`;
membership is still checked, and no data-source failure is
recorded.
`coverage_warning` stays plain diagnostics: `None`, an empty
string, or a non-string gives the guard's default text; a raise
gives an explicit coverage-not-verified warning.
Experimental: this capability may change in a 0.x release.

### `get_owner_warnings() -> dict[str, str]` (`OwnerWarningsProvider`, experimental)

Owner-config health (load failures, duplicate entries); keys land verbatim
in the pipeline warnings map. Pipeline warnings appear in the report's
Guard Warnings and in the run record; notifications show the per-column
owner text with its cause, not the warning. Experimental: this
capability may change in a 0.x release.

### `get_schema_warnings() -> dict[str, str]` (`SchemaWarningsProvider`)

Warnings gathered during column resolution (populated inside
`get_all_columns` / `get_column_usage`), printed after each table scan.

### `describe() -> dict[str, Any]` (`DescribedAdapter`)

JSON-shaped summary of what the adapter reads. Core never interprets
its keys: the scan prints the lines the adapter's
`scan_source_lines(described)` hook returns (default: none). The dbt
hook renders the manifest path, schema version, node count, and a
missing-catalog warning.

### `get_lock_state() -> tuple[bool, str | None]` (`KeepAliveLockState`)

A provider's lock health as `(degraded, reason)`, for the
keep-alive guard's warning. It's optional: a provider without
it gives no lock warning, never an error. No built-in provider
implements it.

### `from_cli(table_name="")` (`CliConstructible`, classmethod)

Production-default construction; reports partial client failure with
`warnings.warn` so the CLI can surface degradation visibly.

### `from_options(options, table_name="")` (`OptionsConstructible`, classmethod)

Construction from `--adapter-option key=value` pairs. Preferred CLI path
when implemented.
Adapters that declare `option_specs` receive a `ResolvedOptions` and
refuse unknown keys with a did-you-mean hint. Adapters without specs
receive the adapter block overlaid by `--adapter-option` pairs and
should ignore keys they do not use. An adapter without `from_options`
accepts no options (a usage error). One blank rule for option/env
pairs: a blank (empty or whitespace-only) option value means unset,
so it falls through to the paired environment variable, and a blank
env value means unset too. Minimal example:

```python
@classmethod
def from_options(cls, options, table_name=""):
    return cls(
        table_name=table_name,
        manifest_path=options.get("manifest"),
        catalog_path=options.get("catalog"),
    )
```

### Capability declarations (`declared_capabilities`)

An adapter can declare capabilities it lacks, so guards render
NOT APPLICABLE instead of NOT EVALUATED. Set a `declared_capabilities`
mapping on the adapter's own class body or on the instance — values
inherited from a base class are not read:

```python
declared_capabilities = {"column_kind": False, "lineage": False, "cleanup_list": False}
```

Known names: `usage`, `schema`, `column_kind`, `lineage`, `owner`,
`keep_alive`, `cleanup_list`. Unknown names raise. Only an explicitly
assigned attribute counts — core reads it via `vars()`, never `getattr`,
so a duck-typed adapter that happens to respond to the name is not treated
as declaring anything. Declared `False` narrows the probed capability map:
the guard reports NOT APPLICABLE and emit proceeds with a visible warning.
An undeclared or merely unwired capability still reads NOT EVALUATED,
and emit refuses. An explicit `True` states the capability is
present: for `column_kind` an all-unknown result then keeps every
column, and the guard's warning points at the adapter's own
warnings instead of suggesting the capability be declared false.
It is not recorded as a data-source failure, and the exit code is
unchanged. Built-in examples: DuckDB declares
`{"column_kind": False}`; dbt declares `{"column_kind": False,
"cleanup_list": False, "owner": False}`; Snowflake and Databricks
declare `column_kind: True`.

### Usage windows (`supported_usage_windows`)

An adapter may declare the usage windows its usage table serves, as
a class attribute:

```python
supported_usage_windows = {1, 7, 30}
```

Core accepts any window 1..30 in config. At pipeline construction,
the pipeline checks the configured window against the declaration:
a refusal is a config-style error, so the scan fails with one error
and exit 1 before any table and before any record is written.
Absent means core's old `{1, 7, 30}`. A window outside a declared
set is refused with `window_days must be one of [...] (usage table
only has usage_...); got N`. A malformed declaration (not a set of
ints) refuses too, fail-closed. Reads use `vars()`, never
`getattr`, so a duck-typed adapter that happens to respond to the
name is not treated as declaring anything. The window read walks
the MRO, so a subclass inherits its parent's declaration;
`declared_capabilities` stays own-class only (never inherited).
Adapters whose
usage serves any window declare the full range explicitly
(`frozenset(range(1, 31))`): Snowflake and Databricks, whose usage
queries parameterize the lookback, and dbt, whose usage is static
lineage with `window_days` ignored. An adapter serving only a few windows declares just those
`{1, 7, 30}`.

## Scan and record hooks

Hooks core reads from the adapter instance during a scan, including
the facts an adapter attaches to the run record. The registered
instance methods are
`canonical_table`, `table_aliases`,
`scan_stale_table_replacement`, `set_scan_context`,
`usage_review_reason`, `get_artifact_warnings`,
`describe_connection`, `run_record_data`, `get_relation_name`,
`get_non_blocking_consumers`, `usage_as_of`,
`resolve_owner_contact`, `covers_table`, and
`coverage_warning`. Adding a hook never bumps
`ADAPTER_API_VERSION`: hooks are optional, so an adapter that
does not define one keeps the documented default. `covers_table`
and `coverage_warning` must be implemented together: defining only
one is refused at registration, and when a pipeline is built from
an unregistered instance, so their default applies only when both
are absent.

The hooks in this section and under Class-level hooks are not
protocols: core reads them with `getattr`, and absence means the
default in the last column of each probed-by-name table. Each call site reads its hook
directly and owns its failure handling: a failing read records a
data-source failure (or fails closed), and a malformed answer is
never silently converted into a decisive value. For a hook that
feeds a verdict, a guard, or an emit decision, no `adapter_*`
accessor coerces an error into a value or truthiness into a bool:
a malformed answer is a contract error, a recorded failure, or
read as absent (the documented absent behavior). The accessors
that still coerce serve display hooks only:

- `adapter_driver_available`: `bool()` on the hook result, and a
  raising hook reads as `False` (driver missing). Display only:
  the "(driver not installed: ...)" suffix on the list-adapters row.
- `adapter_usage_latency_note`: a non-string or blank answer reads
  as absent. Display only: the scan header and result warnings.
- `adapter_driver_extra`: a non-string or empty answer reads as
  absent. Display only: the list-adapters suffix. The suffix
  renders the requirement as an install command: a requirement
  naming DataPrune itself (`dataprune[<extra>]`) renders the
  checkout form, `pip install -e ".[<extra>]"` from the
  DataPrune checkout, because DataPrune is not on a package
  index; any other name-plus-extras requirement renders `pip
  install "<requirement>"`; anything else is shell-quoted as
  one argument.
- `adapter_scan_source_lines`: a non-list answer reads as absent;
  malformed entries are ignored. Display only: the scan-source
  summary lines.

Direct reads handle a malformed answer by kind: a non-bool answer
to a bool hook reads as unknown (a recorded failure, or a refusal
rather than guessing, per the call site); a non-string or blank
answer to a str hook is a recorded failure or reads as absent, per
the call site; a non-list answer to a list hook is a recorded
failure and fails closed. The evidence hooks here
(`get_relation_name`, `get_non_blocking_consumers`, `usage_as_of`,
`resolve_owner_contact`, `covers_table`) return source values
instead: a raw answer is refused at its site, as the table under
Source values states.

Every call into an adapter or plugin hook goes through the
single wrapper in `dataprune.adapters._accessors` (`call_hook`
and its `_invoke_hook` core). Typed errors — adapter,
API-version, and options errors, and every other error
type DataPrune defines — pass through unchanged, as do expected
signals a call site names as passthrough and foreign errors at
call sites whose existing handler owns the mapping and asks the
wrapper to re-raise them; interrupts and exits are never caught.
Otherwise a foreign raise becomes the typed error its call site
handles (a contract error by default), one line naming the
adapter, the hook, and the original failure, chained from it,
never a traceback. A few hooks still have an `adapter_*`
accessor in the private `dataprune.adapters._accessors` for existing call
sites; a new hook gets an accessor only when it validates the
answer and raises a contract error for a malformed one, never
when it would coerce an error or a malformed answer into a
value. See
`docs/adapter-inventory.md` for callers and per-site failure
handling.

### Hooks probed by name

| Hook | Accessor | Default when absent |
|---|---|---|
| `schema_provider.get_relation_name(table)` | — (direct probe) | No warehouse relation recorded. A declared hook returns `SourceValue[str]`: `Known` of a non-empty string records it (stripped), `Unknown` or `Known(None)` records no relation, and `Failed`, a raw value, a blank or non-string non-`None` `Known`, or a raise is a recorded `relation` data-source failure; the spelling probe reads anything but a non-empty `Known` as unknown. When the hook is absent, emit falls back to the scan table; when it is declared but the run records no relation, DDL refuses rather than guessing the target |
| `usage_provider.usage_is_static_lineage_only()` | — (direct probe) | Classic fail-closed usage handling (no static-lineage REVIEW routing) |
| `usage_provider.usage_review_reason(table)` | — (direct probe) | Survivors stay prunable (no REVIEW routing) |
| `lineage_provider.get_non_blocking_consumers(table, column)` | — (direct probe) | No informational-only consumers listed on the card; see `LineageProvider` for its `SourceValue[list[str]]` answer and error handling |
| `adapter_instance.get_artifact_warnings(table)` | `adapter_artifact_warnings` | Probed only when the adapter is a `SchemaWarningsProvider`; otherwise no artifact warnings merged into the result warnings. A hook that cannot take `(table)` fails registration, and one that returns anything but `dict[str, str]` fails the scan as a contract error; an error raised inside the hook is recorded as the `artifact_warnings_error` result warning |
| `adapter_instance.run_record_data(table)` | `adapter_run_record_data` | No adapter data recorded on the run (`{}`); a hook answering `None` records none either. A foreign raise, or a malformed, secret-bearing, or oversize answer, fails the scan table as a contract error |
| `cleanup_list_provider.cleanup_list_path` (attribute; `config_path` is the fallback name for the scheduled-verdict source label only — the run record reads `cleanup_list_path` alone) | — (direct probe) | No cleanup path recorded on the run record |
| `keep_alive_provider.get_keep_alive_tags(table, column)` | — (direct probe) | No tags fetched; the provider reads as tagless (a provider error still fails closed). An adapter fallback answers `SourceValue[list]`, as under `KeepAliveProvider`; the store's holds keep their internal contract |
| `adapter_instance.canonical_table(table)` | `adapter_canonical_table` | Falls back to the class-level canonicalization helper |
| `adapter_instance.table_aliases(table)` | `adapter_table_aliases` | No alternate spellings; the spelling set is just the canonical table |
| `adapter_instance.scan_stale_table_replacement(table)` | `adapter_scan_stale_table_replacement` | Absent — scan stale checks use the class-level hook with the run options |
| `adapter_instance.usage_latency_note` (attribute) | `adapter_usage_latency_note` | No usage-latency note in the scan header or result warnings |
| `adapter_instance.close()` | `adapter_close` | No cleanup call; the scan ends without closing the adapter. A declared `close()` runs at scan end, with an at-exit backstop; make it idempotent: a close that raises is retried once, and a `__slots__` adapter without `__weakref__` can be closed again in a long-running process (add `__weakref__` so it tracks weakly) |
| `declared_capabilities` (attribute) | — (direct probe) | No explicit declarations; the direct member probe stands |
| `adapter_instance.set_scan_context(context)` | `adapter_set_scan_context` | The resolved scan facts as a `ScanContext` (`tables`, `usage_window_days`, `min_age_days`, `lineage_enabled`, `now`, `today`), once per scan, after config defaults resolve — so the adapter can prefetch or batch reads before the per-table provider calls, which each carry only their own parameter. `tables` holds raw config spellings, not canonicalized: canonicalize with your own rules before comparing against per-call tables. A hook that raises refuses the scan with one line, never a traceback. Default: the adapter learns each value only at its own provider call. |

### Instance-method contracts

| Hook | Contract |
|---|---|
| `canonical_table(table)` (instance method) | `str | None`. The adapter's canonical stored-name form for a table spelling, built from the adapter's loaded state (for dbt, the manifest). `None` means the hook declines: callers fail closed instead of falling back. A non-string, non-`None`, empty or blank answer is a contract error. Default when absent: the class-level canonicalization helper runs instead. These hooks can receive spellings other adapters recorded in a shared hold file. A hook that cannot place one may raise or return None; core reads any failure on a stored spelling as "cannot place" (and another adapter's failure as "not claimed"), never as an error. |
| `table_aliases(table)` (instance method) | `list[str]`. Alternate spellings of the canonical table, without the canonical itself: every spelling that resolves to this node's canonical form. Core uses them for old-spelling detection. `hold rekey` moves a stored hold automatically only when it is a declared alias, or a case or quote variant of the canonical table; any other spelling the canonicalizer accepts needs an explicit `--from`/`--to`. Default: `[]`. A non-list answer, or a non-string entry, is a contract error. |
| `scan_stale_table_replacement(table)` (instance method) | `tuple[bool, str \| None, tuple[str, ...]]`. The `stale_table_replacement` answer from the adapter's loaded state (for dbt, the loaded manifest), so scan stale checks keep working when the run options name no manifest. A two-tuple coerces with no candidates; any other shape is a contract error. Default: absent — scan stale checks use the class-level hook. |
| `describe_connection()` (instance method) | `ConnectionReport \| None`. What the scan names about its connection: the display name, the profile, and the options the adapter used. Normally `resolved.report(extra=…)` plus derived entries such as an inferred auth mode. `ConnectionReport` and `ReportEntry`, the type of a report's `entries`, import from `dataprune.adapters.options`. They belong to this experimental hook, so they may change with it under the [Experimental](#experimental) policy. Default: absent — no connection line. A malformed result prints one warning and no line. |
| `set_scan_context(context)` (instance method) | `None`. The resolved scan facts as a `ScanContext` (`tables`, `usage_window_days`, `min_age_days`, `lineage_enabled`, `now`, `today`), once per scan before the first per-table call, so the adapter can prefetch or batch reads. An adapter that caches evidence across provider calls implements this hook, which core calls once per scan, and resets those caches there and in `close()`, so a reused adapter never serves a previous scan's evidence or replays its failures. `now` and `today` are the scan's clock: adapters must use it and must not read their own. A hook that raises refuses the scan with one line. Default: absent — the adapter learns each value at its own provider call. |
| `usage_review_reason(table)` (instance method) | `str \| None`. Why recorded usage is only partial evidence for this table; a non-blank reason routes survivors to REVIEW when lineage evaluated, else to KEEP. A blank or non-string answer fails closed (survivors kept, warning recorded). Default: `None`. |
| `get_artifact_warnings(table)` (instance method) | `dict[str, str]`. Artifact-derived warnings (key to message) for the scan report and track record. A non-dict answer, or a non-string entry, is a contract error. Default: absent — no artifact warnings. |
| `run_record_data(table)` (instance method) | Experimental. `Mapping[str, JSONScalar] \| None`. The non-secret facts the adapter attaches to this table's run record at scan time, stored as `adapter_data` (for dbt, the absolute manifest path, the manifest's adapter type, and the catalog's exact relation for the table). Core stores the mapping unchanged and never reads its keys; the adapter's offline class hooks read it back from the record they receive, and must refuse when data they need is missing rather than guessing. Values are JSON scalars (`str`, `bool`, an `int` in the signed 64-bit range, a finite `float`, or `None`); a bool is itself, never the int it equals. Non-secret facts only, never credentials: a secret-named key, a `SecretStr` value, or a URL or connection string carrying credentials (a password, even an empty one, in any userinfo: a URL nested in scheme prefixes such as `jdbc:postgresql://user:password@host`, a URL inside another URL, a bare `user:password@host`, or Oracle's `user/password@host` after a scheme prefix such as `jdbc:oracle:thin:`; a secret-named parameter in a URL query or fragment; or a secret-named property in a value shaped like a connection string, meaning a libpq keyword DSN, an ODBC, ADO.NET or Azure string, or JDBC driver properties, recognised by a connection keyword such as `host`, `user`, `server`, `uid`, `endpoint`, `hostname` or `password`, or by a `;` list of two or more pairs that names a secret. Names compare exactly, ignoring case, `-`, `_`, `.` and spaces: `password`, `passwd`, `pwd`, `pw`, `pass`, `passphrase`, `sslpassword`, `secret`, `client_secret`, `secret_key`, `private_key`, `account_key`, `shared_access_key`, `access_key`, `api_key`, `api_token`, `token`, `access_token`, `auth_token`, `id_token`, `refresh_token`, `session_token`, `security_token`, `sas_token`, `credential`, `credentials`, `sas`, `bearer`, `jwt`, or a name ending in `signature`; inside a connection string, also any name ending in `token`. A URL query or fragment also counts `sig`, `key`, `auth` and `x-api-key`, and a query name the secret-named key rule matches. A plain `name=value` string is not scanned; an authority that cannot be read refuses too) is a contract error, as is an integer outside that range, a nested or non-finite value, or an answer past the size caps (8 entries, 64-character keys, 4096-character string values), and the error names no key or value. Typed errors pass through unchanged; a foreign raise is a contract error naming the adapter and the hook. Default: absent or `None` — `{}`. |
| `get_relation_name(table)` (instance method) | `SourceValue[str]`. Warehouse relation for a table: `Known` of a non-empty string, `Unknown` for no relation, `Failed` for a lookup that errored (a `relation` data-source failure; the spelling probe reads it as unknown). Default: absent — no relation recorded. |
| `get_non_blocking_consumers(table, column)` (instance method) | `SourceValue[list[str]]`. Informational-only consumers; `Unknown` and `Failed` are a provider error, and the verdict rests on the main lineage call. Default: absent — none listed. |
| `usage_as_of(table)` (instance method) | `SourceValue[date]`. Newest date usage counts include; `Unknown`, `Failed`, a raw value, or a raise reads as unknown. Default: absent — unknown. |
| `resolve_owner_contact(table, column)` (instance method) | `SourceValue[str]`. Current contact for display; `Unknown`, `Failed`, a raw value, or a raise shows the team alone. Default: absent — team only. |
| `covers_table(table)` (instance method) | `SourceValue[bool]`. Whether the cleanup list has entries for a table. A pair with `coverage_warning`: implement both or neither, since an adapter defining only one is refused at registration, and an unregistered instance when a pipeline is built. Only `Known(True)` / `Known(False)` decides, and anything else leaves coverage not verified. Default: both absent — coverage not verified. |
| `coverage_warning(table)` (instance method) | `str \| None`. Plain diagnostics: warning for an uncovered table. A pair with `covers_table`: implement both or neither, since an adapter defining only one is refused at registration, and an unregistered instance when a pipeline is built. `None`, an empty string, or a non-string answer gives the core text. Default: both absent — coverage not verified. |

### `usage_review_reason(table) -> str | None` (probed by name on the usage provider)

When the provider's recorded counts are only partial evidence for a
table — some reads exist that the counts cannot capture — it returns a
string naming the gap. The pipeline then routes that table's guard
survivors to REVIEW when the lineage guard evaluated, else to KEEP;
UNKNOWN columns (absent from the usage result) stay KEEP. The circuit
breaker never counts routed columns. Each low-usage column's
usage-guard reason gets the string appended, and the usage guard result
carries it as `metadata["review_reason"]`, so the evidence card names
the usage guard as the REVIEW decision. Core calls the hook once per
table, after `get_column_usage` and before the guards, with the
scanned table string. An absent hook, or a hook returning `None`,
keeps the default: survivors stay prunable. A declared but
broken hook — not callable, raising, non-string non-`None`, or
blank — fails closed instead: survivors go to
KEEP, never PRUNE or REVIEW, and the scan records a usage data-source
failure, so it exits 1. It is registered as an instance method
taking `("table",)`, so its signature is validated too.

### Prefetching reads (optional facility)

An adapter may issue its independent warehouse reads concurrently
through the shared helper in `src/dataprune/adapters/prefetch.py`
(`PrefetchQueue`). The helper is adapter-agnostic: stdlib only, no
adapter names, SQL, or driver imports. The adapter owns connections
and supplies the callables; the helper only schedules them.

- `submit(key, fn, *, retain=False)` schedules `fn` in a bounded
  worker pool; a repeat key runs once (exact-key dedupe). `get(key)`
  returns the result or re-raises the worker's exception AT THE
  CONSUMPTION POINT. `contains(key)` reports whether the key is
  currently stored. `discard(keys)` cancels pending work for those
  keys and drops them. `close(wait=True, timeout=None)` cancels
  pending work, clears the store, and is idempotent; with `wait`
  it drains running work (up to `timeout` seconds when given),
  without it returns at once. The queue is a context manager.
- `max_workers` must be at least 2. There is no inline mode:
  callers that offer a kill switch bypass the queue entirely at
  concurrency 1, so serial mode is exactly the serial path with
  no threads and no retained results.
- Keys are supplied by the caller. The recommended key is the exact
  `(SQL text, params)` pair: on a miss the read executes
  synchronously as before, so a miss costs time, never correctness.
  A bound that depends on the current time must be computed once per
  scan and used for both prefetch and consumption, or the two keys
  will never match.
- Workers only execute and fetch. All decisions, gates, and adapter
  caches stay on the caller thread; results are consumed at exactly
  the point where the serial code would execute the statement, in
  the same order. A result behind a gate that fails is never
  consumed; it is dropped. A prefetched error never surfaces early
  and never aborts a scan that would not have needed that read.
  Failures are never retained: `get` evicts a failed entry and
  re-raises, so the next consumer retries, exactly as serial does.
- Memory stays bounded: `get` consumes (pops) its entry unless the
  key was submitted with `retain=True` (for scan-wide keys shared
  across items, e.g. one database's view listing); a finished
  item's unconsumed reads are discarded; `close()` clears
  everything. Prefetch the current item plus at most a small
  lookahead (one table). At scan end or on error, close the queue:
  pending work is cancelled or drained. Workers are daemon
  threads: after `close(wait=False)` they can outlive the adapter
  until their statement ends or the process exits, so close()
  never waits on them — cancel running reads server-side first
  on interrupt paths.
- Workers block SIGINT (POSIX), so the kernel never delivers
  Ctrl-C to a worker; `get()` waits in 0.25 s slices, so a pending
  interrupt is raised promptly even if another thread took the
  signal. Callables must not expect SIGINT; threads and processes
  they start inherit the blocked mask.
- Connection strategy by driver threadsafety is the adapter's call:
  with threadsafety 2 (threads may share a connection, not cursors)
  workers share the connection and each opens its own cursor; with
  threadsafety 1 each worker needs its own connection (sharing one
  is forbidden). Session setup (login, timeouts, role settings)
  must complete before any concurrent read.
- Kill switch: offer a concurrency option whose `1` means fully
  serial with no prefetch, exactly the serial path. (Snowflake's
  is `max_concurrency`; see `docs/snowflake.md`.) Core hands the
  adapter the values prefetch needs before the first per-table call
  via the `set_scan_context(context)` hook above.

## Class-level hooks

Core never compares an adapter name against a hard-coded string
(`tests/repo/test_layering.py` enforces this with an AST check). Instead,
warehouse-specific behavior lives on the adapter **class** as hooks,
looked up through the registry without
instantiating the adapter or opening a connection — so offline paths
such as emit from run records keep working. Every hook here is a
classmethod or class attribute; the registered instance methods are
under Scan and record hooks. Adding a hook never bumps
`ADAPTER_API_VERSION`: hooks are optional, so adapters that do not
define one keep the documented default (see `docs/versioning.md` and
Experimental below).

Hook names are reserved: an adapter class attribute or classmethod with
one of these names is a hook and must match the contracts below. Kinds
and signatures of the registered hooks are validated at
registration (`check_adapter_contract`); a malformed hook fails
closed at call time (see the return-type contracts). Core reads
each hook directly at the call site with `getattr`; the call site
owns failure handling:
a failing probe records a data-source failure (or fails closed),
and a malformed answer is handled by kind at the call site, as
above. The wrapper and accessor rules above apply to these
probes too.

### Class hooks probed by name

| Hook | Accessor | Default when absent |
|---|---|---|
| `adapter_cls.table_aliases_offline(table, options)` (classmethod) | `adapter_table_aliases_offline` | No alternate spellings; a manifest-needing hook raises when none is given |
| `adapter_cls.stale_match_name(table)` (classmethod) | `adapter_stale_match_name` | Absent — stale relevance compares by the last dotted part |
| `adapter_cls.relation_absent(record)` (classmethod) | `adapter_relation_absent` | `False` — a missing relation reads as an unanswered lookup |
| `adapter_cls.offline_source_note(options)` (classmethod) | `adapter_offline_source_note` | Absent — refusals name no default source |
| `adapter_cls.source_generated_at(options)` (classmethod) | `adapter_source_generated_at` | Absent, `None`, malformed or raising — the source time is unknown, and a relation-only stale item gets update advice before its preview mapping |
| `adapter_cls.driver_available` (class) | `adapter_driver_available` | No "(driver not installed: ...)" suffix on the list-adapters row |
| `adapter_cls.driver_extra` (class attribute) | `adapter_driver_extra` | Same; the suffix requires both a callable `driver_available` and a non-empty `driver_extra` |

### Class-level contracts

| Hook | Contract |
|---|---|
| `canonical_table_offline(table, options)` (classmethod) | `str`. The adapter's canonical stored-name form for offline commands; `options` carries `database=`/`schema=` defaults. Offline commands pass the resolved offline values (`{offline_key: value or None}`): a present `None` means no value and no fallback, since resolution already consulted the environment. A missing key falls back to the adapter's environment defaults inside the hook. Default when absent: table unchanged. These hooks can receive spellings other adapters recorded in a shared hold file. A hook that cannot place one may raise or return None; core reads any failure on a stored spelling as "cannot place" (and another adapter's failure as "not claimed"), never as an error. |
| `table_aliases_offline(table, options)` (classmethod) | `list[str]`. Alternate spellings of the canonical table, without the canonical itself, from the manifest in `options`, for offline commands. `hold rekey` moves a stored hold automatically only when it is a declared alias, or a case or quote variant of the canonical table; any other spelling the canonicalizer accepts needs an explicit `--from`/`--to`. Default: `[]`. A manifest-needing hook raises when none is given. A non-list answer, or a non-string entry, is a contract error. |
| `stale_table_replacement(table, options)` (classmethod) | `tuple[bool, str \| None, tuple[str, ...]]`. (is_stale, replacement, candidates) for a table the current manifest no longer contains (renamed or deleted, whatever its project). The replacement is the current canonical spelling for the same table, when exactly one exists; None when there is none or several, with the candidates listed so the caller can ask for an explicit mapping instead of guessing. A two-tuple `(bool, str \| None)` coerces with no candidates. Default: `(False, None, ())` — the adapter never reports stale. A manifest-needing hook raises when none is given. |
| `keep_alive_tag_matcher(options, for_removal)` (classmethod) | Callable or `None`. `options=None` means no defaults (partial keys resolve against the scanned table's own parts); a dict resolves missing database/schema keys from the adapter's environment defaults, unless the dict carries a present `None` for the key (resolved, unset). `hold remove` matches stored keys through it. An adapter without option specs hands its matcher every option. For removal, only exact or fully-qualified owned keys match. The matcher it returns takes `(stored_table, stored_column, table, column)`: a three-argument matcher fails closed and must add the queried column. Default: `None` (exact key matching). |
| `quoted_identifier_refusal(table)` (classmethod) | `str | None`. Why the adapter's quoted-identifier syntax refuses a stored spelling (a misplaced or unterminated quote, or text after a closing quote), or `None` when the syntax parses. Syntax only: existence, defaults, part count and bare-name validation stay with canonicalization, so another adapter's valid quoted key is not refused for its bare characters. Hold readers refuse a key this hook refuses instead of ignoring a hold that can match nothing; a key recorded for another adapter is checked against that adapter's hook and refused only when it could still apply to the table read. A malformed or raising hook fails closed. Default: `None`. |
| `scan_warning_key(warning)` (classmethod) | `str | None`. The key under which scan records this warning in the record's warnings, or `None` to not record it. The adapter classifies its own warnings; core never sniffs warning text. Default: `None`. |
| `scan_source_lines(described)` (classmethod) | `list[tuple[str, str]]`. (text, style) lines describing the adapter source from `describe()`'s dict; core never interprets the dict's keys. Default: `[]`. (The dbt adapter's hook renders its manifest lines from the same dict.) |
| `option_specs` (attribute) | `tuple[OptionSpec, ...]`. Every option the adapter reads: key, environment variables, profile key, and whether it may be set as a flag or in config. Default: `()` — core passes the options through unresolved, and an adapter that defines a tag matcher hands them all to it. |
| `read_connection_profile(name)` (classmethod) | `ConnectionProfile`. The named entry from the platform's native profile file, with values keyed by option key. Reads the file with the platform's rules, with no network and no authentication; a missing profile raises naming the file and the known profile names. Default: absent — naming a profile for an adapter without this hook is refused. |
| `driver_available()` (classmethod) | `bool`. Whether the adapter's optional driver is installed, answered without opening a connection. A raising hook reads as missing. Default: absent — no "(driver not installed: ...)" suffix on the list-adapters row. |
| `driver_extra` (attribute) | `str`. The install requirement that provides the optional driver, such as a package extra. An empty string reads as absent. The list-adapters suffix requires both `driver_available` and a non-empty `driver_extra`. Default: absent — no suffix. |
| `emit_dialect` (attribute) | `str`. SQL dialect for DDL quoting. Default: none — callers use `"duckdb"` for a registered adapter that does not declare one. A dialect never comes from a name map. |
| `emit_header_notes(record)` (classmethod) | `list[str]`. Header notes atop emitted DDL. Default: `[]`. |
| `display_name` (attribute) | `str`. Human-facing name for warnings and messages. Default: the registry name. |
| `lineage_guard_default` (attribute) | `tuple[bool, str | None]`. Whether scans default the lineage guard on for this adapter, and why. Default: `(False, None)`. |
| `lineage_consumer_label` (attribute) | `str`. Consumer-kind label for the static-lineage reason (for dbt, "dbt model or exposure"). Default: "downstream consumer". A blank or non-string value is rejected at registration. |
| `offline_context_evident()` (classmethod) | `bool`. Whether the adapter's offline context (env, credentials) is set. Default: `False`. |
| `emit_refusal(record, fmt, context)` (classmethod) | `str | None`. Refusal for emitting `fmt` (`"ddl"`, `"cleanup-list"`, `"markdown"`) for this record, or `None` to allow. For `"ddl"`, `context` carries the command's resolved offline adapter options, the same options the old-spelling checks use; it is empty for the other formats. Scan-time facts the adapter needs back are on the record, in `adapter_data`. **Any non-`None` result is a refusal** — a bool or other non-string result refuses with a message naming the malformed return, never falls through to the permissive path. Default: `None`. |
| `ddl_target(record, dialect)` (classmethod) | `DdlTarget \| str \| None`. DDL dialect and relation for this record, or `None` for core's default (the record's relation with the `emit_dialect` attribute). `dialect` is the explicit `--dialect`, or `None`. A `DdlTarget(dialect, relation)` names the dialect the DROP lines render in and the relation they alter; the accessor checks the dialect is one sqlglot knows and the relation a non-empty name of at most 3 dotted parts. A `str` refuses with that text. Any other result is a contract error. Core calls it after `emit_refusal` and before the relation and parts checks; the target's relation is the name the DROP lines, the parts check and the table-level refusal text read. `DdlTarget` is a frozen dataclass importing from `dataprune.adapters.protocols`. Default: `None`. |
| `relation_absent(record)` (classmethod) | `bool`. True when the record's table has no warehouse relation by design (an ephemeral dbt model), so the relation lookup counts as answered and a run may open a new generation. A non-bool result is a contract error. Default: `False`. |
| `stale_match_name(table)` (classmethod) | `str`. The name stale relevance compares by for a table spelling: a versioned dbt model ID compares by its model name, never by the version suffix. A non-string result is a contract error. Default: absent — relevance compares by the last dotted part. |
| `offline_source_note(options)` (classmethod) | `str \| None`. Names the default source the offline hooks used (for dbt, `target/manifest.json` in the working directory when no manifest is configured), so a refusal caused by that source says which source was used. Consulted only on a refusal path. Anything other than a string or `None` is a contract error. Default: `None`. |
| `source_generated_at(options)` (classmethod) | `str \| None`. When the generated source the offline hooks resolve to was generated (for dbt, the manifest's `metadata.generated_at` when parseable, else its file mtime as UTC ISO-8601; no manifest is `None`). Core compares it with the newest store-row creation time of a stale table relevant only through its recorded relation: rows created later, or an unknown time, add update advice before the preview mapping, which is never ready-to-run in either direction. Anything other than a string or `None` is a contract error; the relation call sites record that error as unknown, because the item refuses anyway. Default: `None`. |
| `cleanup_snippet_data(record, columns)` (classmethod) | `dict`. Cleanup-snippet payload for the columns the snippet prints; a non-dict result is a contract error and refuses (never the flat fallback). The adapter owns the shape: it keeps any scan-time facts the shape needs in `adapter_data` (through `run_record_data(table)`) and refuses its own unknown or unsafe shapes in `emit_refusal`, which runs first. A list adapter must expose `cleanup_list_path` and this hook: a record that names a cleanup list whose adapter has no hook refuses, since a flat entry applies to every table the list feeds and core never guesses a shape or synthesizes a table-qualified payload. Default: absent — a record that names no cleanup list prints the flat `{"index": [...]}` payload. The snippet format is experimental. |
| `synthetic_data` (attribute) | `bool`. Whether the adapter's data is generated (synthetic demo data) rather than read from a real source. Core labels every surface that acts on it — scan header, evidence cards, emitted DDL, cleanup snippet, and checklist — with the shared synthetic-data note. Default: `False` (real data). A non-bool value is a contract error. |
| `default_tables` (attribute) | `tuple[str, ...]`. Scan targets when the scan names none (`--table` or `tables:` in config). Default: `()` — the scan refuses with a usage error instead of guessing a target. A non-tuple value, or a blank table name, is a contract error. |

Return-type contracts: `emit_refusal` returning a non-string non-`None`
value refuses; `ddl_target` returning anything but `None`, a string, or a
`DdlTarget` with a known dialect and a non-empty relation of at most 3
parts raises a contract error that emit surfaces as a refusal (the CLI
exits 1 and records nothing); `cleanup_snippet_data` returning a non-dict raises a
contract error that emit surfaces as a refusal (the CLI exits 1 and
records nothing); `scan_source_lines` entries must be `(str, str)`
pairs — a malformed entry is ignored; `lineage_guard_default` must be
a `(bool, str | None)` tuple; `emit_dialect` must be a dialect sqlglot
knows (validated at registration, normalized at call time);
`emit_header_notes` must return `list[str]` (or `None` for no notes) —
a malformed result raises a contract error that emit surfaces as a
refusal, never a `TypeError`; `keep_alive_tag_matcher` must return a
callable or `None` (a non-callable result raises instead of silently
degrading to exact matching);
`canonical_table_offline` must return a non-empty `str`, and
`canonical_table` must return a non-empty `str` or `None`:
an empty or blank answer is a contract error, since it
would record runs under `''` and let dedupe merge tables;
`scan_warning_key` must return a `str` or `None` (a malformed
result raises rather than becoming a bogus warnings key). `quoted_identifier_refusal`
must return a non-empty `str` or `None`; a malformed result is a
contract error, and hold readers fail closed on it.

Unknown or unregistered adapters: emit and checklist refuse with a
clear message and exit 1 when the record's adapter class is not
registered, and decisions that reduce protection (approve,
ending a hold) refuse too. Conservative decisions (reject,
reopen) proceed with a visible warning. No hook default may be
more permissive than the old behavior for a record whose
adapter cannot be resolved.
`ADAPTER_API_VERSION` is 1.

Current implementers: DuckDB defines `default_tables`,
`display_name`, `emit_dialect`, `set_scan_context`, and `synthetic_data`, and is the
product default adapter. dbt defines `canonical_table`,
`canonical_table_offline`, `ddl_target`, `display_name`, `emit_dialect`,
`emit_refusal`, `get_artifact_warnings`, `get_non_blocking_consumers`,
`get_relation_name`, `keep_alive_tag_matcher`,
`lineage_consumer_label`, `lineage_guard_default`, `offline_source_note`,
`option_specs`, `relation_absent`, `run_record_data`,
`scan_source_lines`,
`scan_stale_table_replacement`,
`scan_warning_key`, `set_scan_context`, `source_generated_at`,
`stale_match_name`,
`stale_table_replacement`,
`table_aliases`, and `table_aliases_offline`. Snowflake defines `canonical_table`,
`canonical_table_offline`, `describe_connection`, `display_name`,
`driver_available`, `driver_extra`, `emit_dialect`,
`emit_header_notes`, `get_relation_name`, `keep_alive_tag_matcher`,
`offline_context_evident`, `option_specs`,
`quoted_identifier_refusal`, `read_connection_profile`, `scan_warning_key`,
`set_scan_context`, and `usage_review_reason`. Databricks
defines `canonical_table`, `canonical_table_offline`,
`describe_connection`, `display_name`, `driver_available`,
`driver_extra`, `emit_dialect`, `emit_header_notes`, `get_relation_name`,
`keep_alive_tag_matcher`,
`lineage_guard_default`, `offline_context_evident`,
`option_specs`, `quoted_identifier_refusal`, `read_connection_profile`,
`scan_warning_key`, `set_scan_context`, and `usage_review_reason`.

No-adapter offline paths never guess across adapters: without
`--adapter`, a spelling is canonicalized by the first registered
adapter that declares `canonical_table_offline` (for option-driven
canonicalization), and `_prefer_stored_spelling` tries every
registered adapter's hook but only adopts a canonical spelling the
store actually holds.

## Experimental

`EXPERIMENTAL_HOOKS`, exported from `dataprune.adapters.protocols`,
names the hooks and capability protocols in this table. An
experimental hook may change or disappear in any 0.x minor release
without an `ADAPTER_API_VERSION` bump, and each such change gets a
CHANGELOG line. Promoting a hook to stable is a documentation
change, with the set updated to match; after that, changing or
removing it is breaking and bumps `ADAPTER_API_VERSION`.

The stable adapter contract includes the two required methods;
`adapter_api_version`, `option_specs` and `OptionSpec`,
`declared_capabilities`, `display_name`, and
`read_connection_profile`; and the evidence providers for lineage,
recency checkpoint, owner, keep-alive, and the cleanup list,
including the cleanup-list version.

Two error types are experimental imports. `DataPruneError`, from
`dataprune.errors`, is the base of DataPrune's own internal errors:
`register_adapter` refuses an adapter with one, so catch it there
rather than `ValueError`. `AdapterContractError`, from
`dataprune.adapters.protocols`, is the `DataPruneError` raised when
an adapter breaks the hook contract: a required method that is
missing, not callable, or cannot take the documented call, or a
hook result of the wrong shape. Either may change in any 0.x minor
release, with a CHANGELOG line.

The source-value types are stable, not experimental:
`SourceValue`, `Known`, `Unknown`, `Failed` (its reserved codes
included), `NOT_REPORTED`, `known_or_unknown`, `failed_from`,
`SchemaColumn`, `ColumnReport`, `ProvenAge`, `ColumnAge`, and the
concrete `RecencyCheckpoint` (see Source values above). They are
covered by `ADAPTER_API_VERSION`, so a change to their shape or
meaning bumps it and a stale plugin is refused. An experimental
hook may still return them; only the hook may change or disappear
without a bump.

| Hook | Area |
|---|---|
| `UsageAsOfProvider` | Capability protocol |
| `OwnerContactProvider` | Capability protocol |
| `CleanupListCoverageProvider` | Capability protocol |
| `OwnerWarningsProvider` | Capability protocol |
| `run_record_data` | Scan and record |
| `get_relation_name` | Scan and record |
| `get_non_blocking_consumers` | Scan and record |
| `usage_as_of` | Scan and record |
| `resolve_owner_contact` | Scan and record |
| `covers_table` | Scan and record |
| `coverage_warning` | Scan and record |
| `canonical_table` | Table identity |
| `canonical_table_offline` | Table identity |
| `table_aliases` | Table identity |
| `table_aliases_offline` | Table identity |
| `keep_alive_tag_matcher` | Table identity |
| `quoted_identifier_refusal` | Table identity |
| `stale_table_replacement` | Table identity |
| `scan_stale_table_replacement` | Table identity |
| `stale_match_name` | Table identity |
| `offline_context_evident` | Table identity |
| `emit_refusal` | Emit |
| `ddl_target` | Emit |
| `emit_header_notes` | Emit |
| `cleanup_snippet_data` | Emit |
| `emit_dialect` | Emit |
| `relation_absent` | Source |
| `offline_source_note` | Source |
| `source_generated_at` | Source |
| `lineage_guard_default` | Scan defaults |
| `default_tables` | Scan defaults |
| `scan_warning_key` | Display and lifecycle |
| `scan_source_lines` | Display and lifecycle |
| `get_artifact_warnings` | Display and lifecycle |
| `usage_review_reason` | Display and lifecycle |
| `set_scan_context` | Display and lifecycle |
| `lineage_consumer_label` | Display and lifecycle |
| `synthetic_data` | Display and lifecycle |
| `describe_connection` | Display and lifecycle |
| `driver_available` | Installation |
| `driver_extra` | Installation |

## Adapter options and connection profiles

An adapter that declares `option_specs` gets one resolution rule for
every option, in `src/dataprune/adapters/options.py` (`OptionSpec`,
`ConnectionProfile`, `ResolvedOptions`, `resolve_options`):

- **Precedence, per option:** flag (`--adapter-option key=value`) →
  environment (first non-blank of the spec's env vars) → config
  (the `adapter:` block) → profile (the spec's `profile_key`).
  Unset options stay absent; the adapter keeps its own defaults.
  The resolved mapping records where each value came from
  (`origin` / `source`), and `require` builds the missing-value error
  from those records.
- **Blank rule:** a blank (empty or whitespace-only) value at any layer
  means unset, so resolution falls through to the next layer.
- **`connection`:** the spec that names a profile. It resolves first
  (flag → env → config), and the reader runs exactly once per command
  for the named profile. A profile is used only when named — never a
  default the profile file happens to mark. A `connection` spec has no
  `profile_key`, and an adapter that declares one must also define
  `read_connection_profile`.
- **Secrets** (`secret=True`: password, token, client id, client secret)
  come from the environment or a profile only. A secret given as a flag
  or a config key is refused, and secrets never appear in a repr, a
  message, or a fingerprint.
- **Source identity** (`source_identity=True`): options whose resolved
  values identify the warehouse source. The scan digests only those
  values into the record's source digest — raw values are never
  stored or printed, and a secret can never carry the flag. An
  approval binds to the recorded relation plus that digest, so a
  scan against another source starts a new generation. Snowflake
  marks `account`; Databricks marks `server_hostname` and `http_path`.
  Snowflake lowercases `account` and Databricks lowercases
  `server_hostname` before hashing (via
  `source_identity_lowercase`), so a case change alone never resets
  approvals; `http_path` stays case-sensitive.
- **Matcher inputs** (`matcher_input=True`): a non-secret option
  the tag matcher needs as data (an alias file, a manifest).
  Core passes exactly the marked options, resolved, to every tag
  matcher it builds (`hold remove` matches stored keys through
  it). Defaults like `database=`/`schema=` are NOT marked.
  Separately, an offline command accepts the base
  `database=`/`schema=`/`connection=` keys plus the named
  adapter's declared matcher inputs (either spelling) and any
  non-secret option with an `offline_key`, resolved from flag,
  environment, config, and profile; anything else is refused
  instead of silently ignored. Without a named adapter, only
  the base keys apply.
- **Credential steering:** an option that steers credentials elsewhere
  (an account, a workspace hostname) is refused in config
  (`config=False`): config must not redirect credentials.
- **Value types:** strings stay strings; integers from a config or
  profile file become strings. Any other type for a mapped key is
  refused, naming the key and its source. Profile values for keys the
  adapter does not declare are ignored — the native files are shared
  with other tools.
- **The reader contract:** `read_connection_profile(name)` reads the
  platform's native file with the platform's rules, with no network
  and no authentication, and returns a `ConnectionProfile` whose values
  are keyed by option key. A missing profile raises naming the file
  and the known profile names. Drivers receive the resolved values,
  never a profile name: the reader is the only place that touches the
  native file.
- **Registration:** `option_specs` must be a tuple of `OptionSpec`;
  keys are unique and match `[a-z][a-z0-9_]*`, env names match
  `[A-Z][A-Z0-9_]*`, and a secret is not a flag, config, or display
  value. A secret never shows its value in `config show`. Every spec
  carries an explicit `show_value` marking: `True` shows the value
  in `config show`, `False` masks it, and an unmarked spec masks it
  too. Mark `True` only a value that is needed to understand
  behavior and identifies no account, person, host, or credential.
  A malformed declaration fails registration.
- **The connection line:** a scan prints one line right after the
  title, for adapters that implement `describe_connection`:

  ```text
  Connection: Snowflake via profile prod (connections.toml in the Snowflake home directory, named by dataprune.yml) — account=profile user=profile authenticator=externalbrowser(profile) warehouse=SNOWFLAKE_WAREHOUSE role=profile database=dataprune.yml schema=--adapter-option
  Connection: Databricks, no profile — server_hostname=DATABRICKS_SERVER_HOSTNAME http_path=DATABRICKS_HTTP_PATH auth=pat(inferred) token=DATABRICKS_TOKEN
  ```

  Each entry is an option the adapter used, in spec order, as
  `key=origin` — `--adapter-option`, an env var name, the config
  label, `profile`, `default`, or `inferred`. Values never print,
  except for `display_value` options (the auth method only), which
  show as `value(origin)`. An adapter drops the options its active
  mode ignores, and returns `None` when it has no resolved options
  (built directly, not from `from_options`).

## `ColumnReport` contract and invariants

Import it as
`from dataprune.adapters.protocols import ColumnReport`, with the
source-value types from the same module: `ColumnReport(name, table,
query_count, created_on=NOT_REPORTED, data_type=NOT_REPORTED,
proven_age=NOT_REPORTED)`. `name` and `table` are plain identity;
every other field is a source value, and a `Failed` field reads
like `Unknown`, with no data-source failure.

- `query_count`: `SourceValue[int]`, required. `Unknown` or
  `Failed` means unknown, never zero. Unknown never prunes;
  `Known(0)` from an explicit source reading is a genuine prunable
  candidate.
- `created_on`: `SourceValue[date]` — a `date`, never a `datetime`
  or a string. Never fabricate a date to fill a gap; use
  `proven_age` for lower bounds, rendered as `>=N`, never as an
  exact age.
- `proven_age`: `SourceValue[ProvenAge]`, where
  `ProvenAge(ge_days, as_of)` pairs a non-bool integer bound from
  0 to 36500 with the `date` that proved it; the two never arrive
  apart.
- `data_type`: deprecated and ignored; report the type on `SchemaColumn`.
- No kind or team rides the row: kind is `SchemaColumn.kind`
  (`Unknown` means the source did not say — unknown, not native;
  unrecognised kinds fail closed), and the team comes from
  `resolve_owner` (a team artifact, never an individual; a live
  person must never be stored).
- Lineage unknown is `Unknown`, and a lineage outage `Failed`;
  neither is ever `Known([])`.

## Third-party adapters

Ship the adapter as its own distribution and register the class under the
`dataprune.adapters` entry-point group:

```toml
[project.entry-points."dataprune.adapters"]
mywarehouse = "my_plugin.module:MyAdapter"
```

Rules: the value is `module:Class`, the class sets `adapter_api_version`,
and the name must not collide with a built-in name. Reserved names:
`duckdb`, `dbt`, `snowflake`, `databricks`.
`dataprune scan --adapter mywarehouse --table orders`
and `list-adapters` pick plugins up automatically.

## Third-party notifiers

Implement `BaseNotifier`: `notify(result)` returns the text for the
CLI to print and raises `NotifyError` on failure. Ship the
notifier as its own distribution under the `dataprune.notifiers`
entry-point group:

```toml
[project.entry-points."dataprune.notifiers"]
mylogger = "my_plugin.module:file_pair"
```

Rules: the value is `module:factory`, where the factory takes the
type's validated settings model plus the configured type spelling
and returns a `BaseNotifier`. The factory sets
`notifier_api_version = NOTIFIER_API_VERSION`, mirroring the adapter
version: a factory that does not declare the current version is
refused at registration with a warning, never a crash. `notify`
receives the scan's `PipelineResult`, read-only: a notifier must
not mutate it. To declare settings, expose a
`(factory, options_model)` pair as the entry-point value. Only
entry points may claim names. Registration through private APIs
isn't supported, and its behavior isn't guaranteed. The
`notification:` block holds `type` plus
the type's settings, each validated against the registered model;
unknown keys are rejected unless the model sets `extra="allow"`.
The name must not collide with a built-in name (`stdout`, `slack`,
`gchat`); a colliding entry point is skipped with a warning, and
an entry point that fails to load (or does not resolve to a
callable factory or a pair) is skipped with a warning, never a
crash. The CLI imports notifier plugins when it starts, on every
subcommand, so a slow-importing plugin slows every command.
`get_notifier` discovers entry points on first call; call
`register_discovered_notifiers()` for explicit discovery.

Minimal example: the path comes from the notifier's own settings.

```python
from pydantic import BaseModel, ConfigDict, Field

from dataprune.notifiers.protocol import NOTIFIER_API_VERSION, BaseNotifier, PipelineResult


class FileNotifierOptions(BaseModel):
    """Settings for the file notifier."""

    model_config = ConfigDict(extra="forbid")

    path: str = Field(description="File the notification is appended to")


class FileNotifier(BaseNotifier):
    def __init__(self, path: str):
        self.path = path

    def notify(self, result: PipelineResult) -> str:
        text = f"scan of {result.table}: {len(result.prunable)} prunable\n"
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(text)
        return ""


def file_factory(options: FileNotifierOptions, type_name: str) -> BaseNotifier:
    return FileNotifier(options.path)


file_factory.notifier_api_version = NOTIFIER_API_VERSION

file_pair = (file_factory, FileNotifierOptions)
```

### The notify contract

`notify` receives a `PipelineResult`; import it from
`dataprune.notifiers.protocol`, never from `dataprune.core`. The
contract is the fields and rules below, and core checks the rules
before every send, built-in or plugin: a result that breaks one is
refused with `NotifyError` naming the rule before anything goes out,
and the scan exits 3. A breaking
change to a field or rule bumps `NOTIFIER_API_VERSION`. Other
`PipelineResult` fields, and `summary()`, are experimental: they may
change or disappear in any 0.x minor release without a bump.

Fields:

| Field | Type | Meaning |
|---|---|---|
| `table` | `str`, not blank | Table that was scanned |
| `total_columns` | `int`, at least 0 | Columns in the table |
| `prunable` | `list[str]` | Columns recommended for removal |
| `needs_review` | `list[str]` | Columns routed to human review |
| `kept` | `list[str]` | Columns kept |
| `already_scheduled` | `list[str]` | Columns already scheduled for removal |
| `halted` | `bool` | Whether the circuit breaker halted the run |
| `halt_reason` | `str` or None | Why the run halted |

Owner teams come from `owner_team_by_column(result)`: a
`dict[str, str | None]` from column name to owner team, matched the way
`notification.routes` matches teams. None, or no entry, means the owner
is unknown; it never names a person.

With `notification.routes` or `notification.default_route`, a routed
send gets `prunable` and `needs_review` narrowed to that team's
columns; the other fields describe the whole table. Core makes a
team's send through `notify_team(result, team)`, whose default calls
`notify`; override it to use the team. `team` is its route's
`owner_team`, else the alphabetically first spelling of it on the
table's evidence cards, without the `(config)` tag. A spelling that
appears on a later scan can change it, so key any state a plugin keeps
on `team.casefold()`. Columns with an unknown owner go to the top-level
destination's `notify`, and a halted run never reaches a route, so
`notify_team` never sees `halted` set.

Checked before each send:

- Column names are non-empty strings (a whitespace-only name is allowed;
  each channel escapes names), and no column is in two of
  `prunable`, `needs_review`, `kept` and `already_scheduled`.
- `total_columns` is at least the number of columns in those lists.
- `halted` is True exactly when `halt_reason` is set, and a halted run
  has an empty `prunable`: its would-be prunable columns are in `kept`.

After each send, core adds a trailing newline when the returned text
lacks one, and prints a note in place of a return value that is not
text. The message has already gone out, so neither fails the send.
`notify` gets a copy of the result, so nothing it changes reaches the
run record, and its own copy of the four column lists, so it cannot
change what another send sees. The table's sends share the other
fields: treat the result as read-only.

`tests/notifiers/test_notifier_contract.py` runs every in-tree notifier
through these checks, and CI fails for an in-tree notifier without a
case. A notifier plugin in this repository adds its own case file that
calls `check_case`.

A `notify_team` send that has no destination for its team, such as a
team with no on-call rotation, raises `NotifyNoTeamDestination`. Core then sends that team's columns to the
top-level destination, with a line naming the team, instead of counting
a failure. Raised anywhere else, including by the top-level destination,
it is an ordinary `NotifyError`. A lookup that failed, rather than found
nothing, raises `NotifyError`, so the send is retried on the next scan.

The contract cannot check how a notifier writes text into its own
channel. Table, column and team names and `halt_reason` are
warehouse-derived and unescaped; escape them once for your channel, as
described in [output-safety.md](output-safety.md).

## Public surface

The stable imports are the table above, and hook stability is
decided under Experimental. Everything else under
`dataprune.adapters` is internal and may move without notice: the
accessors core calls, the registry helpers, and the contract checks
live in private modules, so an adapter imports none of them. The
shared adapter contract suite,
`tests/adapters/test_adapter_contract.py`, runs the same boundary
checks against every registered adapter. A conformance kit for
third-party adapters is a post-release item.
