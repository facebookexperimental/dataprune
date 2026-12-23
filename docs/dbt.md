# dbt adapter

The dbt adapter reads a project's artifacts as static lineage: the
node graph and compiled SQL in `manifest.json`, grounded by the real
warehouse schema in `catalog.json` when one sits beside the manifest.
Registered under the `dbt` entry point. Generate both artifacts with
`dbt docs generate`, after `dbt compile`: lineage needs compiled SQL.

The manifest resolves from the `manifest` option, else
`<project_dir>/target/manifest.json` for the `adapter.project_dir`
setting (or `--adapter-option project_dir=DIR`), else
`target/manifest.json` under the working directory. Manifest
schema versions v10, v11, and v12 are supported (dbt 1.6 and
newer).

## Usage and age

dbt artifacts are a snapshot, not a query log, so usage is unknown:
every `ColumnReport` carries
`query_count=Unknown("dbt artifacts record no query usage")`, never
`Known(0)`. A column is never proven unused by dbt evidence alone;
static lineage routes it to REVIEW, where a person decides. dbt
records no column creation date, so `created_on` stays
`NOT_REPORTED`. A usable catalog table-modification timestamp
counts only as `proven_age=Known(ProvenAge(...))`, a lower bound
on age ("at least N days"), never as a fabricated creation date.
A stamp with an offset, `Z` or `UTC` counts from that instant,
or, for a date, from the end of that day in UTC; a stamp without
one counts as if it were written at UTC-12, the latest it could
be, and a date-only value from the end of that day at UTC-12. The
latest of the catalog's modification stats is used, an unreadable
one leaves the age unknown, and the column is never proven older
than the time actually elapsed, whatever time zone wrote it.

Without `catalog.json`, only documented columns are scanned. With
one, the catalog is the authority on which columns exist, and a
model the catalog does not cover leaves lineage through it unknown:
its parent's columns are kept. Column types come from `catalog.json`
when the scan has one, otherwise from the manifest's documented
`data_type`. A column the source reports no type for is untyped, and
a manifest type never fills in a blank catalog type. A type that
isn't text is a failed type lookup: a `schema_types` data-source
failure that leaves approvals as they are until the artifact is
regenerated.

Ephemeral models and analyses are never built in the warehouse, so
`get_relation_name` returns `Unknown` for them, not a relation.
DDL emit refuses for them instead of naming a table dbt never
built. A scan records the absolute path of the manifest it used on the run, without following
symlinks, so a rotated `target` link points at the current build.
For a node-ID run that carries a relation and no never-built
marker — one written before that marker existed, or one whose
model may have switched since — every present manifest must
confirm a built model: the one named in the config
(`adapter.manifest` or `adapter.project_dir`), the one the scan
recorded, and `target/manifest.json` in the working directory,
with one file under several spellings read once. The configured
and recorded manifests always count, whatever project they now
name — the recorded one is the model's own project by definition,
even after a project rename, and the configured one was named
explicitly. The working directory's manifest counts only when it
is from the model's own dbt project: its project name is the
node's package, or it holds any node of that package. Another
project's working-directory manifest, such as a neighbour's
`target/` in a monorepo, neither confirms nor refuses. Any
checked manifest lacking the node, or marking it never built,
refuses, and the missing-node refusal names which manifest it
was. Every checked manifest must also give the relation the scan
recorded: after an alias, schema, or database change, emit
refuses and names both relations, since the recorded relation
may now be another model's table. Re-scan the table, then approve
its columns again: the re-scan resets approvals made for the old
relation. A manifest that gives no relation refuses until it is
regenerated with relation info. A configured or
working-directory manifest built for another dbt target (a dev
build, for example) refuses the same way, and a re-scan cannot
fix that. The working directory's manifest is always checked, so
first emit from a directory without the other target's manifest;
only then does pointing `adapter.manifest` at a build of the
target the scan used help. A missing recorded manifest is unavailable rather than a refusal, so a
fresh checkout's working-directory manifest can confirm instead;
a configured manifest that is missing refuses, because it was
named explicitly, and any present but unreadable manifest
refuses. With no checked manifest available, DDL refuses too,
naming the working directory's manifest when it is the only one
available and belongs to another project: the record alone
cannot show that dbt builds the table. The refusals name the
remedy: re-scan the table with this version from the project
directory (under its current name, when the model may have been
renamed or removed), regenerate an unreadable manifest, set
`adapter.manifest` in the config to the current manifest, or
emit from the dbt project directory. A model switched to
ephemeral is caught once any checked manifest is regenerated.
Scanning with `--adapter-option manifest=PATH` and then emitting
from another directory keeps working through the recorded path
when that directory's manifest, if it has one from the same
project, also confirms the model. Analysis records refuse from
their node id alone.

## DDL dialect and names

DDL renders in the warehouse's dialect and names the table as
the warehouse stores it: the catalog's exact names when the scan
recorded a catalog-exact relation, else the manifest's names where
the recorded warehouse's rules make them exact. Whether the
manifest's names are exact is decided by the recorded warehouse,
never by the dialect the DDL renders in: an explicit `--dialect`
only chooses quoting and rendering, so it never makes a folding
warehouse's names safe. A scan records the manifest's
`metadata.adapter_type` (lowercased); the catalog's exact relation
when the catalog entry's `metadata` database, schema and name match
the manifest triple: case-insensitively, or exactly on ClickHouse
and BigQuery, whose names are case-sensitive, so a catalog entry
that differs only in letter case names another table; and why there
is no exact relation otherwise (`no_catalog`, or `catalog_mismatch`
when the loaded catalog's entry is missing or names another table).
For an adapter without databases (ClickHouse), the exact relation
is schema and name: the database matches when both the manifest
and the catalog have none.
`relation_name` stays the manifest triple: it is the place key for
approvals and matching, while only the DDL reads the exact
spelling. An explicit `--dialect` supplies the dialect when the
record has none, and overrides a recorded type.

Without a catalog-exact relation, DDL proceeds only where the
warehouse's rules make the manifest's names exact; otherwise it
refuses, stating its reason: no catalog, a catalog from another
build or target, or a run recorded by an earlier version.

| dbt `adapter_type` | DDL dialect | Without a catalog-exact relation |
|---|---|---|
| `snowflake` | `snowflake` | refuses: unquoted names fold to upper case, and the columns' case is unknown |
| `postgres` | `postgres` | refuses: unquoted names fold to lower case |
| `redshift` | `redshift` | refuses: names fold to lower case |
| `clickhouse` | `clickhouse` | refuses: names are case-sensitive |
| `bigquery` | `bigquery` | proceeds: no folding, and column names are case-insensitive |
| `databricks`, `spark` | `databricks`, `spark` | proceeds: identifiers are case-insensitive |
| `duckdb` | `duckdb` | proceeds: case-insensitive |
| `trino`, `athena` | `trino`, `athena` | proceeds: case-insensitive |
| `sqlserver`, `fabric`, `synapse` | `tsql` | proceeds: the default collation is case-insensitive |
| any other | — | refuses: no known naming rule; pass `--dialect` for the dialect |

## Lineage attribution

Lineage answers one question per column: which downstream models,
tests, and exposures read it. In a scan the blocking call returns
`Known` consumers, `Unknown` for a gap in the artifacts, or
`Failed` when the table cannot be resolved; the non-blocking call
returns the dbt tests the same way. A child reads a column when
it names the column, carries a column of the same name, or reads the parent
in a form that cannot be attributed to named columns. Unattributed
reads keep every parent column:

- A star expansion reads every column of the source it expands,
  wherever the star sits: `select *`, `o.*`, a star inside a
  function call or expression (`hash(*)`, `object_construct(*)`),
  a star in a subquery or CTE, and stars after `TOP`, `ALL`,
  `DISTINCT ON`, hints, or comments. `count(*)` reads no column.
  Multiplication (`amount * 2`) reads only the named columns. A
  qualified star attributes only through an alias bound to its
  source by `FROM` or `JOIN`; any other qualifier — a CTE name, a
  bare source name, an unbound alias — keeps the parent's
  columns. Simple star forms count even inside comments and
  strings, because matching is textual. A star with an exclusion
  list (`* EXCEPT (...)`) cannot be determined: lineage is
  `Unknown` and fails closed instead of guessing which columns
  survive the exclusion.
- An implicit read reads every column: a `NATURAL JOIN`,
  including `SEMI` and `ANTI`; a `PIVOT` or `UNPIVOT`, and
  DuckDB `PIVOT_WIDER`/`PIVOT_LONGER`; a DuckDB `COLUMNS(...)`
  selection; positional `$N` and `#N` references (a `#` after an
  operand is an operator; an operator keyword such as `GLOB`,
  `SIMILAR TO` or `AT TIME ZONE` is not an operand, and a `#`
  inside quotes or brackets, as in a DuckDB list `[…]`, always
  starts a positional reference); a table-alias column list
  (`orders as o (oid, cid2)`); and whole-relation reads with no
  column list: `TABLE`, `SUMMARIZE`, `DESCRIBE` or `SHOW` of
  the relation, wherever they appear, and a FROM-first query
  without a select list (also in subqueries, CTEs, after set
  operators, after an `INSERT INTO <table>` prefix (with `AS`,
  `BY NAME`/`BY POSITION` or a column list), after an `EXPLAIN`
  prefix, after `AS TABLE` in a macro, and in pipe syntax). Each
  can read a column without naming it. A `SUMMARIZE`, `DESCRIBE`
  or `SHOW` word inside a select list is a column name, so
  `select id, show from orders` reads `id` and `show` only. A
  `SUMMARIZE`, `DESCRIBE` or `SHOW` word in a select list, and `#`
  after a closing parenthesis, are judged only when the SQL's
  parentheses balance; otherwise they count as reads. A FROM-first
  query with a select list attributes to the columns it names;
  when the SQL's parentheses can't be matched, a FROM-first query
  counts as a whole read whatever its select list; one that starts
  right after a closing parenthesis (after a CTE list, an `INSERT`
  column list or `EXPLAIN` options) is recognized only when the
  parentheses before it pair up correctly. A keyword written as a
  quoted identifier is a name
  and forms none of these; when the SQL's quoting can't be read,
  every form counts, quoted or not.
- A whole-row read reads every column: a source alias used as a
  value (`to_json(o)`, a bare `o` in the select list, a cast of
  `o`), including an alias bound in a comma join. A qualified
  read (`o.amount`) attributes to that column. Whole-row
  detection reads compiled code when the child has any, so an
  alias bound through a raw `ref()` still attributes to named
  columns.
- A Python child reads every column: its reads are not SQL, so
  lineage never attributes them to named columns. Without
  compiled code it also cannot be determined, like a raw-Jinja
  child.
- A child whose reads cannot be determined makes lineage
  `Unknown` in a scan: a model whose only SQL is raw Jinja, a
  Python model without compiled code, a model with no SQL in the manifest, or a model
  missing from `catalog.json`. Scans always run strict, so the
  column is kept as not evaluated. (`strict_lineage` is a
  constructor argument for library callers, not a dbt option;
  with it off, such a child counts as a consumer with
  a warning. Either way the column is kept.) Quoting never makes
  a child's reads undetermined: classification reads the SQL two
  ways — with `//` and `#` as line comments, and without — and
  unions the reads either way finds. A part neither reading can
  strip (a dollar-quoted body, an unterminated string, a
  backslash-escaped quote) falls back to its unstripped text, so
  stars inside strings and comments still count. Run
  `dbt compile` and `dbt docs generate` so the artifacts can
  answer.

Exposures, metrics, and semantic models consume every column of
their parents: the artifacts never say which columns they read.
dbt tests never block a removal; a test that names the column is
listed as information only.

## Holds and stale spellings

Stale-hold checks compare hold keys against the manifest only
for spellings a dbt hold can name: `model`, `seed`, `snapshot`,
and `analysis` node IDs with three parts, versioned `model`
IDs whose fourth part is `v<version>` (a dotted version such
as `v1.5` adds parts), and `source` IDs with four parts. A
versioned hold compares by model name: a hold under a removed
version refuses scans of that model, not of unrelated models
that share the version suffix. Any other spelling — another
adapter's key from a shared hold file, for example — never counts
as a stale dbt node.

A holdable spelling whose package part is not a package in the
manifest is still stale, so a hold left behind by a project
rename is caught, but it is never moved automatically. It may
belong to another adapter or another dbt project, so
`hold rekey` lists it with that caveat and prints its
explicit `--from`/`--to` mapping commented out. The
mapping is not ready to run: uncomment it only if the key is
yours. When the scan finds a stale hold for another table,
its stale-decision warning prints `dataprune hold rekey
--adapter <adapter> --from <old table> --to <current
table>`, with placeholders, not the explicit mapping. The
scan of a dbt model the key could belong to (same
name or alias) refuses until the key is mapped, if it is
yours. Columns several adapters hold
need `--adapter` on
`hold add`. Without it the store must hold the column under
exactly one adapter: several reads as ambiguous and the add
refuses with `column <column> in table <table> has
recommendations under multiple adapters: <a>, <b> — pass
--adapter to disambiguate`, while a config that types an
adapter pins it as the tie-breaker. A dbt node ID that
Databricks also reads as
a `catalog.schema.table` (the usual lower-case three-part
form, e.g. `model.demo.orders`) needs `--adapter dbt` when
both hold recommendations for the column.
Versioned, four-part `source.` and mixed-case node IDs are
claimed by dbt alone and add as before. Hand-written entries
for keys several adapters claim should include `"adapter"`.
`hold add --adapter databricks` records the adapter, and
only a registered adapter name counts.
When no manifest is
configured, offline refusals caused by the manifest name the
`target/manifest.json` that was used.

During a scan, stale checks answer from the loaded manifest.
Offline commands resolve the manifest from the config, or the
same `target/manifest.json` default when the config names
none, so a defaulted manifest protects holds the same way in
both.

A hold follows a renamed model by its name, by its alias, or
through the relation the store recorded for the old node ID:
a model renamed to a new name with the same warehouse
relation keeps its holds. Scan, approve, emit and checklist
refuse, since the table-scoped rekey does not find it. A hold
related only through a recorded relation never gets a
ready-to-run mapping, in either direction: the refusal prints
the explicit `--from`/`--to` mapping only as a `--dry-run`
preview, and asks to confirm the new name is the current name in
your project's manifest before running the same command without
`--dry-run`. When the store recorded the stale ID after this
checkout's manifest was generated, or the order is unknown, it
also says the manifest may be outdated and to update or
regenerate it before confirming. Clock skew between machines
changes only that advice; both refuse.
