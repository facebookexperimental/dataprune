# Databricks adapter

Inventory comes from `system.information_schema`. Usage is gated (see
below); lineage reads Unity Catalog lineage events and same-catalog
views. Recency proves column age from `LAST_ALTERED` (see Recency).
Registered under the `databricks` entry point.

From a checkout, install the drivers with `pip install -e ".[databricks]"`
(the package is not published to PyPI yet; pinned to
`databricks-sql-connector>=4.9,<5` and `databricks-sdk>=0.165,<1`).
Without the drivers, `list-adapters` shows the adapter with a
"(driver not installed)" suffix and scans fail at connect.

Only allowlisted statements run: session setup (`SET STATEMENT_TIMEOUT`)
plus the inventory reads, the usage-gate reads, and the lineage reads.
The adapter never deletes anything.

## Usage gates

`get_column_usage` returns no rows (`[]`), so usage is UNKNOWN for
every column, unless the table passes every gate below, in order. A
gate failure keeps the columns; a query failure (permission, missing
schema, timeout) raises instead, with a remedy.

1. **Table type.** Only MANAGED Delta tables pass. EXTERNAL tables can
   have readers outside Unity Catalog, FOREIGN tables are federated,
   shallow clones reference the source's files, and non-Delta tables
   have no lineage at all.
2. **Shares.** The scan principal must hold USE SHARE on the metastore,
   or share membership is unverifiable. A table in any share, directly
   or through its schema, reads UNKNOWN: readers outside Unity Catalog
   are not recorded.
3. **Coverage.** Lineage coverage (the earliest `system.access`
   lineage event) must predate the usage window, or a never-read table
   is indistinguishable from a latency gap.

The preflight runs once per scan, before the gates: the coverage query
doubles as the `system.access` access probe, and the share proof is
cached. Grants for the scan principal: USE CATALOG on `system`;
USE SCHEMA + SELECT on `system.access`; USE SHARE on the metastore;
BROWSE on scanned catalogs; CAN USE on the warehouse.

The `USE SHARE` grant must be explicit, even for a metastore admin:
the proof query counts only `USE SHARE` rows in
`system.information_schema.metastore_privileges` granted to the scan
principal or to an account group it belongs to. Admin rights — held
directly or through a group — do not substitute for the grant: only
a `USE SHARE` grant row counts. A metastore admin scanning as itself
still needs `GRANT USE SHARE ON METASTORE TO <principal>`. Without a
visible grant, the share-membership check fails closed: usage reads
UNKNOWN (all columns kept), and lineage returns `Failed` ("No USE
SHARE grant is visible for the scan principal…", exit 1).

## Usage counts

A table with usable counts gets one `ColumnReport` per column,
its `query_count` `Known`: distinct lineage events per column over
the window, matched after casefolding (summed across spellings,
including the leading component of a nested path). A column with no
lineage rows reads `Known(0)`. A lineage name that matches a
stored column only under a looser key (normalization or
per-character case) makes the whole table UNKNOWN, as does any read
event with no column rows or a window with no read events at all.

Counts are projection reads only: lineage records columns that flow
into a query's output or target, not columns used only in filters, join
keys, `MERGE ... ON` conditions, or unused CTE columns. A zero count
therefore means "no recorded projection reads", not "unused": low-usage
columns route to REVIEW, never PRUNE. Usage is complete up to ~1 h ago.

## Column kinds

Column kinds follow the table type and format. Delta `MANAGED` and
`EXTERNAL` tables report `Known("native")` (their columns store
data); materialized views and streaming tables report
`Known("derived")`. Views and tables in the legacy Hive
metastore (`hive_metastore`) are refused outright: the scan fails
that table with an error naming the reason, before any kind is
read. Any other table type or format reports `Unknown` with the type and format as its reason: the
column-kind guard keeps every column, and the scan warns with
the table type and format that has no known storage kind.

## Connection

Options resolve flag → environment → config block (the `adapter:`
block in `dataprune.yml`) → connection profile. A failed connect
or sign-in is reported once, and every later table fails with the
same error for the rest of the scan (no repeated browser prompts
or TLS checks); a new scan (`set_scan_context`) or `close()`
retries. Evidence caches are per scan, reset at each scan
and at close, so a reused adapter never serves a previous scan's
evidence or replays its failures. One instant decides the scan:
every time-derived statement binds the scan's clock instead of
reading the server clock, so ages and windows never straddle
midnight. The first warehouse read checks the warehouse clock
against it and refuses past 15 minutes of skew, once per scan.

| Option | Env var | Profile key | Flag | Config file | Notes |
|---|---|---|---|---|---|
| `connection` | `DATABRICKS_CONFIG_PROFILE` | — | ✓ | ✓ | Names the profile; never taken from the file's defaults |
| `server_hostname` | `DATABRICKS_SERVER_HOSTNAME` | `host` | ✓ | never | Steers credentials; required; the hostname only (scheme, path, and query dropped) |
| `http_path` | `DATABRICKS_HTTP_PATH` | `warehouse_id` | ✓ | ✓ | Required; from the profile's warehouse id: `/sql/1.0/warehouses/<id>` |
| `auth` | `DATABRICKS_AUTH_TYPE` | `auth_type` | ✓ | ✓ | `external-browser`, `oauth-m2m`, or `pat`; `databricks-cli` refused |
| `token` | `DATABRICKS_TOKEN` | `token` | never | never | Secret; `pat` only |
| `client_id` | `DATABRICKS_CLIENT_ID` | `client_id` | never | never | Secret; `oauth-m2m` only |
| `client_secret` | `DATABRICKS_CLIENT_SECRET` | `client_secret` | never | never | Secret; `oauth-m2m` only |
| `oauth_scopes` | `DATABRICKS_OAUTH_SCOPES` | — | ✓ | ✓ | `oauth-m2m` only |
| `catalog` | `DATABRICKS_CATALOG` | — | ✓ | ✓ | Catalog default; offline default |
| `schema` | `DATABRICKS_SCHEMA` | — | ✓ | ✓ | Schema default; offline default |
| `statement_timeout` | `DATABRICKS_STATEMENT_TIMEOUT` | — | ✓ | ✓ | Statement timeout, ASCII integer seconds from 0 to 172800 |
| `connect_timeout` | `DATABRICKS_CONNECT_TIMEOUT` | — | ✓ | ✓ | SDK lookup budget, ASCII integer seconds from 1 to 600 |
| `age_proof` | — | — | ✓ | ✓ | `on` (default) or `off` |

Pass options with `--adapter-option key=value`. Precedence per option
is flag, then environment, then config, then profile. A blank value at any layer
means unset. An invalid value is a config error, naming its source.
`dataprune config show` shows the origin of every option and the value
only of the profile name, the auth method, the OAuth scopes, the
behavior toggle, and the timeout numbers; the host, the warehouse
path, the credential holder, and the catalog and schema names print
as `****`.

Offline commands (decisions, holds, evidence reuse) resolve
the catalog/schema the same way for canonicalization, so a short
table becomes the scan's canonical FQN under the same defaults.
Matching stays exact on the stored key: a hold never stops
applying because the defaults changed.

A catalog named like a dbt resource type (`model`, `seed`,
`snapshot`, `analysis`, `test`, `source`, and so on) gives
three-part keys that dbt also reads as node IDs, so
`hold add` needs `--adapter databricks` when the store holds
recommendations under both: without `--adapter` the column
must sit under exactly one adapter, and a config that types
an adapter pins it as the tie-breaker.

The HTTP path must be a SQL warehouse path
(`/sql/1.0/warehouses/<id>` or `/sql/1.0/endpoints/<id>`); cluster paths
are refused.

### Connection profiles

A scan can read its connection settings from `~/.databrickscfg`
(`DATABRICKS_CONFIG_FILE` moves it) instead of the environment. Name
a profile with `--adapter-option connection=<name>` or
`DATABRICKS_CONFIG_PROFILE`. A profile is used only when named: the
file's defaults (`[__settings__] default_profile`, `[DEFAULT]`) are
never picked up on their own, and `[DEFAULT]` is never merged into a
named profile. `__settings__` is reserved and refused as a profile
name.

Each entry maps to the adapter options above; keys the adapter does
not read are ignored, so a file shared with other tools may hold
extra keys. `cluster_id` and `scopes` are not read: warehouse paths
only, and the least-privilege scope stays unless told otherwise.

```ini
[dev]
host = https://example.cloud.databricks.com
warehouse_id = abc123
auth_type = pat
token = ...
```

The SDK never reads the file: DataPrune parses it with the SDK's
file rules, and the SDK keeps its `profile` and `config_file` blanked.
The driver receives the resolved values, never the profile name.

A scan names its connection right after the title, listing the
options it used and where each came from (values never print, except
the auth method):

```text
Connection: Databricks, no profile — server_hostname=DATABRICKS_SERVER_HOSTNAME http_path=DATABRICKS_HTTP_PATH auth=pat(inferred) token=DATABRICKS_TOKEN
```

When auth is unset, the line shows the inferred mode
(`auth=pat(inferred)`). Credentials another auth mode would use are
dropped from the line.

## Auth

Three modes, selected explicitly with `--adapter-option auth=<mode>`,
`DATABRICKS_AUTH_TYPE`, config, or the profile's `auth_type`, else
inferred from exactly one complete credential set across the
environment and the profile (browser login is never inferred). Two
complete sets are an ambiguous error naming each set's sources; no
complete set is an error naming the ways to provide credentials.

- `external-browser`: user-to-machine login in a browser. Needs an
  interactive terminal; cached tokens live under
  `~/.config/databricks-sdk-py/oauth`. The wait for the browser's
  redirect is bounded at 5 minutes. The bound is installed on the
  SDK's own redirect server class and stays for the life of the
  process, so a host application's own later SDK browser login is
  bounded the same way. An SDK that ships its own redirect server
  class is left as it is, and the bound applies only while
  DataPrune's login runs.
- `oauth-m2m`: service principal via `DATABRICKS_CLIENT_ID` +
  `DATABRICKS_CLIENT_SECRET` (environment or profile).
- `pat`: personal access token via `DATABRICKS_TOKEN` (environment
  or profile).

`auth_type = databricks-cli` is refused: use `auth_type =
external-browser`, a token, or a service principal instead. The
Databricks CLI's login flow needs the CLI binary at runtime, so it
is not a supported mode here.

### M2M OAuth scopes

The `oauth_scopes` option (env var `DATABRICKS_OAUTH_SCOPES`) sets the
scopes requested for `oauth-m2m` only; browser login keeps
`sql offline_access`, and PAT is unaffected (it sends no OAuth scopes).
Setting `oauth_scopes` for another mode warns once that it is ignored.
It accepts space- or comma-separated scopes, for example
`--adapter-option oauth_scopes="sql:read:restricted-query"`.

The default is `sql:read:restricted-query`, the least-privilege scope
proven sufficient for inventory and session setup. When creating the
service-principal secret, pick the **Read + Restricted query** level.
The plain `sql` scope is not offered for new secrets, and
requesting it fails at connect with an OAuth scope-mismatch error.

If that error appears, it names the requested and the assigned scopes:
set the scopes to match what the secret was granted. The adapter never
retries with broader scopes.

### Common failures

Error remedies depend on the auth mode; a PAT run never gets
OAuth-scope advice.

- An HTTP 403 with an empty message at session open usually means the
  scope level is too narrow (for `oauth-m2m`: the scope level must
  include Restricted query, `sql:read:restricted-query`). Also check
  `Can use` on the warehouse and Databricks SQL access for the
  principal. A 403 carrying a message is a different failure; see below.
- A 403 "Invalid access token" means the token was rejected: for PAT,
  check `DATABRICKS_TOKEN`.
- A 403 "PERMISSION_DENIED: … is not authorized to use this SQL
  Endpoint" means the principal cannot use the warehouse named by
  `DATABRICKS_HTTP_PATH`: check the warehouse id and the CAN USE grant
  on the warehouse.

## TLS

Before the connector runs, the adapter performs real TLS handshakes
with the workspace host (skipped when an HTTPS proxy applies; the
handshakes share a deadline of `min(connect_timeout, 30)` seconds,
with a 1 s floor per phase), verified against each CA store the
connect will use. An untrusted issuer fails immediately with a TLS
verdict naming the failing store and its remedy, instead of burning
the connector's retry budget.

The two stores trust different bundles:

- The **SDK store**, used by `oauth-m2m` and browser login for the
  SDK's token and metadata fetches (via requests): `REQUESTS_CA_BUNDLE`,
  then `CURL_CA_BUNDLE`, then the certifi bundle. Remedy: set
  `REQUESTS_CA_BUNDLE` to a CA bundle that trusts the issuer.
- The **connector store**, used for the SQL connection (via urllib3):
  the Python runtime's CA store, `SSL_CERT_FILE` / `SSL_CERT_DIR`.
  `SSL_CERT_DIR` is a list of CA directories separated by the OS path
  separator (`:` on Linux and macOS), as OpenSSL reads it: one usable
  directory is enough, entries that are not directories are warned
  about and skipped, and a list with no directory is refused.
  Remedy: set `SSL_CERT_FILE` to a CA bundle that trusts the issuer.

Behind a TLS-inspecting proxy, the bundle must include the proxy's
root CA: certifi alone is not enough, and a root that lives only in
the OS store is not enough for the SDK store. A hostname mismatch
(the certificate does not match the workspace host) gets its own
verdict: check `DATABRICKS_SERVER_HOSTNAME`, or an intercepting proxy.
An expired or not-yet-valid certificate points at the system clock.

On Python 3.13+, both stores apply strict X.509 verification. A CA
certificate without critical basicConstraints — a common
corporate-proxy break on 3.13 — will fail verification even when it
verified on earlier versions; reissue it with critical
basicConstraints.

A CA-bundle variable that is set but names a missing or unloadable
file is rejected up front and named in the verdict: OpenSSL would
otherwise silently ignore it and fail later with a misleading
verification error. Validation of `REQUESTS_CA_BUNDLE` and
`CURL_CA_BUNDLE` runs only for `oauth-m2m` and browser login (the
modes that use the SDK store); the connector-store variables are
always validated.

There is no adapter option for a CA file: the connector's
`_tls_trusted_ca_file` is a private internal argument, not a
documented connect parameter, so the env vars above are the
supported route.

## Log hygiene

The browser-login URL line printed to stderr contains the workspace
host. Redact it before sharing logs. Adapter error messages redact
workspace hosts, HTTP paths, credential values, and other workspace
identifiers.

## System schemas

The metastore's `access` and `query` system schemas may show state
MANAGED. That means they are already enabled; there is no enable step.

## Recency

Column age is proven from `LAST_ALTERED` of the table, its schema, and
its catalog, read in one query with all arithmetic on the server, so the
session time zone never matters. With `min_age_days` 0 or below, every
current column is proven (the check is vacuous). Otherwise every current
column is proven when all of these hold:

- the table is a MANAGED Delta table;
- the table's age and its `LAST_ALTERED` age are both at least the
  cutoff (`min_age_days`);
- the table's `LAST_ALTERED` age is at least the usage lookback
  (`max(cutoff, 30 days)`), or the table was never altered after
  creation (alteration within 10 s of creation belongs to the creating
  script);
- the schema and the catalog each satisfy the same lookback clause;
- the table's `LAST_ALTERED` age is more than 1 hour.

Otherwise no column is proven, with one reason for all columns: the
table created or altered after the cutoff, an alteration inside the
lookback (a rename would move earlier reads to the old name), a
non-MANAGED or non-Delta table, or a missing creation or alteration
time. When the proof runs, `columns` is a `Known` map: a proven column
is `Known(ColumnAge(True))`, a table created after the cutoff is
`Known(ColumnAge(False, note))`, and every other refusal is
`Unknown` with its reason. A failed table lookup or age query
proves nothing and returns
`Failed(error, code="checkpoint_query_failed")` instead. A
rename, a move to another schema, or an UNDROP sets
`LAST_ALTERED` while keeping `CREATED`, so a rename inside the lookback
denies the proof; creating a child table or schema does not move the
container's `LAST_ALTERED`.

Schema-changing RESTORE has not been probed yet: if it leaves
`LAST_ALTERED` unchanged, a column dropped before the cutoff and
restored after it would read as old. A comment, tag, property, or
`CLUSTER BY` change on the table, its schema, or its catalog blocks the
proof for 30 days.

`--adapter-option age_proof=off` disables the proof: every column is
`Unknown("age proof disabled: age_proof option is off")`. The
vacuous `min_age_days` 0 case still proves every column with the
proof disabled. The default is `on`.

## Registration

The adapter is registered under the `databricks` entry point, so
`dataprune scan --adapter databricks --table catalog.schema.table` works and `list-adapters` shows
it. Declared hooks: `display_name` is "Databricks", `emit_dialect` is
"databricks" (backtick quoting), emitted DDL carries the usage caveat,
the `delta.columnMapping.mode` prerequisite, and the data-removal note,
and `lineage_guard_default` turns the lineage guard on unless the
config says otherwise. Offline commands canonicalize tables to
lowercase `catalog.schema.table`, taking the catalog from the generic
`database=` option and then the `DATABRICKS_CATALOG` / `DATABRICKS_SCHEMA`
environment defaults. Holds key on the canonical stored-name FQN;
`hold remove` matches stored keys spelling-tolerantly (lowercase
table parts, a casefolded column), ending only exact or
fully-qualified owned keys.

The adapter also answers these probed names: `usage_latency_note`
names the ~1 h lineage lag in the scan header (filter-only and
join-key reads are not recorded, so low-usage columns go to REVIEW);
`canonical_table` canonicalizes a table under the adapter's
catalog/schema defaults (scans prefer the instance method; offline
commands use `canonical_table_offline`); `usage_review_reason`
always returns the partial-evidence string (lineage counts record
projection reads only), routing survivors to REVIEW;
`driver_available` requires both `databricks.sql` and `databricks.sdk`
to import, and `driver_extra` is `dataprune[databricks]`.

## Test fixtures

Adapter tests use recorded shapes from `tests/fixtures/databricks_live/`
(see `PROVENANCE.md` there for the probe, run time, and SQL behind each
file). `tests/databricks_canned.py` decodes fixture rows to the
connector's Python types: naive datetimes, `Decimal`, MAP/STRUCT/ARRAY
as JSON strings, 0-based ordinals. Error fixtures carry the message,
class, and SQLSTATE, never the server's stack-trace text.

## Lineage

Downstream consumers block every column of their source table.
Lineage returns `Known` consumers — `Known([])` only when the
evidence proves there are none — `Unknown` when consumers cannot be
determined, and `Failed` when a lookup fails.

Consumers come from two sources:

- Lineage events: `system.access.table_lineage` rows over the 395-day
  retention period naming the table as a source, with a target. Every
  target other than the table itself counts: tables, views, clones,
  and paths.
- Same-catalog views: views in the table's catalog whose independence
  cannot be proven. A view with a readable definition counts when the
  definition names the table as `catalog.schema.table`, `schema.table`,
  or bare `table` (each part backticked or bare, case-insensitive,
  with identifier boundaries, so a longer name such as `..._base`
  does not match; a reference explicitly qualified to another schema
  or catalog does not count). A view without a readable definition
  counts unless a lineage event targeting the view was recorded at or
  after its last alteration (less a 10-second tolerance), which shows
  its current sources were observed. Views in other catalogs count
  only through lineage events, and views in `information_schema` are
  excluded. Materialized views and streaming tables are not in the
  view scan, so they count only through lineage events.

Shares gate lineage: without a visible `USE SHARE` grant, share
membership cannot be verified, so lineage is `Failed` (run
`GRANT USE SHARE ON METASTORE TO <principal>`). A shared table's
consumers cannot be determined, so lineage is `Unknown` and the scan
keeps its columns with exit 0. A query error or an unparseable row
makes lineage `Failed`, and the scan exits 1.
