# Snowflake adapter

Usage comes from `SNOWFLAKE.ACCOUNT_USAGE.ACCESS_HISTORY`
(`BASE_OBJECTS_ACCESSED`); schema from `INFORMATION_SCHEMA`; dependents
from `ACCOUNT_USAGE.OBJECT_DEPENDENCIES` plus same-database view text.
Base objects are the right source for pruning a base table: a column read
through a view still counts as a use of the underlying base-table column.

From a checkout, install the driver with `pip install -e ".[snowflake]"`
(the package is not published to PyPI yet; pinned to
`snowflake-connector-python>=3.2,<5`; 5.x is unverified against a live
server). Without the extra, `list-adapters` marks the adapter's driver
as missing instead of pretending it works. Query shapes below follow the documented Snowflake semantics. The
usage and lineage queries and the original DDL-history query match
a live account. The DDL query's target clause and the sentinel probe
are covered by tests built from captured live payloads; the
container rows come from a separate query, with shapes captured live.

## Sign in

`authenticator` (`--adapter-option authenticator=` or
`SNOWFLAKE_AUTHENTICATOR`) selects how a scan signs in. The default is
the service-user token; the browser modes sign a person in through the
browser, with no password or token in the environment.

| Mode | Sign-in | `SNOWFLAKE_USER` | `SNOWFLAKE_PASSWORD` | Prerequisites |
|---|---|---|---|---|
| `password` (default) | Password or PAT | yes | yes | Service user with a PAT restricted to the scan role (see below) |
| `externalbrowser` | SAML SSO through the account's IdP | yes | no (ignored) | SAML SSO configured for the account and the user |
| `oauth_authorization_code` | Snowflake OAuth in the browser (supports MFA) | no (login name) | no (ignored) | Built-in `SNOWFLAKE$LOCAL_APPLICATION` integration (see below) |

Service-user token (scheduled scans): Snowflake requires
multi-factor authentication for human users who sign in with a
password, in every account (trial and reader accounts exempt), and
service users cannot use passwords at all — so a non-interactive scan
must use a programmatic access token (PAT) in `SNOWFLAKE_PASSWORD`.
Generate it restricted to the scan role. By default the user must
be subject to a network policy with one or more network rules to
generate or use a PAT; a human user without one can temporarily
bypass that requirement to use a token (the bypass is time-limited,
and the network policy itself cannot be bypassed).

Browser sign-in (people): run with no `SNOWFLAKE_PASSWORD` set. The
connector opens the sign-in URL in the browser (and prints it, so on
a machine without a browser you can open it manually and paste the
redirect URL back). `externalbrowser` uses the account's SAML
identity provider: if the account has no IdP configured (common on
trial accounts), the scan fails and the error suggests the OAuth code
flow instead. The OAuth code flow needs no IdP and no integration
to create: every account has the built-in `SNOWFLAKE$LOCAL_APPLICATION`
security integration, and the connector defaults to its client
(`LOCAL_APPLICATION`) and redirect URI (`http://127.0.0.1`). The
integration is still rolling out to accounts; check it exists (and
is enabled) with
`SHOW SECURITY INTEGRATIONS LIKE 'SNOWFLAKE$LOCAL_APPLICATION';`.
The OAuth code flow requires snowflake-connector-python ≥ 3.16.0.
Custom OAuth integrations are out of scope: the flow always uses the
built-in local-application client. To change the loopback redirect
URI, set `oauth_redirect_uri` (`SNOWFLAKE_OAUTH_REDIRECT_URI`), which
must be an `http://127.0.0.1[:port][/path]` URL. When `SNOWFLAKE_USER`
is set for the OAuth code flow, it is sent as the login name and
must match the identity used in the browser. Options that do not
apply to the selected mode are warned about once and ignored, even
when the value would be invalid in the mode that uses it.

One prompt per run: a scan opens exactly one Snowflake connection,
shared by the concurrent reads (prefetch workers use the captured
connection, never connect themselves) and the cancel path. A browser
sign-in therefore happens at most once per process. A failed
connect or sign-in, in any mode, fails every table with the same
message instead of retrying per table; a later scan or a reopened
adapter tries again. Across runs, the connector may reuse cached
credentials — but only on macOS/Windows and only when `keyring` is
installed: DataPrune requests credential caching only then. With
`keyring` on macOS/Windows, `externalbrowser` may skip the prompt
(the SSO token is cached in the OS keyring; the server must also
issue ID tokens, `ALLOW_ID_TOKEN`, or there is nothing to cache),
and the OAuth flow may reuse a cached access token (the user is the
cache key, so OAuth caching also needs `SNOWFLAKE_USER`). On Linux,
DataPrune never requests caching, so every run prompts; the
connector's on-disk file cache stays opt-in and is not enabled.
Without `keyring`, no credential caching is requested, so every run
prompts (and for `externalbrowser` on macOS/Windows the connector
still prints its own `keyring`-is-not-installed warning, which is
expected: the connector forces the cache read there).
If the Snowflake session expires mid-scan, the connector may prompt
again to re-authenticate.

One instant decides the scan, in serial and concurrent modes alike:
every time-derived statement binds the scan's clock instead of
reading the server clock, so ages and windows never straddle
midnight. The usage window, the observed lower bound, cutoffs,
lookbacks, and retention starts all bind that instant; none of them
reads `CURRENT_TIMESTAMP()`. The first warehouse use, direct calls
included, reads `SELECT CURRENT_TIMESTAMP()` and refuses the scan
when the warehouse clock and this machine's clock differ by more
than 15 minutes. The refusal holds for the rest of the scan; a new
scan or `close()` checks again.

Ctrl-C during the browser wait exits 130 with no traceback. The
OAuth callback wait is bounded by `external_browser_timeout`
(`SNOWFLAKE_EXTERNAL_BROWSER_TIMEOUT`, connector default 120 s);
the `externalbrowser` wait has no timeout in the connector, so
Ctrl-C is the way out of it. Sign-in failures name the remedy:
a missing IdP, a browser timeout, no browser, a missing or disabled
OAuth integration, or a wrong account or user. Without a browser or
an interactive terminal (no terminal to paste the redirect URL
into), the sign-in fails with a message saying to use password mode
with a token for unattended runs. DataPrune never logs
tokens, authorization codes, or redirect query strings; the
connector itself prints the sign-in URL so it can be opened manually.

## Privileges and role

The scan role needs, on the scanned database:

- `USAGE` on the database, schema, and a warehouse.
- `SELECT` on the scanned table (for `INFORMATION_SCHEMA` reads).
- `IMPORTED PRIVILEGES` on the `SNOWFLAKE` database, or the
  `GOVERNANCE_VIEWER` role, for `ACCOUNT_USAGE` views.

Without the history grant the history queries fail with error 002003
and the scan fails with exit 1 — it never silently reports "usage
unknown". The same 002003 fires when the database, schema, or table
itself is missing or not visible to the role, so check the name first.

`ACCESS_HISTORY` requires Enterprise edition or higher; on Standard
the history queries fail and the scan fails with exit 1.
`OBJECT_DEPENDENCIES` is an account-usage view with the same privilege
requirements as above. `SHOW GRANTS` (share detection) only sees grants
the role is entitled to; see the coverage gaps.

When a role is configured (`SNOWFLAKE_ROLE` or `--adapter-option role=`),
the adapter runs `USE SECONDARY ROLES NONE` on sessions it opens, so
the scan runs with exactly that role: with Snowflake's
`DEFAULT_SECONDARY_ROLES=ALL` a session "as role X" would otherwise
also carry the user's other roles' privileges, and testing a
restricted role would prove nothing. If that statement fails, the
adapter warns once and proceeds — extra privileges only widen
visibility, never make a prune less safe. With no role configured
the session defaults are left alone, and connections injected by
the caller are never altered.

Connections the adapter opens pin `paramstyle='pyformat'`, the
binding its queries use, so a host process that changed the
connector's global default does not break them. A connection
injected by the caller, or returned by `connection_factory`, must
bind the same way (the connector's default): one that binds
otherwise is refused with a message naming the fix, and the
refusal is remembered for the rest of the scan.

## Warehouse and cost

Scans run bounded server-side aggregates (`COUNT(DISTINCT QUERY_ID)`
per column over `LATERAL FLATTEN`) plus small `LIMIT 1` probes — never
a raw history fetchall. The object-sentinel probe scans the window but
stops at the first hit. An XSMALL warehouse is plenty, with 60 s
auto-suspend; Snowflake bills a 60 s minimum per resume.
Set `SNOWFLAKE_WAREHOUSE` to scan through your own warehouse. Every
`SELECT` needs an active warehouse (`SNOWFLAKE_WAREHOUSE` or the
user's default); without one every query fails closed with "No
active warehouse".

## Concurrent reads

A scan issues its independent warehouse reads concurrently instead
of one after another: a one-table scan runs its schema, usage,
recency, and lineage reads in overlapping waves (the slow
account-usage visibility probe, the usage sentinel, and the lineage
dependency read no longer wait on each other). Evaluation order,
every gate, and every verdict are unchanged — prefetched results
are consumed at exactly the point where the serial code would
execute the statement, and an error surfaces at that consumption
point with the same mapping. A worker's failure is never retained:
the next consumer of the same read retries, exactly as serial
does. Workers share the connection (the driver's threadsafety is 2)
and each opens its own cursor; session setup completes first.
The scan closes the adapter in a `finally` on every exit path.
On interrupt and at scan end, in-flight statements are cancelled
server-side by request id: the connector assigns each cursor a
request id just before sending (`cursor._request_id`), and
`connection._cancel_query(sql, request_id)` aborts that request
(the same endpoint the connector's own SIGINT handler uses).
The cancel sends the exact SQL text the connector sent — the
interpolated text for pyformat bindings
(`cursor._preprocess_pyformat_query`), the template for
qmark/server-side bindings — because `_cancel_query` matches on
the exact SQL query; sending the `%s` template would silently
match nothing for every parameterized read. If the binding is
unknown (a missing `is_pyformat` or preprocessing routine, or a
preprocessing failure), no cancel text is registered and that
read is not cancelled — never a guessed text. Cancels run
concurrently on daemon threads under one ~2 s total deadline
(the connector's cancel POST has no timeout of its own); after
it, close() moves on. Cancel uses the synchronous execute path,
so results and error mapping are unchanged. The private cancel
API is feature-detected (attribute plus signature): if the
connector lacks it, or a cancel fails, close() falls back to
closing the queue without waiting and exits — a worker wedged
at the network level is abandoned (daemon) and dies with the
process, but in-flight queries may then run to completion
server-side. Close order is queue first, then cancels, then the
connection, so no read can start after close begins. A read
that had not registered when close or a new scan context began
is refused, not started. Ctrl-C
exits promptly (typically well under a second with the cancel
working; up to about 2 s for the cancel round when the cancel
endpoint is slow, plus up to about 5 s for the connection close
(one attempt), and the same at scan end; the queue is never
drained waiting on the warehouse), and repeated Ctrl-C exits
130 with no traceback. The cancel itself is best effort: it
depends on the connector's private cancel API. One limit
remains: a worker in the middle of `fetchall()` on a large
multi-chunk result downloads chunks on the connector's own
non-daemon threads, which the interpreter joins at exit — a big
download can still delay exit, and unregistering before
`fetchall` (so a finished query is never cancelled) also makes
that download uncancellable. Cancels are best effort until
verified against a live warehouse.

Speculative cost (billed warehouse time — these are
`ACCOUNT_USAGE`/`ACCESS_HISTORY` reads of 3–12 s each): results
behind a gate that fails are dropped, never consumed. On a
refusal path that is at most ~3 reads (usage probe + aggregate
behind a sentinel hit or a shared table; one table-DDL row
behind a sentinel hit). On a schema-evolution or replica
refusal path, the container-rows read is speculative too (only
the shortcut consumes it, which those paths never reach), plus
the 2 lineage reads when usage kept all columns. On the happy
path it is 0 when lineage runs — except when every column is
already kept by an earlier guard, so lineage never evaluates
them: then the 2 lineage reads (`OBJECT_DEPENDENCIES` +
`VIEWS`) run speculatively and are never consumed. Identical successful reads run once per scan (exact SQL text
plus params), which removes the repeated
`INFORMATION_SCHEMA.VIEWS` read per table — with one caveat: the
view listing is reused for the whole scan, so a view created
mid-scan that references a later table is missed until the next
scan. The recency proof is the exception to the run-once rule:
it re-reads the `TABLES` row after the column list, and re-reads
container `CREATED`/`LAST_ALTERED` at each table's recency entry,
so those reads repeat per recency table by design.

Prefetch and consumption share the scan's single instant, so they
always agree. A long scan judges later tables against the
scan-start time: strictly conservative, but runs compared across
time differ by up to the scan duration.

Knob: `max_concurrency` (`--adapter-option max_concurrency=` or
`SNOWFLAKE_MAX_CONCURRENCY`; option beats env, blank means unset,
anything but an ASCII integer 1–32 is a config error), default 8.
`1` means fully serial with no prefetch, exactly the serial path.
On a shared or busy warehouse, 8 concurrent statements
can take the whole default `MAX_CONCURRENCY_LEVEL` (8) and queue
other users' queries: lower `max_concurrency` there.
Multi-table scans also prefetch the next table's visibility probe
while the current table is evaluated (one table of lookahead,
probe only — the next table's `TABLES` row, which carries
`LAST_DDL`, is read at that table's own start, so a column added
in between cannot pass the age check against a stale value).

## Connection profiles

A scan can read its connection settings from the Snowflake
connections file instead of the environment. The connector finds
the file in the Snowflake home directory: `SNOWFLAKE_HOME` when
that directory exists (default `~/.snowflake/`), otherwise the OS
config directory — `~/.config/snowflake/` on Linux (XDG variables
can move it), `~/Library/Application Support/snowflake/` on macOS,
`%USERPROFILE%\AppData\Local\snowflake\` on Windows. A
`SNOWFLAKE_HOME` naming a directory that does not exist falls back
to the OS config directory. Inside that directory, profiles live
in `connections.toml` when it exists, otherwise in the
`[connections]` table of `config.toml` (when both exist,
`connections.toml` replaces the `[connections]` table).
`SNOWFLAKE_CONNECTIONS`, a TOML string, replaces both files. Name a
profile with `--adapter-option connection=<name>` or
`SNOWFLAKE_DEFAULT_CONNECTION_NAME`. A profile is used only when
named: the file's default connection is never picked up on its own.

Each entry maps to the adapter options below; keys the adapter does
not read are ignored, so a file shared with other tools may hold
extra keys.

```toml
[prod]
account = "ACME"
user = "scanner"
password = "..."
warehouse = "COMPUTE_WH"
database = "ANALYTICS"
schema = "PUBLIC"
role = "SCANNER"
```

In `connections.toml` and in `SNOWFLAKE_CONNECTIONS`, each profile is
a top-level table (`[prod]`); in `config.toml` it nests under
`[connections.prod]`.

Precedence per option is flag, then environment, then config, then
profile. The driver receives the resolved values, never the profile
name, so unmapped keys in a shared file cannot change connector
behavior.

A scan names its connection right after the title, listing the
options it used and where each came from (values never print, except
the auth method):

```text
Connection: Snowflake via profile prod (connections.toml in the Snowflake home directory, named by dataprune.yml) — account=profile user=profile authenticator=externalbrowser(profile) warehouse=SNOWFLAKE_WAREHOUSE role=profile database=dataprune.yml schema=--adapter-option
```

When the authenticator is unset, the line shows the default
(`authenticator=password(default)`). Options the active mode ignores
(a password in a browser mode, the OAuth options outside the OAuth
code flow) are dropped from the line.

Permissions: a profile file writable by group or others is refused
on every connector version — restrict it with `chmod 600 <file>`.
A file readable by others, or owned by another user, warns when the
connector reads it.

## Environment and auth

See [Sign in](#sign-in) for the modes. There is no key-pair option.
Options resolve flag → environment → config block (the `adapter:`
block in `dataprune.yml`) → connection profile.

| Option | Env var | Profile key | Flag | Config file | Notes |
|---|---|---|---|---|---|
| `connection` | `SNOWFLAKE_DEFAULT_CONNECTION_NAME` | — | ✓ | ✓ | Names the profile; never taken from the file's default |
| `account` | `SNOWFLAKE_ACCOUNT` | `account` | ✓ | never | Steers credentials; required |
| `user` | `SNOWFLAKE_USER` | `user` | ✓ | ✓ | Required for password and externalbrowser modes |
| `password` | `SNOWFLAKE_PASSWORD` | `password` | never | never | Secret; password mode only; dropped with a warning in browser modes |
| `authenticator` | `SNOWFLAKE_AUTHENTICATOR` | `authenticator` | ✓ | ✓ | `password` (default), `externalbrowser`, or `oauth_authorization_code`; an unsupported value is refused, naming its source |
| `oauth_redirect_uri` | `SNOWFLAKE_OAUTH_REDIRECT_URI` | `oauth_redirect_uri` | ✓ | ✓ | OAuth code flow only; must be `http://127.0.0.1[:port][/path]`; unset means the connector default `http://127.0.0.1` |
| `external_browser_timeout` | `SNOWFLAKE_EXTERNAL_BROWSER_TIMEOUT` | `external_browser_timeout` | ✓ | ✓ | OAuth callback wait, seconds (connector default 120; does not bound the `externalbrowser` wait) |
| `warehouse` | `SNOWFLAKE_WAREHOUSE` | `warehouse` | ✓ | ✓ | Warehouse for scan queries |
| `role` | `SNOWFLAKE_ROLE` | `role` | ✓ | ✓ | Role; default role when unset |
| `database` | `SNOWFLAKE_DATABASE` | `database` | ✓ | ✓ | Default database for partial table names; offline default |
| `schema` | `SNOWFLAKE_SCHEMA` | `schema` | ✓ | ✓ | Default schema for partial table names; offline default |
| `login_timeout` | `SNOWFLAKE_LOGIN_TIMEOUT` | `login_timeout` | ✓ | ✓ | Driver login timeout, ASCII integer seconds from 1 to 86400 |
| `network_timeout` | `SNOWFLAKE_NETWORK_TIMEOUT` | `network_timeout` | ✓ | ✓ | Driver network timeout, ASCII integer seconds from 1 to 86400 |
| `statement_timeout` | `SNOWFLAKE_STATEMENT_TIMEOUT` | — | ✓ | ✓ | `STATEMENT_TIMEOUT_IN_SECONDS` on opened sessions, ASCII integer seconds from 0 to 604800; not a connector parameter, so never read from profiles |
| `max_concurrency` | `SNOWFLAKE_MAX_CONCURRENCY` | — | ✓ | ✓ | Concurrent warehouse reads (default 8; `1` = fully serial); not a connector parameter, so never read from profiles |

`scan --adapter-option` accepts every option above except `password`
(anything else is refused so typos fail loudly). One blank rule: a
blank option value means unset, so it falls through to the
environment variable, and a blank env value means unset too.
`approve`, `reject`, `hold add`, `hold remove`, `hold list`,
and `hold rekey` accept `database=`/`schema=`/`connection=`
offline so options-only
setups can manage holds and decisions; any other key is refused, as
are options on adapters without offline hooks (DuckDB, dbt).
Databricks takes the same three keys (`database=` fills its
catalog). The password never travels on the command
line. Driver errors redact Snowflake hosts (com, cn, and mil suffixes) and the
account, in any casing, before they reach the console, warnings, or run records.
`dataprune config show` shows the origin of every option and the value
only of the profile name, the auth method, the timeout numbers,
and the concurrency count; the account, user, redirect URL, role,
warehouse, database, and schema print as `****`.
A statement timeout surfaces as errno 000630 (the adapter maps it to
the raise-`SNOWFLAKE_STATEMENT_TIMEOUT` hint); a plain cancel is
000604. Multi-line driver detail and session-setup warnings collapse
to single spaces, so no literal `\n` reaches user-facing text.

Holds record under the canonical key: `hold add` canonicalizes
the spelling through the resolved adapter, and refuses when the
store holds no recommendation for the column. Without `--adapter`,
the store must hold the column under exactly one adapter: a dbt
node ID that Databricks also reads as a `catalog.schema.table`
(the usual lower-case three-part form, e.g. `model.demo.orders`)
needs `--adapter dbt` when both hold recommendations for the
column. When refused, re-run with `--adapter snowflake`
(canonical key) or record under the spelling the refusal names.
Scans, decisions, holds, and evidence reuse all resolve the
database/schema the same way (flag → environment → config
block → connection profile),
so a short table canonicalizes to the scan's canonical FQN under
the same defaults. Matching stays exact on the stored key: a hold
never stops applying because the defaults changed.

## Latency and retention

Account-usage views lag real time by roughly 3 hours, and
`ACCESS_HISTORY` retains 365 days. The scan keeps the usage window
ending at now (late rows only add usage, so cutting them would be less
safe) and states the caveat in the scan header, the report's warnings,
and atop emitted DDL. `window_days` is capped at 30 by configuration,
so no scan can ask past retention; a `min_age_days` over 365 refuses
instead of failing: the checkpoint's `columns` is a `Known` map
with every column `Unknown("min_age_days=N exceeds the 365-day
ACCESS_HISTORY retention")`, so the ages read unknown and the scan
continues. `INFORMATION_SCHEMA.TABLES.LAST_DDL`, by contrast,
is real time — the recency proof below leans on exactly that — and it
equals `CREATED` at creation for directly created tables. A `NULL`
value is normal for tables that arrive through a schema or database
clone: they never take the shortcut, so only read columns prove
(fail-closed). It is only maintained on primary databases (see the
replication gap).

## Recency proof

Snowflake records no per-column creation time, and `LAST_ALTERED`
moves on data changes, so age needs proof. A column counts as older
than `min_age_days` when either holds:

1. Observed in `ACCESS_HISTORY` at or before the cutoff (server-side
   `SELECT DISTINCT` over the last 365 days), minus any column vetoed
   below.
2. The table and its `LAST_DDL` both predate the cutoff, with
   `LAST_DDL` non-`NULL`. `LAST_DDL` is real time, so this proves
   every current column with no table-history read when `LAST_DDL`
   predates the usage-window lookback; when `LAST_DDL` is inside
   the window, the consult runs first (window-checked shortcut:
   only a clean consult proves, minus touched and reintroduced
   columns: the consult must hold any matched in-window entry
   (any such entry counts as explaining `LAST_DDL` — the same
   limit as the observation path, where the entry need not be
   the one that moved `LAST_DDL`), or `LAST_DDL` at creation, and must hold
   no unknown operation or sub-operation, no dict-shape ALTER
   entry that could hide a rename, and no RENAME sub-operation
   without a previous column name). A `NULL` `LAST_DDL` proves nothing (normal for tables
   that arrive through a schema or database clone: they never take
   the shortcut, so only read columns prove). This shortcut is the only
   DDL-based proof: when `LAST_DDL` is newer than the cutoff,
   history proves nothing about unobserved
   columns. Name-keyed history cannot see a rename into place (the ADD
   is recorded under the old name), near-miss renames hide inside any
   tolerance window, and `ACCESS_HISTORY` does not record every query —
   so a newer `LAST_DDL` keeps every never-observed column with "age
   unknown: table schema changed since the cutoff".

`CREATED` and `LAST_DDL` are tri-state evidence. A genuine `NULL`
`LAST_DDL` is known-absent: a table that arrives by schema or database clone
reports `NULL` `LAST_DDL` until its first DDL sets it, so `NULL`
with `CREATED` at or before the cutoff means no DDL since the
cutoff. The observation path trusts `NULL` only to let a positive
observation stand, never as proof on its own, which is why the
shortcut still refuses `NULL`. A `NULL` `CREATED` has no
documented meaning, so it is unknown. A placeholder (epoch 0 and
similar), unparseable, or missing cell is unknown too: the
shortcut refuses, an unknown `CREATED` counts as possibly
changed, and an unknown `LAST_DDL` vetoes every observed column
(the DDL that moved it may still sit inside the ~3h history lag,
so no history reading can rule a post-cutoff touch out) and names
the reason for never-read columns. The `TABLES` row is re-read
once the column list is known, after the early refusals: a column
added between the `TABLES` and `COLUMNS` reads would otherwise
pair a fresh column list with a stale `LAST_DDL` and prove old.
An unchanged re-read lets the proof proceed on the cached meta; a
changed type, `CREATED`, or `LAST_DDL` (unknown readings included)
leaves every column unproven, and a failed or empty re-read fails
the checkpoint.

The history consultation is conservative: an entry proves anything
about this table only when its name matches the stored name exactly
(quoted parts verbatim, unquoted parts upper-folded, all three
parts). A name matching only after case folding — a quoted
case-variant twin table, or a two-part name with no database — can
veto or poison but never proves presence or explains `LAST_DDL`.
Absence evidence may come from such a fold-only row: its
CREATE/REPLACE list counts for the reintroduced veto and for
pre-cutoff omissions, never as a sighting, so a twin table's list
can over-veto this table's columns but cannot prove them.
Snapshot presence is exact the same way: a CREATE/REPLACE list
counts a column only on an exact stored-name match, verbatim with
no trimming, unquoting, or case folding. A key carrying quotes
counts only for a stored name carrying those quotes: unquoting it
would let a column whose name itself starts and ends with a quote
vouch for the unquoted name. History lowercases
dict-shape keys, so a lowercased dict key could denote a
case-variant twin that existed in the window: it refuses instead
of vouching for the uppercase column, and a dict-shape snapshot
establishes continuity only for names it matches verbatim.
Folded name forms still add vetoes. `TRUNCATED`/`-1`/unknown/unparseable keys,
entries with unqualified names, swaps, drops, and unknown operations
poison the whole table, as do schema/database swaps, renames,
replaces, clones, drops and creates (a container identity break
makes every table inside a different object). A 2-part
DATABASE-domain name is a child object (e.g. a database role),
not the database: it is ignored, never a break — unless another
name on the same row matches the database as a 1-part name. An
unparseable or truncated TABLE ALTER in the usage window is
treated as post-cutoff, so it poisons instead of only setting
pre_poison. A `LAST_DDL` inside the ~3h history lag window
proves nothing either way, since the causing DDL may still be
invisible. Live history records column ALTER operations as `ALTER_COLUMN_*`
sub-operations — SET/DROP NOT NULL, SET/DROP DEFAULT, SET DATA TYPE,
COMMENT — and each touches only its own column. DDL run inside
`EXECUTE IMMEDIATE` or a stored procedure is logged on the inner
statement. Tables
with automatic schema evolution enabled refuse the
proof outright — evolution can add columns with no DDL at all — as do
tables `SHOW TABLES` does not list. A failed or malformed flag
read fails the table's recency checkpoint instead (a data-source
failure, so the scan exits 1). The flag parses
strictly: only `Y`/`YES`/`TRUE`/`T`/`1` (or boolean true /
integer 1) enable and `N`/`NO`/`FALSE`/`F`/`0` (or false / 0)
disable; any other value is unreadable, fails the checkpoint,
and is never cached.

Vetoes (name continuity): any column touched by post-cutoff `ADD` or
`RENAME`-class DDL loses its observed proof, even on young tables. A
`CREATE OR REPLACE` since the cutoff does not by itself veto a column
present in every post-cutoff snapshot list (dbt-style replaces stay
workable); a column absent from any snapshot yet present now was
reintroduced and is unproven, as is any column under an unparseable
snapshot. For CREATE-family DDL, only the top-level objectName names
the subject, so a clone or copy OF a table does not affect it.
Continuity must also hold at the cutoff whenever a DDL
happened since it: an old observation needs at-cutoff evidence (no
pre-cutoff DROP of the column, no pre-cutoff CREATE/REPLACE list
omitting it, and no table-identity break, or a sighting after any
break later than every drop — a pre-cutoff snapshot listing it or
an exact pre-cutoff ADD of it). A pre-cutoff list that omits the
column counts as a drop at the list's time, cleared only by such
a later sighting; a lookalike ADD (a case-variant or trimmed
name) is not a sighting, and neither is a rename into the name,
whether or not a post-cutoff `CREATE OR REPLACE` re-created the
table — a rename into a dropped name leaves no entry under this name
at all. When `LAST_DDL` is newer than the cutoff and no post-cutoff
DDL entry under this name explains it, every observed proof is vetoed:
history need not record every query, so the absence of a DROP record
cannot vouch for the current columns. A `CREATED` past the cutoff
counts exactly like a newer `LAST_DDL` for both this veto and the
at-cutoff check, so a `NULL` `LAST_DDL` cannot skip them on a young
table. A snapshot establishes continuity, never age.

Anything else (young table, touching DDL, poisoned history) keeps
the column with a truthful "age unknown" reason, never "too
recent". In the checkpoint's `Known` map a proven column is
`Known(ColumnAge(True))` and an unproven one is `Unknown` with
that reason; a failure that stops the checkpoint returns
`Failed(error, code="checkpoint_query_failed")` for `columns`
instead. An unreadable DDL history fails the checkpoint when
`LAST_DDL` or `CREATED` is past the cutoff, or `CREATED` is
unknown; otherwise (an old table whose `LAST_DDL` is at or before
the cutoff, or `NULL`) old observations stand without the veto
check. A window-check consult error fails the checkpoint for a
never-read column that depended on it. One documented blind spot: `RENAME COLUMN` in the
live (array) shape vetoes both the new name and the previous name
(via `previousObjectName`); in the documented (dict) shape only
the new name is vetoed, since the old name is untracked — a
rename into a dropped name stays a blind spot for the dict shape.
In the window-checked shortcut, a dict-shape ALTER entry with no
previous name blocks proof entirely and falls through to the
observation path.

Usage counts reads by exact fully-qualified name and column name, so
reads under a table's or column's old name — from before a rename
inside the usage window — are dropped, not attributed to the current
name. That is safe because recency vetoes renames inside the usage
window for `min_age_days` ≥ 1, for container, table and column
renames: the consult poisons container RENAME/SWAP/REPLACE/CLONE/
DROP/UNDROP breaks dated after now - max(min_age_days, 30), even
when they predate the cutoff; the consult treats table RENAME TO,
table SWAP and RENAME COLUMN rows in [lookback, cutoff) as
post-cutoff. The shortcut is window-checked: when `LAST_DDL` is
inside the usage window, the consult runs first and only a clean
consult (no error, poison, or recreate) proves, minus touched and
reintroduced columns; the consult must also hold any matched
in-window entry — any such entry counts as explaining `LAST_DDL`,
as on the observation path — (or `LAST_DDL` at creation),
and must hold no unknown operation or sub-operation, no
dict-shape ALTER entry that could hide a rename, and no RENAME
sub-operation without a previous column name. The window-check skips tables with a quoted
table or column name: it falls through to path 1 instead.
`min_age_days` 0 is vacuous: the whole
schema proves with no veto.

The recency shortcut above (LAST_DDL and CREATED both before the
cutoff) does not skip this check: it also consults the cached
container rows, and a schema/database identity break within
max(min_age_days, 30) days — 30 is the usage-window cap — makes
the table unprovable, since a container rename or swap may not
move the table's LAST_DDL. A shortcut denied by such a break falls
through to the observation path (path 1) instead of returning
unprovable; path 1 poisons the same non-CREATE breaks, so the table
stays unprovable on both paths for those. A pre-cutoff CREATE break
is the exception: it only sets pre_break, and path 1 can still
prove there (see the CREATE rule below). The shortcut also honors the DDL
truncation sentinel, scoped to container-domain rows inside its
lookback; the consult keeps the 365-day, all-domain check.
Container `CREATED`/`LAST_ALTERED` are re-read at each table's
recency entry, so a swap landing between two tables of one scan
vetoes the second table's lag and alteration guards instead of
reusing the first table's times. Every per-scan data cache
(table meta, columns, container times and rows, dependents,
sentinel probes, and the rest) resets when a scan starts and
when the adapter closes, so a later scan re-reads rather than
serving stale evidence.

Container CREATE rows follow a narrower rule: a verified no-op
(the container's current CREATED predates the row by more than
60 seconds) and a table born inside the container after the row
are not breaks; a non-plain creationMode, a clone/replica/share/
backup marker, or an undatable row is a break, and a fresh CREATE
stays a break on the consult path. A no-op verifies only for a
row naming the container by its exact stored name; a fold-only
twin row cannot clear a CREATE. Rule 1 relies on RENAME/SWAP/
UNDROP records being logged: a later move could place an older
container into the name, making a real CREATE read as a no-op;
those moves fall inside the same lookback window and are
themselves breaks. Rule 1 also assumes a cloned, replicated or
restored container gets a new CREATED or carries a marker (a
clone/replica/share/backup key or a non-plain creationMode): if
a clone kept the source's CREATED with no marker, rule 1 would
read it as a no-op. Live data shows every clone gets a new
CREATED (verified 2026-11-05), so the assumption holds for clones.

Container-alteration guard: when a schema's or database's
LAST_ALTERED exceeds its CREATED by more than 5 seconds and is
inside the usage-window lookback, the container may have been
renamed, swapped, or undropped without a logged record, so every
column is vetoed on both paths. This covers swaps and renames
that leave no DDL record: the 3h lag guard alone cannot catch
them once its window passes. Property changes also move
LAST_ALTERED: SET COMMENT, DATA_RETENTION_TIME_IN_DAYS, and
ENABLE MANAGED ACCESS, so a container changed that way makes its
tables unprovable for max(min_age_days, 30) days; SET TAG and GRANT
do not move LAST_ALTERED. A large database clone can leave
LAST_ALTERED more than 5 seconds after CREATED. That veto costs
nothing at min_age_days ≥ 30; below that, read columns of tables
in a fresh database clone (which have no LAST_DDL) stay unproven
until the clone's LAST_ALTERED leaves the 30-day lookback.

Quoted-name rule: a table whose schema or database stored name
needs quoting (not a plain uppercase identifier, or a Snowflake
reserved keyword) is unprovable on both paths. Quoted renames,
swaps and drops are logged, and an undrop is caught by the
alteration guard, but a CREATE OR REPLACE of a quoted-lowercase
container is not logged: it can replace the container and its
tables without a record. Quoted-uppercase names are logged like
plain names. The rule stays on until a container-creation-time
rule lands.

## Dependents lineage

Any dependent of the table counts as a consumer of every column:

- `ACCOUNT_USAGE.OBJECT_DEPENDENCIES` rows referencing the table, in
  any database (views, materialized views, dynamic tables, streams).
  Like all account-usage views this lags ~3h: a dependent created
  minutes ago may not show yet.
- `INFORMATION_SCHEMA.VIEWS` definitions in the same database that
  mention the table (case-insensitive; a bare mention matches on
  identifier boundaries that also work for names starting or
  ending in a non-word character, such as `ORDERS$`; a `NULL`
  definition counts, since it cannot prove independence). The `INFORMATION_SCHEMA`
  schema itself is excluded server-side: live Snowflake lists its ~63
  system views there with `NULL` definitions, and counting them made
  every column appear consumed. Only views visible to the scan
  role are checked. A view the scan role does not own also reads
  with a `NULL` definition (`INFORMATION_SCHEMA` hides non-owner
  definitions), so it still counts as a dependent: with
  `USE SECONDARY ROLES NONE`, an owner role that would otherwise be
  active as a secondary role does not reveal the text.

One query set per table per scan (cached); per-column view parsing is
future work. A table granted to any share or database role has
invisible consumer-side dependents, so its lineage is `Unknown`:
the column is kept and no data-source failure is recorded. Any
other lookup failure is `Failed` and fails closed. Dependents
themselves return as `Known`.
The adapter declares no cleanup_list or owner capability, so those
guards read NOT APPLICABLE instead of a fake pass.

## Coverage gaps (usage UNKNOWN, never 0)

Reported counts are `ColumnReport` rows with a `Known`
`query_count` (`Known(0)` for a column with no reads in a usable
window); a usage-UNKNOWN table gets no rows (`[]`) rather than
`Unknown` counts, unless the read itself fails and raises.

- No `ACCESS_HISTORY` row for the table in the window: latency gap and
  never-queried are indistinguishable; the scan warns.
- `TRUNCATED` / `-1` sentinels at object level (consult: window-wide
  probe; shortcut: container-domain rows inside its lookback) or
  on the table's own rows, non-array `columns` (string, JSON null,
  object), empty or missing column info, a `-1` or `TRUNCATED`
  column id (matched as text, so the string sentinel never fails
  the probe), or any malformed entry (column probe).
- 1-/2-part object names ending in the table, or same-object
  spellings the exact match cannot attribute: UNKNOWN, never silently
  dropped. Fully qualified other tables stay ignored.
- Tables granted to any share, or to any database role (`SHOW
  GRANTS`): consumer reads are invisible to the provider account. A
  database role may itself be granted to a share, and `SHOW GRANTS`
  only sees grants the role is entitled to, so "not shared" is
  unprovable either way. A failed or malformed `SHOW GRANTS`
  answer (empty, missing the `granted_to` column, a short row, or
  a NULL or blank `granted_to`) is a data-source failure: the
  columns are kept and the scan exits 1.
- Hybrid and Iceberg tables: reads outside Snowflake SQL never land in
  access history, so counts would under-read. The `IS_HYBRID` and
  `IS_ICEBERG` flags parse strictly: `Y`/`YES`/`TRUE`/`T`/`1` (or
  boolean true / integer 1) mean yes, `N`/`NO`/`FALSE`/`F`/`0` (or
  false / 0) mean no, and anything else — a NULL, blank,
  unrecognised, or missing flag — is unknown and makes usage
  UNKNOWN the same way, since another engine cannot be ruled out.
- Tables missing from `ACCOUNT_USAGE.TABLES` (the existence probe
  requires `DELETED IS NULL`, so a dropped namesake does not count;
  shared/imported, or newer than the usage latency).
- Queries served from the result cache (`RESULT_SCAN`) add no
  base-object reads of their own, as does anything still inside the ~3h
  lag.
- A zero-copy `CLONE` of the table logs one read on every column in
  `ACCESS_HISTORY` (observed live). Fail-safe: it can only keep
  columns, never prune them. Cloning a DATABASE logs no reads of
  its tables.
- Replication: `LAST_DDL` is maintained only on primary databases, so
  the recency proof is refused for secondary (replicated) databases.
  Detection is `SHOW REPLICATION DATABASES` (legacy replication) plus
  `SHOW REPLICATION GROUPS` with a member check per group that is
  not known primary and whose `object_types` include `DATABASES`
  (`SHOW REPLICATION GROUPS` already lists `FAILOVER` rows, so the
  Business-Critical-only `SHOW FAILOVER GROUPS` is never issued).
  Rows match the session account read
  from `CURRENT_ACCOUNT_NAME()` / `CURRENT_ACCOUNT()` /
  `CURRENT_ORGANIZATION_NAME()` — a locator match, or a name match
  with the org agreeing — never the configured `SNOWFLAKE_ACCOUNT`,
  whose preferred `orgname-account_name` form starts with the org.
  The listings span the organization, so a first-name match could read
  a secondary as its primary. A failed lookup or an unreadable shape
  fails the table's recency checkpoint (a data-source failure, so
  the scan exits 1); ambiguity (e.g. replication rows but none for
  this account) still refuses.
  An empty member list for a visible secondary group also refuses:
  `SHOW DATABASES IN GROUP` only returns databases the role can
  `MONITOR`, so emptiness cannot mean "not a member". Groups whose
  `object_types` lack `DATABASES` cannot replicate a database and
  never refuse. An unreadable `is_primary` refuses like a possible
  secondary when the group holds this database, and is ignored
  when it cannot.
  Residual: group rows are visible only with `MONITOR` on the group, so
  a role without it detects legacy secondaries (any `USAGE` suffices
  there) but not group secondaries; grant the scan role `MONITOR` on
  replication groups (including failover groups, and on the scanned
  databases) for full coverage.
- Plain views are refused outright — scan the base table instead.
  Materialized views, external tables, and dynamic tables map to
  `Known("derived")`; other tables with a readable `IS_DYNAMIC`
  map to `Known("native")`. An unreadable `IS_DYNAMIC` (NULL, blank,
  unrecognised, or missing) on a table not already derived makes
  the kind `Failed("the IS_DYNAMIC flag could not be read")`, which
  core reads as unknown, so the column-kind guard keeps the column
  instead of treating it as stored; the schema warning names the
  unreadable `IS_DYNAMIC` flag. The scan records it under the
  `snowflake_column_kind` warning key when it is the table's only
  schema warning; a table's schema warnings are recorded as one
  joined message, so beside other schema warnings it is recorded
  under `snowflake_usage_quality`. The console prints it either way.

Only `EVENT_SOURCE = 'snowflake_sql'` counts. Identifiers follow
Snowflake rules: quoted parts keep case, unquoted parts upper-fold;
runs, holds, and tags key on the canonical stored-name FQN so
every spelling resolves to one table. For usage credit, column names
match exactly — case, whitespace, and quotes are never folded,
trimmed, or unquoted; a history name matching a stored column only
after trimming, unquoting, or casefolding reads usage UNKNOWN.
DDL keys match in both exact and normalized form for vetoes, so
either form vetoes. Snapshot presence is stricter: a column counts
as listed only on an exact stored-name match (each key verbatim,
quoted keys included), never on a trimmed, unquoted, or
case-variant twin. The docs (dict) shape's keys are lowercased by
history, so a dict key counts only verbatim: a lowercased key
refuses rather than vouching for its uppercase column, since a
case-variant twin in the window shares the rendering. The live
(array) shape's `objectName` keeps case (Snowflake 2026_01
behavior-change bundle BCR-2178/2179: dict shape to array shape,
`{"value": x}` wrappers gone). Identifiers spliced into a
statement beside bind placeholders escape `%` (the connector
interpolates only when params are passed, and those statements
always carry them), so a quoted database name containing `%`
scans like any other.

`SHOW` appears only where `INFORMATION_SCHEMA` has no equivalent: one
`LIKE`-narrowed `SHOW TABLES` for the schema-evolution flag (recency
proof) and one `SHOW GRANTS ON TABLE` (share detection), both with
exact client-side matching. Table flags always come from
`INFORMATION_SCHEMA.TABLES`.

## Known limitations (live-run checklist)

Live runs resolved some of these; the rest stay conservative:

- `DROP`/`UNDROP` records are present in `ACCESS_HISTORY` (confirmed
  live). Any dated post-cutoff entry under the table's name currently
  suppresses the unexplained-change veto, even when it is not the
  DDL that moved `LAST_DDL`.
- Whether `ACCESS_HISTORY`'s `objectId` equals
  `ACCOUNT_USAGE.TABLES.TABLE_ID`. If it does, history matching
  can pin table identity instead of trusting names.
- Container renames/swaps/undrops within the ~3h history lag are
  caught by the lag guard: if the schema's or database's
  LAST_ALTERED is within ~3h of now, every column is unproven
  on both paths. A failed lag lookup fails the table's recency
  checkpoint (a data-source failure, so the scan exits 1); a
  missing container or multiple rows still leaves columns unproven.
- A schema or database renamed, swapped, undropped, or changed by
  a property change that moves LAST_ALTERED (SET COMMENT,
  DATA_RETENTION_TIME_IN_DAYS, ENABLE MANAGED ACCESS) within
  max(min_age_days, 30) days leaves its tables unprovable: the
  container-alteration guard vetoes when LAST_ALTERED exceeds
  CREATED by more than 5 seconds inside the lookback. This costs
  availability for containers altered for any reason in that window.
- Tables in a schema or database whose stored name needs quoting
  are unprovable: a CREATE OR REPLACE of a quoted-lowercase
  container is not logged and can replace the container and its
  tables without a record, while quoted renames, swaps and drops
  are logged. The window-check also skips tables with a
  quoted table or column name.
- Table SET COMMENT and a no-op DROP COLUMN IF EXISTS move
  LAST_DDL without any DDL record, so after the cutoff they leave
  never-read columns unprovable (e.g. dbt persist_docs).
- A no-op `CREATE SCHEMA IF NOT EXISTS` is logged like a plain
  create (carrying the existing objectId) and verifies as a no-op
  under rule 1. A no-op `CREATE DATABASE IF NOT EXISTS`,
  `CREATE TABLE IF NOT EXISTS`, and `DROP DATABASE IF EXISTS`
  (absent) leave no record. A no-op `ADD COLUMN IF NOT EXISTS`
  is logged as an ADD (with the existing column's objectId) and
  vetoes that column, but does not move LAST_DDL. A logged no-op
  with a distinct creationMode not yet allowlisted still breaks.
- One unattributable container row anywhere (malformed name)
  makes every table unprovable (fail-closed, availability only).
- The container read scales with the scanned databases'
  schema/database DDL (after the server-side column-free
  exclusion), plus unattributable rows, which every table sees.
- After a failover promotion, reads made on the old primary
  before the promotion are invisible to this account's
  ACCESS_HISTORY. Whenever a table's database belongs to a
  primary failover group holding DATABASES, its columns route to
  REVIEW: usage counts may under-count for every column,
  including columns with visible reads, so nothing auto-prunes
  and a human decides. The check fires only for visible groups
  (see the residual note above); a failed or malformed group
  listing or member-list read is a data-source failure: the
  columns are kept and the scan exits 1. An empty member list
  for a failover group holding DATABASES is different: `SHOW
  DATABASES IN FAILOVER GROUP` lists only databases the role can
  `MONITOR`, so emptiness cannot mean "not a member" — the
  table's usage is unknown, the columns are kept with a warning
  naming the `MONITOR` grant, and the scan does not fail for it.
  An unreadable
  `is_primary` is a data-source failure the same way only when
  its failover group holds this database, never a secondary
  reading; a damaged flag on any other group does not fail the
  scan. Only positively
  verified membership in a primary failover group routes to
  REVIEW.

## Demo

Maintainers run a live smoke test against a real account before releases.
