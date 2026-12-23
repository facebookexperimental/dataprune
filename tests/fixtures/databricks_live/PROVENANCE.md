# Provenance — recorded Databricks shapes

Each file carries rows recorded from a trial workspace, in the shape the
adapter's query returns them. `probe` is a neutral label for the query
family, `run_utc` is when the recording ran, `sql` is the probe query
(or the derivation, for grouped rows), and `notes` says which values are
recorded and which are derived or shaped.

## Reading the files

- `columns` are the adapter query's result columns, in order; `types`
  are the connector's type names for those columns (`timestamp` is a
  naive datetime, `map` / `struct` / `array` come back as JSON strings,
  `decimal` as a decimal string, `binary` as a `0x`-prefixed hex string).
- `rows` hold JSON values; `tests/databricks_canned.py` decodes them to
  the connector's Python types.
- Derived rows (grouped detail rows, ages computed from recorded
  timestamps) are marked as derived in `notes`; they are functions of
  recorded values, not new recordings.
- Shaped variants (`coverage-late`, `coverage-empty`) reuse the recorded
  first event with an adjusted window, to exercise gates the recording
  did not hit. They are labeled as shaped.
- The trace text of recorded errors is NOT copied: error fixtures carry
  the message, class, and SQLSTATE, plus whether the diagnostic field
  held a trace. Tests attach a short synthetic trace to prove it never
  reaches output.
- Not picked: audit rows (no adapter query reads them) and tag rows
  (keep-alive work comes later). No fixture names a principal, a host,
  or a workspace id.

## Files

### `columns-demo.json`

- Probe: columns, demo table
- Run: 2026-11-16T08:48:35.975813+00:00
- SQL:

```sql
SELECT column_name, full_data_type, ordinal_position, partition_index FROM system.information_schema.columns WHERE table_catalog = 'dataprune_demo' AND table_schema = 'demo' AND table_name = 'wide_events' ORDER BY ordinal_position
```

- Notes: Recorded 40 columns, 0-based ordinals, no partition columns.

### `columns-spellings.json`

- Probe: columns, mixed-case spellings
- Run: 2026-11-12T22:20:50.191398+00:00
- SQL:

```sql
SELECT column_name, ordinal_position FROM system.information_schema.columns WHERE table_catalog = 'dataprune_probe' AND table_name LIKE '%wide%' ORDER BY ordinal_position
```

- Notes: Stored column spellings: mixed case, a space, a backtick, non-ASCII.

### `coverage-covered.json`

- Probe: lineage coverage
- Run: 2026-11-16T08:48:07.517141+00:00
- SQL:

```sql
SELECT 'table_lineage' AS src, min(event_date) AS first_day, min(event_time) AS first_event FROM system.access.table_lineage WHERE event_date >= date_sub(current_date(), 400)
UNION ALL SELECT 'column_lineage', min(event_date), min(event_time) FROM system.access.column_lineage WHERE event_date >= date_sub(current_date(), 400)
UNION ALL SELECT 'audit', min(event_date), min(event_time) FROM system.access.audit WHERE event_date >= date_sub(current_date(), 400)
```

- Notes: first_event is the recorded earliest table_lineage event_time. window_start is the probe run time minus the 7-day window, so the recorded coverage predates the window. window_start is the adapter's third coverage-query column: the reason names both instants, so the adapter returns the window start from the server.

### `coverage-empty.json`

- Probe: lineage coverage, no events
- Run: 2026-11-16T08:48:07.517141+00:00
- SQL:

```sql
SELECT 'table_lineage' AS src, min(event_date) AS first_day, min(event_time) AS first_event FROM system.access.table_lineage WHERE event_date >= date_sub(current_date(), 400)
UNION ALL SELECT 'column_lineage', min(event_date), min(event_time) FROM system.access.column_lineage WHERE event_date >= date_sub(current_date(), 400)
UNION ALL SELECT 'audit', min(event_date), min(event_time) FROM system.access.audit WHERE event_date >= date_sub(current_date(), 400)
```

- Notes: Shaped variant for the no-events gate: no lineage events recorded, so first_event is NULL and covered is NULL (min() over zero rows is NULL, not false). A gate must treat NULL as not covered, never as covered. The window start is shaped. window_start is the adapter's third coverage-query column: the reason names both instants, so the adapter returns the window start from the server.

### `coverage-late.json`

- Probe: lineage coverage, late
- Run: 2026-11-16T08:48:07.517141+00:00
- SQL:

```sql
SELECT 'table_lineage' AS src, min(event_date) AS first_day, min(event_time) AS first_event FROM system.access.table_lineage WHERE event_date >= date_sub(current_date(), 400)
UNION ALL SELECT 'column_lineage', min(event_date), min(event_time) FROM system.access.column_lineage WHERE event_date >= date_sub(current_date(), 400)
UNION ALL SELECT 'audit', min(event_date), min(event_time) FROM system.access.audit WHERE event_date >= date_sub(current_date(), 400)
```

- Notes: Shaped variant for the late-coverage gate: first_event is recorded, window_start is set shortly before it so coverage starts after the window. window_start is the adapter's third coverage-query column: the reason names both instants, so the adapter returns the window start from the server.

### `error-connect-invalid-client.json`

- Probe: connect, bad secret
- Run: 2026-11-12T22:25:03.706020+00:00
- SQL:

```sql
<connect>
```

- Notes: Recorded connect-time error. App id replaced by a neutral placeholder; context carries method, http-code, error-message.

- Error: class `None`, SQLSTATE `None`.

- Context: `{"method": "OpenSession", "http-code": null, "error-message": ""}`.

### `error-connect-invalid-token.json`

- Probe: connect, bad token
- Run: 2026-11-12T22:25:05.048863+00:00
- SQL:

```sql
<connect>
```

- Notes: Recorded connect-time error. App id replaced by a neutral placeholder; context carries method, http-code, error-message.

- Error: class `None`, SQLSTATE `None`.

- Context: `{"method": "OpenSession", "http-code": 403, "error-message": ": Invalid access token."}`.

### `error-connect-wrong-warehouse.json`

- Probe: connect, wrong warehouse
- Run: 2026-11-12T22:25:06.246087+00:00
- SQL:

```sql
<connect>
```

- Notes: Recorded connect-time error. App id replaced by a neutral placeholder; context carries method, http-code, error-message.

- Error: class `None`, SQLSTATE `None`.

- Context: `{"method": "OpenSession", "http-code": 403, "error-message": "PERMISSION_DENIED: <principal> is not authorized to use this SQL Endpoint. Please contact your administrator."}`.

### `error-not-found.json`

- Probe: not-found error
- Run: 2026-11-12T22:24:24.549180+00:00
- SQL:

```sql
DESCRIBE TABLE dataprune_probe.nope.nope
```

- Notes: Recorded NOT_FOUND error. Message, class, and SQLSTATE below; the trace text is not copied.

- Error: class `TABLE_OR_VIEW_NOT_FOUND`, SQLSTATE `42P01`.

- Trace in diagnostic field: `True`.

### `error-permission-catalog.json`

- Probe: permission error, catalog
- Run: 2026-11-12T22:21:48.409392+00:00
- SQL:

```sql
DESCRIBE TABLE <catalog>.t.np_ctrl
```

- Notes: Recorded permission error with no error class and no SQLSTATE. Principal and catalog replaced by neutral placeholders. The trace text is not copied.

- Error: class `None`, SQLSTATE `None`.

- Trace in diagnostic field: `True`.

### `error-permission-schema.json`

- Probe: permission error, schema
- Run: 2026-11-12T22:24:24.816608+00:00
- SQL:

```sql
SELECT count(*) FROM system.query.history WHERE start_time >= current_timestamp() - INTERVAL 1 HOUR
```

- Notes: Recorded permission error for a system schema the principal cannot use. Principal replaced by a neutral placeholder. The trace text is not copied.

- Error: class `INSUFFICIENT_PERMISSIONS`, SQLSTATE `42501`.

- Trace in diagnostic field: `True`.

### `error-timeout.json`

- Probe: timeout error
- Run: 2026-11-12T22:24:36.841550+00:00
- SQL:

```sql
SELECT sum(x.id * y.id) FROM range(200000) x CROSS JOIN range(200000) y
```

- Notes: Recorded statement-timeout error. The diagnostic field echoes the message; no stack trace.

- Error: class `None`, SQLSTATE `None`.

- Trace in diagnostic field: `False`.

### `lineage-detail-view-mediated.json`

- Probe: lineage detail, view-mediated read
- Run: 2026-11-16T08:57:49.801263+00:00
- SQL:

```sql
Recorded column-lineage detail rows for a read through a view.
```

- Notes: The read reaches the source through view expansion: direct_access is false, target is a view.

### `lineage-targets-clones.json`

- Probe: lineage targets, clone source
- Run: 2026-11-16T08:57:59.130430+00:00
- SQL:

```sql
Distinct (target, target_type) from recorded table-lineage detail rows.
```

- Notes: Clones are consumers: a deep clone, a shallow clone, and a replaced clone target.

### `lineage-targets-empty.json`

- Probe: lineage targets, demo table
- Run: 2026-11-16T08:57:59.130430+00:00
- SQL:

```sql
Distinct (target, target_type) from recorded table-lineage detail rows.
```

- Notes: No recorded target for the demo table: no downstream consumers.

### `lineage-targets-self.json`

- Probe: lineage targets, self-target
- Run: 2026-11-16T08:57:59.130430+00:00
- SQL:

```sql
Distinct (target, target_type) from recorded table-lineage detail rows.
```

- Notes: A write targeting its own table: the source is its own consumer, excluded by the self rule.

### `lineage-targets-view.json`

- Probe: lineage targets, view base
- Run: 2026-11-16T08:57:59.130430+00:00
- SQL:

```sql
Distinct (target, target_type) from recorded table-lineage detail rows.
```

- Notes: A view created over the base table is a consumer.

### `lineage-view-events.json`

- Probe: lineage view events
- Run: 2026-11-16T08:57:59.130430+00:00
- SQL:

```sql
Newest event_time per VIEW target from recorded table-lineage detail rows.
```

- Notes: Newest lineage event per view, as Unix seconds.

### `lineage-views.json`

- Probe: lineage views, demo catalog
- Run: 2026-11-16T08:48:55.205291+00:00
- SQL:

```sql
SELECT table_catalog, table_schema, table_name, view_definition FROM system.information_schema.views WHERE table_schema <> 'information_schema'
```

- Notes: Recorded view definition; altered_epoch from the recorded last_altered of the same view. The definition names the base table, not the demo table.

### `read-events-clones.json`

- Probe: read events, clone source
- Run: 2026-11-16T08:57:59.130430+00:00
- SQL:

```sql
Derived from recorded table- and column-lineage detail rows over the recorded window.
```

- Notes: Three clone reads, all with targets, so no column-less reads.

### `read-events-column-less.json`

- Probe: read events, column-less reads
- Run: 2026-11-16T08:57:59.130430+00:00
- SQL:

```sql
Derived from recorded table- and column-lineage detail rows over the recorded window.
```

- Notes: Read events for dataprune_probe.b.t03: one event with no target and no column rows, so the column-less gate fires.

### `read-events-none.json`

- Probe: read events, none
- Run: 2026-11-16T08:48:39.274139+00:00
- SQL:

```sql
WITH t AS (SELECT DISTINCT event_id FROM system.access.table_lineage WHERE event_date >= date_sub(current_date(), 2) AND event_time >= timestampadd(DAY, -1, current_timestamp()) AND source_table_full_name = 'dataprune_demo.demo.wide_events'),
c AS (SELECT DISTINCT event_id FROM system.access.column_lineage WHERE event_date >= date_sub(current_date(), 3) AND source_table_full_name = 'dataprune_demo.demo.wide_events')
SELECT (SELECT COUNT(*) FROM t) AS read_events, (SELECT COUNT(*) FROM t LEFT ANTI JOIN c USING (event_id)) AS column_less_events
```

- Notes: Recorded read-events query for a window with no read events.

### `read-events.json`

- Probe: read events, demo table
- Run: 2026-11-16T08:57:59.130430+00:00
- SQL:

```sql
Derived from recorded table- and column-lineage detail rows over the recorded window.
```

- Notes: Eight read events, all with column rows, so no column-less reads.

### `reads-casefold.json`

- Probe: reads per column, mixed-case spellings
- Run: 2026-11-16T08:57:49.801263+00:00
- SQL:

```sql
Grouped detail rows by source_column_name, counting distinct event_id.
```

- Notes: Derived from recorded column-lineage detail rows: the query spelling is kept, one event per spelling.

### `reads-empty.json`

- Probe: reads per column, none
- Run: 2026-11-16T08:48:36.585931+00:00
- SQL:

```sql
SELECT source_column_name, COUNT(DISTINCT event_id) AS reads FROM system.access.column_lineage WHERE event_date >= date_sub(current_date(), 2) AND event_time >= timestampadd(DAY, -1, current_timestamp()) AND source_table_full_name = 'dataprune_demo.demo.wide_events' GROUP BY source_column_name
```

- Notes: Recorded reads query for a window with no column rows.

### `reads-per-column.json`

- Probe: reads per column, demo table
- Run: 2026-11-16T08:47:32.373829+00:00
- SQL:

```sql
SELECT source_column_name, count(DISTINCT event_id) AS reads FROM system.access.column_lineage
WHERE event_date >= date_sub(current_date(), 6) AND source_table_full_name = 'dataprune_demo.demo.wide_events' GROUP BY 1 ORDER BY 1
```

- Notes: Recorded per-column distinct events for the demo table. The 28 unlisted columns read zero.

### `recency-container-renamed.json`

- Probe: recency, renamed containers
- Run: 2026-11-12T22:17:08.592740+00:00
- SQL:

```sql
Recorded created/last_altered of a renamed schema and a renamed catalog.
```

- Notes: Schema and catalog renames move the container's last_altered.

### `recency-demo.json`

- Probe: recency, demo table
- Run: 2026-11-16T08:48:51.478467+00:00
- SQL:

```sql
SELECT t.created, t.last_altered, s.created AS schema_created, s.last_altered AS schema_last_altered, c.created AS catalog_created, c.last_altered AS catalog_last_altered, current_timestamp() AS server_now
FROM system.information_schema.tables t JOIN system.information_schema.schemata s ON s.catalog_name = t.table_catalog AND s.schema_name = t.table_schema JOIN system.information_schema.catalogs c ON c.catalog_name = t.table_catalog
WHERE t.table_catalog = 'dataprune_demo' AND t.table_schema = 'demo' AND t.table_name = 'wide_events'
```

- Notes: Ages in seconds from the recorded created/last_altered values with server_now at the probe run. Table never altered (gap 0); container gaps are a few seconds.

### `recency-renamed.json`

- Probe: recency, renamed / moved / undropped tables
- Run: 2026-11-12T22:17:08.592740+00:00
- SQL:

```sql
Ages from the recorded created/last_altered of tables renamed, moved, and dropped-then-undropped, with their containers.
```

- Notes: One row per table, in the order renamed, moved, undropped. Each was altered after creation: renames, moves, and undrops all move last_altered.

### `recency-replaced.json`

- Probe: recency, replaced table
- Run: 2026-11-12T22:17:08.592740+00:00
- SQL:

```sql
Ages from the recorded created/last_altered of a table rebuilt after creation.
```

- Notes: Table rebuilt after creation: created is old, last_altered is new (gap over 100 s), with the recorded ages of its schema and catalog.

### `share-membership-none.json`

- Probe: share membership
- Run: 2026-11-16T08:48:56.294091+00:00
- SQL:

```sql
SELECT share_name FROM system.information_schema.table_share_usage WHERE catalog_name = 'dataprune_demo' AND schema_name = 'demo' AND table_name = 'wide_events' UNION ALL SELECT share_name FROM system.information_schema.schema_share_usage WHERE catalog_name = 'dataprune_demo' AND schema_name = 'demo'
```

- Notes: Recorded share-membership query for an unshared table: zero rows.

### `share-membership-schema.json`

- Probe: share membership
- Run: 2026-11-16T17:00:41.420884+00:00
- SQL:

```sql
SELECT share_name, catalog_name, schema_name FROM system.information_schema.schema_share_usage WHERE catalog_name LIKE 'dataprune%'
```

- Notes: Recorded schema-level row, share_name column only.

### `share-membership-table.json`

- Probe: share membership
- Run: 2026-11-16T17:00:41.014044+00:00
- SQL:

```sql
SELECT share_name, catalog_name, schema_name, table_name FROM system.information_schema.table_share_usage WHERE catalog_name LIKE 'dataprune%'
```

- Notes: Recorded table-level row, share_name column only.

### `share-proof-listing-after.json`

- Probe: share proof listing
- Run: 2026-11-16T17:00:40.691602+00:00
- SQL:

```sql
SELECT privilege_type, grantee = current_user() AS to_me FROM system.information_schema.metastore_privileges
```

- Notes: Recorded privilege listing after the grant: the USE_SHARE row is spelled with an underscore. The space-spelled query returned zero rows even after the grant.

### `share-proof-listing-before.json`

- Probe: share proof listing
- Run: 2026-11-16T17:00:34.255672+00:00
- SQL:

```sql
SELECT privilege_type, grantee = current_user() AS to_me FROM system.information_schema.metastore_privileges
```

- Notes: Recorded privilege listing before the grant: no USE_SHARE row.

### `share-proof-none.json`

- Probe: share proof, no grant visible
- Run: 2026-11-16T17:00:34.255672+00:00
- SQL:

```sql
SELECT privilege_type, grantee = current_user() AS to_me FROM system.information_schema.metastore_privileges
```

- Notes: n counts the USE_SHARE rows in the recorded privilege listing before the grant.

### `share-proof.json`

- Probe: share proof, grant visible
- Run: 2026-11-16T17:00:40.691602+00:00
- SQL:

```sql
SELECT privilege_type, grantee = current_user() AS to_me FROM system.information_schema.metastore_privileges
```

- Notes: n counts the USE_SHARE rows in the recorded privilege listing after the grant.

### `table-meta-demo.json`

- Probe: table meta, demo table
- Run: 2026-11-16T08:48:35.273257+00:00
- SQL:

```sql
SELECT table_type, data_source_format, created, last_altered, storage_path FROM system.information_schema.tables WHERE table_catalog = 'dataprune_demo' AND table_schema = 'demo' AND table_name = 'wide_events'
```

- Notes: First two columns of the recorded table row.

### `table-meta-view.json`

- Probe: table meta, view
- Run: 2026-11-12T22:21:44.312301+00:00
- SQL:

```sql
SELECT table_name, table_type, data_source_format, created, last_altered, storage_path IS NOT NULL AS has_path FROM system.information_schema.tables WHERE table_catalog = 'dataprune_demo' ORDER BY 1
```

- Notes: Recorded information-schema row for a view.

### `tables-mixed-case.json`

- Probe: tables, mixed-case names
- Run: 2026-11-12T22:20:49.878682+00:00
- SQL:

```sql
SELECT table_schema, table_name FROM system.information_schema.tables WHERE table_catalog = 'dataprune_probe' AND table_schema LIKE '%probe%'
```

- Notes: Schema and table were created mixed-case; the catalog stores both lowercase, while column names keep their case.

### `types-round-trip.json`

- Probe: type round-trip
- Run: 2026-11-12T22:24:06.814844+00:00
- SQL:

```sql
SELECT current_timestamp() AS ts, current_date() AS d, CAST('2026-11-10 12:00:00' AS TIMESTAMP_NTZ) AS ts_ntz, map('k', 1) AS m, named_struct('x', 1, 'y', 'a') AS s, array(1, 2) AS arr, CAST(1.5 AS DECIMAL(10,2)) AS dec, CAST(NULL AS STRING) AS n, X'CAFE' AS bin
```

- Notes: One recorded row per connector type: timestamps are naive datetimes, MAP/STRUCT/ARRAY come back as JSON strings, DECIMAL as a decimal string, BINARY as a hex string.
