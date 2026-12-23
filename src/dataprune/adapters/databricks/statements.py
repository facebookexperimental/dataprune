# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Every SQL statement the adapter builds, as module constants.

The statement allowlist compares executed SQL against these templates, so
a statement the adapter does not build is refused before it runs.
"""

from __future__ import annotations

IDENTITY_SQL = "SELECT current_user(), current_catalog(), current_schema()"

TABLE_META_SQL = (
    "SELECT table_type, data_source_format "
    "FROM system.information_schema.tables "
    "WHERE table_catalog = :cat AND table_schema = :sch AND table_name = :tbl"
)

COLUMNS_SQL = (
    "SELECT column_name, full_data_type, ordinal_position, partition_index "
    "FROM system.information_schema.columns "
    "WHERE table_catalog = :cat AND table_schema = :sch AND table_name = :tbl "
    "ORDER BY ordinal_position"
)

# Age proof: ages and gaps in seconds, computed on the server relative
# to the bound scan instant, so one scan judges every table against the
# same time. The display columns carry the table's raw timestamps the
# refusal reasons render. The Delta check reads data_source_format from
# the cached table meta, not from this row.
RECENCY_SQL = (
    "SELECT t.table_type, "
    ":scan_epoch - unix_timestamp(t.created) AS t_age, "
    ":scan_epoch - unix_timestamp(t.last_altered) AS t_alt_age, "
    "unix_timestamp(t.last_altered) - unix_timestamp(t.created) AS t_gap, "
    ":scan_epoch - unix_timestamp(s.last_altered) AS s_alt_age, "
    "unix_timestamp(s.last_altered) - unix_timestamp(s.created) AS s_gap, "
    ":scan_epoch - unix_timestamp(c.last_altered) AS c_alt_age, "
    "unix_timestamp(c.last_altered) - unix_timestamp(c.created) AS c_gap, "
    "t.created, t.last_altered "
    "FROM system.information_schema.tables t "
    "JOIN system.information_schema.schemata s "
    "ON s.catalog_name = t.table_catalog AND s.schema_name = t.table_schema "
    "JOIN system.information_schema.catalogs c ON c.catalog_name = t.table_catalog "
    "WHERE t.table_catalog = :cat AND t.table_schema = :sch AND t.table_name = :tbl"
)

# Coverage, once per scan: lineage coverage, doubling as the system.access probe.
# The server compares coverage against the window start derived from the
# bound scan instant, so the reason can name both instants.
COVERAGE_SQL = (
    "SELECT min(event_time) <= timestampadd(DAY, -:days, timestamp_seconds(:scan_epoch)) AS covered, "
    "min(event_time) AS first_event, "
    "timestampadd(DAY, -:days, timestamp_seconds(:scan_epoch)) AS window_start "
    "FROM system.access.table_lineage "
    "WHERE event_date >= date_sub(to_date(timestamp_seconds(:scan_epoch)), 400)"
)

# Share proof, once per scan: whether the principal can prove share membership.
# Without USE SHARE the principal sees no share usage, so membership is
# unverifiable and every table reads UNKNOWN.
USE_SHARE_PROOF_SQL = (
    "SELECT count(*) AS n FROM system.information_schema.metastore_privileges "
    "WHERE privilege_type = 'USE_SHARE' "
    "AND (grantee = current_user() OR is_account_group_member(grantee))"
)

# Share membership, per table: share membership through the table or its schema.
SHARE_MEMBERSHIP_SQL = (
    "SELECT share_name FROM system.information_schema.table_share_usage "
    "WHERE catalog_name = :cat AND schema_name = :sch AND table_name = :tbl "
    "UNION ALL "
    "SELECT share_name FROM system.information_schema.schema_share_usage "
    "WHERE catalog_name = :cat AND schema_name = :sch"
)

USAGE_GATE_STATEMENTS = (COVERAGE_SQL, USE_SHARE_PROOF_SQL, SHARE_MEMBERSHIP_SQL)

# Reads, per table: distinct lineage events per column. Every entity type and
# both direct-access values count: the query filters on neither, so
# view-mediated rows count like direct rows.
USAGE_READS_SQL = (
    "SELECT source_column_name, count(DISTINCT event_id) AS reads "
    "FROM system.access.column_lineage "
    "WHERE event_date >= date_sub(to_date(timestamp_seconds(:scan_epoch)), :days + 1) "
    "AND event_time >= timestampadd(DAY, -:days, timestamp_seconds(:scan_epoch)) "
    "AND lower(source_table_full_name) = :fqn "
    "GROUP BY source_column_name"
)

# Read events, per table: read events, and read events that carried no column rows.
# An event with a target (a clone, a CTAS, a CREATE VIEW) is a write, not
# a column-less read. The column side intentionally carries no event_time
# filter: its date range is a superset of the event side's window.
USAGE_READ_EVENTS_SQL = (
    "WITH t AS ("
    "SELECT event_id, bool_or(target_type IS NOT NULL) AS writes "
    "FROM system.access.table_lineage "
    "WHERE event_date >= date_sub(to_date(timestamp_seconds(:scan_epoch)), :days + 1) "
    "AND event_time >= timestampadd(DAY, -:days, timestamp_seconds(:scan_epoch)) "
    "AND lower(source_table_full_name) = :fqn "
    "GROUP BY event_id), "
    "c AS ("
    "SELECT DISTINCT event_id FROM system.access.column_lineage "
    "WHERE event_date >= date_sub(to_date(timestamp_seconds(:scan_epoch)), :days + 2) "
    "AND lower(source_table_full_name) = :fqn) "
    "SELECT count(*) AS read_events, "
    "count_if(NOT t.writes AND c.event_id IS NULL) AS column_less_reads "
    "FROM t LEFT JOIN c ON c.event_id = t.event_id"
)

USAGE_COUNT_STATEMENTS = (USAGE_READS_SQL, USAGE_READ_EVENTS_SQL)

# --- Lineage ----------------------------------------------------------
# Lineage events naming this table as a source, over the 395-day
# retention period. Catalog views in the table's catalog, with
# definitions and alteration times. The newest lineage event per view
# in the catalog, to judge whether a view without a readable definition
# has been observed in its current form.

LINEAGE_CONSUMERS_SQL = (
    "SELECT coalesce(target_table_full_name, target_path) AS consumer, target_type "
    "FROM system.access.table_lineage "
    "WHERE event_date >= date_sub(to_date(timestamp_seconds(:scan_epoch)), 395) "
    "AND lower(source_table_full_name) = :fqn AND target_type IS NOT NULL "
    "GROUP BY 1, 2"
)

LINEAGE_CATALOG_VIEWS_SQL = (
    "SELECT t.table_schema, t.table_name, v.view_definition, "
    "unix_timestamp(t.last_altered) AS altered_epoch "
    "FROM system.information_schema.tables t "
    "LEFT JOIN system.information_schema.views v "
    "ON v.table_catalog = t.table_catalog AND v.table_schema = t.table_schema "
    "AND v.table_name = t.table_name "
    "WHERE t.table_catalog = :cat AND t.table_type = 'VIEW' "
    "AND t.table_schema <> 'information_schema'"
)

LINEAGE_VIEW_EVENTS_SQL = (
    "SELECT lower(target_table_full_name) AS view_name, "
    "max(unix_timestamp(event_time)) AS last_event_epoch "
    "FROM system.access.table_lineage "
    "WHERE event_date >= date_sub(to_date(timestamp_seconds(:scan_epoch)), 395) "
    "AND target_type = 'VIEW' AND lower(target_table_catalog) = :cat "
    "GROUP BY 1"
)

LINEAGE_STATEMENTS = (
    LINEAGE_CONSUMERS_SQL,
    LINEAGE_CATALOG_VIEWS_SQL,
    LINEAGE_VIEW_EVENTS_SQL,
)

# Warehouse clock, once per scan: the server instant in microseconds,
# checked against the client bracket before any warehouse read.
WAREHOUSE_CLOCK_SQL = "SELECT unix_micros(current_timestamp())"

ALLOWED_STATEMENTS = (
    IDENTITY_SQL,
    TABLE_META_SQL,
    COLUMNS_SQL,
    RECENCY_SQL,
    WAREHOUSE_CLOCK_SQL,
    *USAGE_GATE_STATEMENTS,
    *USAGE_COUNT_STATEMENTS,
    *LINEAGE_STATEMENTS,
)
