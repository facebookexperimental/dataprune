# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Canned Snowflake connection for adapter tests: a scripted cursor over the adapter's SQL.

``FakeScript`` holds the scenario; ``FakeCursor`` answers each statement the
adapter sends from it; ``make_adapter`` builds an adapter over the fake.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import UTC, timedelta

from snowflake_semantic_fake import (
    _escape_char_from_sql,
    _like_to_regex,
    check_show_statements,
)

from dataprune.adapters.snowflake import (
    SnowflakeAdapter,
    SnowflakeAdapterError,
    _split_table,
)
from dataprune.core import clock as _product_clock

TABLE = "DATAPRUNE_DEMO.DEMO.WIDE_EVENTS"
FQN = "DATAPRUNE_DEMO.DEMO.WIDE_EVENTS"


@dataclass
class FakeScript:
    columns: list[str] = field(default_factory=lambda: ["A", "B", "C"])
    table_type: str | None = "BASE TABLE"
    table_exists: bool = True
    usage_agg_rows: list[tuple[object, object, object]] = field(default_factory=list)
    usage_probe_rows: list[tuple[str, ...]] = field(default_factory=list)
    sentinel_rows: list[tuple[str, ...]] = field(default_factory=list)
    grant_rows: list[tuple] | None = None
    grant_columns: tuple[str, ...] | None = None
    show_tables_rows: list[tuple] | None = None
    replication_rows: list[tuple] | None = None
    replication_columns: tuple[str, ...] | None = None
    session_identity: tuple | None = None
    replication_groups_rows: list[tuple] = field(default_factory=list)
    failover_groups_rows: list[tuple] = field(default_factory=list)
    group_members_rows: dict[str, list[tuple]] = field(default_factory=dict)
    observed_rows: list[tuple[str, str]] = field(default_factory=list)
    ddl_rows: list[tuple[str, str]] = field(default_factory=list)
    ddl_sentinel_rows: list[tuple] = field(default_factory=list)
    # Current CREATED per container, keyed ("SCHEMA", "DB.SCHEMA") /
    # ("DATABASE", "DB") in stored form (quoted parts verbatim,
    # unquoted upper-folded); absent = CREATED unknown (the row
    # still exists, with an old LAST_ALTERED, below).
    container_created: dict[tuple[str, str], object] = field(default_factory=dict)
    # Current LAST_ALTERED per container, same keys. Default is
    # CREATED (an unaltered container); when neither is set, the
    # row exists with CREATED unknown and LAST_ALTERED old (400d)
    # for the scenario table's own containers only, so the lag
    # check passes and rule 1 does not verify. Any other container
    # name returns no row: a wrong-cased lookup must not read as
    # the scenario table's container.
    container_last_altered: dict[tuple[str, str], object] = field(default_factory=dict)
    # Containers whose SCHEMATA/DATABASES lookup returns no rows
    # (missing container -> fail closed).
    container_missing: set[tuple[str, str]] = field(default_factory=set)
    dependency_rows: list[tuple[object, object, object, object]] = field(default_factory=list)
    view_rows: list[tuple[str, str, object]] = field(default_factory=list)
    column_types: dict[str, object] = field(default_factory=dict)
    raise_on: str | None = None
    error_text: str | None = None
    raise_errno: int | None = None
    created: object = None
    last_ddl: object = None
    last_ddl_is_null: bool = False
    show_evolution: str = "N"
    is_dynamic: object = "NO"
    is_hybrid: object = "NO"
    is_iceberg: object = "NO"
    in_account_usage: bool = True
    # The warehouse clock: an absolute value served as-is (a
    # datetime, or garbage for the unreadable-clock tests), else the
    # client clock as the product sees it plus this offset. The
    # default reads through the product's own datetime binding, so
    # the pinned-clock fixtures and the moved-clock CI job move the
    # fake and the product together (no skew by default).
    server_now: object = None
    server_skew: timedelta | None = None


def fake_container_times(
    script: FakeScript,
    key: tuple[str, str],
    scenario_table: str = TABLE,
    extra_tables: frozenset[tuple[str, str]] | None = None,
) -> list[tuple]:
    """(CREATED, LAST_ALTERED) rows for a container lookup.

    CREATED comes from container_created (a list means several
    rows). LAST_ALTERED comes from container_last_altered, default
    CREATED; when neither is set, the row exists with CREATED
    unknown and LAST_ALTERED old (400d) for the scenario tables'
    own exact containers only, so the lag check passes and rule 1
    does not verify. Any other container name returns no row.
    container_missing means no rows. Explicitly configured rows
    are served for any container; only the default is restricted.
    The scenario tables are the constructor's table plus every
    table the adapter has looked up through the TABLES query, so
    one adapter scanning a second table in another database or
    schema still finds that table's containers.
    """
    from datetime import datetime, timedelta

    if key in script.container_missing:
        return []
    created = script.container_created.get(key)
    last = script.container_last_altered.get(key, created)
    if created is None and last is None:
        own: set[tuple[str, str]] = set()
        try:
            db, sch, _name = _split_table(scenario_table, None, None)
        except SnowflakeAdapterError:
            db, sch = None, None
        if db is not None and sch is not None:
            own.add(("SCHEMA", f"{db}.{sch}"))
            own.add(("DATABASE", db))
        for extra_db, extra_sch in extra_tables or ():
            own.add(("SCHEMA", f"{extra_db}.{extra_sch}"))
            own.add(("DATABASE", extra_db))
        if key not in own:
            return []
        last = datetime.now(UTC) - timedelta(days=400)
    if isinstance(created, list):
        if isinstance(last, list):
            return list(zip(created, last))
        return [(c, last) for c in created]
    return [(created, last)]


def _fake_from_db(sql: str, view: str) -> str:
    """Database qualifier of a ``<db>.INFORMATION_SCHEMA.<view>`` read.

    Parses the FROM identifier strictly (quoted with "" escapes, or
    bare): a malformed qualifier errors instead of mis-matching,
    like Snowflake's parser. Unqualified reads are rejected in
    ``FakeCursor.execute`` before dispatch.
    """
    import re as _re

    match = _re.search(rf"FROM\s+\"((?:[^\"]|\"\")*)\"\.INFORMATION_SCHEMA\.{view}", sql)
    if match is not None:
        return match.group(1).replace('""', '"')
    match = _re.search(rf"FROM\s+([A-Za-z_][A-Za-z0-9_$]*)\.INFORMATION_SCHEMA\.{view}", sql)
    if match is not None:
        return match.group(1)
    raise AssertionError(f"malformed FROM identifier for {view} in {sql!r}")


def _fake_plain_string(value: object) -> str | None:
    """A plain string, or the value of a {"value": ...} wrapper, else None."""
    if isinstance(value, str):
        return value
    if isinstance(value, dict) and isinstance(value.get("value"), str):
        return value.get("value")
    return None


class FakeCursor:
    """Canned-row cursor emulating Snowflake's documented semantics.

    Server-side predicates are emulated, with a doc-cited note on
    their NULL and case behavior: session context (no current
    database), VARIANT nulls, domain filters, TABLE IN/LIKE name
    filters, exact stored-name matches. Sentinel probes are
    canned: the scenario lists the rows that hit; the scoped probe
    additionally emulates the domain filter and the time window
    for rows that carry timestamps (timeless rows count as
    inside). Role visibility and warehouse/session context
    are not modeled: every read succeeds as if the role saw
    it and a warehouse were active.
    """

    def __init__(self, script: FakeScript, table: str = TABLE) -> None:
        self.script = script
        self.scenario_table = table
        # (database, schema) pairs the adapter has looked up through
        # the TABLES query: each is a scenario table, so its
        # containers get the default container row too.
        self.tables_seen: set[tuple[str, str]] = set()
        # The default CREATED is computed once: the real catalog
        # stores timestamps, so repeated TABLES reads return the
        # identical value.
        self._default_created = None
        self.executed: list[str] = []
        self.params: list[tuple[object, ...]] = []
        self._rendered_sql = ""
        self.description = (("QUERY_ID",), ("BASE_OBJECTS_ACCESSED",))

    def _script_created(self):
        """The scenario CREATED: explicit, or the cached 400-day default."""
        if self.script.created is not None:
            return self.script.created
        if self._default_created is None:
            from datetime import datetime, timedelta

            self._default_created = datetime.now(UTC) - timedelta(days=400)
        return self._default_created

    def _effective_last_ddl(self, created):
        """LAST_DDL as served: explicit, NULL-flagged, or CREATED."""
        if self.script.last_ddl_is_null:
            return None
        if self.script.last_ddl is None:
            return created
        return self.script.last_ddl

    def execute(self, sql, params=None):
        self.executed.append(sql)
        self.params.append(tuple(params or ()))
        if (
            "INFORMATION_SCHEMA.TABLES" in sql
            and params is not None
            and len(params) >= 2
            and all(isinstance(part, str) for part in params[:2])
        ):
            # The adapter looked this table up: its containers are
            # scenario containers, with the default row.
            self.tables_seen.add((params[0], params[1]))
        if self.script.raise_on and self.script.raise_on in sql:
            exc = RuntimeError(self.script.error_text or "boom")
            if self.script.raise_errno is not None:
                exc.errno = self.script.raise_errno  # type: ignore[attr-defined]
            raise exc
        import re as _re

        # Snowflake has no current database for this session: an
        # unqualified INFORMATION_SCHEMA reference fails, so the
        # adapter must qualify every one with its database.
        if _re.search(r"(?<![\w\".])INFORMATION_SCHEMA\.", sql):
            raise RuntimeError(
                "This session does not have a current database. "
                "Call 'USE DATABASE', or use a fully-qualified name."
            )
        # The driver interpolates pyformat params client-side, and
        # only when params are passed: a placeholder/param mismatch
        # or a stray % raises there, a doubled %% renders one
        # literal %, and an empty-params statement keeps its text.
        # Mirror that rendering for FROM parsing, like the
        # connector's own preprocessing.
        self._rendered_sql = sql
        if params:
            try:
                self._rendered_sql = sql % tuple(params)
            except (TypeError, ValueError) as exc:
                raise AssertionError(
                    f"pyformat mismatch for {sql!r} with {tuple(params)!r}: {exc}"
                ) from exc
        # SHOW grammar is validated against the documented
        # templates (the adapter's SHOWs are string-built).
        if sql.strip().upper().startswith("SHOW "):
            check_show_statements(sql)
        self._sql = sql
        return self

    def fetchall(self):
        sql = self._sql
        if sql.startswith("SHOW GRANTS"):
            self.description = (
                ("created_on",),
                ("privilege",),
                ("granted_on",),
                ("name",),
                ("granted_to",),
                ("grantee_name",),
                ("grant_option",),
                ("granted_by",),
            )
            if self.script.grant_columns is not None:
                self.description = tuple((name,) for name in self.script.grant_columns)
            if self.script.grant_rows is not None:
                return list(self.script.grant_rows)
            return [
                (None, "OWNERSHIP", "TABLE", "WIDE_EVENTS", "ROLE", "SYSADMIN", False, "SYSADMIN")
            ]
        if sql.startswith("SHOW TABLES"):
            import re as re_lib

            self.description = (("created_on",), ("name",), ("enable_schema_evolution",))
            if self.script.show_tables_rows is not None:
                return list(self.script.show_tables_rows)
            match = re_lib.search(r"LIKE '((?:[^']|'')*)'", sql)
            name = match.group(1).replace("''", "'") if match else ""
            return [(None, name, self.script.show_evolution)]
        if sql.startswith("SELECT CURRENT_ACCOUNT_NAME()"):
            self.description = (
                ("CURRENT_ACCOUNT_NAME()",),
                ("CURRENT_ACCOUNT()",),
                ("CURRENT_ORGANIZATION_NAME()",),
            )
            if self.script.session_identity is not None:
                return [tuple(self.script.session_identity)]
            # Doc-shaped default: lowercase name and org, name !=
            # locator, so name/locator/org handling stay distinguishable.
            return [("my_account1", "XY12345", "myorg")]
        if sql.startswith("SELECT CURRENT_TIMESTAMP()"):
            self.description = (("CURRENT_TIMESTAMP()",),)
            if self.script.server_now is not None:
                return [(self.script.server_now,)]
            now = _product_clock.datetime.now(UTC)
            if self.script.server_skew is not None:
                now = now + self.script.server_skew
            return [(now,)]
        if sql.startswith("SHOW REPLICATION DATABASES"):
            self.description = (
                ("name",),
                ("is_primary",),
                ("account_name",),
                ("account_locator",),
                ("organization_name",),
            )
            if self.script.replication_columns is not None:
                self.description = tuple((name,) for name in self.script.replication_columns)
            if self.script.replication_rows is not None:
                width = len(self.description)
                return [tuple(r) + (None,) * (width - len(r)) for r in self.script.replication_rows]
            return []
        if sql.startswith("SHOW REPLICATION GROUPS"):
            self.description = (
                ("account_name",),
                ("name",),
                ("type",),
                ("is_primary",),
                ("account_locator",),
                ("organization_name",),
                ("object_types",),
            )
            width = len(self.description)
            return [
                tuple(r) + (None,) * (width - len(r)) for r in self.script.replication_groups_rows
            ]
        if sql.startswith("SHOW FAILOVER GROUPS"):
            self.description = (
                ("account_name",),
                ("name",),
                ("type",),
                ("is_primary",),
                ("account_locator",),
                ("organization_name",),
                ("object_types",),
            )
            width = len(self.description)
            return [tuple(r) + (None,) * (width - len(r)) for r in self.script.failover_groups_rows]
        if sql.startswith("SHOW DATABASES IN"):
            import re as re_lib

            self.description = (("name",),)
            match = re_lib.search(r'GROUP "((?:[^"]|"")*)"', sql)
            group = match.group(1).replace('""', '"') if match else ""
            return list(self.script.group_members_rows.get(group, []))
        if "INFORMATION_SCHEMA.COLUMNS" in sql:
            self.description = (("COLUMN_NAME",), ("DATA_TYPE",))
            return [(c, self.script.column_types.get(c, "TEXT")) for c in self.script.columns]
        if "INFORMATION_SCHEMA.SCHEMATA" in sql:
            # Container CREATED/LAST_ALTERED lookup (rule 1 + lag
            # guard): the DB comes from the FROM clause, the schema
            # from the bound param.
            self.description = (("CREATED",), ("LAST_ALTERED",))
            db_part = _fake_from_db(self._rendered_sql, "SCHEMATA")
            (sch_param,) = self.params[-1]
            # Exact stored-form match: a quoted "demo" is not DEMO.
            return fake_container_times(
                self.script,
                ("SCHEMA", f"{db_part}.{sch_param}"),
                self.scenario_table,
                frozenset(self.tables_seen),
            )
        if "INFORMATION_SCHEMA.DATABASES" in sql:
            self.description = (("CREATED",), ("LAST_ALTERED",))
            _fake_from_db(self._rendered_sql, "DATABASES")  # strict FROM parse
            (db_param,) = self.params[-1]
            return fake_container_times(
                self.script,
                ("DATABASE", str(db_param)),
                self.scenario_table,
                frozenset(self.tables_seen),
            )
        if "INFORMATION_SCHEMA.TABLES" in sql:
            self.description = (
                ("TABLE_TYPE",),
                ("CREATED",),
                ("LAST_DDL",),
                ("IS_DYNAMIC",),
                ("IS_HYBRID",),
                ("IS_ICEBERG",),
            )
            if not self.script.table_exists:
                return []

            created = self._script_created()
            last_ddl = self._effective_last_ddl(created)
            return [
                (
                    self.script.table_type,
                    created,
                    last_ddl,
                    self.script.is_dynamic,
                    self.script.is_hybrid,
                    self.script.is_iceberg,
                )
            ]
        if "ACCOUNT_USAGE.TABLES" in sql:
            self.description = (("FOUND",),)
            return [(1,)] if self.script.in_account_usage else []
        if "OBJECT_DEPENDENCIES" in sql:
            self.description = (
                ("REFERENCING_DATABASE",),
                ("REFERENCING_SCHEMA",),
                ("REFERENCING_OBJECT_NAME",),
                ("REFERENCING_OBJECT_DOMAIN",),
            )
            return list(self.script.dependency_rows)
        if "INFORMATION_SCHEMA.VIEWS" in sql:
            self.description = (
                ("TABLE_SCHEMA",),
                ("TABLE_NAME",),
                ("VIEW_DEFINITION",),
            )
            return list(self.script.view_rows)
        if "OBJECT_MODIFIED_BY_DDL" in sql and "objectId::STRING" in sql:
            # The DDL truncation sentinel probe: only sentinel rows.
            self.description = (("OBJECT_MODIFIED_BY_DDL",),)
            # Canned rows are (payload,) timeless, or (started,
            # payload) timestamped. The probe's QUERY_START_TIME >=
            # %s bound (params[0]) drops timestamped rows outside
            # the window; timeless rows count as inside (fail
            # closed).
            from datetime import datetime as _datetime

            bound = self.params[-1][0] if self.params and self.params[-1] else None
            rows = []
            for row in self.script.ddl_sentinel_rows:
                if len(row) == 2:
                    started, payload = row
                    if isinstance(started, str):
                        try:
                            started = _datetime.fromisoformat(started.replace("Z", "+00:00"))
                        except ValueError:
                            started = None
                    if (
                        isinstance(started, _datetime)
                        and isinstance(bound, _datetime)
                        and started < bound
                    ):
                        continue
                    rows.append((payload,))
                else:
                    rows.append(row)
            if "IN ('SCHEMA','DATABASE','TRUNCATED')" in sql:
                # The shortcut's scoped probe: only
                # container-domain rows hit; a TABLE-domain
                # truncation elsewhere must not block the shortcut.
                scoped = []
                for row in rows:
                    payload = row[0] if row else None
                    try:
                        parsed = json.loads(payload) if isinstance(payload, str) else payload
                    except (ValueError, TypeError):
                        continue
                    if isinstance(parsed, dict) and str(
                        parsed.get("objectDomain") or ""
                    ).strip().upper() in ("SCHEMA", "DATABASE", "TRUNCATED"):
                        scoped.append(row)
                return scoped
            return rows
        if "OBJECT_MODIFIED_BY_DDL" in sql:
            self.description = (("QUERY_START_TIME", "DDL"),)

            created = self._script_created()
            last_ddl = self._effective_last_ddl(created)
            rows = [
                (ts if ts is not None else last_ddl, payload)
                for ts, payload in self.script.ddl_rows
            ]
            if "IN ('SCHEMA', 'DATABASE')" in sql and "LIKE" not in sql:
                # Container read: only SCHEMA/DATABASE rows, minus the
                # column-free ops the server filters.
                filtered = []
                for ts, payload in rows:
                    try:
                        parsed = json.loads(payload) if isinstance(payload, str) else payload
                    except ValueError:
                        filtered.append((ts, payload))
                        continue
                    if not isinstance(parsed, dict):
                        filtered.append((ts, payload))
                        continue
                    if str(parsed.get("objectDomain") or "").strip().upper() not in (
                        "SCHEMA",
                        "DATABASE",
                    ):
                        continue
                    # Server-side op filter, with Snowflake's
                    # VARIANT-null semantics (docs, semi-structured
                    # data): a MISSING key is SQL NULL (IS NULL TRUE,
                    # row passes); a JSON null is VARIANT null
                    # (IS NULL FALSE, ::STRING is SQL NULL,
                    # COALESCE -> '' NOT IN (...), row passes); a
                    # listed op is dropped.
                    if (
                        "operationType" in parsed
                        and parsed["operationType"] is not None
                        and str(parsed["operationType"]).strip().upper()
                        in (
                            "GRANT",
                            "REVOKE",
                            "DESCRIBE",
                            "SHOW",
                            "REFRESH",
                            "SUSPEND",
                            "RESUME",
                        )
                    ):
                        continue
                    filtered.append((ts, payload))
                return filtered
            # TABLE-domain DDL read: the server's
            # objectDomain = 'TABLE' filter excludes container
            # rows; they reach the consult only via the container
            # read. Unparseable rows stay (the adapter poisons);
            # a missing/JSON-null domain drops the row (SQL NULL
            # = 'TABLE' is not TRUE).
            filtered = []
            for ts, payload in rows:
                try:
                    parsed = json.loads(payload) if isinstance(payload, str) else payload
                except ValueError:
                    filtered.append((ts, payload))
                    continue
                if not isinstance(parsed, dict):
                    filtered.append((ts, payload))
                    continue
                if str(parsed.get("objectDomain") or "").strip().upper() != "TABLE":
                    continue
                filtered.append((ts, payload))
            if "LIKE" in sql and self.params and self.params[-1]:
                # The server's LIKE name filters (objectName /
                # properties.objectName / properties.swapTargetName),
                # OR'd on each field with an IN arm over the name
                # spellings, drop non-matching rows. Unparseable rows
                # stay (no name to match, fail closed, like the
                # semantic fake); a dict row needs one candidate to
                # match either arm.
                like_pat = _like_to_regex(str(self.params[-1][-1]), _escape_char_from_sql(sql))
                exact_names = {
                    str(p).upper()
                    for p in self.params[-1]
                    if isinstance(p, str) and not p.startswith("%")
                }
                kept = []
                for ts, payload in filtered:
                    try:
                        parsed = json.loads(payload) if isinstance(payload, str) else payload
                    except ValueError:
                        kept.append((ts, payload))
                        continue
                    if not isinstance(parsed, dict):
                        kept.append((ts, payload))
                        continue
                    candidates = []
                    if isinstance(parsed.get("objectName"), str):
                        candidates.append(parsed["objectName"])
                    props = parsed.get("properties")
                    if isinstance(props, dict):
                        for key in ("objectName", "swapTargetName"):
                            if key in props:
                                target = _fake_plain_string(props.get(key))
                                if isinstance(target, str):
                                    candidates.append(target)
                    if any(like_pat.match(c.upper()) for c in candidates) or any(
                        c.upper() in exact_names for c in candidates
                    ):
                        kept.append((ts, payload))
                return kept
            return filtered
        if "FLATTEN" in sql and "GROUP BY" in sql:
            self.description = (("OBJECT_NAME",), ("COLUMN_NAME",), ("USES",))
            return list(self.script.usage_agg_rows)
        if "FLATTEN" in sql and "OUTER" in sql:
            self.description = (("QUERY_ID",),)
            return list(self.script.usage_probe_rows)
        if "FLATTEN" in sql and "TRUNCATED" in sql:
            self.description = (("QUERY_ID",),)
            return list(self.script.sentinel_rows)
        if "FLATTEN" in sql:
            self.description = (("OBJECT_NAME", "COLUMN_NAME"),)
            return list(self.script.observed_rows)
        raise AssertionError(f"unexpected SQL: {sql}")

    def close(self):
        pass


class FakeConnection:
    def __init__(self, script: FakeScript, table: str | None = None) -> None:
        self.script = script
        self.cursor_obj = FakeCursor(script, table if table is not None else TABLE)
        self.closed = False

    def cursor(self):
        return self.cursor_obj

    def close(self):
        self.closed = True


def make_adapter(
    script: FakeScript, table: str = TABLE, account: str | None = None
) -> SnowflakeAdapter:
    return SnowflakeAdapter(
        table_name=table, connection=FakeConnection(script, table=table), account=account
    )
