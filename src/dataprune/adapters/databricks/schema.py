# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Inventory: table meta, columns, kinds, refusals."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from dataprune.adapters.databricks._scope import _ScanScope
from dataprune.adapters.databricks.connection import ConnectionMixin, DatabricksAdapterError
from dataprune.adapters.databricks.identifiers import (
    parse_table_reference,
    validate_stored_column_name,
)
from dataprune.adapters.databricks.statements import COLUMNS_SQL, TABLE_META_SQL
from dataprune.adapters.protocols import Known, SchemaColumn, SourceValue, Unknown


@dataclass
class TableMeta:
    """Cached description of one table."""

    catalog: str
    schema: str
    name: str
    table_type: str | None
    data_source_format: str | None

    @property
    def canonical(self) -> str:
        """Canonical ``catalog.schema.name`` form."""
        return f"{self.catalog}.{self.schema}.{self.name}"

    def kind(self) -> str | None:
        """Storage kind, or None when unknown or not a stored table."""
        table_type = (self.table_type or "").upper()
        if table_type in ("MATERIALIZED_VIEW", "STREAMING_TABLE"):
            return "derived"
        if (
            table_type in ("MANAGED", "EXTERNAL")
            and (self.data_source_format or "").upper() == "DELTA"
        ):
            return "native"
        return None


class SchemaMixin(ConnectionMixin):
    """Schema and column reads from information_schema.

    Host attributes: the per-scan evidence caches in ``_scope``.
    """

    catalog: str | None
    schema: str | None
    _scope: _ScanScope

    def canonical_table(self, table: str) -> str:
        """Canonical stored-name FQN for ``table`` under this adapter's defaults."""
        try:
            parts = parse_table_reference(table, self.catalog, self.schema)
        except ValueError as exc:
            raise DatabricksAdapterError(self._scrubbed(str(exc))) from exc
        return ".".join(parts)

    def get_relation_name(self, table: str) -> SourceValue[str]:
        """Canonical unquoted FQN: the warehouse relation to emit DDL against."""
        return Known(self.canonical_table(table or getattr(self, "table_name", "")))

    def _table_meta(self, table: str) -> TableMeta:
        """Describe ``table``; cached per table within one scan."""
        key = table or getattr(self, "table_name", "")
        cached = self._scope.table_meta.get(key)
        if cached is not None:
            return cached
        try:
            catalog, schema, name = parse_table_reference(key, self.catalog, self.schema)
        except ValueError as exc:
            raise DatabricksAdapterError(self._scrubbed(str(exc))) from exc
        if catalog == "hive_metastore":
            raise DatabricksAdapterError(
                f"Table {catalog}.{schema}.{name} is in the legacy Hive metastore: "
                "no Unity Catalog lineage or information schema; refused.",
            )
        rows = self._fetch(
            TABLE_META_SQL,
            {"cat": catalog, "sch": schema, "tbl": name},
        )
        if not rows:
            raise DatabricksAdapterError(
                f"Table {catalog}.{schema}.{name} not found or not visible to the scan principal.",
            )
        if len(rows) > 1:
            raise DatabricksAdapterError(
                f"Table {catalog}.{schema}.{name} returned more than one information-schema "
                "row; refusing to scan.",
            )
        meta = self._meta_from_row(rows[0], catalog, schema, name)
        self._scope.table_meta[key] = meta
        return meta

    @staticmethod
    def _meta_from_row(row: tuple[Any, ...], catalog: str, schema: str, name: str) -> TableMeta:
        if not isinstance(row, (tuple, list)) or len(row) < 2:
            raise DatabricksAdapterError(
                f"Table {catalog}.{schema}.{name} returned an information-schema row "
                "outside the documented shape; refusing to scan.",
            )
        table_type = row[0]
        data_source_format = row[1]
        if table_type is not None and not isinstance(table_type, str):
            raise DatabricksAdapterError(
                f"Table {catalog}.{schema}.{name} returned a non-string table type; refusing to scan.",
            )
        if data_source_format is not None and not isinstance(data_source_format, str):
            raise DatabricksAdapterError(
                f"Table {catalog}.{schema}.{name} returned a non-string data source format; "
                "refusing to scan.",
            )
        if (table_type or "").upper() == "VIEW":
            raise DatabricksAdapterError(
                f"Table {catalog}.{schema}.{name} is a VIEW: views can't be scanned — "
                "scan the base table instead.",
            )
        return TableMeta(
            catalog=catalog,
            schema=schema,
            name=name,
            table_type=table_type,
            data_source_format=data_source_format,
        )

    def _columns_and_types(self, table: str) -> tuple[list[str], dict[str, str | None]]:
        """Column names and full data types, cached per table."""
        meta = self._table_meta(table)
        key = (meta.catalog, meta.schema, meta.name)
        cached = self._scope.columns.get(key)
        if cached is not None:
            return cached
        rows = self._fetch(
            COLUMNS_SQL,
            {"cat": meta.catalog, "sch": meta.schema, "tbl": meta.name},
        )
        names, types = self._parse_column_rows(rows, meta)
        self._scope.columns[key] = (names, types)
        return names, types

    @staticmethod
    def _parse_column_rows(
        rows: list[tuple[Any, ...]], meta: TableMeta
    ) -> tuple[list[str], dict[str, str | None]]:
        names: list[str] = []
        types: dict[str, str | None] = {}
        for row in rows:
            if not isinstance(row, (tuple, list)) or len(row) < 2:
                raise DatabricksAdapterError(
                    f"Table {meta.canonical} returned a column row outside the documented "
                    "shape; refusing to scan.",
                )
            try:
                name = validate_stored_column_name(row[0])
            except ValueError as exc:
                raise DatabricksAdapterError(
                    f"Table {meta.canonical} returned an invalid column name; "
                    f"refusing to scan ({exc}).",
                ) from exc
            raw_type = row[1]
            if raw_type is not None and not isinstance(raw_type, str):
                raise DatabricksAdapterError(
                    f"Table {meta.canonical} returned a non-string data type for column {name!r}; "
                    "refusing to scan.",
                )
            if name in types:
                raise DatabricksAdapterError(
                    f"Table {meta.canonical} returned duplicate column name {name!r}; "
                    "duplicate names are ambiguous and fail the table.",
                )
            names.append(name)
            types[name] = raw_type
        folded: dict[str, str] = {}
        for name in names:
            key = name.casefold()
            if key in folded and folded[key] != name:
                raise DatabricksAdapterError(
                    f"Table {meta.canonical} has column names {folded[key]!r} and {name!r} "
                    "that differ only by case; Unity Catalog resolves column names "
                    "case-insensitively, so the schema is ambiguous and the table fails.",
                )
            folded[key] = name
        return names, types

    def get_all_columns(self, table: str) -> list[SchemaColumn]:
        """Schema columns; see ``SchemaProvider``."""
        meta = self._table_meta(table)
        names, types = self._columns_and_types(table)
        if not names:
            raise DatabricksAdapterError(
                f"Table {meta.canonical} has no columns in system.information_schema.columns",
            )
        raw = meta.kind()
        if raw is None:
            # Name the type and format: the guard warning alone
            # would not say why every kind is unknown. The text
            # carries no "; " so joined per-table strings stay
            # parseable by exact message.
            self._warn(
                table,
                f"column kind unknown: {meta.canonical} is table type "
                f"{meta.table_type or 'unknown'} with format "
                f"{meta.data_source_format or 'unknown'}, which has no known "
                "storage kind (only Delta MANAGED or EXTERNAL tables store "
                "columns, materialized views and streaming tables derive "
                "them), so every column is kept",
            )
            kind: SourceValue[str] = Unknown(
                f"table type {meta.table_type or 'unknown'} with format "
                f"{meta.data_source_format or 'unknown'} has no known storage kind"
            )
        else:
            kind = Known(raw)
        columns = []
        for name in names:
            raw_type = types.get(name)
            if raw_type is None or not raw_type.strip():
                data_type: SourceValue[str] = Unknown("no data type reported")
            else:
                data_type = Known(raw_type)
            columns.append(SchemaColumn(name=name, kind=kind, data_type=data_type))
        return columns
