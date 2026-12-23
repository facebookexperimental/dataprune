# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Identifier handling: parsing, validation and canonical keys.

Table parts are lowercased, column names keep their stored case, and the
canonical key is ``catalog.schema.table``.
"""

from __future__ import annotations

from typing import NoReturn

from dataprune.adapters._identifiers import split_identifier_parts

MAX_IDENTIFIER_LENGTH = 255
_CONTROL_CHARS = frozenset(chr(code) for code in range(0x20)) | {"\x7f"}


def _fail(message: str) -> NoReturn:
    raise ValueError(message)


def _validate_table_part(part: str, *, quoted: bool, ref: str) -> None:
    if not part:
        _fail(f"Invalid table name {ref!r}: empty identifier part")
    if len(part) > MAX_IDENTIFIER_LENGTH:
        _fail(
            f"Invalid table name {ref!r}: identifier part exceeds {MAX_IDENTIFIER_LENGTH} characters"
        )
    if any(char in _CONTROL_CHARS for char in part):
        _fail(f"Invalid table name {ref!r}: identifier part holds a control character")
    if "." in part:
        _fail(f"Invalid table name {ref!r}: identifier part holds a period")
    if not quoted and (" " in part or "/" in part):
        _fail(
            f"Invalid table name {ref!r}: unquoted identifier part holds a space or forward slash"
        )


def split_segments(ref: str) -> list[tuple[str, bool]]:
    """Split a dotted reference into ``(part, was_quoted)`` segments.

    Nothing is stripped, and only a dot or the end of the reference
    may follow a closing backtick.
    """
    return split_identifier_parts(
        ref,
        quote="`",
        misplaced="misplaced backtick",
        unterminated="unterminated quoted identifier",
        error=ValueError,
    )


def _resolve_defaults(
    segments: list[tuple[str, bool]],
    ref: str,
    catalog_default: str | None,
    schema_default: str | None,
) -> tuple[str, str, str]:
    """Fill 1–2-part names from the configured defaults."""
    raw_parts = [part for part, _ in segments]
    if len(segments) == 3:
        return raw_parts[0], raw_parts[1], raw_parts[2]
    if len(segments) == 2:
        if not catalog_default:
            _fail(f"Invalid table name {ref!r}: two-part name needs a configured catalog default")
        _validate_table_part(catalog_default, quoted=False, ref=ref)
        return catalog_default, raw_parts[0], raw_parts[1]
    if not catalog_default or not schema_default:
        _fail(
            f"Invalid table name {ref!r}: one-part name needs configured catalog and schema defaults"
        )
    _validate_table_part(catalog_default, quoted=False, ref=ref)
    _validate_table_part(schema_default, quoted=False, ref=ref)
    return catalog_default, schema_default, raw_parts[0]


def parse_table_reference(
    ref: str,
    catalog_default: str | None,
    schema_default: str | None,
) -> tuple[str, str, str]:
    """Parse ``ref`` into lowercased ``(catalog, schema, table)`` parts."""
    if not isinstance(ref, str) or not ref.strip():
        _fail("Invalid table name: expected [catalog.[schema.]]table")
    segments = split_segments(ref)
    if not 1 <= len(segments) <= 3:
        _fail(f"Invalid table name {ref!r}: expected [catalog.[schema.]]table")
    if any(part == "" for part, _ in segments):
        _fail(f"Invalid table name {ref!r}: empty identifier part")
    for part, was_quoted in segments:
        _validate_table_part(part, quoted=was_quoted, ref=ref)
    catalog, schema, table = _resolve_defaults(segments, ref, catalog_default, schema_default)
    return catalog.lower(), schema.lower(), table.lower()


def validate_container_name(name: str, what: str = "catalog") -> str:
    """Validate a configured catalog/schema default as one identifier part."""
    if not isinstance(name, str) or not name.strip():
        _fail(f"Invalid {what} default: expected a non-empty identifier")
    value = name.strip()
    _validate_table_part(value, quoted=False, ref=value)
    return value.lower()


def validate_stored_column_name(name: object) -> str:
    """Validate a column name read from the information schema."""
    if not isinstance(name, str) or not name:
        _fail(f"Invalid column name {name!r}: expected a non-empty string")
    if "\x00" in name:
        _fail("Invalid column name: holds NUL")
    return name
