# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Unambiguous keep-alive tag keys.

A flat ``table.column`` key is ambiguous when either side
contains a dot: ``(a.b, c)`` and ``(a, b.c)`` both spell
``a.b.c``, so one remove could erase another identity's
hold. A codec key prefixes the table with its length
(``"<len(table)>.<table>.<column>"``), so the table/column
split is exact.

Hold files carry the marker ``"__format__": 2``: every
other key is a codec key with exactly one meaning, its
decoded pair. A file holding tag keys but no marker is
refused at load rather than read under several meanings,
so a stored key can never protect a pair it does not
name, and a remove can never erase another pair's hold.
The marker itself is never a tag key: readers skip it.
"""

from __future__ import annotations

#: A hold file with the format marker: codec keys only.
TAG_FORMAT_V2 = 2

#: Reserved key naming a format 2 hold file. It has no dot,
#: so it can never be a ``table.column`` key, and it is
#: never a tag key: readers skip it.
TAG_FORMAT_MARKER = "__format__"

#: Longest stored tag key a hold file may hold. A longer key
#: refuses at load and at save: no real table and column
#: pair needs more, and an unbounded key makes every read
#: expand and compare it.
MAX_TAG_KEY_LENGTH = 4096


def encode_tag_key(table: str, column: str) -> str:
    """Unambiguous key for one (table, column) pair."""
    return f"{len(table)}.{table}.{column}"


def decode_tag_key(key: str) -> tuple[str, str] | None:
    """(table, column) for a codec key, or None when it does not decode.

    Strict: the length prefix is ASCII digits only, with no
    sign, space, underscore or leading zero, and it names
    the exact length of the table that follows. Forms the
    writer never produces (``+3``, `` 3``, ``01``,
    non-ASCII digits) never decode, so a hand-written key
    with such a first part is refused at load instead of
    being read as some other pair.
    """
    dot = key.find(".")
    if dot <= 0:
        return None
    prefix = key[:dot]
    if not prefix or any(char < "0" or char > "9" for char in prefix):
        return None
    if len(prefix) > 1 and prefix[0] == "0":
        return None
    try:
        length = int(prefix)
    except ValueError:
        return None
    start = dot + 1
    end = start + length
    if end >= len(key) or key[end] != ".":
        return None
    return (key[start:end], key[end + 1 :])


def tag_key_pairs(key: str) -> list[tuple[str, str]]:
    """The single reading of a stored key: its decoded pair, or none.

    A key that does not strictly decode means no pair. That
    case is unreachable for a loaded file, because load
    refuses such keys; callers matching stored keys against
    a table still get a safe empty reading instead of an
    invented one.
    """
    decoded = decode_tag_key(key)
    return [decoded] if decoded is not None else []
