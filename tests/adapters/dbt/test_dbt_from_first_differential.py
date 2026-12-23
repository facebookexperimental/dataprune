# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""The FROM-first and star analyses agree with their references on random soups.

The ``_old_*`` oracles below are verbatim copies of the previous
implementation; only their names and their calls to each other carry
the ``_old_`` prefix. Shared helpers they call
(``_depends_on_parent``, ``_view_unquoted``, ``_dotted_runs``,
``_ref_is_parent``, ``_parent_refs``, ``_operand_after``,
``_is_word_token``, ``_is_number_token``, ``_normalize_ref``,
``_qualified_star_aliases``, ``_source_aliases``, ``_sql_tokens``)
and the ``_SET_OPERATORS``, ``_BARE_STAR_RE`` and
``_NON_OPERAND_WORDS`` constants are imported unchanged.
"""

from __future__ import annotations

import random
from typing import Any

from dataprune.adapters.dbt_adapter import (
    _BARE_STAR_RE,
    _NON_OPERAND_WORDS,
    _SET_OPERATORS,
    _alias_after_run,
    _depends_on_parent,
    _dotted_runs,
    _from_first_reads_parent,
    _from_opens_query,
    _head_reads_parent,
    _implicit_reads_in_reading,
    _implicit_reads_parent,
    _is_number_token,
    _is_word_token,
    _KeywordView,
    _normalize_ref,
    _operand_after,
    _operand_before,
    _paren_structure,
    _parent_refs,
    _qualified_star_aliases,
    _quoted_pass_reads_view,
    _ref_is_parent,
    _simple_star_reads_parent,
    _source_aliases,
    _sql_tokens,
    _star_expansions,
    _token_star_reads_parent,
    _view_alias_after_run,
    _view_from_first_reads,
    _view_from_opens_query,
    _view_unquoted,
)

PARENT = "model.test.orders"


def _old_matching_open_paren(tokens: list[str], close_index: int) -> int | None:
    """Index of the ``(`` matching the ``)`` at ``close_index``, or None."""
    depth = 0
    for cursor in range(close_index, -1, -1):
        if tokens[cursor] == ")":
            depth += 1
        elif tokens[cursor] == "(":
            depth -= 1
            if depth == 0:
                return cursor
    return None


def _old_token_depths(tokens: list[str]) -> tuple[list[int], bool]:
    """Per-token parenthesis depth, and whether the parentheses balance."""
    depths: list[int] = []
    depth = 0
    balanced = True
    for token in tokens:
        if token == ")":
            depth -= 1
            if depth < 0:
                balanced = False
        depths.append(depth)
        if token == "(":
            depth += 1
    return depths, balanced and depth == 0


def _old_insert_prefix_opens(tokens: list[str], index: int) -> bool:
    """True when the ``from`` at ``index`` follows an INSERT INTO prefix.

    Reference for the insert-prefix context: the same walk as the
    analysis, but parens match by backward scan and the relation
    run by linear search, so the oracle shares no structure with
    the code it checks.
    """
    cursor = index - 1
    if tokens[cursor] == ")":
        opener = _old_matching_open_paren(tokens, cursor)
        if opener is None:
            return False
        cursor = opener - 1
    if cursor < 0:
        return False
    if cursor - 1 >= 0 and tokens[cursor] in ("name", "position") and tokens[cursor - 1] == "by":
        cursor -= 2
    if cursor < 0:
        return False
    if cursor - 1 >= 0 and _is_word_token(tokens[cursor]) and tokens[cursor - 1] == "as":
        cursor -= 2
    if cursor < 0:
        return False
    start = None
    for run_start, run_end, _ref in _dotted_runs(tokens):
        if run_end == cursor + 1:
            start = run_start
            break
    if start is None:
        return False
    cursor = start - 1
    if cursor < 0 or tokens[cursor] != "into":
        return False
    if cursor - 1 >= 0 and tokens[cursor - 1] == "insert":
        return True
    return (
        cursor - 3 >= 0
        and tokens[cursor - 1] in ("replace", "ignore")
        and tokens[cursor - 2] == "or"
        and tokens[cursor - 3] == "insert"
    )


def _old_explain_prefix_opens(tokens: list[str], index: int) -> bool:
    """True when the ``from`` at ``index`` follows an EXPLAIN prefix.

    Reference for the explain-prefix context: ``explain`` must
    stand at a statement start, followed by nothing, ``analyze``
    or ``analyse``, or a parenthesized option list matched by
    backward scan.
    """
    prev = index - 1
    if tokens[prev] == "explain" and (prev == 0 or tokens[prev - 1] == ";"):
        return True
    if (
        prev - 1 >= 0
        and tokens[prev] in ("analyze", "analyse")
        and tokens[prev - 1] == "explain"
        and (prev - 1 == 0 or tokens[prev - 2] == ";")
    ):
        return True
    if tokens[prev] == ")":
        opener = _old_matching_open_paren(tokens, prev)
        return (
            opener is not None
            and opener - 1 >= 0
            and tokens[opener - 1] == "explain"
            and (opener - 1 == 0 or tokens[opener - 2] == ";")
        )
    return False


def _old_from_opens_query(tokens: list[str], index: int) -> bool:
    """True when the ``from`` at ``index`` opens a FROM-first query block."""
    if index == 0:
        return True
    prev = tokens[index - 1]
    if prev in ("(", ";", "as", "summarize", "describe", "show"):
        return True
    cursor = index - 1
    if prev == "name" and cursor - 1 >= 0 and tokens[cursor - 1] == "by":
        cursor -= 2
        if cursor < 0:
            return False
    if tokens[cursor] in ("all", "distinct"):
        cursor -= 1
        if cursor < 0:
            return False
    if tokens[cursor] in _SET_OPERATORS:
        return True
    if _old_insert_prefix_opens(tokens, index):
        return True
    if _old_explain_prefix_opens(tokens, index):
        return True
    if index >= 2 and tokens[index - 1] == "table" and tokens[index - 2] == "as":
        return True
    if prev != ")":
        return False
    open_index = _old_matching_open_paren(tokens, index - 1)
    if open_index is None or open_index < 1:
        return False
    if tokens[open_index - 1] == "as":
        return True
    if (
        open_index >= 2
        and tokens[open_index - 1] == "materialized"
        and tokens[open_index - 2] == "as"
    ):
        return True
    return (
        open_index >= 3
        and tokens[open_index - 1] == "materialized"
        and tokens[open_index - 2] == "not"
        and tokens[open_index - 3] == "as"
    )


def _old_from_first_reads_parent(
    tokens: list[str],
    parent_runs: list[tuple[int, int, str]],
    parent_node: dict[str, Any],
    child_node: dict[str, Any],
) -> bool:
    """True when a select-less FROM-first block reads the parent whole.

    Each opening ``from`` owns the tokens after it, up to its block
    end at its own depth. A block with a ``select`` at its own depth
    names its columns, so only select-less blocks count, and only
    parent runs at the block's own depth. When the parentheses
    don't balance, block ends can't be trusted, so any opening
    ``from`` counts instead.
    """
    openings = [
        index
        for index, token in enumerate(tokens)
        if token == "from" and _old_from_opens_query(tokens, index)
    ]
    if not openings:
        return False
    depends = _depends_on_parent(parent_node, child_node)
    if not parent_runs and not depends:
        return False
    depths, balanced = _old_token_depths(tokens)
    if not balanced:
        return True
    block_found = False
    for opening in openings:
        base = depths[opening]
        end = len(tokens)
        for cursor in range(opening + 1, len(tokens)):
            if depths[cursor] < base:
                end = cursor
                break
            if depths[cursor] == base and (
                tokens[cursor] == ";" or tokens[cursor] in _SET_OPERATORS
            ):
                end = cursor
                break
        if any(
            tokens[cursor] == "select" and depths[cursor] == base
            for cursor in range(opening + 1, end)
        ):
            continue
        block_found = True
        for start, _end, _ref in parent_runs:
            if opening < start < end and depths[start] == base:
                return True
    return block_found and not parent_runs and depends


def _old_view_matching_open_paren(view: _KeywordView, close_index: int) -> int | None:
    """Index of the ``(`` matching the ``)`` at ``close_index``, quoted-aware."""
    depth = 0
    for cursor in range(close_index, -1, -1):
        if view.quoted[cursor]:
            continue
        if view.tokens[cursor] == ")":
            depth += 1
        elif view.tokens[cursor] == "(":
            depth -= 1
            if depth == 0:
                return cursor
    return None


def _old_view_token_depths(view: _KeywordView) -> tuple[list[int], bool]:
    """Per-token depth counting unquoted parens only, and whether they balance."""
    depths: list[int] = []
    depth = 0
    balanced = True
    for index, token in enumerate(view.tokens):
        if token == ")" and not view.quoted[index]:
            depth -= 1
            if depth < 0:
                balanced = False
        depths.append(depth)
        if token == "(" and not view.quoted[index]:
            depth += 1
    return depths, balanced and depth == 0


def _old_view_insert_prefix_opens(view: _KeywordView, index: int) -> bool:
    """True when the ``from`` at ``index`` follows an INSERT INTO prefix, quoted-aware.

    Reference for the insert-prefix context in the view pass:
    keywords and parens must be unquoted, while relation and
    alias words may be quoted. Parens match by quoted-aware
    backward scan and the relation run by linear search.
    """
    tokens = view.tokens
    cursor = index - 1
    if _view_unquoted(view, cursor, ")"):
        opener = _old_view_matching_open_paren(view, cursor)
        if opener is None:
            return False
        cursor = opener - 1
    if cursor < 0:
        return False
    if (
        cursor - 1 >= 0
        and (_view_unquoted(view, cursor, "name") or _view_unquoted(view, cursor, "position"))
        and _view_unquoted(view, cursor - 1, "by")
    ):
        cursor -= 2
    if cursor < 0:
        return False
    if (
        cursor - 1 >= 0
        and _is_word_token(tokens[cursor])
        and _view_unquoted(view, cursor - 1, "as")
    ):
        cursor -= 2
    if cursor < 0:
        return False
    start = None
    for run_start, run_end, _ref in _dotted_runs(tokens):
        if run_end == cursor + 1:
            start = run_start
            break
    if start is None:
        return False
    cursor = start - 1
    if cursor < 0 or not _view_unquoted(view, cursor, "into"):
        return False
    if cursor - 1 >= 0 and _view_unquoted(view, cursor - 1, "insert"):
        return True
    return (
        cursor - 3 >= 0
        and (
            _view_unquoted(view, cursor - 1, "replace")
            or _view_unquoted(view, cursor - 1, "ignore")
        )
        and _view_unquoted(view, cursor - 2, "or")
        and _view_unquoted(view, cursor - 3, "insert")
    )


def _old_view_explain_prefix_opens(view: _KeywordView, index: int) -> bool:
    """True when the ``from`` at ``index`` follows an EXPLAIN prefix, quoted-aware.

    Reference for the explain-prefix context in the view pass:
    ``explain`` must stand unquoted at a statement start, and the
    option list matches by quoted-aware backward scan.
    """
    prev = index - 1
    if _view_unquoted(view, prev, "explain") and (prev == 0 or _view_unquoted(view, prev - 1, ";")):
        return True
    if (
        prev - 1 >= 0
        and (_view_unquoted(view, prev, "analyze") or _view_unquoted(view, prev, "analyse"))
        and _view_unquoted(view, prev - 1, "explain")
        and (prev - 1 == 0 or _view_unquoted(view, prev - 2, ";"))
    ):
        return True
    if _view_unquoted(view, prev, ")"):
        opener = _old_view_matching_open_paren(view, prev)
        return (
            opener is not None
            and opener - 1 >= 0
            and _view_unquoted(view, opener - 1, "explain")
            and (opener - 1 == 0 or _view_unquoted(view, opener - 2, ";"))
        )
    return False


def _old_view_from_opens_query(view: _KeywordView, index: int) -> bool:
    """True when the ``from`` at ``index`` opens a FROM-first query block."""
    if index == 0:
        return True
    prev = view.tokens[index - 1]
    if prev in ("(", ";", "as", "summarize", "describe", "show") and not view.quoted[index - 1]:
        return True
    cursor = index - 1
    if (
        _view_unquoted(view, cursor, "name")
        and cursor - 1 >= 0
        and _view_unquoted(view, cursor - 1, "by")
    ):
        cursor -= 2
        if cursor < 0:
            return False
    if view.tokens[cursor] in ("all", "distinct") and not view.quoted[cursor]:
        cursor -= 1
        if cursor < 0:
            return False
    if view.tokens[cursor] in _SET_OPERATORS and not view.quoted[cursor]:
        return True
    if _old_view_insert_prefix_opens(view, index):
        return True
    if _old_view_explain_prefix_opens(view, index):
        return True
    if (
        index >= 2
        and _view_unquoted(view, index - 1, "table")
        and _view_unquoted(view, index - 2, "as")
    ):
        return True
    if not _view_unquoted(view, index - 1, ")"):
        return False
    open_index = _old_view_matching_open_paren(view, index - 1)
    if open_index is None or open_index < 1:
        return False
    if _view_unquoted(view, open_index - 1, "as"):
        return True
    if (
        open_index >= 2
        and _view_unquoted(view, open_index - 1, "materialized")
        and _view_unquoted(view, open_index - 2, "as")
    ):
        return True
    return (
        open_index >= 3
        and _view_unquoted(view, open_index - 1, "materialized")
        and _view_unquoted(view, open_index - 2, "not")
        and _view_unquoted(view, open_index - 3, "as")
    )


def _old_view_from_first_reads(
    view: _KeywordView,
    parent_runs: list[tuple[int, int, str]],
    parent_node: dict[str, Any],
    child_node: dict[str, Any],
) -> bool:
    """True when a select-less FROM-first block reads the parent whole, quoted-aware.

    Like the blind check, but keywords, block ends and the select
    skip only see unquoted tokens, and depth counts unquoted
    parens only. When the quoting can't be read, any opening
    ``from`` counts instead: block ends can't be trusted.
    """
    tokens = view.tokens
    openings = [
        index
        for index, token in enumerate(tokens)
        if token == "from"
        and _view_unquoted(view, index, "from")
        and _old_view_from_opens_query(view, index)
    ]
    if not openings:
        return False
    depends = _depends_on_parent(parent_node, child_node)
    if not parent_runs and not depends:
        return False
    depths, balanced = _old_view_token_depths(view)
    if not balanced or not view.readable:
        return True
    block_found = False
    for opening in openings:
        base = depths[opening]
        end = len(tokens)
        for cursor in range(opening + 1, len(tokens)):
            if depths[cursor] < base:
                end = cursor
                break
            if depths[cursor] == base and (
                _view_unquoted(view, cursor, ";")
                or tokens[cursor] in _SET_OPERATORS
                and not view.quoted[cursor]
            ):
                end = cursor
                break
        if any(
            _view_unquoted(view, cursor, "select") and depths[cursor] == base
            for cursor in range(opening + 1, end)
        ):
            continue
        block_found = True
        for start, _end, _ref in parent_runs:
            if opening < start < end and depths[start] == base:
                return True
    return block_found and not parent_runs and depends


def _pre_from_opens_query(tokens: list[str], index: int) -> bool:
    """True when the ``from`` at ``index`` opens a FROM-first query block.

    Verbatim copy of the pre-change reference: the opening
    contexts before the statement prefixes.
    """
    if index == 0:
        return True
    prev = tokens[index - 1]
    if prev in ("(", ";", "as", "summarize", "describe", "show"):
        return True
    cursor = index - 1
    if prev == "name" and cursor - 1 >= 0 and tokens[cursor - 1] == "by":
        cursor -= 2
        if cursor < 0:
            return False
    if tokens[cursor] in ("all", "distinct"):
        cursor -= 1
        if cursor < 0:
            return False
    if tokens[cursor] in _SET_OPERATORS:
        return True
    if prev != ")":
        return False
    open_index = _old_matching_open_paren(tokens, index - 1)
    if open_index is None or open_index < 1:
        return False
    if tokens[open_index - 1] == "as":
        return True
    if (
        open_index >= 2
        and tokens[open_index - 1] == "materialized"
        and tokens[open_index - 2] == "as"
    ):
        return True
    return (
        open_index >= 3
        and tokens[open_index - 1] == "materialized"
        and tokens[open_index - 2] == "not"
        and tokens[open_index - 3] == "as"
    )


def _pre_from_first_reads_parent(
    tokens: list[str],
    parent_runs: list[tuple[int, int, str]],
    parent_node: dict[str, Any],
    child_node: dict[str, Any],
) -> bool:
    """True when a select-less FROM-first block reads the parent whole.

    Verbatim copy of the pre-change reference, reading through the
    pre-change openings.
    """
    openings = [
        index
        for index, token in enumerate(tokens)
        if token == "from" and _pre_from_opens_query(tokens, index)
    ]
    if not openings:
        return False
    depends = _depends_on_parent(parent_node, child_node)
    if not parent_runs and not depends:
        return False
    depths, balanced = _old_token_depths(tokens)
    if not balanced:
        return True
    block_found = False
    for opening in openings:
        base = depths[opening]
        end = len(tokens)
        for cursor in range(opening + 1, len(tokens)):
            if depths[cursor] < base:
                end = cursor
                break
            if depths[cursor] == base and (
                tokens[cursor] == ";" or tokens[cursor] in _SET_OPERATORS
            ):
                end = cursor
                break
        if any(
            tokens[cursor] == "select" and depths[cursor] == base
            for cursor in range(opening + 1, end)
        ):
            continue
        block_found = True
        for start, _end, _ref in parent_runs:
            if opening < start < end and depths[start] == base:
                return True
    return block_found and not parent_runs and depends


def _pre_view_from_opens_query(view: _KeywordView, index: int) -> bool:
    """True when the ``from`` at ``index`` opens a FROM-first query block.

    Verbatim copy of the pre-change quoted-aware reference: the
    opening contexts before the statement prefixes.
    """
    if index == 0:
        return True
    prev = view.tokens[index - 1]
    if prev in ("(", ";", "as", "summarize", "describe", "show") and not view.quoted[index - 1]:
        return True
    cursor = index - 1
    if (
        _view_unquoted(view, cursor, "name")
        and cursor - 1 >= 0
        and _view_unquoted(view, cursor - 1, "by")
    ):
        cursor -= 2
        if cursor < 0:
            return False
    if view.tokens[cursor] in ("all", "distinct") and not view.quoted[cursor]:
        cursor -= 1
        if cursor < 0:
            return False
    if view.tokens[cursor] in _SET_OPERATORS and not view.quoted[cursor]:
        return True
    if not _view_unquoted(view, index - 1, ")"):
        return False
    open_index = _old_view_matching_open_paren(view, index - 1)
    if open_index is None or open_index < 1:
        return False
    if _view_unquoted(view, open_index - 1, "as"):
        return True
    if (
        open_index >= 2
        and _view_unquoted(view, open_index - 1, "materialized")
        and _view_unquoted(view, open_index - 2, "as")
    ):
        return True
    return (
        open_index >= 3
        and _view_unquoted(view, open_index - 1, "materialized")
        and _view_unquoted(view, open_index - 2, "not")
        and _view_unquoted(view, open_index - 3, "as")
    )


def _pre_view_from_first_reads(
    view: _KeywordView,
    parent_runs: list[tuple[int, int, str]],
    parent_node: dict[str, Any],
    child_node: dict[str, Any],
) -> bool:
    """True when a select-less FROM-first block reads the parent whole, quoted-aware.

    Verbatim copy of the pre-change reference, reading through the
    pre-change openings.
    """
    tokens = view.tokens
    openings = [
        index
        for index, token in enumerate(tokens)
        if token == "from"
        and _view_unquoted(view, index, "from")
        and _pre_view_from_opens_query(view, index)
    ]
    if not openings:
        return False
    depends = _depends_on_parent(parent_node, child_node)
    if not parent_runs and not depends:
        return False
    depths, balanced = _old_view_token_depths(view)
    if not balanced or not view.readable:
        return True
    block_found = False
    for opening in openings:
        base = depths[opening]
        end = len(tokens)
        for cursor in range(opening + 1, len(tokens)):
            if depths[cursor] < base:
                end = cursor
                break
            if depths[cursor] == base and (
                _view_unquoted(view, cursor, ";")
                or tokens[cursor] in _SET_OPERATORS
                and not view.quoted[cursor]
            ):
                end = cursor
                break
        if any(
            _view_unquoted(view, cursor, "select") and depths[cursor] == base
            for cursor in range(opening + 1, end)
        ):
            continue
        block_found = True
        for start, _end, _ref in parent_runs:
            if opening < start < end and depths[start] == base:
                return True
    return block_found and not parent_runs and depends


def _pre_implicit_reads_in_reading(
    readable: str, parent_node: dict[str, Any], child_node: dict[str, Any]
) -> bool:
    """True when one reading reads the parent without naming columns.

    Verbatim copy of the pre-change reading, except it reads
    through the pre-change FROM-first oracle.
    """
    tokens = _sql_tokens(readable)
    refs, names = _parent_refs(parent_node)
    runs = _dotted_runs(tokens)
    parent_runs = [run for run in runs if _ref_is_parent(run[2], refs, names)]
    form = False
    for index, token in enumerate(tokens):
        following = tokens[index + 1] if index + 1 < len(tokens) else None
        if token == "natural":
            cursor = index + 1
            while cursor < len(tokens) and tokens[cursor] in (
                "left",
                "right",
                "full",
                "inner",
                "outer",
                "semi",
                "anti",
            ):
                cursor += 1
            form = form or (cursor < len(tokens) and tokens[cursor] == "join")
        elif (
            token in ("pivot", "unpivot", "pivot_wider", "pivot_longer")
            or (token == "columns" and following == "(")
            or (token == "$" and following is not None and _is_number_token(following))
            or (token == "#" and following is not None and _is_number_token(following))
        ):
            form = True
    if form and (parent_runs or _depends_on_parent(parent_node, child_node)):
        return True
    if _head_reads_parent(tokens, runs, refs, names, parent_node, child_node):
        return True
    if _pre_from_first_reads_parent(tokens, parent_runs, parent_node, child_node):
        return True

    def alias_list(run: tuple[int, int, str]) -> bool:
        alias = _alias_after_run(tokens, run[1])
        return alias is not None and alias[0] + 1 < len(tokens) and tokens[alias[0] + 1] == "("

    if any(alias_list(run) for run in parent_runs):
        return True
    return (
        not parent_runs
        and _depends_on_parent(parent_node, child_node)
        and any(
            start > 0 and tokens[start - 1] in ("from", "join") and alias_list((start, end, ref))
            for start, end, ref in runs
        )
    )


def _pre_quoted_pass_reads_view(
    view: _KeywordView, parent_node: dict[str, Any], child_node: dict[str, Any]
) -> bool:
    """True when the quoted-aware pass reads the parent without naming columns.

    Verbatim copy of the pre-change pass, except it reads through
    the pre-change FROM-first oracle.
    """
    tokens = view.tokens
    refs, names = _parent_refs(parent_node)
    runs = _dotted_runs(tokens)
    parent_runs = [run for run in runs if _ref_is_parent(run[2], refs, names)]
    if _pre_view_from_first_reads(view, parent_runs, parent_node, child_node):
        return True

    def alias_list(run: tuple[int, int, str]) -> bool:
        alias = _view_alias_after_run(view, run[1])
        return (
            alias is not None
            and alias[0] + 1 < len(tokens)
            and _view_unquoted(view, alias[0] + 1, "(")
        )

    if any(alias_list(run) for run in parent_runs):
        return True
    return (
        not parent_runs
        and _depends_on_parent(parent_node, child_node)
        and any(
            start > 0
            and (_view_unquoted(view, start - 1, "from") or _view_unquoted(view, start - 1, "join"))
            and alias_list((start, end, ref))
            for start, end, ref in runs
        )
    )


def _pre_implicit_reads_parent(
    readings: tuple[str | _KeywordView, str | _KeywordView],
    parent_node: dict[str, Any],
    child_node: dict[str, Any],
) -> bool:
    """True if either reading has an implicit read of the parent.

    Verbatim copy of the pre-change entry point, reading through
    the pre-change oracles.
    """
    for reading in readings:
        if isinstance(reading, _KeywordView):
            view = reading
            text = reading.reading
        else:
            tokens = _sql_tokens(reading)
            view = _KeywordView(tokens, [False] * len(tokens), True, reading)
            text = reading
        if _pre_implicit_reads_in_reading(text, parent_node, child_node):
            return True
        if _pre_quoted_pass_reads_view(view, parent_node, child_node):
            return True
    return False


def _old_operand_before(tokens: list[str], index: int) -> bool:
    if index == 0:
        return False
    prev = tokens[index - 1]
    # Local allowlist: these words end an operand even though they
    # sit in the keyword set that binding detection relies on.
    if prev in ("end", "null", "true", "false"):
        return True
    if _is_number_token(prev):
        # A row limit (``top 10 *``) ends no operand: the star expands.
        return not (index >= 2 and tokens[index - 2] == "top")
    if prev == "]":
        return True
    if prev == ")":
        open_index = _old_matching_open_paren(tokens, index - 1)
        if open_index is None or open_index == 0:
            return True
        before = tokens[open_index - 1]
        # ``top (10) *`` and ``distinct on (x) *`` end no operand.
        return not (
            before == "top"
            or (before == "on" and open_index >= 2 and tokens[open_index - 2] == "distinct")
        )
    return _is_word_token(prev) and prev not in _NON_OPERAND_WORDS


def _old_star_expansions(tokens: list[str]) -> list[str | None]:
    """Star expansions in token order: the alias for ``alias.*``, else None.

    A star expands columns unless it is ``count(*)``, multiplication
    (an operand on both sides), or part of ``**``. Every other star
    expands, wherever it sits: inside a function call, parentheses,
    an expression, or after ``TOP``, ``ALL``, and hints.
    """
    expansions: list[str | None] = []
    for index, token in enumerate(tokens):
        if token != "*":
            continue
        prev = tokens[index - 1] if index else None
        if prev == "(" and index >= 2 and tokens[index - 2] == "count":
            continue
        if prev == ".":
            alias = tokens[index - 2] if index >= 2 else None
            expansions.append(alias if alias is not None and _is_word_token(alias) else None)
            continue
        if _old_operand_before(tokens, index) and _operand_after(tokens, index):
            continue
        expansions.append(None)
    return expansions


def _old_simple_star_reads_parent(
    sql: str, parent_node: dict[str, Any], child_node: dict[str, Any]
) -> bool:
    """Return True if a simple star form in ``sql`` expands the parent node.

    The floor under token-level detection: a star after SELECT or
    a comma, or a qualified ``alias.*``, read on the raw SQL text
    with comments and strings intact. Token-level detection only
    adds reads beyond this rule.
    """
    normalized = _normalize_ref(sql)
    bare = _BARE_STAR_RE.search(normalized) is not None
    qualified = _qualified_star_aliases(normalized)
    if not bare and not qualified:
        return False
    refs, names = _parent_refs(parent_node)
    alias_map, sources = _source_aliases(normalized)
    depends_on_parent = _depends_on_parent(parent_node, child_node)
    if qualified:
        for alias in qualified:
            if alias in alias_map:
                if any(_ref_is_parent(ref, refs, names) for ref in alias_map[alias]):
                    return True
            elif alias in names or depends_on_parent:
                return True
        if not bare:
            return False
    if any(_ref_is_parent(source, refs, names) for source in sources):
        return True
    return depends_on_parent


def _old_token_star_reads_parent(
    readable: str,
    parent_node: dict[str, Any],
    child_node: dict[str, Any],
) -> bool:
    """True when one reading's star expansions read the parent."""
    expansions = _old_star_expansions(_sql_tokens(readable))
    if not expansions:
        return False
    refs, names = _parent_refs(parent_node)
    alias_map, sources = _source_aliases(readable)
    depends_on_parent = _depends_on_parent(parent_node, child_node)
    bare = False
    for alias in expansions:
        if alias is None:
            bare = True
            continue
        if alias in alias_map:
            if any(_ref_is_parent(ref, refs, names) for ref in alias_map[alias]):
                return True
            continue
        if alias in names or depends_on_parent:
            return True
    if not bare:
        return False
    if any(_ref_is_parent(source, refs, names) for source in sources):
        return True
    if not sources:
        return True
    return depends_on_parent


_SOUP_WORDS = (
    "from",
    "select",
    "(",
    ")",
    ";",
    "union",
    "all",
    "by",
    "name",
    "as",
    "materialized",
    "not",
    "table",
    "summarize",
    "orders",
    "customers",
    ",",
    "*",
    "#",
)

_CASES = 3000


def test_from_first_analysis_matches_its_reference_on_token_soups():
    """Random soups, quoted or not, decide exactly as the reference did."""
    rng = random.Random(11)
    parent_node: dict[str, Any] = {
        "unique_id": PARENT,
        "name": "orders",
        "alias": "orders",
        "resource_type": "model",
        "schema": "analytics",
        "database": "prod",
    }
    refs, names = _parent_refs(parent_node)
    balanced_seen = 0
    unbalanced_seen = 0
    quoted_balanced_seen = 0
    quoted_unbalanced_seen = 0
    for _case in range(_CASES):
        tokens = [rng.choice(_SOUP_WORDS) for _ in range(rng.randrange(0, 40))]
        quoted = [rng.random() < 0.25 for _ in tokens]
        readable = rng.random() < 0.8
        view = _KeywordView(tokens, quoted, readable, "")
        runs = _dotted_runs(tokens)
        parent_runs = [run for run in runs if _ref_is_parent(run[2], refs, names)]
        parens = _paren_structure(tokens)
        view_parens = _paren_structure(tokens, quoted)
        old_depths, old_balanced = _old_token_depths(tokens)
        old_view_depths, old_view_balanced = _old_view_token_depths(view)
        assert parens.balanced == old_balanced
        assert view_parens.balanced == old_view_balanced
        balanced_seen += old_balanced
        unbalanced_seen += not old_balanced
        quoted_balanced_seen += old_view_balanced
        quoted_unbalanced_seen += not old_view_balanced
        assert set(parens.open_of) == {i for i, token in enumerate(tokens) if token == ")"}
        assert set(view_parens.open_of) == {
            i for i, token in enumerate(tokens) if token == ")" and not quoted[i]
        }
        for close, opener in parens.open_of.items():
            assert opener == _old_matching_open_paren(tokens, close)
            if opener is not None:
                assert parens.close_of[opener] == close
        for close, opener in view_parens.open_of.items():
            assert opener == _old_view_matching_open_paren(view, close)
            if opener is not None:
                assert view_parens.close_of[opener] == close
        if old_balanced:
            for index, depth in enumerate(old_depths):
                assert (parens.group[index] == -1) == (depth == 0), (tokens, index)
        if old_view_balanced:
            for index, depth in enumerate(old_view_depths):
                assert (view_parens.group[index] == -1) == (depth == 0), (tokens, quoted, index)
        for index, token in enumerate(tokens):
            if token != "from":
                continue
            assert _from_opens_query(tokens, index, parens) == _old_from_opens_query(
                tokens, index
            ), tokens
            assert _view_from_opens_query(view, index, view_parens) == _old_view_from_opens_query(
                view, index
            ), (tokens, quoted)
        for depends in (False, True):
            child_node: dict[str, Any] = {"depends_on": {"nodes": [PARENT] if depends else []}}
            assert _from_first_reads_parent(
                tokens, parent_runs, parent_node, child_node
            ) == _old_from_first_reads_parent(tokens, parent_runs, parent_node, child_node), (
                tokens,
                depends,
            )
            assert _view_from_first_reads(
                view, parent_runs, parent_node, child_node
            ) == _old_view_from_first_reads(view, parent_runs, parent_node, child_node), (
                tokens,
                quoted,
                readable,
                depends,
            )
    assert balanced_seen > 200, balanced_seen
    assert unbalanced_seen > 200, unbalanced_seen
    assert quoted_balanced_seen > 200, quoted_balanced_seen
    assert quoted_unbalanced_seen > 200, quoted_unbalanced_seen


def test_operand_before_matches_its_reference_on_token_soups():
    """Random soups decide star-versus-multiplication exactly as the reference did."""
    rng = random.Random(12)
    stars_seen = 0
    for _case in range(_CASES):
        tokens = [rng.choice(_SOUP_WORDS) for _ in range(rng.randrange(0, 40))]
        parens = _paren_structure(tokens)
        assert _star_expansions(tokens) == _old_star_expansions(tokens), tokens
        for index, token in enumerate(tokens):
            if token != "*" and token != "#":
                continue
            stars_seen += token == "*"
            assert _operand_before(tokens, index, parens) == _old_operand_before(tokens, index), (
                tokens,
                index,
            )
    assert stars_seen > 200, stars_seen


_SQL_SOUP_WORDS = (
    "select",
    "*",
    ",",
    "from",
    "join",
    "as",
    "on",
    "using",
    "where",
    "orders",
    "customers",
    "a",
    "b",
    "cid",
    ".",
    "(",
    ")",
    "count",
    "top",
    "distinct",
    "1",
    "2",
    "union",
    "all",
    "x",
)


def test_star_reads_match_their_reference_on_sql_soups():
    """Random SQL soups attribute stars exactly as the reference did."""
    rng = random.Random(13)
    parent_node: dict[str, Any] = {
        "unique_id": PARENT,
        "name": "orders",
        "alias": "orders",
        "resource_type": "model",
        "schema": "analytics",
        "database": "prod",
    }
    for _case in range(_CASES):
        sql = " ".join(rng.choice(_SQL_SOUP_WORDS) for _ in range(rng.randrange(0, 40)))
        for depends in (False, True):
            child_node: dict[str, Any] = {"depends_on": {"nodes": [PARENT] if depends else []}}
            assert _simple_star_reads_parent(
                sql, parent_node, child_node
            ) == _old_simple_star_reads_parent(sql, parent_node, child_node), (sql, depends)
            assert _token_star_reads_parent(
                sql, parent_node, child_node
            ) == _old_token_star_reads_parent(sql, parent_node, child_node), (sql, depends)
    for _case in range(200):
        refs = [rng.choice(("orders", "customers")) for _ in range(rng.randrange(1, 7))]
        joins = " join ".join(f"{ref} {rng.choice(('a', 'b'))}" for ref in refs)
        stars = " ".join(rng.choice(("a.*", "b.*", "*", "1")) for _ in range(rng.randrange(0, 7)))
        sql = f"select {stars} 1 from {joins}"
        for depends in (False, True):
            child_node = {"depends_on": {"nodes": [PARENT] if depends else []}}
            assert _simple_star_reads_parent(
                sql, parent_node, child_node
            ) == _old_simple_star_reads_parent(sql, parent_node, child_node), (sql, depends)
            assert _token_star_reads_parent(
                sql, parent_node, child_node
            ) == _old_token_star_reads_parent(sql, parent_node, child_node), (sql, depends)


_PREFIX_SOUP_WORDS = _SOUP_WORDS + (
    "insert",
    "into",
    "or",
    "replace",
    "ignore",
    "position",
    "explain",
    "analyze",
    "analyse",
    "with",
)


_PREFIX_FRAGMENTS = (
    ("insert", "into", "orders", "from"),
    ("insert", "into", "orders", "by", "name", "from"),
    ("insert", "into", "orders", "by", "position", "from"),
    ("insert", "into", "orders", "as", "customers", "from"),
    ("insert", "into", "orders", "(", "orders", ",", "customers", ")", "from"),
    ("insert", "or", "replace", "into", "orders", "from"),
    ("insert", "or", "ignore", "into", "orders", "from"),
    ("explain", "from"),
    ("explain", "analyze", "from"),
    ("explain", "analyse", "from"),
    ("explain", "(", "orders", ")", "from"),
    ("as", "table", "from"),
)


def _prefix_soup_tokens(rng: random.Random, case: int) -> list[str]:
    """Soup tokens for the prefix tests: pure soups alternating with spliced ones.

    Every other case splices a statement-prefix fragment between two
    pure-soup halves, at a statement start half the time, so the new
    contexts fire often instead of by chance. Every fragment word is
    in ``_PREFIX_SOUP_WORDS``.
    """
    if case % 2 == 0:
        return [rng.choice(_PREFIX_SOUP_WORDS) for _ in range(rng.randrange(0, 40))]
    fragment = list(rng.choice(_PREFIX_FRAGMENTS))
    head = [rng.choice(_PREFIX_SOUP_WORDS) for _ in range(rng.randrange(0, 20))]
    tail = [rng.choice(_PREFIX_SOUP_WORDS) for _ in range(rng.randrange(0, 20))]
    if rng.random() < 0.5:
        head = head + [";"] if head else []
    return head + fragment + tail


def test_from_first_prefix_contexts_match_extended_reference_on_token_soups():
    """Random prefix soups open exactly where the extended reference opens."""
    rng = random.Random(14)
    for _case in range(_CASES):
        tokens = _prefix_soup_tokens(rng, _case)
        quoted = [rng.random() < 0.25 for _ in tokens]
        readable = rng.random() < 0.8
        view = _KeywordView(tokens, quoted, readable, "")
        parens = _paren_structure(tokens)
        view_parens = _paren_structure(tokens, quoted)
        run_start_by_end = {end: start for start, end, _ref in _dotted_runs(tokens)}
        for index, token in enumerate(tokens):
            if token != "from":
                continue
            assert _from_opens_query(
                tokens, index, parens, run_start_by_end
            ) == _old_from_opens_query(tokens, index), tokens
            assert _view_from_opens_query(
                view, index, view_parens, run_start_by_end
            ) == _old_view_from_opens_query(view, index), (tokens, quoted)


def test_from_first_prefix_analysis_extends_pre_change_reference_on_token_soups():
    """Random prefix soups read wherever the pre-change reference read.

    The statement-prefix contexts only add reads: the new
    openings and the new implicit read are True wherever their
    pre-change oracles were. The implicit half asserts the
    unreadable fallback directly: the precision PR narrows the
    readable path, so the dispatch no longer extends the
    pre-change oracle, but the fallback still does.
    """
    rng = random.Random(15)
    parent_node: dict[str, Any] = {
        "unique_id": PARENT,
        "name": "orders",
        "alias": "orders",
        "resource_type": "model",
        "schema": "analytics",
        "database": "prod",
    }
    for _case in range(_CASES):
        tokens = _prefix_soup_tokens(rng, _case)
        quoted = [rng.random() < 0.25 for _ in tokens]
        readable = rng.random() < 0.8
        view = _KeywordView(tokens, quoted, readable, "")
        parens = _paren_structure(tokens)
        view_parens = _paren_structure(tokens, quoted)
        run_start_by_end = {end: start for start, end, _ref in _dotted_runs(tokens)}
        for index, token in enumerate(tokens):
            if token != "from":
                continue
            if _pre_from_opens_query(tokens, index):
                assert _from_opens_query(tokens, index, parens, run_start_by_end), tokens
            if _pre_view_from_opens_query(view, index):
                assert _view_from_opens_query(view, index, view_parens, run_start_by_end), (
                    tokens,
                    quoted,
                )
        for depends in (False, True):
            child_node: dict[str, Any] = {"depends_on": {"nodes": [PARENT] if depends else []}}
            readings = (" ".join(tokens), view)
            if _pre_implicit_reads_parent(readings, parent_node, child_node):
                assert _implicit_reads_in_reading(
                    readings[0], parent_node, child_node
                ) or _quoted_pass_reads_view(view, parent_node, child_node), (
                    tokens,
                    quoted,
                    readable,
                    depends,
                )


_UNTOUCHED_SOUP_WORDS = tuple(
    word for word in _PREFIX_SOUP_WORDS if word not in ("summarize", "describe", "show", "#")
)


def _untouched_soup_tokens(rng: random.Random, case: int) -> list[str]:
    """Soup tokens the precision rules can't touch, prefix-shaped.

    The same shape as ``_prefix_soup_tokens`` — pure soups
    alternating with spliced statement-prefix fragments — over the
    prefix vocabulary without ``summarize``, ``describe``, ``show``
    or ``#``.
    """
    if case % 2 == 0:
        return [rng.choice(_UNTOUCHED_SOUP_WORDS) for _ in range(rng.randrange(0, 40))]
    fragment = list(rng.choice(_PREFIX_FRAGMENTS))
    head = [rng.choice(_UNTOUCHED_SOUP_WORDS) for _ in range(rng.randrange(0, 20))]
    tail = [rng.choice(_UNTOUCHED_SOUP_WORDS) for _ in range(rng.randrange(0, 20))]
    if rng.random() < 0.5:
        head = head + [";"] if head else []
    return head + fragment + tail


def test_from_first_prefix_dispatch_extends_pre_change_reference_on_untouched_soups():
    """Untouched soups read wherever the pre-change dispatch and prefix reads read.

    The precision rules judge only quoted keywords, ``#``, and
    ``summarize``/``describe``/``show`` in a select list, and on
    unquoted input the quote-aware pass reads exactly what the
    plain pass reads — so these soups (no quoted tokens, no heads,
    no ``#``) reach the final dispatch with every pre-existing
    read intact, plus every read the prefix contexts add.
    """
    for fragment in _PREFIX_FRAGMENTS:
        assert all(word in _UNTOUCHED_SOUP_WORDS for word in fragment), fragment
    rng = random.Random(16)
    parent_node: dict[str, Any] = {
        "unique_id": PARENT,
        "name": "orders",
        "alias": "orders",
        "resource_type": "model",
        "schema": "analytics",
        "database": "prod",
    }
    refs, names = _parent_refs(parent_node)
    pre_fired = 0
    prefix_only = 0
    for _case in range(_CASES):
        tokens = _untouched_soup_tokens(rng, _case)
        quoted = [False] * len(tokens)
        readable = rng.random() < 0.8
        view = _KeywordView(tokens, quoted, readable, "")
        runs = _dotted_runs(tokens)
        parent_runs = [run for run in runs if _ref_is_parent(run[2], refs, names)]
        readings = (" ".join(tokens), view)
        pre_case = False
        old_only_case = False
        for depends in (False, True):
            child_node: dict[str, Any] = {"depends_on": {"nodes": [PARENT] if depends else []}}
            pre = _pre_implicit_reads_parent(readings, parent_node, child_node)
            first = _old_from_first_reads_parent(
                tokens, parent_runs, parent_node, child_node
            ) or _old_view_from_first_reads(view, parent_runs, parent_node, child_node)
            expected = pre or first
            pre_case = pre_case or pre
            old_only_case = old_only_case or (first and not pre)
            if expected:
                assert _implicit_reads_parent(readings, parent_node, child_node), (
                    tokens,
                    readable,
                    depends,
                )
        pre_fired += pre_case
        prefix_only += old_only_case
    assert pre_fired >= 300, pre_fired
    assert prefix_only >= 300, prefix_only
