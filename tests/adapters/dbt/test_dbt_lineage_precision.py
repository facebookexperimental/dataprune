# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""The quote-aware implicit-read pass only removes reads.

The ``_old_*`` oracles below are verbatim copies of the post-prefix
base's ``_implicit_reads_parent`` dispatch and its view helpers;
only their names and their calls to each other carry the ``_old_``
prefix. The blind half is byte-identical, so it is imported
unchanged. The ``_ref_*`` oracles are scan-based references for
the new select-list ``from``-opening rule, with the shared
prefix-context helpers imported unchanged.
"""

from __future__ import annotations

import bisect
import random
from typing import Any

from dataprune.adapters.dbt_adapter import (
    _SET_OPERATORS,
    _block_end,
    _block_lookups,
    _depends_on_parent,
    _dotted_runs,
    _explain_prefix_opens,
    _from_positions,
    _grouped_starts,
    _hash_is_positional,
    _implicit_reads_in_reading,
    _implicit_reads_parent,
    _insert_prefix_opens,
    _KeywordView,
    _operand_before,
    _paren_structure,
    _parent_refs,
    _ref_is_parent,
    _sql_tokens,
    _view_alias_after_run,
    _view_from_opens_query,
    _view_unquoted,
)

PARENT = "model.test.orders"


def _old_view_from_opens_query(
    view: _KeywordView,
    index: int,
    parens: Any,
    run_start_by_end: dict[int, int] | None = None,
) -> bool:
    """True when the ``from`` at ``index`` opens a FROM-first query block.

    ``run_start_by_end`` maps a dotted run's end index (exclusive) to its
    start; when None it is built from ``_dotted_runs``. The
    hot-path callers always pass it, so the check stays O(1) per
    ``from``.
    """
    if run_start_by_end is None:
        run_start_by_end = {end: start for start, end, _ref in _dotted_runs(view.tokens)}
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
    if _insert_prefix_opens(view.tokens, index, parens, run_start_by_end, view.quoted):
        return True
    if _explain_prefix_opens(view.tokens, index, parens, view.quoted):
        return True
    if (
        index >= 2
        and _view_unquoted(view, index - 1, "table")
        and _view_unquoted(view, index - 2, "as")
    ):
        return True
    if not _view_unquoted(view, index - 1, ")"):
        return False
    open_index = parens.open_of[index - 1]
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
    parens = _paren_structure(tokens, view.quoted)
    run_start_by_end = {end: start for start, end, _ref in _dotted_runs(tokens)}
    openings = [
        index
        for index, token in enumerate(tokens)
        if token == "from"
        and _view_unquoted(view, index, "from")
        and _old_view_from_opens_query(view, index, parens, run_start_by_end)
    ]
    if not openings:
        return False
    depends = _depends_on_parent(parent_node, child_node)
    if not parent_runs and not depends:
        return False
    if not parens.balanced or not view.readable:
        return True
    terminators, selects = _block_lookups(tokens, parens, view.quoted)
    run_starts = _grouped_starts(parens, [start for start, _end, _ref in parent_runs])
    block_found = False
    for opening in openings:
        base = parens.group[opening]
        end = _block_end(parens, terminators, base, opening, len(tokens))
        group_selects = selects.get(base, [])
        cursor = bisect.bisect_right(group_selects, opening)
        if cursor < len(group_selects) and group_selects[cursor] < end:
            continue
        block_found = True
        starts = run_starts.get(base, [])
        cursor = bisect.bisect_right(starts, opening)
        if cursor < len(starts) and starts[cursor] < end:
            return True
    return block_found and not parent_runs and depends


def _old_quoted_pass_reads_view(
    view: _KeywordView, parent_node: dict[str, Any], child_node: dict[str, Any]
) -> bool:
    """True when the quoted-aware pass reads the parent without naming columns."""
    tokens = view.tokens
    refs, names = _parent_refs(parent_node)
    runs = _dotted_runs(tokens)
    parent_runs = [run for run in runs if _ref_is_parent(run[2], refs, names)]
    if _old_view_from_first_reads(view, parent_runs, parent_node, child_node):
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


def _old_implicit_reads_parent(
    readings: tuple[str | _KeywordView, str | _KeywordView],
    parent_node: dict[str, Any],
    child_node: dict[str, Any],
) -> bool:
    """True if either reading has an implicit read of the parent."""
    for reading in readings:
        if isinstance(reading, _KeywordView):
            view = reading
            text = reading.reading
        else:
            tokens = _sql_tokens(reading)
            view = _KeywordView(tokens, [False] * len(tokens), True, reading)
            text = reading
        if _implicit_reads_in_reading(text, parent_node, child_node):
            return True
        if _old_quoted_pass_reads_view(view, parent_node, child_node):
            return True
    return False


_SOUP_WORDS = (
    "from",
    "select",
    "(",
    ")",
    ";",
    "union",
    "all",
    "distinct",
    "by",
    "name",
    "as",
    "materialized",
    "not",
    "table",
    "summarize",
    "describe",
    "show",
    "natural",
    "left",
    "right",
    "join",
    "pivot",
    "unpivot",
    "columns",
    "$",
    "#",
    "1",
    "2",
    "orders",
    "customers",
    "o",
    ",",
    ".",
    "*",
    "on",
    "using",
    "top",
    "count",
    "end",
    "order_id",
    "insert",
    "into",
    "explain",
    "analyze",
    "analyse",
    "position",
    "or",
    "replace",
    "ignore",
)

_CASES = 3000


def test_quote_aware_pass_only_removes_implicit_reads():
    """On random consistent views, a new read implies an old read."""
    rng = random.Random(21)
    parent_node: dict[str, Any] = {
        "unique_id": PARENT,
        "name": "orders",
        "alias": "orders",
        "resource_type": "model",
        "schema": "analytics",
        "database": "prod",
    }
    new_true = 0
    for _case in range(_CASES):
        tokens = [rng.choice(_SOUP_WORDS) for _ in range(rng.randrange(0, 40))]
        quoted = [rng.random() < 0.25 for _ in tokens]
        readable = rng.random() < 0.8
        reading = " ".join(tokens)
        assert _sql_tokens(reading) == tokens, tokens
        view = _KeywordView(tokens, quoted, readable, reading)
        for depends in (False, True):
            child_node: dict[str, Any] = {"depends_on": {"nodes": [PARENT] if depends else []}}
            new = _implicit_reads_parent((view, view), parent_node, child_node)
            new_true += new
            if new:
                assert _old_implicit_reads_parent((view, view), parent_node, child_node), (
                    tokens,
                    quoted,
                    readable,
                    depends,
                )
    assert new_true > 200, new_true


def _ref_view_matching_open_paren(view: _KeywordView, close_index: int) -> int | None:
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


def _ref_head_in_select_list(view: _KeywordView, index: int) -> bool:
    """Scan-based check that the head at ``index`` sits in a select list."""
    groups: list[int] = []
    stack: list[int] = []
    for pos, token in enumerate(view.tokens):
        is_paren = not view.quoted[pos]
        if token == ")" and is_paren:
            if stack:
                stack.pop()
            groups.append(stack[-1] if stack else -1)
        else:
            groups.append(stack[-1] if stack else -1)
            if token == "(" and is_paren:
                stack.append(pos)
    base = groups[index]
    for cursor in range(index - 1, -1, -1):
        if view.quoted[cursor] or groups[cursor] != base:
            continue
        token = view.tokens[cursor]
        if token == "select":
            return True
        if token == "from" or token == ";" or token in _SET_OPERATORS:
            return False
    return False


def _ref_view_from_opens_query(view: _KeywordView, index: int) -> bool:
    """Scan-based ``from``-opening check with select-list heads as names."""
    run_start_by_end = {end: start for start, end, _ref in _dotted_runs(view.tokens)}
    if index == 0:
        return True
    prev = view.tokens[index - 1]
    if prev in ("(", ";", "as") and not view.quoted[index - 1]:
        return True
    if (
        prev in ("summarize", "describe", "show")
        and not view.quoted[index - 1]
        and not _ref_head_in_select_list(view, index - 1)
    ):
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
    parens = _paren_structure(view.tokens, view.quoted)
    if _insert_prefix_opens(view.tokens, index, parens, run_start_by_end, view.quoted):
        return True
    if _explain_prefix_opens(view.tokens, index, parens, view.quoted):
        return True
    if (
        index >= 2
        and _view_unquoted(view, index - 1, "table")
        and _view_unquoted(view, index - 2, "as")
    ):
        return True
    if not _view_unquoted(view, index - 1, ")"):
        return False
    open_index = _ref_view_matching_open_paren(view, index - 1)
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


_HEAD_SOUP_WORDS = (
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
    "describe",
    "show",
    "explain",
    "analyze",
    "analyse",
    "prepare",
    "create",
    "insert",
    "into",
    "position",
    "or",
    "replace",
    "ignore",
    "where",
    "distinct",
    "orders",
    "customers",
    ",",
    "*",
    "#",
)


def test_head_gated_from_opening_matches_its_reference_on_token_soups():
    """The structure-based select-list opening agrees with the scan on soups."""
    rng = random.Random(11)
    for _case in range(_CASES):
        tokens = [rng.choice(_HEAD_SOUP_WORDS) for _ in range(rng.randrange(0, 40))]
        quoted = [rng.random() < 0.25 for _ in tokens]
        readable = rng.random() < 0.8
        view = _KeywordView(tokens, quoted, readable, "")
        parens = _paren_structure(tokens, quoted)
        terminators, selects = _block_lookups(tokens, parens, quoted)
        lookups = (selects, _from_positions(tokens, parens, quoted), terminators)
        for index, token in enumerate(tokens):
            if token != "from":
                continue
            assert _view_from_opens_query(
                view, index, parens, heads_in_select_list_are_names=True, lookups=lookups
            ) == _ref_view_from_opens_query(view, index), (tokens, quoted, index)


_UNBALANCED_SOUP_WORDS = tuple(word for word in _SOUP_WORDS if word != "#")


def test_unbalanced_parens_match_post_prefix_reference_on_token_soups():
    """Unquoted, hash-less, unbalanced soups read exactly as the reference.

    With no quoted tokens and no ``#``, every remaining precision
    decision depends on the paren structure, and each fails closed
    when the parentheses don't balance — so the new dispatch must
    equal the post-prefix reference, with and without ``depends``.
    """
    rng = random.Random(23)
    parent_node: dict[str, Any] = {
        "unique_id": PARENT,
        "name": "orders",
        "alias": "orders",
        "resource_type": "model",
        "schema": "analytics",
        "database": "prod",
    }
    kept = 0
    extra_open = 0
    extra_close = 0
    tries = 0
    while kept < 2000 and tries < 20000:
        tries += 1
        tokens = [rng.choice(_UNBALANCED_SOUP_WORDS) for _ in range(rng.randrange(0, 40))]
        quoted = [False] * len(tokens)
        parens = _paren_structure(tokens, quoted)
        if parens.balanced:
            continue
        if any(open_index is None for open_index in parens.open_of.values()):
            extra_close += 1
        if any(index not in parens.close_of for index, token in enumerate(tokens) if token == "("):
            extra_open += 1
        kept += 1
        reading = " ".join(tokens)
        assert _sql_tokens(reading) == tokens, tokens
        readable = rng.random() < 0.8
        view = _KeywordView(tokens, quoted, readable, reading)
        for depends in (False, True):
            child_node: dict[str, Any] = {"depends_on": {"nodes": [PARENT] if depends else []}}
            assert _implicit_reads_parent((view, view), parent_node, child_node) == (
                _old_implicit_reads_parent((view, view), parent_node, child_node)
            ), (tokens, readable, depends)
    assert kept >= 2000, kept
    assert extra_open > 100 and extra_close > 100, (extra_open, extra_close)


def _pre_hash_is_positional(view: _KeywordView, index: int, parens: Any) -> bool:
    """True when the ``#`` at ``index`` starts a positional reference.

    Verbatim copy of the pre-change check: quoted names and the
    star check's operand rule decide, with ``#`` after ``)`` failing
    closed when the parentheses don't balance.
    """
    if index > 0 and view.quoted[index - 1]:
        return False
    if not parens.balanced and index > 0 and _view_unquoted(view, index - 1, ")"):
        return True
    return not _operand_before(view.tokens, index, parens)


_HASH_SOUP_WORDS = (
    "glob",
    "to",
    "escape",
    "returning",
    "for",
    "leading",
    "trailing",
    "both",
    "if",
    "time",
    "zone",
    "#",
    "1",
    "2",
    "select",
    "from",
    "(",
    ")",
    ",",
    ";",
    "*",
    ".",
    "+",
    "orders",
    "o",
    "x",
    "s",
)

_OPERATOR_KEYWORDS = frozenset(
    {
        "glob",
        "to",
        "escape",
        "returning",
        "for",
        "leading",
        "trailing",
        "both",
        "if",
    }
)


def test_hash_after_operator_word_only_adds_positional_reads():
    """The operator-keyword rule only adds positional ``#`` reads on soups."""
    rng = random.Random(24)
    diffs = 0
    for _case in range(_CASES):
        tokens = [rng.choice(_HASH_SOUP_WORDS) for _ in range(rng.randrange(0, 40))]
        quoted = [rng.random() < 0.25 for _ in tokens]
        view = _KeywordView(tokens, quoted, True, "")
        parens = _paren_structure(tokens, quoted)
        for index, token in enumerate(tokens):
            if token != "#":
                continue
            old = _pre_hash_is_positional(view, index, parens)
            new = _hash_is_positional(view, index, parens)
            if old:
                assert new, (tokens, quoted, index)
            if new and not old:
                diffs += 1
                prev_unquoted = index > 0 and not quoted[index - 1]
                assert quoted[index] or (
                    prev_unquoted
                    and (
                        tokens[index - 1] in _OPERATOR_KEYWORDS
                        or (
                            tokens[index - 1] == "zone"
                            and index > 1
                            and _view_unquoted(view, index - 2, "time")
                        )
                    )
                ), (tokens, quoted, index)
    assert diffs >= 300, diffs
