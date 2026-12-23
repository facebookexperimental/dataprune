# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Dependency-free text helpers for output sinks.

This module has no dataprune imports: the escaping helpers are used by
``dataprune.emit`` and the CLI and storage layers, and a shared home
with no imports keeps its importers from depending on each other.
``dataprune.emit`` re-exports these names. The install-command
renderer also lives here: adapters, notifiers and the CLI all render
install hints, and this is the module every one of them may import.
"""

from __future__ import annotations

import json
import os
import re
import shlex
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass


def shell_command(argv: Iterable[str]) -> str:
    """Shell command line for ``argv``: every argument quoted as needed.

    Suggested commands are built from argv, never by interpolating
    values into a template: quoting each argument keeps a hostile
    name one argument. Placeholders are arguments too and quote
    like any other. Display escaping applies to the assembled
    line, never to the arguments first: escaping first would bake
    the display form into the argument the shell receives.

    Args:
        argv: Command and arguments, in order.

    Returns:
        The command line, with arguments quoted as needed.
    """
    return shlex.join(argv)


# A package name with optional extras: the form a driver requirement
# takes. Anything wider (version specifiers, markers, URLs) is not
# this form.
_REQUIREMENT_RE = re.compile(
    r"^([A-Za-z0-9]|[A-Za-z0-9][A-Za-z0-9._-]*[A-Za-z0-9])(?:\[([A-Za-z0-9._,\s-]*)\])?$"
)


def _requirement_parts(requirement: str) -> tuple[str, str | None] | None:
    """Normalized name and extras for a name-plus-extras requirement, else None."""
    match = _REQUIREMENT_RE.match(requirement.strip())
    if match is None:
        return None
    extras = match.group(2)
    if extras is not None:
        extras = ",".join(part.strip() for part in extras.split(",") if part.strip())
    return re.sub(r"[-_.]+", "-", match.group(1)).lower(), extras


def is_dataprune_requirement(requirement: str) -> bool:
    """Whether ``requirement`` names DataPrune itself.

    Args:
        requirement: Package requirement, usually ``name[extra]``.

    Returns:
        True when the requirement is DataPrune's own name, with or
        without extras, in the name-plus-extras form.
    """
    parts = _requirement_parts(requirement)
    return parts is not None and parts[0] == "dataprune"


def install_command(requirement: str) -> str:
    """Pip install command for ``requirement``.

    DataPrune installs from a checkout and is not on a package
    index, so a requirement naming DataPrune itself renders the
    editable checkout form, ``pip install -e ".[extra]"``; any
    other requirement renders the index form. A requirement
    outside the name-plus-extras form (a version specifier, shell
    characters) goes through :func:`shell_command` so it stays
    one argument.

    Args:
        requirement: Package requirement, usually ``name[extra]``.

    Returns:
        The install command, without surrounding prose.
    """
    parts = _requirement_parts(requirement)
    if parts is not None and parts[0] == "dataprune":
        if parts[1]:
            return f'pip install -e ".[{parts[1]}]"'
        return 'pip install -e "."'
    if parts is not None:
        return f'pip install "{requirement.strip()}"'
    return shell_command(["pip", "install", requirement.strip()])


def substitute_placeholders(argv: Iterable[str]) -> list[str]:
    """``argv`` with table/column values that cannot copy exactly replaced.

    The value after ``--table``, ``--from`` or ``--to`` becomes
    ``<TABLE>`` and after ``--column`` becomes ``<COLUMN>`` when
    :func:`needs_reveal` holds for it: a name with a hidden
    character or a direction mark prints plainly, and a copy would
    silently hold or drop the wrong column. Every other value
    passes through: shell quoting keeps it exact.
    """
    out: list[str] = []
    pending: str | None = None
    for arg in argv:
        if pending == "--column" and needs_reveal(arg):
            out.append("<COLUMN>")
        elif pending in ("--table", "--from", "--to") and needs_reveal(arg):
            out.append("<TABLE>")
        else:
            out.append(arg)
        pending = arg if arg in ("--table", "--from", "--to", "--column") else None
    return out


# Default_Ignorable_Code_Point (Unicode 15.0): characters with no
# visible form that a terminal or editor may still act on. Python
# exposes no such property, so the ranges are hardcoded; the
# matching test compares them with the published list.
_DEFAULT_IGNORABLE_RANGES: tuple[tuple[int, int], ...] = (
    (0x00AD, 0x00AD),
    (0x034F, 0x034F),
    (0x061C, 0x061C),
    (0x115F, 0x1160),
    (0x17B4, 0x17B5),
    (0x180B, 0x180F),
    (0x200B, 0x200F),
    (0x202A, 0x202E),
    (0x2060, 0x206F),
    (0x3164, 0x3164),
    (0xFE00, 0xFE0F),
    (0xFEFF, 0xFEFF),
    (0xFFA0, 0xFFA0),
    (0xFFF0, 0xFFF8),
    (0x1BCA0, 0x1BCA3),
    (0x1D173, 0x1D17A),
    (0xE0000, 0xE0FFF),
)


def _code_points(ranges: tuple[tuple[int, int], ...]) -> frozenset[int]:
    """Code points covered by inclusive ranges."""
    return frozenset(cp for start, end in ranges for cp in range(start, end + 1))


_DEFAULT_IGNORABLE = _code_points(_DEFAULT_IGNORABLE_RANGES)

# Variation selectors and joiners: visible scripts need them, so
# they stay unchanged in every display form.
_EXEMPT = _code_points(
    (
        (0x180B, 0x180D),
        (0x180F, 0x180F),
        (0x200C, 0x200D),
        (0xFE00, 0xFE0F),
        (0xE0100, 0xE01EF),
    )
)

# Direction marks: unchanged in ordinary display, escaped only when
# an identifier must be seen exactly.
_MARKS = frozenset({0x061C, 0x200E, 0x200F})

# Terminal-active members of the ignorable set: embeddings,
# overrides and isolates.
_REFUSE_IGNORABLE = _code_points(((0x202A, 0x202E), (0x2066, 0x206F)))

# Invisible spoofers: the ignorable set minus the exemptions,
# marks and terminal-active members, plus the interlinear
# annotation characters (not ignorable, but they hide following text).
_HIDDEN = (_DEFAULT_IGNORABLE - _EXEMPT - _MARKS - _REFUSE_IGNORABLE) | {
    0xFFF9,
    0xFFFA,
    0xFFFB,
}

# Non-breaking spaces: every space separator except the ordinary space,
# hardcoded (the Zs table is small and stable); the matching test
# compares this table with the category scan under the running Python.
_SPACES = frozenset(
    {
        0x00A0,
        0x1680,
        0x2000,
        0x2001,
        0x2002,
        0x2003,
        0x2004,
        0x2005,
        0x2006,
        0x2007,
        0x2008,
        0x2009,
        0x200A,
        0x202F,
        0x205F,
        0x3000,
    }
)


def _is_refuse_code_point(code_point: int) -> bool:
    """Whether a code point is terminal-active."""
    return (
        code_point < 0x20
        or 0x7F <= code_point <= 0x9F
        or code_point in (0x2028, 0x2029)
        or 0x202A <= code_point <= 0x202E
        or 0x2066 <= code_point <= 0x206F
        or 0xD800 <= code_point <= 0xDFFF
    )


def has_refuse_chars(text: str) -> bool:
    """Whether ``text`` holds a terminal-active character.

    Args:
        text: Text to check.

    Returns:
        True when any character is a control, a bidi embedding,
        override or isolate, a line/paragraph separator, or a
        lone surrogate.
    """
    return any(_is_refuse_code_point(ord(ch)) for ch in text)


def has_lone_surrogate(text: str) -> bool:
    """Whether ``text`` holds a lone surrogate code point."""
    return any(0xD800 <= ord(ch) <= 0xDFFF for ch in text)


def has_hidden_chars(text: str) -> bool:
    """Whether ``text`` holds a hidden or non-breaking-space character.

    The three registry subdivision flags (England, Scotland,
    Wales) do not count: their tag characters are visible as a
    flag. Tag characters anywhere else do.

    Args:
        text: Text to check, usually an identifier.

    Returns:
        True when any character outside a valid flag sequence is
        in the hidden set or is a non-breaking space.
    """
    index = 0
    while index < len(text):
        end = _flag_sequence_end(text, index)
        if end is not None:
            index = end
            continue
        code_point = ord(text[index])
        if code_point in _HIDDEN or code_point in _SPACES:
            return True
        index += 1
    return False


def _is_flag_tag(code_point: int) -> bool:
    """Whether a code point is a subdivision-flag tag letter or digit."""
    return 0xE0061 <= code_point <= 0xE007A or 0xE0030 <= code_point <= 0xE0039


# The only subdivision flags in the Unicode registry: England,
# Scotland and Wales (RGI). Any other tag sequence renders as a
# plain black flag, so exempting it would smuggle hidden text:
# several such sequences in a row spell an instruction no human
# reading the output can see.
_SUBDIVISION_FLAGS = frozenset(
    "".join(chr(0xE0000 + ord(ch)) for ch in code) for code in ("gbeng", "gbsct", "gbwls")
)


def _flag_sequence_end(text: str, start: int) -> int | None:
    """End index past a registry subdivision flag sequence, or None.

    A valid sequence is the black flag, exactly one of ``gbeng``,
    ``gbsct`` or ``gbwls`` in tag characters, then the cancel tag.
    Anything else — a longer run, another tag spelling, an
    uppercase or otherwise out-of-range tag character, a missing
    cancel tag — is not a flag: its tag characters are hidden
    characters and escape like any other.
    """
    if ord(text[start]) != 0x1F3F4:
        return None
    index = start + 1
    while index < len(text) and _is_flag_tag(ord(text[index])):
        index += 1
    if (
        index - start - 1 == 5
        and index < len(text)
        and ord(text[index]) == 0xE007F
        and text[start + 1 : index] in _SUBDIVISION_FLAGS
    ):
        return index + 1
    return None


def _escape_code_point(code_point: int) -> str:
    r"""Visible escape for one code point: 8 digits above the BMP.

    ``\\ue0067`` reads as U+E006 followed by "7"; the 8-digit form
    ``\\U000e0067`` names the tag character unambiguously.
    """
    if code_point > 0xFFFF:
        return f"\\U{code_point:08x}"
    return f"\\u{code_point:04x}"


def _visible_text(text: str, *, reveal: bool) -> str:
    """Escape terminal-active and invisible characters; reveal also escapes marks and spaces."""
    if all(0x20 <= ord(ch) <= 0x7E for ch in text):
        return text
    escape = _HIDDEN if not reveal else _HIDDEN | _MARKS | _SPACES
    out: list[str] = []
    index = 0
    while index < len(text):
        end = _flag_sequence_end(text, index)
        if end is not None:
            out.append(text[index:end])
            index = end
            continue
        ch = text[index]
        code_point = ord(ch)
        if ch == "\n":
            out.append("\\n")
        elif ch == "\r":
            out.append("\\r")
        elif ch == "\t":
            out.append("\\t")
        elif _is_refuse_code_point(code_point) or code_point in escape:
            out.append(_escape_code_point(code_point))
        else:
            out.append(ch)
        index += 1
    return "".join(out)


def display_text(text: str) -> str:
    """Escape terminal-active and invisible characters for display.

    Healthy scripts stay unchanged: exempt joiners and variation
    selectors, direction marks and non-breaking spaces print as
    they are, as do accents, CJK and emoji. The three registry
    subdivision flags pass unchanged. The result is idempotent:
    escaping it again changes nothing.

    Args:
        text: Text to display on one line.

    Returns:
        The text with terminal-active and hidden characters shown
        as visible escapes.
    """
    return _visible_text(text, reveal=False)


# The old comment-text helper, kept as an alias: it now follows the
# same policy as display_text, including bidi and hidden escaping.
escape_comment_text = display_text


def reveal_text(text: str) -> str:
    """Escape characters that must not hide in an identifier shown exactly.

    Like :func:`display_text`, plus direction marks and non-breaking
    spaces, so a copied name cannot silently differ from the shown
    one. The three registry subdivision flags still pass unchanged.

    Args:
        text: Identifier text to show exactly.

    Returns:
        The text with every hidden, mark and space character shown
        as a visible escape.
    """
    return _visible_text(text, reveal=True)


def needs_reveal(text: str) -> bool:
    """Whether revealing ``text`` would change it.

    Args:
        text: Text to check, usually an identifier.

    Returns:
        True when :func:`reveal_text` changes ``text``.
    """
    return reveal_text(text) != text


def placeholder_exact_note(label: str, value: str) -> str:
    """Exact name to show next to a placeholder for ``value``.

    The revealed form shows every hidden character, and the
    JSON-escaped string names the exact value a copy must use: a
    reader typing only the visible placeholder would hold or drop
    the wrong column. Callers include this only where a placeholder
    was actually substituted, and escape it for their own sink.
    """
    return f"{label}: {reveal_text(value)} (exact: {json.dumps(value, ensure_ascii=True)})"


def display_path(path: object) -> str:
    """``path`` with the home directory shown as ``~``.

    A home path carries the user name, so printed paths shorten it;
    anything outside the home directory prints in full. A path
    that is not UTF-8 (lone surrogates through surrogateescape)
    shows with ``backslashreplace`` escapes and never crashes
    the output encoding.
    """
    text = str(path)
    home = os.path.expanduser("~")
    if home and (text == home or text.startswith(home + os.sep)):
        text = "~" + text[len(home) :]
    return text.encode("utf-8", "backslashreplace").decode("utf-8")


def expand_path(path: str) -> str:
    """Expand a leading ``~/`` to the home directory; anything else unchanged.

    Only the current user's ``~`` expands. A path naming another
    user's home must be refused by the caller first (see
    :func:`refuse_tilde_user`): expanding it would be surprising,
    and passing it through would create a literal ``~user`` path.
    """
    if path == "~" or path.startswith("~/") or path.startswith("~" + os.sep):
        return os.path.expanduser("~") + path[1:]
    return path


def refuse_tilde_user(path: str) -> None:
    """Raise when ``path`` names another user's home (``~user/...``).

    Expanding another user's home is surprising for a store or tag
    path, and passing it through creates a literal ``~user`` path.
    Callers convert the error to their own kind: pydantic validators
    let it stand, click call sites turn it into a usage error.
    """
    if path.startswith("~") and len(path) > 1 and path[1] not in ("/", os.sep):
        raise ValueError(
            "refusing a path that names another user's home (~user/...): use an absolute path",
        )


def comment_line(prefix: str, text: str) -> str:
    """One comment line: the whole text is escaped, so it cannot break out."""
    return f"{prefix} {escape_comment_text(text)}"


_CODING_COOKIE_RE = re.compile(r"coding\s*[:=]", re.IGNORECASE)


def neutralize_coding_cookie(text: str) -> str:
    """Break an encoding cookie: ``coding:utf-7`` becomes ``coding -utf-7``.

    Python honors an encoding declaration in a comment on lines 1–2 of a
    source file, so a reason starting ``coding:utf-7`` in a snippet header
    could change how the whole snippet decodes. Neutralizing the token in
    every printed comment closes that, whatever line it lands on.
    The store keeps the verbatim reason; only the printed form is sanitized.
    """
    return _CODING_COOKIE_RE.sub("coding -", text)


def escape_markdown_text(text: str, *, double_backslash: bool = True) -> str:
    r"""Escape field data for markdown files: one line, no HTML, links, or images.

    Backticks become entities too: a raw prose backtick would shift which
    backticks pair and expose raw brackets inside code spans as HTML.
    Ampersands go first so later entities are not double-escaped; the
    bracket and bang kill link and image syntax (a table named like an
    image would otherwise render an external image). Backslashes double
    so a trailing one can't hard-break a line, keeping the \uXXXX
    control sequences readable.
    "No links" is standard markdown: GFM and email autolinkers may still
    link a bare URL or address. Emphasis markers are left alone so prose
    stays readable.
    """
    out = escape_comment_text(text).replace("&", "&amp;")
    if double_backslash:
        out = out.replace("\\", "\\\\")
    return (
        out.replace("<", "&lt;").replace("`", "&#96;").replace("[", "&#91;").replace("!", "&#33;")
    )


def code_span(text: str) -> str:
    """Render field data as a markdown code span.

    The fence runs one backtick longer than any run inside, so names with
    backticks stay intact; only control characters are escaped, since
    brackets render literally in spans.
    """
    content = escape_comment_text(text)
    longest = max((len(run) for run in re.findall(r"`+", content)), default=0)
    fence = "`" * (longest + 1)
    # A span stripped of one edge space renders short, so names wrapped in
    # spaces (but holding other text) get padding; backtick edges always do.
    both_spaces = content.startswith(" ") and content.endswith(" ") and content.strip(" ")
    if content.startswith("`") or content.endswith("`") or both_spaces:
        return f"{fence} {content} {fence}"
    return f"{fence}{content}{fence}"


def capped_names(names: Sequence[str], *, limit: int = 10) -> list[str]:
    """The first ``limit`` names, then ``"and N more"`` when more remain.

    For a warning that names failing items grouped by cause: the
    names under one cause, capped so a wide table does not list
    every failing item.

    Args:
        names: Failing item names, in order.
        limit: How many names to show before the overflow count.

    Returns:
        The first ``limit`` names, plus ``"and N more"`` when more remain.
    """
    shown = list(names[:limit])
    if len(names) > limit:
        shown.append(f"and {len(names) - limit} more")
    return shown


@dataclass(frozen=True)
class CauseSummary:
    """Causes shown in a grouped warning, plus the overflow line.

    For a warning that names failing items grouped by cause: the
    first causes with their capped names, and one overflow line
    counting the hidden causes and the distinct items under them.
    Another warning builder can adopt this shape later.
    """

    shown: tuple[tuple[str, tuple[str, ...]], ...]
    overflow: str | None


def summarize_causes(
    causes_to_names: Mapping[str, Sequence[str]],
    *,
    max_causes: int = 5,
    max_names: int = 10,
) -> CauseSummary:
    """Summarize failing items grouped by cause for a warning.

    Keeps the first ``max_causes`` causes in the mapping's
    insertion order, each with its names capped at ``max_names``.
    The overflow line counts the hidden causes and the distinct
    names across them, or is None when nothing is hidden.

    Args:
        causes_to_names: Failing item names by cause, in first-seen order.
        max_causes: How many causes to show before the overflow line.
        max_names: How many names to show under each shown cause.

    Returns:
        The shown causes with capped names, and the overflow line.

    Raises:
        ValueError: When either limit is below one.
    """
    if max_causes < 1:
        raise ValueError(f"max_causes must be at least 1, got {max_causes}")
    if max_names < 1:
        raise ValueError(f"max_names must be at least 1, got {max_names}")
    items = list(causes_to_names.items())
    shown = tuple(
        (cause, tuple(capped_names(names, limit=max_names))) for cause, names in items[:max_causes]
    )
    hidden = items[max_causes:]
    if not hidden:
        return CauseSummary(shown=shown, overflow=None)
    hidden_causes = len(hidden)
    hidden_names = {name for _, names in hidden for name in names}
    cause_word = "cause" if hidden_causes == 1 else "causes"
    column_word = "column" if len(hidden_names) == 1 else "columns"
    return CauseSummary(
        shown=shown,
        overflow=(
            f"and {hidden_causes} more {cause_word} across {len(hidden_names)} {column_word}"
        ),
    )
