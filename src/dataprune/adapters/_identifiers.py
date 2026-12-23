# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""One dotted-identifier tokenizer for the warehouse adapters.

Each warehouse owns its quote character, error type and wording,
whitespace handling, and part validation; this module owns the
splitting itself, so every dialect reads a quoted part the same way.
"""

from __future__ import annotations

from enum import Enum, auto


class _State(Enum):
    """Where the tokenizer stands within one identifier part."""

    START = auto()
    BARE = auto()
    QUOTED = auto()
    AFTER_CLOSE = auto()


def split_identifier_parts(
    ref: str,
    *,
    quote: str,
    misplaced: str,
    unterminated: str,
    error: type[Exception],
) -> list[tuple[str, bool]]:
    """Split a dotted reference into its identifier parts.

    A part is bare or fully quoted. Inside quotes a doubled quote
    is one literal quote, and dots and whitespace are verbatim.
    Only a dot or the end of the reference may follow a closing
    quote: text glued after one names a different part from the
    one the quotes spell, so it is refused rather than merged
    into the quoted part. Bare text is returned raw, empty parts
    included, for the caller to validate.

    Args:
        ref: Dotted reference, with any dialect whitespace handling applied.
        quote: The dialect's one-character quote.
        misplaced: Reason wording for a quote inside a bare part.
        unterminated: Reason wording for a quoted part that never closes.
        error: Error type to raise, naming the reference.

    Returns:
        ``(text, was_quoted)`` per part, in order; quoted text has
        its quotes removed and doubled quotes unescaped.

    Raises:
        Exception: The given ``error`` type, for a misplaced or
            unterminated quote or text after a closing quote.
    """
    parts: list[tuple[str, bool]] = []
    text: list[str] = []
    state = _State.START
    index = 0
    while index < len(ref):
        char = ref[index]
        if state is _State.QUOTED:
            if char != quote:
                text.append(char)
                index += 1
            elif index + 1 < len(ref) and ref[index + 1] == quote:
                text.append(quote)
                index += 2
            else:
                state = _State.AFTER_CLOSE
                index += 1
            continue
        if char == ".":
            parts.append(("".join(text), state is _State.AFTER_CLOSE))
            text = []
            state = _State.START
        elif state is _State.AFTER_CLOSE:
            raise error(f"Invalid table name {ref!r}: text after a closing quote")
        elif char == quote:
            if state is _State.BARE:
                raise error(f"Invalid table name {ref!r}: {misplaced}")
            state = _State.QUOTED
        else:
            text.append(char)
            state = _State.BARE
        index += 1
    if state is _State.QUOTED:
        raise error(f"Invalid table name {ref!r}: {unterminated}")
    parts.append(("".join(text), state is _State.AFTER_CLOSE))
    return parts
