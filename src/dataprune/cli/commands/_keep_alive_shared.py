# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Shared console-line helper for the hold and decision commands."""

from __future__ import annotations

import sys

from rich.text import Text

from dataprune.cli.output import console, exact
from dataprune.core.text import escape_comment_text


def print_console_line(text: Text) -> None:
    """Print one console line; exact UTF-8 when stdout cannot encode it.

    Under an ASCII locale with UTF-8 mode off, stdout's encoding
    cannot carry non-ASCII text: the line then goes out as UTF-8
    bytes through the exact path instead of the console, so a
    non-ASCII owner, reason or name never raises mid-report.
    """
    plain = text.plain
    encoding = getattr(sys.stdout, "encoding", None) or "utf-8"
    try:
        plain.encode(encoding)
    except (UnicodeEncodeError, LookupError):
        exact([escape_comment_text(plain) + "\n"])
    else:
        console.print(text)
