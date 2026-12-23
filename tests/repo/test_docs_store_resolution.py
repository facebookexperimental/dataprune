# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Docs state the one store-resolution rule: flag, env, config, default.

These tests check structure and coverage — the precedence table's
row order and the defaults paragraph naming each command family's
default — not exact sentences, so rewording the docs does not
break them.
"""

from __future__ import annotations

from helpers import TESTS_DIR

ROOT = TESTS_DIR.parent

# Table rows in precedence order; the test asserts this order, not
# the row text.
_TABLE_ROWS = (
    "--store",
    "DATAPRUNE_STORE",
    "store.path",
    "Default",
)


def _defaults_paragraph(text: str) -> str:
    for paragraph in text.split("\n\n"):
        flat = " ".join(paragraph.split())
        if "Defaults when nothing resolves" in flat:
            return flat
    raise AssertionError("no defaults paragraph found")


def test_precedence_table_rows_in_order() -> None:
    for name in ("docs/review-workflow.md", "README.md"):
        text = (ROOT / name).read_text(encoding="utf-8")
        positions = [text.index(row) for row in _TABLE_ROWS]
        assert positions == sorted(positions)


def test_defaults_paragraph_names_each_family_default() -> None:
    for name in ("docs/review-workflow.md", "README.md"):
        paragraph = _defaults_paragraph((ROOT / name).read_text(encoding="utf-8"))
        assert "evidence" in paragraph
        assert "no store" in paragraph
        assert "dataprune.db" in paragraph
        assert "hold add" in paragraph
        assert "hold import" in paragraph


def test_store_doc_points_at_precedence_table() -> None:
    text = (ROOT / "docs" / "store.md").read_text(encoding="utf-8")
    assert "review-workflow.md" in text
    assert "evidence" in text
    assert "hold import" in text


def test_changelog_is_first_release_notes() -> None:
    """[0.1.0] reads as first-release notes: no migration framing.

    The single store is described in final terms (one SQLite store,
    per-step saves, newest run wins); behavior changes are plain
    descriptions, not Migration/Breaking/Upgrade passages.
    """
    text = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    release_notes = text.split("## [0.1.0]", 1)[1].split("\n## ", 1)[0]
    assert "Migration" not in release_notes
    assert "Breaking" not in release_notes
    assert "Upgrade note" not in release_notes
    assert "One SQLite store" in release_notes
    assert "dataprune.db" in release_notes
    assert "--no-notify" in release_notes
    assert "EMIT" in release_notes
    assert "blank" in release_notes
    assert "refuses with no store" in release_notes
