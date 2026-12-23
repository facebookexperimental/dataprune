# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""The docs index lists every doc, and every doc is linked from somewhere.

A document with no inbound link is undiscoverable except by browsing
filenames, so the index is the backstop: it links every doc, and the
link check below counts the index as a referrer.
"""

from __future__ import annotations

import re

from helpers import TESTS_DIR

REPO_ROOT = TESTS_DIR.parent
DOCS_DIR = REPO_ROOT / "docs"

_PUBLIC_MARKDOWN_DIRS = (DOCS_DIR, REPO_ROOT / "examples", REPO_ROOT / ".github")
_PUBLIC_MARKDOWN_FILES = (
    REPO_ROOT / "README.md",
    REPO_ROOT / "CHANGELOG.md",
    REPO_ROOT / "CODE_OF_CONDUCT.md",
    REPO_ROOT / "CONTRIBUTING.md",
    REPO_ROOT / "CONTRIBUTORS.md",
    REPO_ROOT / "SECURITY.md",
    REPO_ROOT / "THIRD_PARTY_NOTICES.md",
)


def _public_markdown_files() -> list[object]:
    files: list[object] = []
    for directory in _PUBLIC_MARKDOWN_DIRS:
        if directory.is_dir():
            files.extend(directory.rglob("*.md"))
    files.extend(path for path in _PUBLIC_MARKDOWN_FILES if path.is_file())
    return files


def test_docs_index_lists_every_doc_once() -> None:
    index = (DOCS_DIR / "README.md").read_text(encoding="utf-8")
    docs = sorted(path.name for path in DOCS_DIR.glob("*.md") if path.name != "README.md")
    linked = sorted(set(re.findall(r"\(([A-Za-z0-9_.-]+\.md)\)", index)))
    assert linked == docs, (linked, docs)


def test_docs_index_groups_by_audience() -> None:
    index = (DOCS_DIR / "README.md").read_text(encoding="utf-8")
    for heading in ("## For users", "## For adapter authors", "## For contributors"):
        assert heading in index, heading


def test_every_doc_has_an_inbound_link() -> None:
    files = _public_markdown_files()
    texts = {path: path.read_text(encoding="utf-8") for path in files}
    unlinked = []
    for doc in sorted(DOCS_DIR.glob("*.md")):
        if doc.name == "README.md":
            continue
        referrers = [path for path, text in texts.items() if path != doc and doc.name in text]
        if not referrers:
            unlinked.append(doc.name)
    assert not unlinked, unlinked


def test_readme_and_contributing_link_the_docs_index() -> None:
    for name in ("README.md", "CONTRIBUTING.md"):
        text = (REPO_ROOT / name).read_text(encoding="utf-8")
        assert "docs/README.md" in text, name


def test_docs_index_and_readme_link_plugin_example() -> None:
    """The installable plugin example is linked, not only mentioned."""
    index = (DOCS_DIR / "README.md").read_text(encoding="utf-8")
    assert "../examples/plugin/README.md" in index, index
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    section = readme.split("## Scan your own table", 1)[1].split("## Architecture", 1)[0]
    assert "examples/plugin/README.md" in section, section
