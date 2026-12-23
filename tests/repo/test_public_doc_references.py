# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Every doc cited in dataprune/ must ship in the public copy.

Only the docs in PUBLIC_DOCS may be cited; any other doc must not be
named at all, and every cited section must exist.
"""

from __future__ import annotations

import re

import pytest
from helpers import TESTS_DIR

REPO_ROOT = TESTS_DIR.parent
PACKAGE = REPO_ROOT / "src" / "dataprune"
PUBLIC_DOCS = {
    "docs/adapter-protocol.md",
    "docs/adapter-inventory.md",
    "docs/configuration.md",
    "docs/databricks.md",
    "docs/snowflake.md",
}
DOC_REF = re.compile(r"docs/[A-Za-z0-9_./-]+\.md")
# Any non-word separator between the words: ASCII hyphens, spaces and
# underscores, the U+2010-U+2015 hyphen range, and markdown emphasis
# or backticks. ``authors?`` keeps the singular covered too.
_FORBIDDEN_KEEP_ALIVE_WORDING = re.compile(
    r"keep[\W_]*alive[\W_]*(?:repo|authors?|plugin|registration)", re.IGNORECASE
)


def _forbidden_keep_alive_wording(section: str) -> list[str]:
    """Keep-alive wording that names the internal repo as a plugin interface, in any spelling."""
    return _FORBIDDEN_KEEP_ALIVE_WORDING.findall(section)


def test_all_doc_references_are_public() -> None:
    # A missing package root must fail, not pass vacuously.
    assert PACKAGE.is_dir(), f"package root {PACKAGE} does not exist"
    for path in sorted(PACKAGE.rglob("*.py")):
        for number, line in enumerate(path.read_text().splitlines(), start=1):
            for ref in DOC_REF.findall(line):
                assert ref in PUBLIC_DOCS, f"{path}:{number}: {ref} is not a public doc"


def test_cited_sections_exist() -> None:
    config = (REPO_ROOT / "docs" / "configuration.md").read_text()
    assert "## `lineage_guard`" in config
    assert "## `column_kind_guard`" in config
    protocol = (REPO_ROOT / "docs" / "adapter-protocol.md").read_text()
    assert "LineageProvider" in protocol
    assert "OwnerProvider" in protocol


def test_stable_imports_table_lists_no_keep_alive_registration_api() -> None:
    # The keep-alive contract is internal in 0.1.0: core's hold
    # and adapter views implement it, so the stable-imports table
    # must list no keep-alive registration API, and the intro sentence
    # must name only adapter and notifier authors.
    protocol = (REPO_ROOT / "docs" / "adapter-protocol.md").read_text()
    heading = "## Stable imports"
    assert heading in protocol, "Stable imports section is missing"
    section = protocol.split(heading, 1)[1].split("\n## ", 1)[0]
    assert "register_keep_alive_repo" not in section
    assert "KeepAliveRepo" not in section
    assert "open_keep_alive_repo" not in section
    forbidden = _forbidden_keep_alive_wording(section)
    assert not forbidden, (
        f"stable imports name the keep-alive repo as a plugin interface: {forbidden}"
    )
    assert "core's hold and adapter views" in section
    assert "not yet a plugin interface" in section


@pytest.mark.parametrize(
    "wording",
    [
        "keep-alive repo",
        "keep alive repo",
        "keep_alive repo",
        "keepalive repo",
        "keep-alive-repo",
        "Keep-Alive Repo",
        "keep-alive authors",
        "keep alive authors",
        "keep-alive plugin",
        "keep-alive registration",
        "keep-alive-repo authors",
        "`keep-alive` repo",
        "keep-alive **repo**",
        "keep\u2011alive repo",
        "keep\u2013alive repo",
    ],
)
def test_forbidden_keep_alive_wording_covers_similar_spellings(wording: str) -> None:
    """Every spelling of the internal repo as a plugin interface is flagged."""
    section = f"These are the imports {wording} may rely on."
    assert _forbidden_keep_alive_wording(section), section


def test_forbidden_keep_alive_wording_allows_the_current_intro() -> None:
    """The contract wording and the current intro stay allowed."""
    section = (
        "The keep-alive contract is internal in 0.1.0: core's hold and "
        "adapter views implement it, and it is not yet a plugin "
        "interface. These are the imports adapter and notifier authors "
        "may rely on."
    )
    assert not _forbidden_keep_alive_wording(section)
