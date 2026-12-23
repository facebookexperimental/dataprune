# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Every runtime dependency appears in the third-party notices.

The notices file lists each runtime dependency and each non-dev
extra dependency with its licence. A dependency added to
pyproject.toml without a notices row fails here, so the list
cannot drift from the declared dependencies.
"""

from __future__ import annotations

import re
import tomllib

from helpers import TESTS_DIR

REPO = TESTS_DIR.parent
NOTICES = REPO / "THIRD_PARTY_NOTICES.md"
_NON_RUNTIME_EXTRAS = {"dev"}


def _normalize(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _declared_runtime_dependencies() -> set[str]:
    with (REPO / "pyproject.toml").open("rb") as handle:
        project = tomllib.load(handle)["project"]
    requirements = list(project["dependencies"])
    for extra, extra_requirements in project["optional-dependencies"].items():
        if extra not in _NON_RUNTIME_EXTRAS:
            requirements.extend(extra_requirements)
    names = set()
    for requirement in requirements:
        match = re.match(r"[A-Za-z0-9_.-]+", requirement)
        assert match is not None, requirement
        names.add(_normalize(match.group(0)))
    return names


def _notice_packages(text: str) -> set[str]:
    packages = set()
    for line in text.splitlines():
        if not line.startswith("|"):
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if len(cells) != 3 or cells[0] in ("Package", "---"):
            continue
        packages.add(_normalize(cells[0]))
    return packages


def _missing_notices(text: str) -> set[str]:
    return _declared_runtime_dependencies() - _notice_packages(text)


def test_notices_cover_every_runtime_dependency() -> None:
    """The notices tables name exactly the declared runtime deps."""
    text = NOTICES.read_text(encoding="utf-8")
    assert _notice_packages(text) == _declared_runtime_dependencies()


def test_a_missing_notice_row_is_detected() -> None:
    """Dropping a dependency's row makes the coverage check fail."""
    text = NOTICES.read_text(encoding="utf-8")
    doctored = "\n".join(line for line in text.splitlines() if not line.startswith("| duckdb"))
    assert _missing_notices(doctored) == {"duckdb"}
