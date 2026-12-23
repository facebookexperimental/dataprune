# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Declared dependency floors load the config on the lowest versions.

Python 3.11 is the floor, pydantic 2.11 is the floor the
lowest-direct CI job tests, and ``Self`` comes from the standard
library, so no backport package is declared.
"""

from __future__ import annotations

import re
import tomllib

from helpers import TESTS_DIR


def _project() -> dict:
    with (TESTS_DIR.parent / "pyproject.toml").open("rb") as handle:
        return tomllib.load(handle)["project"]


def _dependencies() -> list[str]:
    return _project()["dependencies"]


def _dev_dependencies() -> list[str]:
    return _project()["optional-dependencies"]["dev"]


def _floor(requirement: str) -> tuple[int, int, int]:
    # Floors may name only a major version (pytest-cov>=5).
    match = re.search(r">=\s*(\d+)(?:\.(\d+))?(?:\.(\d+))?", requirement)
    assert match is not None, requirement
    return (
        int(match.group(1)),
        int(match.group(2) or 0),
        int(match.group(3) or 0),
    )


def test_python_floor_is_3_11() -> None:
    """The supported floor is Python 3.11 or newer."""
    assert _project()["requires-python"] == ">=3.11"


def test_pydantic_floor_loads_guard_sections() -> None:
    """The pydantic floor is 2.11."""
    pydantic = [req for req in _dependencies() if req.startswith("pydantic")]
    assert len(pydantic) == 1, pydantic
    assert _floor(pydantic[0]) >= (2, 11, 0), pydantic[0]


def test_yaml_floor_has_a_python_3_12_wheel() -> None:
    """The PyYAML floor is 6.0.2."""
    yaml_reqs = [req for req in _dependencies() if req.startswith("pyyaml")]
    assert len(yaml_reqs) == 1, yaml_reqs
    assert _floor(yaml_reqs[0]) >= (6, 0, 2), yaml_reqs[0]


def test_duckdb_floor_passes_on_python_3_12() -> None:
    """The DuckDB floor is 0.10.2."""
    duckdb = [req for req in _dependencies() if req.startswith("duckdb")]
    assert len(duckdb) == 1, duckdb
    assert _floor(duckdb[0]) >= (0, 10, 2), duckdb[0]


def test_pytest_floor_passes_the_registry_fixture() -> None:
    """The pytest floor is 8.3: earlier releases fail the registry fixture."""
    pytest_reqs = [req for req in _dev_dependencies() if req.startswith("pytest>=")]
    assert len(pytest_reqs) == 1, pytest_reqs
    assert _floor(pytest_reqs[0]) >= (8, 3, 0), pytest_reqs[0]


def test_pytest_cov_floor_accepts_cov_report_flags() -> None:
    """The pytest-cov floor is 7: earlier releases write statement-only data that cannot combine with branch data."""
    cov_reqs = [req for req in _dev_dependencies() if req.startswith("pytest-cov")]
    assert len(cov_reqs) == 1, cov_reqs
    assert _floor(cov_reqs[0]) >= (7, 0, 0), cov_reqs[0]


def test_no_typing_extensions_declared_or_imported() -> None:
    """``Self`` is stdlib on 3.11+: no backport is declared or imported."""
    dependencies = _dependencies()
    assert not [req for req in dependencies if req.startswith("typing_extensions")]
    offenders = [
        str(path.relative_to(TESTS_DIR.parent))
        for path in (TESTS_DIR.parent / "src").rglob("*.py")
        if "typing_extensions" in path.read_text(encoding="utf-8")
    ]
    assert offenders == []


def test_self_comes_from_typing() -> None:
    """The ``Self`` user imports it from ``typing``."""
    for relative in ("src/dataprune/core/config.py",):
        text = (TESTS_DIR.parent / relative).read_text(encoding="utf-8")
        assert "from typing import" in text and "Self" in text, relative
        assert "typing_extensions" not in text, relative


def test_poethepoet_floor_expands_runner_temp_default() -> None:
    """The poethepoet floor is 0.32: earlier releases reject ${VAR:-default}."""
    poe_reqs = [req for req in _dev_dependencies() if req.startswith("poethepoet")]
    assert len(poe_reqs) == 1, poe_reqs
    assert _floor(poe_reqs[0]) >= (0, 32, 0), poe_reqs[0]
