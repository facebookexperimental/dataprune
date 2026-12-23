# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
#

"""Every source file carries a Meta MIT header."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from helpers import TESTS_DIR

import scripts.check_license_headers as license_check

REPO = TESTS_DIR.parent


def test_public_tree_has_license_headers():
    """The header check passes once every source file has a header."""
    result = subprocess.run(
        [sys.executable, "scripts/check_license_headers.py", "--check"],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    if not (REPO / ".license-header-exclude").is_file():
        assert "Skipped 0 file(s)" in result.stdout


def _headed(body: bytes) -> bytes:
    return b"".join(line + b"\n" for line in license_check.header_lines("#")) + b"\n" + body


def _headed_sql(body: bytes) -> bytes:
    return b"".join(line + b"\n" for line in license_check.header_lines("--")) + b"\n" + body


def test_license_check_walk_ignores_environment_folders(tmp_path: Path) -> None:
    """Without git, the walk skips the documented environment folders.

    Installed packages carry no project header, so a tree holding the
    Quick Start or development environment must still check its own
    source files only.
    """
    root = tmp_path / "tree"
    root.mkdir()
    (root / "a.py").write_bytes(_headed(b"x = 1\n"))
    for folder in (".venv", ".venv-dev"):
        package = root / folder / "lib" / "package"
        package.mkdir(parents=True)
        (package / "module.py").write_text("x = 1\n", encoding="utf-8")
    assert license_check.main(["--check", "--root", str(root)]) == 0


def test_license_check_ignores_a_fixtures_directory_above_the_root(tmp_path: Path) -> None:
    """Only fixtures inside the tree are exempt, never an ancestor's name."""
    root = tmp_path / "fixtures" / "tree"
    root.mkdir(parents=True)
    (root / "a.py").write_text("x = 1\n", encoding="utf-8")
    assert license_check.main(["--check", "--root", str(root)]) == 1


def test_license_check_counts_exclusions_under_a_fixtures_ancestor(tmp_path: Path, capsys) -> None:
    """The skipped count classifies by root-relative path too."""
    root = tmp_path / "fixtures" / "tree"
    root.mkdir(parents=True)
    (root / "a.py").write_bytes(_headed(b"x = 1\n"))
    (root / "skip.py").write_text("y = 2\n", encoding="utf-8")
    (root / ".license-header-exclude").write_text("skip.py  # excluded\n", encoding="utf-8")
    assert license_check.main(["--check", "--root", str(root)]) == 0
    assert "Skipped 1 file(s)" in capsys.readouterr().out


def test_license_check_fixtures_inside_the_tree_stay_exempt(tmp_path: Path) -> None:
    """A fixtures directory inside the tree still gets no header."""
    root = tmp_path / "tree"
    (root / "fixtures").mkdir(parents=True)
    (root / "a.py").write_bytes(_headed(b"x = 1\n"))
    (root / "fixtures" / "b.py").write_text("y = 2\n", encoding="utf-8")
    assert license_check.main(["--check", "--root", str(root)]) == 0


def test_license_check_all_fixture_tree_errors(tmp_path: Path, capsys) -> None:
    """A tree with nothing but fixtures is an error, not a vacuous pass."""
    root = tmp_path / "tree"
    (root / "fixtures").mkdir(parents=True)
    (root / "fixtures" / "b.py").write_text("y = 2\n", encoding="utf-8")
    assert license_check.main(["--check", "--root", str(root)]) == 2
    assert "ERROR:" in capsys.readouterr().out


def test_license_check_sql_requires_header(tmp_path: Path) -> None:
    """A SQL file without a `--` header fails the check."""
    root = tmp_path / "tree"
    root.mkdir()
    (root / "a.py").write_bytes(_headed(b"x = 1\n"))
    (root / "q.sql").write_text("SELECT 1;\n", encoding="utf-8")
    assert license_check.main(["--check", "--root", str(root)]) == 1
    (root / "q.sql").write_bytes(_headed_sql(b"SELECT 1;\n"))
    assert license_check.main(["--check", "--root", str(root)]) == 0


def test_license_check_sql_fixture_requires_header(tmp_path: Path) -> None:
    """A SQL fixture without a header fails the check."""
    root = tmp_path / "tree"
    (root / "fixtures").mkdir(parents=True)
    (root / "a.py").write_bytes(_headed(b"x = 1\n"))
    (root / "fixtures" / "f.sql").write_text("SELECT 1;\n", encoding="utf-8")
    assert license_check.main(["--check", "--root", str(root)]) == 1
    (root / "fixtures" / "f.sql").write_bytes(_headed_sql(b"SELECT 1;\n"))
    assert license_check.main(["--check", "--root", str(root)]) == 0


def test_license_check_json_fixtures_stay_exempt(tmp_path: Path) -> None:
    """A JSON fixture without a header still passes: JSON holds no comment."""
    root = tmp_path / "tree"
    (root / "fixtures").mkdir(parents=True)
    (root / "a.py").write_bytes(_headed(b"x = 1\n"))
    (root / "fixtures" / "g.json").write_text("{}\n", encoding="utf-8")
    assert license_check.main(["--check", "--root", str(root)]) == 0
