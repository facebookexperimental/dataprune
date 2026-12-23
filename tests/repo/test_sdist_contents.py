# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
"""The sdist is a usable source tree: docs and examples ship, tests do not."""

from __future__ import annotations

import ast
import importlib.metadata
import importlib.util
import shutil
import subprocess
import sys
import tarfile
from collections.abc import Callable
from pathlib import Path

import pytest
from helpers import TESTS_DIR

REPO = TESTS_DIR.parent

REQUIRED = [
    "README.md",
    "LICENSE",
    "pyproject.toml",
    "CHANGELOG.md",
    "THIRD_PARTY_NOTICES.md",
    "CONTRIBUTING.md",
    "CONTRIBUTORS.md",
    "SECURITY.md",
    "CODE_OF_CONDUCT.md",
    "docs/README.md",
    "docs/project-rules.md",
    "dataprune.yml.example",
    "constraints/dev.txt",
    "docs/adapter-inventory.md",
    "docs/adapter-protocol.md",
    "docs/code-style.md",
    "docs/configuration.md",
    "docs/databricks.md",
    "docs/dbt.md",
    "docs/environment.md",
    "docs/glossary.md",
    "docs/images/contribution-workflow.png",
    "docs/images/pipeline-overview.svg",
    "docs/output-safety.md",
    "docs/review-workflow.md",
    "docs/snowflake.md",
    "docs/store.md",
    "docs/user-guide.md",
    "docs/versioning.md",
    "examples/databricks.yml",
    "examples/dbt.yml",
    "examples/plugin/README.md",
    "examples/plugin/myduckdb_adapter.py",
    "examples/plugin/pyproject.toml",
    "examples/snowflake.yml",
    ".github/CODEOWNERS",
    ".github/ISSUE_TEMPLATE/bug_report.md",
    ".github/ISSUE_TEMPLATE/enhancement_request.md",
    ".github/workflows/ci.yml",
    "scripts/_tree.py",
    "scripts/check_license_headers.py",
    "scripts/check_public_artifact.py",
    "scripts/generate_config_reference.py",
    "src/dataprune/__init__.py",
    "src/dataprune/py.typed",
]

# Standard files setuptools always puts in an sdist, besides the
# MANIFEST.in selections. Package files live under src/dataprune/.
_STANDARD_FILES = {"PKG-INFO", "setup.cfg", "MANIFEST.in"}
_ALLOWED_PREFIXES = ("src/dataprune/", "src/dataprune.egg-info/")


_COPY_IGNORE = shutil.ignore_patterns(
    ".git",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "*.egg-info",
    "dist",
    "build",
    ".venv",
    ".venv-dev",
    "venv",
)


def _copy_ignore(root: Path) -> Callable[[str, list[str]], set[str]]:
    """Ignore callable skipping transient coverage output at the copied root.

    Pytest-cov writes per-worker coverage files into the working
    directory and deletes them when they are combined, so a copy of
    the live tree must skip those names at the root or it races
    their deletion. Coverage output below the root is kept: grafted
    directories ship in the sdist, so a stray there must stay
    visible to the checks on the sdist contents.
    """
    resolved_root = root.resolve()

    def _ignore(directory: str, names: list[str]) -> set[str]:
        ignored = set(_COPY_IGNORE(directory, names))
        if Path(directory).resolve() == resolved_root:
            ignored.update(
                name
                for name in names
                if name == "coverage.xml"
                or name == "htmlcov"
                or name == ".coverage"
                or name.startswith(".coverage.")
            )
        return ignored

    return _ignore


def _build_backend_available() -> bool:
    """True when ``build`` and its setuptools backend are installed.

    ``find_spec("build")`` alone is not enough: a stray ``build/``
    directory on ``sys.path`` reads as a namespace package, so that
    check passes while ``python -m build`` fails. Installed
    distribution metadata proves a real backend is present.
    """
    try:
        importlib.metadata.version("build")
        importlib.metadata.version("setuptools")
    except importlib.metadata.PackageNotFoundError:
        return False
    return True


def _sdist_members(scratch: Path) -> list[str]:
    """File paths in an sdist built from a scratch copy, without the top dir.

    The build runs in a copy of the tree, never in the checkout, so
    concurrent workers cannot collide on build outputs.
    """
    if not _build_backend_available():
        pytest.skip("build backend is not installed")
    tree = shutil.copytree(REPO, scratch / "tree", ignore=_copy_ignore(REPO))
    outdir = scratch / "dist"
    result = subprocess.run(
        [sys.executable, "-m", "build", "--sdist", "--no-isolation", "--outdir", str(outdir)],
        cwd=tree,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    sdists = sorted(outdir.glob("*.tar.gz"))
    assert len(sdists) == 1, [path.name for path in outdir.iterdir()]
    with tarfile.open(sdists[0], "r:gz") as archive:
        names = [member.name for member in archive.getmembers() if member.isfile()]
    assert names, "sdist holds no files"
    top = names[0].split("/")[0]
    assert top, names[0]
    assert all(name.startswith(top + "/") for name in names), names[:3]
    return [name[len(top) + 1 :] for name in names]


@pytest.fixture(scope="session")
def sdist_members(tmp_path_factory: pytest.TempPathFactory) -> list[str]:
    """The sdist file list, built once per session from a scratch copy."""
    return _sdist_members(tmp_path_factory.mktemp("sdist"))


def test_build_backend_guard_skips_with_only_a_stray_build_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """A stray build/ directory is not a backend: the guard reports none.

    With no installed backend, the stray directory alone fools
    find_spec (it reads as a namespace package), so the guard must
    rest on distribution metadata, not on importability.
    """
    (tmp_path / "build").mkdir()
    monkeypatch.syspath_prepend(str(tmp_path))
    assert importlib.util.find_spec("build") is not None

    def _missing(_name: str) -> str:
        raise importlib.metadata.PackageNotFoundError(_name)

    monkeypatch.setattr(importlib.metadata, "version", _missing)
    assert not _build_backend_available()


def test_sdist_holds_docs_examples_and_release_notes(sdist_members: list[str]):
    """The sdist holds the docs and files the README references."""
    missing = [path for path in REQUIRED if path not in sdist_members]
    assert not missing, missing


def test_sdist_holds_only_known_paths(sdist_members: list[str]):
    """Every sdist path is a listed file, a standard file, or a package file.

    This is the no-leak check: tests and paths outside the known set
    are not listed anywhere, so any of them entering the sdist fails here.
    """
    unexpected = [
        name
        for name in sdist_members
        if name not in REQUIRED
        and name not in _STANDARD_FILES
        and not name.startswith(_ALLOWED_PREFIXES)
    ]
    assert not unexpected, unexpected


def test_copy_skips_coverage_file_that_vanishes_mid_copy(tmp_path: Path) -> None:
    """A coverage data file deleted while the tree is copied is not an error.

    Concurrent workers write per-process coverage files and delete them
    when they combine, so a copy of the live tree must skip those names:
    a file listed and then deleted before its turn cannot fail the copy.
    """
    source = tmp_path / "source"
    source.mkdir()
    (source / "keep.txt").write_text("keep\n", encoding="utf-8")
    coverage_file = source / ".coverage.localhost.12345.abcdef"
    coverage_file.write_text("coverage\n", encoding="utf-8")
    (source / "htmlcov").mkdir()
    (source / "htmlcov" / "index.html").write_text("report\n", encoding="utf-8")
    (source / "coverage.xml").write_text("<coverage/>\n", encoding="utf-8")

    def _vanishing_copy(src: str, dst: str) -> str:
        coverage_file.unlink(missing_ok=True)
        return shutil.copy2(src, dst)

    tree = shutil.copytree(
        source, tmp_path / "tree", ignore=_copy_ignore(source), copy_function=_vanishing_copy
    )
    assert (tree / "keep.txt").read_text(encoding="utf-8") == "keep\n"
    assert not (tree / ".coverage.localhost.12345.abcdef").exists()
    assert not (tree / "coverage.xml").exists()
    assert not (tree / "htmlcov").exists()


def test_sdist_keeps_coverage_output_below_the_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Coverage output below the copied root ships in the sdist, so it is seen.

    The ignore applies only at the root, but the grafted directories
    ship: a stray under ``docs/`` or ``examples/`` enters the sdist
    built from the copy, where the only-known-paths check catches it.
    """
    source = tmp_path / "source"
    shutil.copytree(REPO, source, ignore=_copy_ignore(REPO))
    (source / "docs" / "coverage.xml").write_text("<coverage/>\n", encoding="utf-8")
    htmlcov = source / "docs" / "htmlcov"
    htmlcov.mkdir()
    (htmlcov / "index.html").write_text("report\n", encoding="utf-8")
    (source / "examples" / "plugin" / ".coverage").write_text("coverage\n", encoding="utf-8")
    monkeypatch.setattr(sys.modules[__name__], "REPO", source)
    members = _sdist_members(tmp_path / "scratch")
    assert {
        "docs/coverage.xml",
        "docs/htmlcov/index.html",
        "examples/plugin/.coverage",
    } <= set(members), members


def test_repo_tree_copies_use_the_root_only_ignore() -> None:
    """Every copy of the repo root passes the root-only ignore for that root.

    Checking the ignore definition alone would pass if a copy call
    switched to a different ignore, so the calls themselves are
    pinned: each copy of the repo root must pass ``_copy_ignore(REPO)``.
    """
    for name in ("test_sdist_contents.py", "test_py_typed.py", "test_plugin_example.py"):
        module = ast.parse((TESTS_DIR / "repo" / name).read_text(encoding="utf-8"))
        copies = []
        for node in ast.walk(module):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if not (
                isinstance(func, ast.Attribute)
                and func.attr == "copytree"
                and isinstance(func.value, ast.Name)
                and func.value.id == "shutil"
            ):
                continue
            if not node.args or not isinstance(node.args[0], ast.Name):
                continue
            if node.args[0].id == "REPO":
                copies.append(node)
        assert copies, name
        for node in copies:
            ignore = next((kw.value for kw in node.keywords if kw.arg == "ignore"), None)
            assert isinstance(ignore, ast.Call), (name, ast.dump(node))
            assert isinstance(ignore.func, ast.Name) and ignore.func.id == "_copy_ignore", (
                name,
                ast.dump(node),
            )
            assert len(ignore.args) == 1, (name, ast.dump(node))
            arg = ignore.args[0]
            assert isinstance(arg, ast.Name) and arg.id == "REPO", (name, ast.dump(node))
