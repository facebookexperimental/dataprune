# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
"""The installed wheel is typed: mypy reads the protocol types.

The wheel is built once per session from a scratch copy of the source
tree, and installed into a scratch venv outside the checkout, so the
checkout itself cannot supply the types and concurrent workers cannot
collide on build outputs. The current environment's mypy checks the
plugin against that venv, so nothing is installed from the network.
Without the PEP 561 marker, mypy reports import-untyped and the
invalid call below passes silently.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import importlib.util
import os
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pytest
from helpers import TESTS_DIR

REPO = TESTS_DIR.parent

PLUGIN = (
    "from dataprune.adapters.protocols import UsageProvider\n"
    "\n"
    "\n"
    "def describe(provider: UsageProvider) -> None:\n"
    '    provider.get_column_usage("orders", 30)\n'
    "\n"
    "\n"
    "def broken(provider: UsageProvider) -> None:\n"
    '    provider.describe_usage("orders", 30)\n'
)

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


def _content_hash(path: Path) -> str | None:
    """SHA-256 of a file's contents, or None when it cannot be read."""
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(65536), b""):
                digest.update(chunk)
    except OSError:
        return None
    return digest.hexdigest()


def _snapshot_entry(path: Path) -> tuple[int, int, str | None]:
    """Fingerprint of one artifact entry: mtime, size, content hash.

    Directories carry no content hash; their entries are fingerprinted
    separately. A symlink hashes its target, so retargeting to a
    same-length target is still a change. An unreadable file hashes
    to None and is still tracked by mtime and size.
    """
    stat = path.lstat()
    if path.is_symlink():
        target = os.readlink(path)
        return stat.st_mtime_ns, stat.st_size, hashlib.sha256(target.encode("utf-8")).hexdigest()
    if not path.is_file():
        return stat.st_mtime_ns, 0, None
    return stat.st_mtime_ns, stat.st_size, _content_hash(path)


def _snapshot_artifacts(root: Path) -> dict[str, tuple[int, int, str | None]]:
    """Fingerprint snapshot of build artifacts under ``root``, by relative path.

    Covers ``build/``, ``dist/``, and any ``*.egg-info`` at the root or
    under ``src/``, recursively. An editable install's egg-info is part
    of the snapshot, so its mere presence is not a leftover; only
    entries that appear or change after the build are. A change is a
    new or removed entry, or a different mtime, size, or content hash:
    a rewrite that keeps the original mtime is still caught.
    """
    snapshot: dict[str, tuple[int, int, str | None]] = {}
    candidates = [
        root / "build",
        root / "dist",
        *root.glob("*.egg-info"),
        *(root / "src").glob("*.egg-info"),
    ]
    for candidate in candidates:
        if candidate.is_symlink():
            snapshot[str(candidate.relative_to(root))] = _snapshot_entry(candidate)
            continue
        if not candidate.exists():
            continue
        if candidate.is_dir():
            snapshot[str(candidate.relative_to(root))] = _snapshot_entry(candidate)
            for path in sorted(candidate.rglob("*")):
                snapshot[str(path.relative_to(root))] = _snapshot_entry(path)
        else:
            snapshot[str(candidate.relative_to(root))] = _snapshot_entry(candidate)
    return snapshot


def _artifact_drift(
    before: dict[str, tuple[int, int, str | None]],
    after: dict[str, tuple[int, int, str | None]],
) -> list[str]:
    """New, removed, or changed artifact entries between two snapshots."""
    drift = [f"new: {path}" for path in sorted(set(after) - set(before))]
    drift += [f"removed: {path}" for path in sorted(set(before) - set(after))]
    drift += [
        f"changed: {path}"
        for path in sorted(set(before) & set(after))
        if before[path] != after[path]
    ]
    return drift


def _run(command: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(command, cwd=cwd, capture_output=True, text=True, check=False)


@pytest.fixture(scope="session")
def repo_artifacts_before_build() -> dict[str, tuple[int, int, str | None]]:
    """Build-artifact snapshot, taken before any build in this session."""
    return _snapshot_artifacts(REPO)


@pytest.fixture(scope="session")
def mypy_result(
    tmp_path_factory: pytest.TempPathFactory,
    repo_artifacts_before_build: dict[str, tuple[int, int, str | None]],
) -> tuple[str, int]:
    """(output, return code) of mypy on a plugin checked against the wheel."""
    if not _build_backend_available():
        pytest.skip("build backend is not installed")
    scratch = tmp_path_factory.mktemp("typed-wheel")
    tree = shutil.copytree(REPO, scratch / "tree", ignore=_copy_ignore(REPO))
    dist = scratch / "dist"
    built = _run(
        [sys.executable, "-m", "build", "--wheel", "--no-isolation", "--outdir", str(dist)],
        cwd=tree,
    )
    assert built.returncode == 0, built.stdout + built.stderr
    wheels = sorted(dist.glob("*.whl"))
    assert len(wheels) == 1, [path.name for path in dist.iterdir()]
    venv_python = scratch / "venv" / "bin" / "python"
    venv = _run([sys.executable, "-m", "venv", str(scratch / "venv")], cwd=scratch)
    assert venv.returncode == 0, venv.stdout + venv.stderr
    installed = _run(
        [
            str(venv_python),
            "-m",
            "pip",
            "install",
            "--quiet",
            "--no-deps",
            "--no-index",
            str(wheels[0]),
        ],
        cwd=scratch,
    )
    assert installed.returncode == 0, installed.stdout + installed.stderr
    plugin = scratch / "plugin.py"
    plugin.write_text(PLUGIN, encoding="utf-8")
    checked = _run(
        [
            sys.executable,
            "-m",
            "mypy",
            "--show-error-codes",
            "--python-executable",
            str(venv_python),
            "plugin.py",
        ],
        cwd=scratch,
    )
    return checked.stdout + checked.stderr, checked.returncode


@pytest.fixture(scope="session")
def wheel_metadata(
    tmp_path_factory: pytest.TempPathFactory,
    repo_artifacts_before_build: dict[str, tuple[int, int, str | None]],
) -> str:
    """METADATA text of a wheel built from a scratch copy of the source tree."""
    if not _build_backend_available():
        pytest.skip("build backend is not installed")
    scratch = tmp_path_factory.mktemp("wheel-metadata")
    tree = shutil.copytree(REPO, scratch / "tree", ignore=_copy_ignore(REPO))
    dist = scratch / "dist"
    built = _run(
        [sys.executable, "-m", "build", "--wheel", "--no-isolation", "--outdir", str(dist)],
        cwd=tree,
    )
    assert built.returncode == 0, built.stdout + built.stderr
    wheels = sorted(dist.glob("*.whl"))
    assert len(wheels) == 1, [path.name for path in dist.iterdir()]
    import zipfile

    with zipfile.ZipFile(wheels[0]) as zf:
        names = [name for name in zf.namelist() if name.endswith("METADATA")]
        assert len(names) == 1, zf.namelist()
        return zf.read(names[0]).decode("utf-8")


def test_wheel_metadata_carries_project_urls(wheel_metadata: str) -> None:
    """The built wheel's metadata names the project's homepage, repository, issues, and changelog."""
    base = "https://github.com/facebookexperimental/dataprune"
    assert f"Project-URL: Homepage, {base}" in wheel_metadata
    assert f"Project-URL: Repository, {base}" in wheel_metadata
    assert f"Project-URL: Issues, {base}/issues" in wheel_metadata
    assert f"Project-URL: Changelog, {base}/blob/main/CHANGELOG.md" in wheel_metadata


def test_wheel_types_reject_invalid_provider_call(mypy_result: tuple[str, int]):
    """The real protocol types apply: a nonexistent method is rejected."""
    output, returncode = mypy_result
    assert returncode != 0, output
    assert 'has no attribute "describe_usage"' in output, output
    assert "[attr-defined]" in output, output


def test_wheel_types_have_no_import_untyped(mypy_result: tuple[str, int]):
    """No import-untyped: mypy reads the wheel, not a stub fallback."""
    output, _returncode = mypy_result
    assert "import-untyped" not in output, output


def test_wheel_types_accept_valid_provider_call(mypy_result: tuple[str, int]):
    """The valid protocol call is clean: only the invalid call errors."""
    output, _returncode = mypy_result
    assert "get_column_usage" not in output, output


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


def test_preexisting_egg_info_is_not_a_new_leftover(tmp_path: Path) -> None:
    """An egg-info present before the build, untouched, is not drift.

    Simulates an editable install's egg-info in a scratch tree: the
    build writes elsewhere, so the pre-existing entry is unchanged.
    """
    egg_info = tmp_path / "src" / "dataprune.egg-info"
    egg_info.mkdir(parents=True)
    (egg_info / "PKG-INFO").write_text("Metadata-Version: 2.1\n", encoding="utf-8")
    before = _snapshot_artifacts(tmp_path)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    (scratch / "wheel.whl").write_text("built elsewhere", encoding="utf-8")
    drift = _artifact_drift(before, _snapshot_artifacts(tmp_path))
    assert not drift, drift


def test_new_build_directory_is_a_leftover(tmp_path: Path) -> None:
    """A build/ directory appearing after the snapshot is drift."""
    before = _snapshot_artifacts(tmp_path)
    (tmp_path / "build").mkdir()
    (tmp_path / "build" / "output").write_text("new", encoding="utf-8")
    drift = _artifact_drift(before, _snapshot_artifacts(tmp_path))
    assert any(entry.startswith("new: build") for entry in drift), drift


def test_changed_egg_info_file_is_a_leftover(tmp_path: Path) -> None:
    """An egg-info file whose mtime changes after the snapshot is drift."""
    egg_info = tmp_path / "src" / "dataprune.egg-info"
    egg_info.mkdir(parents=True)
    target = egg_info / "PKG-INFO"
    target.write_text("Metadata-Version: 2.1\n", encoding="utf-8")
    before = _snapshot_artifacts(tmp_path)
    mtime_ns = target.stat().st_mtime_ns + 2_000_000_000
    os.utime(target, ns=(mtime_ns, mtime_ns))
    drift = _artifact_drift(before, _snapshot_artifacts(tmp_path))
    assert any(entry.startswith("changed: ") for entry in drift), drift


def test_rewritten_egg_info_file_with_preserved_mtime_is_a_leftover(tmp_path: Path) -> None:
    """An egg-info file rewritten with its mtime kept is drift.

    A copy that preserves times, or a filesystem with coarse
    timestamps, rewrites a file without moving its mtime. The
    snapshot records size and a content hash too, so a same-length
    rewrite with the original mtime still shows up.
    """
    egg_info = tmp_path / "src" / "dataprune.egg-info"
    egg_info.mkdir(parents=True)
    target = egg_info / "PKG-INFO"
    target.write_text("Metadata-Version: 2.1\n", encoding="utf-8")
    stat = target.stat()
    before = _snapshot_artifacts(tmp_path)
    target.write_text("Metadata-Version: 2.2\n", encoding="utf-8")
    os.utime(target, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    drift = _artifact_drift(before, _snapshot_artifacts(tmp_path))
    assert drift == ["changed: src/dataprune.egg-info/PKG-INFO"], drift


def test_wheel_build_adds_or_changes_no_artifacts_in_repo(
    mypy_result: tuple[str, int],
    repo_artifacts_before_build: dict[str, tuple[int, int, str | None]],
):
    """Building the wheel adds no artifact and changes none existing.

    An editable install's egg-info predates the build and must not
    count as a leftover; only entries that appear or change do.
    """
    del mypy_result
    drift = _artifact_drift(repo_artifacts_before_build, _snapshot_artifacts(REPO))
    assert not drift, drift
