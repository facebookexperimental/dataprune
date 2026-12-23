# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""The code build id: stable per tree, sensitive to any byte, lazy."""

from __future__ import annotations

import hashlib
import os
import pathlib
import re
import subprocess
import sys
from pathlib import Path

import pytest
from helpers import TESTS_DIR

import dataprune

REPO_ROOT = TESTS_DIR.parent
_HEX64 = re.compile(r"^[0-9a-f]{64}$")


def _tree(root: Path) -> Path:
    pkg = root / "pkg"
    pkg.mkdir(parents=True)
    (pkg / "a.py").write_text("A = 1\n", encoding="utf-8")
    (pkg / "b.py").write_text("B = 2\n", encoding="utf-8")
    return pkg


def test_build_id_differs_on_one_byte_difference(tmp_path: Path) -> None:
    """Trees differing in one source byte get different ids."""
    first = _tree(tmp_path / "first")
    second = _tree(tmp_path / "second")
    (second / "b.py").write_text("B = 3\n", encoding="utf-8")
    assert dataprune.build_id(root=first) != dataprune.build_id(root=second)


def test_build_id_hashes_a_name_that_is_not_utf8(tmp_path: Path) -> None:
    """A file name that is not valid UTF-8 hashes as its bytes instead of failing."""
    first = _tree(tmp_path / "first")
    second = _tree(tmp_path / "second")
    try:
        (first / os.fsdecode(b"bad\xff.py")).write_bytes(b"X = 1\n")
        (second / os.fsdecode(b"bad\xfe.py")).write_bytes(b"X = 1\n")
    except (OSError, UnicodeError):
        pytest.skip("this file system refuses names that are not UTF-8")
    first_id = dataprune.build_id(root=first)
    assert first_id is not None and _HEX64.match(first_id)
    assert first_id != dataprune.build_id(root=second)


def test_build_id_hashes_utf8_names_as_their_utf8_bytes(tmp_path: Path) -> None:
    """A valid UTF-8 name hashes as its UTF-8 bytes, so existing ids stay the same."""
    pkg = _tree(tmp_path)
    (pkg / "café.py").write_text("C = 3\n", encoding="utf-8")
    digest = hashlib.sha256()
    for name in ("a.py", "b.py", "café.py"):
        name_bytes = name.encode("utf-8")
        data = (pkg / name).read_bytes()
        digest.update(len(name_bytes).to_bytes(8, "big"))
        digest.update(name_bytes)
        digest.update(len(data).to_bytes(8, "big"))
        digest.update(data)
    assert dataprune.build_id(root=pkg) == digest.hexdigest()


def test_build_id_stable_for_same_tree(tmp_path: Path) -> None:
    """The same tree gives the same 64-hex id."""
    pkg = _tree(tmp_path)
    first = dataprune.build_id(root=pkg)
    assert first is not None and _HEX64.match(first)
    assert dataprune.build_id(root=pkg) == first


def test_build_id_ignores_walk_order(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """File order never changes the id: reversed walks hash the same."""
    pkg = _tree(tmp_path)
    expected = dataprune.build_id(root=pkg)
    orig_rglob = pathlib.Path.rglob

    def _reversed(self, pattern):
        return reversed(list(orig_rglob(self, pattern)))

    monkeypatch.setattr(pathlib.Path, "rglob", _reversed)
    dataprune.build_id.cache_clear()
    try:
        assert dataprune.build_id(root=pkg) == expected
    finally:
        dataprune.build_id.cache_clear()


def test_build_id_skips_caches_and_bytecode(tmp_path: Path) -> None:
    """__pycache__ and .pyc files never change the id."""
    pkg = _tree(tmp_path)
    cache_dir = pkg / "__pycache__"
    cache_dir.mkdir()
    (cache_dir / "a.cpython-312.pyc").write_bytes(b"\x00\x01compiled")
    (pkg / "stray.pyc").write_bytes(b"\x00\x01stray")
    lone = _tree(tmp_path / "lone")
    assert dataprune.build_id(root=pkg) == dataprune.build_id(root=lone)


def test_build_id_none_for_missing_root(tmp_path: Path) -> None:
    """A root that is not a directory gives None."""
    assert dataprune.build_id(root=tmp_path / "nope") is None


def test_build_id_none_for_file_root(tmp_path: Path) -> None:
    """A root that is a file, like a zip import path, gives None."""
    leaf = tmp_path / "leaf.py"
    leaf.write_text("x = 1\n", encoding="utf-8")
    assert dataprune.build_id(root=leaf) is None


def test_build_id_none_when_files_unreadable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unreadable files give None instead of raising."""
    pkg = _tree(tmp_path)

    def _boom(self, *args, **kwargs):
        raise OSError("unreadable")

    monkeypatch.setattr(pathlib.Path, "read_bytes", _boom)
    try:
        assert dataprune.build_id(root=pkg) is None
    finally:
        monkeypatch.undo()


def test_build_id_none_without_file(monkeypatch: pytest.MonkeyPatch) -> None:
    """A package without __file__ gives None."""
    monkeypatch.delattr(dataprune, "__file__")
    dataprune.build_id.cache_clear()
    try:
        assert dataprune.build_id() is None
    finally:
        dataprune.build_id.cache_clear()


def test_import_does_not_compute_build_id() -> None:
    """Importing dataprune hashes nothing; the id computes on first call."""
    script = (
        "import hashlib, sys\n"
        "calls = []\n"
        "orig_sha256 = hashlib.sha256\n"
        "def _spy(*args, **kwargs):\n"
        "    calls.append(1)\n"
        "    return orig_sha256(*args, **kwargs)\n"
        "hashlib.sha256 = _spy\n"
        "import dataprune\n"
        "at_import = len(calls)\n"
        'sys.stdout.write(f"{at_import}\\n{dataprune.build_id()}\\n{dataprune.__file__}\\n")\n'
    )
    env = {
        key: value for key, value in os.environ.items() if key not in ("PYTHONIOENCODING", "LANG")
    }
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env=env,
        cwd=REPO_ROOT,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    at_import, build_id, package_file = proc.stdout.splitlines()
    assert at_import == "0"
    assert _HEX64.match(build_id)
    assert Path(package_file) == REPO_ROOT / "src" / "dataprune" / "__init__.py"
