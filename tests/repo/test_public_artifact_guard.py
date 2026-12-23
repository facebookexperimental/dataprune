# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for the generic artifact checker in scripts/check_public_artifact.py.

These tests cover forbidden archive paths, the forbidden package
path, the denylist file loading, and the command-line validation.
"""

from __future__ import annotations

import io
import json
import re
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path

import pytest
from helpers import TESTS_DIR

import scripts.check_public_artifact as guard

REPO = TESTS_DIR.parent


def test_artifact_findings_flags_forbidden_path():
    """An archive member under tests/ must be rejected."""
    with tempfile.TemporaryDirectory() as tmp:
        wheel_path = Path(tmp) / "test.whl"
        with zipfile.ZipFile(wheel_path, "w") as archive:
            archive.writestr("dataprune/__init__.py", b"# clean")
            archive.writestr("tests/test_private_probe.py", b"")
        findings = guard.artifact_findings(wheel_path)
        assert any(
            "forbidden archive path component: tests" in finding.reason for finding in findings
        )


def test_artifact_findings_flags_forbidden_package():
    """An archive member under a configured forbidden package must be rejected."""
    with tempfile.TemporaryDirectory() as tmp:
        wheel_path = Path(tmp) / "test.whl"
        with zipfile.ZipFile(wheel_path, "w") as archive:
            archive.writestr("dataprune/__init__.py", b"# clean")
            archive.writestr("forbidden_pkg/__init__.py", b"# clean")
        findings = guard.artifact_findings(wheel_path, forbidden_packages=[("forbidden_pkg",)])
        assert any("forbidden package path" in finding.reason for finding in findings)


def test_artifact_findings_flags_nested_forbidden_package_path():
    """A nested configured path must be rejected too."""
    with tempfile.TemporaryDirectory() as tmp:
        wheel_path = Path(tmp) / "test.whl"
        with zipfile.ZipFile(wheel_path, "w") as archive:
            archive.writestr("dataprune/__init__.py", b"# clean")
            archive.writestr("forbidden_pkg/sub/__init__.py", b"# clean")
        findings = guard.artifact_findings(
            wheel_path, forbidden_packages=[("forbidden_pkg", "sub")]
        )
        assert any("forbidden package path" in finding.reason for finding in findings)


def test_artifact_findings_without_forbidden_packages_accepts_any_path():
    """With no forbidden packages given, no package path is rejected."""
    with tempfile.TemporaryDirectory() as tmp:
        wheel_path = Path(tmp) / "test.whl"
        with zipfile.ZipFile(wheel_path, "w") as archive:
            archive.writestr("dataprune/__init__.py", b"# clean")
            archive.writestr("forbidden_pkg/__init__.py", b"# clean")
        findings = guard.artifact_findings(wheel_path)
        assert not any("forbidden package path" in finding.reason for finding in findings)


def test_load_forbidden_packages_reads_config_file():
    """Config lines parse to dotted-path tuples; blanks and comments are ignored."""
    with tempfile.TemporaryDirectory() as tmp:
        config = Path(tmp) / "forbidden_packages.txt"
        config.write_text("# comment\n\nforbidden_pkg\nforbidden_pkg.sub\n", encoding="utf-8")
        assert guard.load_forbidden_packages(config) == [
            ("forbidden_pkg",),
            ("forbidden_pkg", "sub"),
        ]


def test_load_forbidden_packages_missing_file_raises():
    """A missing config fails closed, never empty."""
    with (
        tempfile.TemporaryDirectory() as tmp,
        pytest.raises(ValueError, match="missing"),
    ):
        guard.load_forbidden_packages(Path(tmp) / "missing.txt")


def test_load_forbidden_packages_empty_file_raises():
    """An existing but empty config fails closed, never empty."""
    with tempfile.TemporaryDirectory() as tmp:
        config = Path(tmp) / "forbidden_packages.txt"
        config.write_text("# only a comment\n\n", encoding="utf-8")
        with pytest.raises(ValueError, match="empty"):
            guard.load_forbidden_packages(config)


def test_artifact_findings_blanks_record_hashes():
    """A top-level RECORD has its hash column blanked; its path column scans."""
    patterns = [("probe", re.compile(rb"secret-probe"))]
    with tempfile.TemporaryDirectory() as tmp:
        wheel_path = Path(tmp) / "test.whl"
        with zipfile.ZipFile(wheel_path, "w") as archive:
            archive.writestr("dataprune/__init__.py", b"# clean")
            archive.writestr(
                "dataprune-0.1.0.dist-info/RECORD",
                b"dataprune/__init__.py,sha256=secret-probe,1\n",
            )
        # The probe is only in the hash column, which is blanked.
        assert guard.artifact_findings(wheel_path, patterns) == []
    with tempfile.TemporaryDirectory() as tmp:
        wheel_path = Path(tmp) / "test.whl"
        with zipfile.ZipFile(wheel_path, "w") as archive:
            archive.writestr("dataprune/__init__.py", b"# clean")
            archive.writestr(
                "dataprune-0.1.0.dist-info/RECORD",
                b"dataprune/secret-probe.py,sha256=abc,1\n",
            )
        # The probe is in the path column, which is still scanned.
        findings = guard.artifact_findings(wheel_path, patterns)
        assert any("probe" in finding.reason for finding in findings)
    with tempfile.TemporaryDirectory() as tmp:
        wheel_path = Path(tmp) / "test.whl"
        with zipfile.ZipFile(wheel_path, "w") as archive:
            archive.writestr("dataprune/__init__.py", b"# secret-probe\n")
        findings = guard.artifact_findings(wheel_path, patterns)
        assert any("probe" in finding.reason for finding in findings)


def test_artifact_findings_scans_nested_record():
    """A nested RECORD is scanned in full, hash column included."""
    patterns = [("probe", re.compile(rb"secret-probe"))]
    with tempfile.TemporaryDirectory() as tmp:
        wheel_path = Path(tmp) / "test.whl"
        with zipfile.ZipFile(wheel_path, "w") as archive:
            archive.writestr("dataprune/__init__.py", b"# clean")
            archive.writestr(
                "dataprune/vendor/thing-1.0.dist-info/RECORD",
                b"dataprune/__init__.py,sha256=secret-probe,1\n",
            )
        findings = guard.artifact_findings(wheel_path, patterns)
        assert any("probe" in finding.reason for finding in findings)
    with tempfile.TemporaryDirectory() as tmp:
        sdist_path = Path(tmp) / "test-0.1.0.tar.gz"
        with tarfile.open(sdist_path, "w:gz") as archive:
            data = b"dataprune/__init__.py,sha256=secret-probe,1\n"
            info = tarfile.TarInfo("test-0.1.0/src/dataprune/thing.dist-info/RECORD")
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
        findings = guard.artifact_findings(sdist_path, patterns)
        assert any("probe" in finding.reason for finding in findings)


def test_artifact_findings_clean_wheel_passes():
    """A wheel with no forbidden paths and no denylist hits passes."""
    with tempfile.TemporaryDirectory() as tmp:
        wheel_path = Path(tmp) / "test.whl"
        with zipfile.ZipFile(wheel_path, "w") as archive:
            archive.writestr("dataprune/__init__.py", b"# clean")
        assert guard.artifact_findings(wheel_path) == []


def _machine_path(*parts: str) -> str:
    """Build a machine-specific path without spelling it literally."""
    return "/".join(["", *parts])


def test_builtin_flags_unix_home_path():
    """A /home/<user>/ path is a generic leak: flagged without any denylist."""
    probe = _machine_path("home", "probe-user", "x")
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp) / "dataprune"
        tmp_path.mkdir()
        (tmp_path / "core_module.py").write_bytes(f"PROBE_PATH = '{probe}'".encode())
        findings = guard.source_findings(tmp_path)
        assert any("machine-specific absolute path" in finding.reason for finding in findings)
    with tempfile.TemporaryDirectory() as tmp:
        wheel_path = Path(tmp) / "test.whl"
        with zipfile.ZipFile(wheel_path, "w") as archive:
            archive.writestr("dataprune/public_probe.py", f"PROBE_PATH = '{probe}'\n")
        findings = guard.artifact_findings(wheel_path)
        assert any("machine-specific absolute path" in finding.reason for finding in findings)


def test_builtin_flags_unix_users_path():
    """A /Users/<user>/ path is a generic leak: flagged without any denylist."""
    probe = _machine_path("Users", "probe-user", "x")
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp) / "dataprune"
        tmp_path.mkdir()
        (tmp_path / "core_module.py").write_bytes(f"PROBE_PATH = '{probe}'".encode())
        findings = guard.source_findings(tmp_path)
        assert any("machine-specific absolute path" in finding.reason for finding in findings)
    with tempfile.TemporaryDirectory() as tmp:
        wheel_path = Path(tmp) / "test.whl"
        with zipfile.ZipFile(wheel_path, "w") as archive:
            archive.writestr("dataprune/public_probe.py", f"PROBE_PATH = '{probe}'\n")
        findings = guard.artifact_findings(wheel_path)
        assert any("machine-specific absolute path" in finding.reason for finding in findings)


def test_builtin_flags_windows_users_path():
    """A Windows Users path is a generic leak: flagged without any denylist."""
    sep = chr(92)
    sample = f"PROBE_PATH = 'C:{sep}Users{sep}probe-user{sep}Documents'".encode()
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp) / "dataprune"
        tmp_path.mkdir()
        (tmp_path / "core_module.py").write_bytes(sample)
        findings = guard.source_findings(tmp_path)
        assert any("machine-specific absolute path" in finding.reason for finding in findings)
    with tempfile.TemporaryDirectory() as tmp:
        wheel_path = Path(tmp) / "test.whl"
        with zipfile.ZipFile(wheel_path, "w") as archive:
            archive.writestr("dataprune/public_probe.py", sample.decode() + "\n")
        findings = guard.artifact_findings(wheel_path)
        assert any("machine-specific absolute path" in finding.reason for finding in findings)


def _public_pattern(label: str) -> re.Pattern[bytes]:
    for name, pattern in guard.PUBLIC_CONTENT_PATTERNS:
        if name == label:
            return pattern
    raise AssertionError(f"public pattern not found: {label}")


def _join(*parts: bytes) -> bytes:
    """Join sample parts so no denylisted literal appears in this file."""
    return b"".join(parts)


@pytest.mark.parametrize(
    ("label", "sample", "matches"),
    [
        ("internal ticket id", _join(b"T", b"123456"), True),
        ("internal ticket id", _join(b"D", b"-", b"123456"), True),
        ("internal ticket id", _join(b"INC", b"123"), True),
        ("internal ticket id", _join(b"SEV", b"-", b"123"), True),
        ("internal ticket id", b"E402", False),
        ("internal ticket id", b"BCR-2178", False),
        ("internal ticket id", b"T123", False),
        ("internal ticket id", _join(b"T12345", b"67_notes"), True),
        ("internal ticket id", _join(b"D12345", b"67-notes"), True),
        ("internal ticket id", b"D1234567-89AB-CDEF-1234-56789ABCDEF0", False),
        ("internal ticket id", b"T1234567A", False),
        ("internal ticket id", b"AT1234567", False),
        ("internal ticket id", b"T1", False),
        ("internal ticket id", b"D1", False),
        ("internal ticket id", b"T12345", False),
        ("internal ticket id", b"D99999", False),
        ("internal ticket id", b"2026", False),
        ("internal ticket id", b"v1.2.3", False),
        ("internal ticket id", b"1.2.3rc1", False),
        ("internal ticket id", b"3.12.13", False),
        ("internal ticket id", b"#123", False),
        ("internal incident reference", _join(b"incident #", b"101"), True),
        ("internal incident reference", _join(b"Incident ", b"1234"), True),
        ("internal incident reference", _join(b"incident", b"#7"), True),
        ("internal incident reference", b"an incident occurred", False),
        ("internal incident reference", b"two coincident 3D points", False),
        ("internal incident reference", b"an incident 2 years ago", False),
        ("internal incident reference", b"the 2019 incident 3 times", False),
        ("internal incident reference", b"an incident", False),
        ("labelled unixname", _join(b"unixname", b": ", b"exampleuser"), True),
        ("labelled unixname", _join(b"unixname", b"=", b"exampleuser"), True),
        ("labelled unixname", _join(b'"unixname"', b": ", b'"exampleuser"'), True),
        ("labelled unixname", _join(b"--unix", b"name exampleuser"), True),
        ("labelled unixname", _join(b"--unix", b"name=exampleuser"), True),
        ("labelled unixname", b"a unixname in prose", False),
        ("labelled unixname", _join(b"--unix", b"name"), False),
        ("labelled unixname", _join(b'"unixname"'), False),
    ],
)
def test_public_denylist_patterns(label, sample, matches):
    """Each built-in public pattern fires on its sample and only then."""
    pattern = _public_pattern(label)
    assert (pattern.search(sample) is not None) is matches


def test_public_denylist_flags_without_internal_denylist():
    """The built-in public denylist works with no --denylist file."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp) / "dataprune"
        tmp_path.mkdir()
        (tmp_path / "planted.py").write_bytes(_join(b"task = ", b"T", b"123456") + b"\n")
        findings = guard.source_findings(tmp_path)
        assert any("internal ticket id" in finding.reason for finding in findings)
    with tempfile.TemporaryDirectory() as tmp:
        wheel_path = Path(tmp) / "test.whl"
        with zipfile.ZipFile(wheel_path, "w") as archive:
            archive.writestr("dataprune/__init__.py", b"# clean")
            archive.writestr("dataprune/core.py", _join(b"task = ", b"T", b"123456") + b"\n")
        findings = guard.artifact_findings(wheel_path)
        assert any("internal ticket id" in finding.reason for finding in findings)


def test_source_findings_scans_file_names():
    """A leak in a file name flags even when the content is clean."""
    patterns = [("probe", re.compile(rb"secret-probe"))]
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp) / "dataprune"
        tmp_path.mkdir()
        (tmp_path / "secret-probe-notes.md").write_bytes(b"# clean\n")
        findings = guard.source_findings(tmp_path, patterns)
        assert any("secret-probe-notes.md" in finding.member for finding in findings)


def test_source_findings_excludes_listed_files():
    """A file in the exclude list is skipped even when it matches a pattern."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp) / "dataprune"
        tmp_path.mkdir()
        planted = tmp_path / "planted.py"
        planted.write_bytes(b"PROBE = 'planted-probe-string'")
        (tmp_path / "clean.py").write_bytes(b"# clean")
        patterns = [("planted probe", re.compile(rb"planted-probe-string"))]
        assert guard.source_findings(tmp_path, patterns) != []
        assert guard.source_findings(tmp_path, patterns, exclude=[planted]) == []


def test_source_findings_fails_when_every_file_excluded(tmp_path: Path):
    """A tree whose files are all excluded fails instead of passing."""
    root = tmp_path / "tree"
    root.mkdir()
    only = root / "only.py"
    only.write_bytes(b"# clean")
    with pytest.raises(ValueError, match=r"scanned no files \(0 scanned, 0 skipped"):
        guard.source_findings(
            root,
            [("test leak", re.compile(rb"LEAKME"))],
            exclude=[only],
        )


def test_source_findings_reports_unreadable_file(monkeypatch):
    """An unreadable file must be a finding, not a silent skip."""
    original_read_bytes = Path.read_bytes

    def fake_read_bytes(self):
        if self.name == "planted.py":
            raise OSError("permission denied")
        return original_read_bytes(self)

    monkeypatch.setattr(Path, "read_bytes", fake_read_bytes)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp) / "dataprune"
        tmp_path.mkdir()
        (tmp_path / "planted.py").write_bytes(b"# clean\n")
        findings = guard.source_findings(tmp_path)
    assert len(findings) == 1
    assert findings[0].member == "planted.py"
    assert "unreadable file" in findings[0].reason
    assert "permission denied" in findings[0].reason


def test_load_denylist_rejects_malformed_entry():
    """A denylist entry without a label or pattern must fail, not load."""
    with tempfile.TemporaryDirectory() as tmp:
        denylist = Path(tmp) / "denylist.json"
        denylist.write_text(json.dumps([{"pattern": "x"}]), encoding="utf-8")
        with pytest.raises(ValueError, match="malformed entry"):
            guard.load_denylist(denylist)


def test_load_denylist_rejects_unknown_flags():
    """A denylist entry with unknown flags must fail, not load."""
    with tempfile.TemporaryDirectory() as tmp:
        denylist = Path(tmp) / "denylist.json"
        denylist.write_text(
            json.dumps([{"label": "probe", "pattern": "x", "flags": "MULTILINE"}]),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="unknown flags"):
            guard.load_denylist(denylist)


def test_main_applies_denylist_file():
    """A --denylist file applies its patterns to the scanned tree."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        (tmp_path / "planted.py").write_bytes(b"PROBE = 'planted-probe-string'")
        denylist = tmp_path / "denylist.json"
        denylist.write_text(
            json.dumps(
                [{"label": "planted probe", "pattern": "planted-probe-string", "flags": ""}]
            ),
            encoding="utf-8",
        )
        result = subprocess.run(
            [
                sys.executable,
                "scripts/check_public_artifact.py",
                "--source-root",
                str(tmp_path),
                "--denylist",
                str(denylist),
            ],
            cwd=REPO,
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 1
        assert "planted probe" in result.stdout


def test_main_without_denylist_checks_paths_only():
    """Without --denylist, pattern hits pass; only forbidden paths are checked."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        (tmp_path / "planted.py").write_bytes(b"PROBE = 'planted-probe-string'")
        result = subprocess.run(
            [
                sys.executable,
                "scripts/check_public_artifact.py",
                "--source-root",
                str(tmp_path),
            ],
            cwd=REPO,
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0
        assert "OK:" in result.stdout


def test_main_rejects_malformed_denylist():
    """A malformed --denylist file must fail, not scan without patterns."""
    with tempfile.TemporaryDirectory() as tmp:
        denylist = Path(tmp) / "denylist.json"
        denylist.write_text("{not json", encoding="utf-8")
        result = subprocess.run(
            [
                sys.executable,
                "scripts/check_public_artifact.py",
                "--source-root",
                str(tmp),
                "--denylist",
                str(denylist),
            ],
            cwd=REPO,
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 2
        assert "ERROR:" in result.stdout
        assert "OK:" not in result.stdout


def test_main_rejects_missing_source_root():
    """A missing --source-root must fail, not print OK over zero files."""
    result = subprocess.run(
        [
            sys.executable,
            "scripts/check_public_artifact.py",
            "--source-root",
            "definitely-not-here",
        ],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 2
    assert "does not exist" in result.stdout
    assert "OK:" not in result.stdout


def test_main_rejects_file_source_root():
    """A --source-root pointing at a file must fail, not scan zero files."""
    with tempfile.NamedTemporaryFile(suffix=".py", delete=False) as handle:
        handle.write(b"# clean\n")
        file_path = handle.name
    try:
        result = subprocess.run(
            [sys.executable, "scripts/check_public_artifact.py", "--source-root", file_path],
            cwd=REPO,
            capture_output=True,
            text=True,
            check=False,
        )
    finally:
        Path(file_path).unlink()
    assert result.returncode == 2
    assert "is not a directory" in result.stdout
    assert "OK:" not in result.stdout


def test_main_rejects_empty_source_root():
    """An existing but empty --source-root must fail, not print OK over zero files."""
    with tempfile.TemporaryDirectory() as tmp:
        result = subprocess.run(
            [
                sys.executable,
                "scripts/check_public_artifact.py",
                "--source-root",
                tmp,
            ],
            cwd=REPO,
            capture_output=True,
            text=True,
            check=False,
        )
    assert result.returncode == 2
    assert "no files to scan" in result.stdout
    assert "OK:" not in result.stdout


def test_main_accepts_existing_directory_source_root():
    """A real directory with a clean file still passes."""
    with tempfile.TemporaryDirectory() as tmp:
        Path(tmp, "core_module.py").write_text("# clean\n", encoding="utf-8")
        result = subprocess.run(
            [sys.executable, "scripts/check_public_artifact.py", "--source-root", tmp],
            cwd=REPO,
            capture_output=True,
            text=True,
            check=False,
        )
    assert result.returncode == 0
    assert "OK:" in result.stdout


def test_source_findings_ignores_forbidden_ancestor_above_root(tmp_path: Path):
    """A forbidden name above the root skips nothing; the leak still flags."""
    root = tmp_path / "secretpkg" / "tree"
    (root / "secretpkg").mkdir(parents=True)
    (root / "leak.py").write_bytes(b"LEAKME\n")
    (root / "secretpkg" / "skip.py").write_bytes(b"LEAKME\n")
    findings = guard.source_findings(
        root,
        [("test leak", re.compile(rb"LEAKME"))],
        exclude=[],
        forbidden_packages=[("secretpkg",)],
    )
    assert [finding.member for finding in findings] == ["leak.py"]


def test_source_findings_fails_when_every_file_skipped(tmp_path: Path):
    """A tree whose files all skip as forbidden fails instead of passing."""
    root = tmp_path / "tree"
    (root / "secretpkg").mkdir(parents=True)
    (root / "secretpkg" / "only.py").write_bytes(b"LEAKME\n")
    with pytest.raises(ValueError, match="scanned no files"):
        guard.source_findings(
            root,
            [("test leak", re.compile(rb"LEAKME"))],
            exclude=[],
            forbidden_packages=[("secretpkg",)],
        )


def test_main_exits_2_when_every_file_skipped():
    """A root holding only cache files scans nothing and exits 2."""
    with tempfile.TemporaryDirectory() as tmp:
        cache = Path(tmp) / "__pycache__"
        cache.mkdir()
        (cache / "mod.cpython-312.pyc").write_bytes(b"cached")
        result = subprocess.run(
            [sys.executable, "scripts/check_public_artifact.py", "--source-root", tmp],
            cwd=REPO,
            capture_output=True,
            text=True,
            check=False,
        )
    assert result.returncode == 2
    assert "scanned no files" in result.stdout
    assert "OK:" not in result.stdout


def test_artifact_findings_rejects_empty_archive(tmp_path: Path):
    """An archive with no members fails instead of passing unscanned."""
    wheel_path = tmp_path / "empty.whl"
    with zipfile.ZipFile(wheel_path, "w"):
        pass
    with pytest.raises(ValueError, match="no files"):
        guard.artifact_findings(wheel_path)


def test_main_exits_2_for_empty_artifact():
    """The CLI maps an empty artifact to exit 2, never OK."""
    with tempfile.TemporaryDirectory() as tmp:
        Path(tmp, "core_module.py").write_text("# clean\n", encoding="utf-8")
        wheel_path = Path(tmp) / "empty.whl"
        with zipfile.ZipFile(wheel_path, "w"):
            pass
        result = subprocess.run(
            [
                sys.executable,
                "scripts/check_public_artifact.py",
                "--source-root",
                tmp,
                str(wheel_path),
            ],
            cwd=REPO,
            capture_output=True,
            text=True,
            check=False,
        )
    assert result.returncode == 2
    assert "no files" in result.stdout
    assert "contains no forbidden paths" not in result.stdout
