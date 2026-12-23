# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Type rendering in the generated config reference."""

from __future__ import annotations

import typing

import pytest
from pydantic import BaseModel

import scripts.generate_config_reference as gen


class _Settings(BaseModel):
    enabled: bool = True


@pytest.mark.parametrize(
    ("annotation", "expected"),
    [
        (list[str], "list of str"),
        (set[str], "set of str"),
        (tuple[str, ...], "tuple of str"),
        (dict[str, int], "object"),
        (list, "list"),
        (str, "str"),
        (str | None, "str (optional)"),
        (int | None, "int (optional)"),
        (_Settings, "object"),
        (list[_Settings], "list of object"),
        (list[str] | None, "list of str (optional)"),
        (typing.Any, "Any"),
    ],
)
def test_render_type_is_version_stable(annotation, expected):
    assert gen._render_type(annotation) == expected


def test_generated_reference_matches_committed_doc():
    committed = (gen.REPO_ROOT / "docs" / "configuration.md").read_text(encoding="utf-8")
    assert gen.generate() == committed


def test_check_passes_when_doc_matches_and_writes_nothing(tmp_path):
    """Check mode compares in memory: a matching doc passes and stays untouched."""
    doc = tmp_path / "configuration.md"
    doc.write_text(gen.generate(), encoding="utf-8")
    before = doc.stat().st_mtime_ns
    assert gen.main(["--check", "--output", str(doc)]) == 0
    assert doc.stat().st_mtime_ns == before
    assert not list(tmp_path.glob(".*.tmp"))


def test_check_fails_with_diff_when_doc_drifts(tmp_path, capsys):
    """A drifted doc fails the check with a diff and is never rewritten."""
    doc = tmp_path / "configuration.md"
    drifted = gen.generate().replace("configuration reference", "configuration referencX", 1)
    doc.write_text(drifted, encoding="utf-8")
    assert gen.main(["--check", "--output", str(doc)]) == 1
    captured = capsys.readouterr()
    assert "configuration referencX" in captured.out
    assert "configuration.md" in captured.err
    assert "poe docs" in captured.err
    assert doc.read_text(encoding="utf-8") == drifted


def test_check_fails_when_doc_lacks_final_newline(tmp_path, capsys):
    """A doc missing only its final newline fails with a non-empty diff."""
    doc = tmp_path / "configuration.md"
    rendered = gen.generate()
    assert rendered.endswith("\n")
    doc.write_text(rendered[:-1], encoding="utf-8")
    assert gen.main(["--check", "--output", str(doc)]) == 1
    captured = capsys.readouterr()
    assert captured.out != ""
    assert "---" in captured.out
    assert "configuration.md" in captured.err


def test_check_missing_doc_fails_cleanly(tmp_path, capsys):
    """A missing doc is a clean check failure, not a traceback."""
    missing = tmp_path / "configuration.md"
    assert gen.main(["--check", "--output", str(missing)]) == 1
    assert "configuration.md" in capsys.readouterr().err
    assert not missing.exists()


def test_check_commands_use_in_memory_mode():
    """The poe and CI checks compare in memory instead of writing a fixed temp path."""
    pyproject = (gen.REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    ci = (gen.REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "generate_config_reference.py --check" in pyproject
    assert "generate_config_reference.py --check" in ci
    assert "/tmp}/configuration.md" not in pyproject
    assert "/tmp}/configuration.md" not in ci
