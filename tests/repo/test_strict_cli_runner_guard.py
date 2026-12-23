# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Guard: tests run the CLI through the strict runner, never a bare one.

A bare ``CliRunner`` swallows an unhandled exception into
``result.exception``, so a test can pass on a crash. Every test
file therefore constructs ``StrictCliRunner`` (or uses the
``cli_runner`` fixture, which returns one). This guard scans the
Python files under ``tests/`` and fails on a ``CliRunner`` import,
name, or attribute outside the allowlist. Prose that mentions
Click's runner is not code and does not count.
"""

from __future__ import annotations

import ast
from pathlib import Path

from helpers import TESTS_DIR

# Repo-relative files that may name Click's runner, with the reason.
# Full paths, so a same-named file elsewhere is still checked.
ALLOWLIST = {
    "tests/strict_cli_runner.py": "defines StrictCliRunner, the strict subclass",
}

_ADVICE = "use StrictCliRunner from strict_cli_runner, or the cli_runner fixture"


def check_file(path: Path) -> list[str]:
    """Bare-runner problems in one file, as ``name:line: detail`` lines."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    problems: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "click.testing":
            if any(alias.name == "CliRunner" for alias in node.names):
                problems.append(f"{path.name}:{node.lineno}: CliRunner import; {_ADVICE}")
        elif isinstance(node, ast.Name) and node.id == "CliRunner":
            problems.append(f"{path.name}:{node.lineno}: CliRunner name; {_ADVICE}")
        elif isinstance(node, ast.Attribute) and node.attr == "CliRunner":
            problems.append(f"{path.name}:{node.lineno}: CliRunner attribute; {_ADVICE}")
    return problems


def _write_probe(tmp_path: Path, source: str) -> Path:
    probe = tmp_path / "test_probe.py"
    probe.write_text(source, encoding="utf-8")
    return probe


def check_tree(tests_dir: Path) -> list[str]:
    """Bare-runner problems under one tests tree, outside the allowlist."""
    problems: list[str] = []
    for path in sorted(tests_dir.rglob("*.py")):
        if path.relative_to(tests_dir.parent).as_posix() in ALLOWLIST:
            continue
        problems += check_file(path)
    return problems


def test_no_bare_cli_runner_outside_the_allowlist() -> None:
    """Every Python file under tests/ must pass the bare-runner guard."""
    assert check_tree(TESTS_DIR) == []


def test_allowlist_entries_exist_and_stay_needed() -> None:
    """Each allowlisted file exists and still names the bare runner."""
    for name in ALLOWLIST:
        path = TESTS_DIR.parent / name
        assert path.is_file(), f"allowlisted file is gone: {name}"
        assert check_file(path) != [], f"allowlist entry is no longer needed: {name}"


def test_guard_checks_a_same_named_file_elsewhere(tmp_path: Path) -> None:
    """The allowlist covers one path, not every file with that name."""
    source = "from click.testing import CliRunner\n\nrunner = CliRunner()\n"
    tests_dir = tmp_path / "tests"
    nested = tests_dir / "nested"
    nested.mkdir(parents=True)
    (tests_dir / "strict_cli_runner.py").write_text(source, encoding="utf-8")
    (nested / "strict_cli_runner.py").write_text(source, encoding="utf-8")
    problems = check_tree(tests_dir)
    assert len(problems) == 2
    assert "CliRunner import" in problems[0]
    assert "CliRunner name" in problems[1]


def test_guard_catches_a_bare_construction(tmp_path: Path) -> None:
    probe = _write_probe(
        tmp_path,
        "from click.testing import CliRunner\n"
        "\n"
        "def test_probe():\n"
        '    result = CliRunner().invoke(cli, ["emit"])\n'
        "    assert result.exit_code == 0\n",
    )
    problems = check_file(probe)
    assert len(problems) == 2
    assert "CliRunner import" in problems[0]
    assert "CliRunner name" in problems[1]


def test_guard_catches_an_aliased_import(tmp_path: Path) -> None:
    probe = _write_probe(
        tmp_path,
        "from click.testing import CliRunner as Runner\n"
        "\n"
        "def test_probe():\n"
        '    result = Runner().invoke(cli, ["emit"])\n'
        "    assert result.exit_code == 0\n",
    )
    problems = check_file(probe)
    assert len(problems) == 1
    assert "CliRunner import" in problems[0]


def test_guard_catches_the_attribute_form(tmp_path: Path) -> None:
    probe = _write_probe(
        tmp_path,
        "import click.testing\n"
        "\n"
        "def test_probe():\n"
        '    result = click.testing.CliRunner().invoke(cli, ["emit"])\n'
        "    assert result.exit_code == 0\n",
    )
    problems = check_file(probe)
    assert len(problems) == 1
    assert "CliRunner attribute" in problems[0]


def test_guard_catches_a_subclass_and_an_annotation(tmp_path: Path) -> None:
    probe = _write_probe(
        tmp_path,
        "from click.testing import CliRunner\n"
        "\n"
        "class _Runner(CliRunner):\n"
        "    pass\n"
        "\n"
        "def _run(runner: CliRunner) -> None:\n"
        '    runner.invoke(cli, ["emit"])\n',
    )
    problems = check_file(probe)
    assert len(problems) == 3


def test_guard_allows_the_strict_runner_and_prose(tmp_path: Path) -> None:
    probe = _write_probe(
        tmp_path,
        '"""CliRunner behavior, exercised through the strict runner."""\n'
        "\n"
        "from strict_cli_runner import StrictCliRunner\n"
        "\n"
        "\n"
        "def test_probe(cli_runner):\n"
        '    bare = StrictCliRunner().invoke(cli, ["emit"])\n'
        '    fixture = cli_runner.invoke(cli, ["emit"])\n'
        "    assert bare.exit_code == fixture.exit_code == 0\n",
    )
    assert check_file(probe) == []
