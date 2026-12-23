# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""CLI stream guard: test files must read streams from the cli_runner fixture. Rules: inside a test, .stdout / .stderr must come from cli_runner.invoke(...); .output of a cli_runner result must not appear in an assert."""

from __future__ import annotations

import ast
from pathlib import Path

from helpers import TESTS_DIR

REPO_ROOT = TESTS_DIR.parent

NON_CLI_PRODUCERS = {"run", "Popen", "check_output", "communicate"}


def _call_kind(call: ast.Call) -> str | None:
    func = call.func
    if isinstance(func, ast.Attribute):
        if func.attr in NON_CLI_PRODUCERS:
            return None
        if func.attr == "invoke":
            base = func.value
            if isinstance(base, ast.Name) and base.id == "cli_runner":
                return "fixture"
            return "other"
    if isinstance(func, ast.Name) and func.id.startswith("_") and func.id not in {"_write"}:
        # local helpers such as _invoke/_decide/_scan that wrap StrictCliRunner().invoke
        return "helper"
    return None


def check_file(path: Path) -> list[str]:
    tree = ast.parse(path.read_text())
    problems: list[str] = []
    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if not fn.name.startswith("test"):
            continue
        bound: dict[str, str] = {}
        for node in ast.walk(fn):
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
                kind = _call_kind(node.value)
                for target in node.targets:
                    if isinstance(target, ast.Name) and kind:
                        bound[target.id] = kind
        assert_tests = [n.test for n in ast.walk(fn) if isinstance(n, ast.Assert)]
        in_assert_test = {id(x) for t in assert_tests for x in ast.walk(t)}
        for node in ast.walk(fn):
            if not (isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)):
                continue
            kind = bound.get(node.value.id)
            if kind is None:
                continue
            if node.attr in {"stdout", "stderr"} and kind != "fixture":
                problems.append(
                    f"{path.name}:{node.lineno} {fn.name}: .{node.attr} on non-fixture runner"
                )
            if node.attr == "output" and kind == "fixture" and id(node) in in_assert_test:
                problems.append(
                    f"{path.name}:{node.lineno} {fn.name}: .output on cli_runner in assert"
                )
    return problems


def _write_probe(tmp_path: Path, source: str) -> Path:
    probe = tmp_path / "test_probe.py"
    probe.write_text(source)
    return probe


def test_cli_stream_assertions_use_separate_runner():
    """Every test file must pass the CLI stream guard (see rules above)."""
    problems: list[str] = []
    for path in sorted((REPO_ROOT / "tests").rglob("test_*.py")):
        problems += check_file(path)
    assert problems == []


def test_guard_catches_bare_runner_stderr(tmp_path: Path):
    """Probe 1: bare-runner .stderr is flagged even where cli_runner is used."""
    probe = _write_probe(
        tmp_path,
        "def test_probe(cli_runner):\n"
        '    cli_runner.invoke(cli, ["x"])\n'
        '    result = StrictCliRunner().invoke(cli, ["emit"])\n'
        '    assert "x" in result.stderr\n',
    )
    problems = check_file(probe)
    assert len(problems) == 1
    assert ".stderr on non-fixture runner" in problems[0]


def test_guard_catches_bare_runner_stdout_assert(tmp_path: Path):
    """Probe 2: bare-runner `stdout == ""` is flagged (how the 8.1 failures read)."""
    probe = _write_probe(
        tmp_path,
        "def test_probe():\n"
        '    result = StrictCliRunner().invoke(cli, ["emit"])\n'
        '    assert result.stdout == ""\n',
    )
    problems = check_file(probe)
    assert len(problems) == 1
    assert ".stdout on non-fixture runner" in problems[0]


def test_guard_catches_fixture_output_in_assert(tmp_path: Path):
    """Probe 3: fixture .output in an assert condition is flagged."""
    probe = _write_probe(
        tmp_path,
        "def test_probe(cli_runner):\n"
        '    result = cli_runner.invoke(cli, ["emit"])\n'
        '    assert "x" not in result.output\n',
    )
    problems = check_file(probe)
    assert len(problems) == 1
    assert ".output on cli_runner in assert" in problems[0]


def test_guard_ignores_subprocess_and_comments(tmp_path: Path):
    """Negative controls: subprocess streams and comments are not flagged."""
    probe = _write_probe(
        tmp_path,
        "# .stderr in a comment must not flag\n"
        "def test_probe():\n"
        '    proc = subprocess.run(["x"], capture_output=True, text=True)\n'
        "    assert proc.returncode == 0, proc.stderr\n"
        '    out = Popen(["x"], stdout=PIPE).communicate()[0]\n',
    )
    assert check_file(probe) == []
