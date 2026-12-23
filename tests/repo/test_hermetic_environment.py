# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Hermetic environment: every documented variable is covered by the fixture.

docs/environment.md lists every variable the product reads. The
autouse fixture in tests/conftest.py must delete every one of them
(by prefix or by name) so a contributor who exports DATAPRUNE_STORE
as the docs suggest never pollutes their real audit trail by
running the tests. This test compares the doc against the fixture's
declared coverage; adding a variable to the doc without covering
it in the fixture fails here.
"""

from __future__ import annotations

import ast
import importlib.util
import os
import re
from pathlib import Path

import pytest
from helpers import TESTS_DIR

REPO_ROOT = TESTS_DIR.parent
_ENV_VAR = re.compile(r"^[A-Z][A-Z0-9_]*$")


def _documented_variables() -> set[str]:
    """Env-var-shaped tokens documented in docs/environment.md.

    Only backtick-quoted tokens shaped like env vars count: config
    keys (``store.path``), flags (``--store``), and the webhook row's
    config key (``notification.webhook_url_env``) are not variables.
    """
    text = (REPO_ROOT / "docs" / "environment.md").read_text(encoding="utf-8")
    return {token for token in re.findall(r"`([^`]+)`", text) if _ENV_VAR.match(token)}


def _fixture_coverage() -> tuple[tuple[str, ...], set[str]]:
    """The fixture's declared prefixes and explicit names, from conftest AST."""
    tree = ast.parse((TESTS_DIR / "conftest.py").read_text(encoding="utf-8"))
    prefixes: tuple[str, ...] = ()
    names: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if not isinstance(target, ast.Name):
            continue
        if target.id == "_HERMETIC_ENV_PREFIXES":
            prefixes = tuple(elt.value for elt in node.value.elts if isinstance(elt, ast.Constant))
        if target.id == "_HERMETIC_ENV_VARS":
            names = {elt.value for elt in node.value.elts if isinstance(elt, ast.Constant)}
    assert prefixes, "conftest declares no _HERMETIC_ENV_PREFIXES"
    assert names, "conftest declares no _HERMETIC_ENV_VARS"
    return prefixes, names


def test_every_documented_variable_is_covered_by_the_fixture():
    prefixes, names = _fixture_coverage()
    uncovered = sorted(
        var for var in _documented_variables() if not var.startswith(prefixes) and var not in names
    )
    assert uncovered == []


def _conftest_module():
    """`tests/conftest.py` loaded by path, under a unique module name.

    A plain `import conftest` resolves to whichever `conftest.py`
    pytest imported last (other test folders have their own), so it is
    not the tests/conftest.py this test needs.
    """
    spec = importlib.util.spec_from_file_location("_hermetic_conftest", TESTS_DIR / "conftest.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_fixture_body_deletes_variables_and_redirects_home(tmp_path):
    """Applying the hermetic patch clears documented variables and redirects HOME."""
    runner_env = dict(os.environ)
    try:
        os.environ["DATAPRUNE_STORE"] = "/tmp/should-not-be-seen.db"
        os.environ["SNOWFLAKE_ACCOUNT"] = "should-not-be-seen"
        os.environ["HOME"] = "/nonexistent-runner-home"
        patch = _conftest_module()._apply_hermetic_environment(tmp_path)
        assert "DATAPRUNE_STORE" not in os.environ
        assert "SNOWFLAKE_ACCOUNT" not in os.environ
        assert os.environ["HOME"] == str(tmp_path / "home")
        assert Path(os.environ["HOME"]).is_dir()
        patch.undo()
        assert os.environ["DATAPRUNE_STORE"] == "/tmp/should-not-be-seen.db"
        assert os.environ["SNOWFLAKE_ACCOUNT"] == "should-not-be-seen"
        assert os.environ["HOME"] == "/nonexistent-runner-home"
    finally:
        os.environ.clear()
        os.environ.update(runner_env)


def test_test_monkeypatch_undo_leaves_fixture_environment(monkeypatch):
    """A test's `monkeypatch.undo()` undoes only the test's own changes."""
    fixture_home = os.environ["HOME"]
    monkeypatch.setenv("DATAPRUNE_STORE", "/tmp/should-not-be-seen.db")
    monkeypatch.setenv("HOME", "/nonexistent-test-home")
    monkeypatch.undo()
    assert "DATAPRUNE_STORE" not in os.environ
    assert os.environ["HOME"] == fixture_home


def test_hermetic_fixture_is_autouse():
    """The fixture itself must exist and run for every test."""
    tree = ast.parse((TESTS_DIR / "conftest.py").read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef):
            continue
        if node.name != "_hermetic_environment":
            continue
        for decorator in node.decorator_list:
            if (
                isinstance(decorator, ast.Call)
                and isinstance(decorator.func, ast.Attribute)
                and decorator.func.attr == "fixture"
                and any(
                    kw.arg == "autouse"
                    and isinstance(kw.value, ast.Constant)
                    and kw.value.value is True
                    for kw in decorator.keywords
                )
            ):
                return
    raise AssertionError("no @pytest.fixture(autouse=True) _hermetic_environment in conftest")


def test_working_directory_restore_undoes_the_fixture_tmp_dir(tmp_path):
    """Teardown returns to the start directory from the fixture tmp dir."""
    fixture_tmp = tmp_path / "fixture-tmp"
    fixture_tmp.mkdir()
    os.chdir(fixture_tmp)
    _conftest_module()._restore_working_directory(
        "test_x", tmp_path.resolve(), fixture_tmp.resolve()
    )
    assert Path.cwd() == tmp_path.resolve()


def test_working_directory_restore_fails_on_a_leaked_directory(tmp_path):
    """A test leaving the worker elsewhere fails, and the start is restored."""
    fixture_tmp = tmp_path / "fixture-tmp"
    elsewhere = tmp_path / "elsewhere"
    fixture_tmp.mkdir()
    elsewhere.mkdir()
    os.chdir(elsewhere)
    with pytest.raises(AssertionError, match="left the working directory"):
        _conftest_module()._restore_working_directory(
            "test_x", tmp_path.resolve(), fixture_tmp.resolve()
        )
    assert Path.cwd() == tmp_path.resolve()
