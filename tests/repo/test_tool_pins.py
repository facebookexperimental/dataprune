# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Dependencies install at bounded versions; development tools are pinned.

CI and the documented setup must install the same tool versions:
pyproject.toml bounds every dev dependency, constraints/dev.txt pins
each one exactly (plus pip), and every CI step that installs pip,
pre-commit, build, or the dev extra installs through the constraints
file. The lowest-direct job is the one exception: it tests the
declared floors, so it resolves without the constraints file.
"""

from __future__ import annotations

import re
import tomllib

import pytest
import yaml
from helpers import TESTS_DIR

REPO = TESTS_DIR.parent
CONSTRAINTS = REPO / "constraints" / "dev.txt"


def _normalize(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _dev_requirements() -> list[str]:
    with (REPO / "pyproject.toml").open("rb") as handle:
        project = tomllib.load(handle)["project"]
    return project["optional-dependencies"]["dev"]


def _requirement_name(requirement: str) -> str:
    match = re.match(r"[A-Za-z0-9_.-]+", requirement)
    assert match is not None, requirement
    return _normalize(match.group(0))


def _constraint_pins() -> dict[str, str]:
    pins: dict[str, str] = {}
    for line in CONSTRAINTS.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        name, sep, version = stripped.partition("==")
        assert sep and version, f"constraints line is not an exact pin: {line!r}"
        pins[_normalize(name)] = version
    return pins


def test_every_dev_dependency_is_bounded() -> None:
    """Each dev requirement carries a ceiling or an exact pin."""
    for requirement in _dev_requirements():
        assert "<" in requirement or "==" in requirement, requirement


def _runtime_requirements() -> list[str]:
    with (REPO / "pyproject.toml").open("rb") as handle:
        project = tomllib.load(handle)["project"]
    extras = project["optional-dependencies"]
    return [
        *project["dependencies"],
        *extras["notify"],
        *extras["snowflake"],
        *extras["databricks"],
    ]


def test_every_runtime_dependency_is_bounded() -> None:
    """Each runtime requirement carries a ceiling or an exact pin.

    An install must never resolve an untested major: emit reads
    sqlglot AST keys, and the other libraries shape the CLI, config,
    and store, so every ceiling rises only after the new major is
    tested. The floors stay what the lowest-direct job installs.
    """
    for requirement in _runtime_requirements():
        assert "<" in requirement or "==" in requirement, requirement


def test_constraints_pin_every_dev_tool_and_pip() -> None:
    """The constraints file pins pip and every dev dependency exactly."""
    pins = _constraint_pins()
    expected = {_requirement_name(req) for req in _dev_requirements()} | {"pip"}
    assert expected <= set(pins), sorted(expected - set(pins))


def test_ci_tool_installs_use_the_constraints_file() -> None:
    """CI installs pip, pre-commit, build, and dev deps via constraints."""
    doc = yaml.safe_load((REPO / ".github" / "workflows" / "ci.yml").read_text()) or {}
    offenders: list[str] = []
    for job_name, job in doc["jobs"].items():
        for step in job.get("steps", []):
            for line in (step.get("run") or "").splitlines():
                stripped = line.strip()
                if "pip install" not in stripped:
                    continue
                if "lowest-direct" in stripped or "uv==" in stripped:
                    continue
                if ".whl" in stripped:
                    continue
                installs_tool = (
                    "--upgrade pip" in stripped
                    or stripped.endswith(" pip")
                    or " pre-commit" in stripped
                    or " build" in stripped
                    or "[dev" in stripped
                )
                if installs_tool and "-c constraints/dev.txt" not in stripped:
                    offenders.append(f"{job_name}: {stripped}")
    assert not offenders, offenders


def _documented_venvs(text: str) -> list[tuple[str, bool]]:
    """Path and ``--clear`` flag of every venv a text creates."""
    creations = re.findall(r"python3(?:\.\d+)? -m venv\s+([^&\n]+)", text)
    assert creations, "no documented venv"
    venvs = []
    for creation in creations:
        tokens = creation.split()
        paths = [token for token in tokens if not token.startswith("-")]
        assert len(paths) == 1, tokens
        venvs.append((paths[0], "--clear" in tokens))
    return venvs


def _documented_venv(text: str) -> tuple[str, bool]:
    """Path and ``--clear`` flag of the one venv a text creates."""
    venvs = _documented_venvs(text)
    assert len(venvs) == 1, venvs
    return venvs[0]


def _unignored_venvs(text: str, gitignore: str) -> list[str]:
    """Documented venv paths no whole line of a gitignore covers."""
    lines = {line.strip() for line in gitignore.splitlines()}
    return [path for path, _ in _documented_venvs(text) if f"{path}/" not in lines]


def _documented_environment_texts() -> tuple[str, tuple[tuple[str, str], ...]]:
    """Quick Start text and each named development setup text."""
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    quick_start = readme.split("## Quick Start", 1)[1].split("## Development", 1)[0]
    development = readme.split("## Development", 1)[1].split("## Scan your own table", 1)[0]
    contributing = (REPO / "CONTRIBUTING.md").read_text(encoding="utf-8")
    return quick_start, (("README Development", development), ("CONTRIBUTING", contributing))


def test_documented_development_environment_is_separate_from_quick_start() -> None:
    """Dev checks never reuse an environment holding the adapter extras.

    The Quick Start installs the extras into its environment, and the
    type checker fails inside their stubs on Python 3.12, so the
    development steps create their own environments (or clear the old
    one) and activate those same paths.
    """
    quick_start, development = _documented_environment_texts()
    quick_path, _ = _documented_venv(quick_start)
    for name, text in development:
        for path, clear in _documented_venvs(text):
            assert path != quick_path or clear, (name, path, quick_path)
            assert f"source {path}/bin/activate" in text, (name, path)


def test_documented_development_environments_are_gitignored() -> None:
    """A documented environment can never be committed by accident.

    A source copy may leave ``.gitignore`` out, so only this check
    skips there; it runs wherever the file is present, a checkout
    included.
    """
    gitignore = REPO / ".gitignore"
    if not gitignore.exists():
        pytest.skip(".gitignore is not in this tree (this source copy leaves it out)")
    ignored = gitignore.read_text(encoding="utf-8")
    _, development = _documented_environment_texts()
    for name, text in development:
        offenders = _unignored_venvs(text, ignored)
        assert not offenders, (name, offenders)


def test_versioned_python_venv_is_checked_against_gitignore() -> None:
    """A versioned interpreter does not hide a documented environment.

    The extras type check needs Python 3.11 by name, so its
    environment faces the same gitignore check as one created with
    plain ``python3``. Entries match whole lines, so ``.venv/`` never
    covers ``venv/``.
    """
    gitignore = ".venv/\nvenv/\n"
    assert _unignored_venvs("python3.11 -m venv .venv-extras\n", gitignore) == [".venv-extras"]
    assert _unignored_venvs("python3.11 -m venv venv\n", gitignore) == []
    assert _unignored_venvs("python3.11 -m venv venv\n", ".venv/\n") == ["venv"]


def test_documented_setup_installs_from_constraints() -> None:
    """CONTRIBUTING and the README dev setup install via constraints."""
    for name in ("CONTRIBUTING.md", "README.md"):
        text = (REPO / name).read_text(encoding="utf-8")
        dev_installs = [line for line in text.splitlines() if 'pip install -e ".[dev]"' in line]
        assert not dev_installs, (name, dev_installs)
        assert 'pip install -c constraints/dev.txt -e ".[dev]"' in text, name


def test_poe_tasks_run_in_the_activated_environment() -> None:
    """Poe never picks a project ``.venv`` over the activated environment.

    The auto executor detects ``./venv`` or ``./.venv`` and runs every
    task there, even from an activated development environment, so a
    checkout holding the Quick Start extras would type-check against
    them. The simple executor uses the activated environment as-is.
    """
    with (REPO / "pyproject.toml").open("rb") as handle:
        poe = tomllib.load(handle)["tool"]["poe"]
    assert poe.get("executor") == {"type": "simple"}
