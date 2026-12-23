# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""The README plugin example is a real installable distribution.

``examples/plugin/`` carries the README's adapter code verbatim, so
the docs cannot drift from the code. The install test builds the
DataPrune wheel and the plugin wheel with ``--no-isolation`` and
installs both into a scratch venv with ``--no-index``, so nothing
comes from the network and the checkout itself cannot supply the
adapter. The venv runs carry the scratch venv's own package
directory first on PYTHONPATH, then the test environment's
package directory for the runtime dependencies (click, duckdb);
what is under test is the plugin's own install, registration,
and scan.
"""

from __future__ import annotations

import importlib.util
import os
import re
import shutil
import subprocess
import sys
import sysconfig
import zipfile
from collections.abc import Callable
from pathlib import Path

import pytest
from helpers import TESTS_DIR

from dataprune.adapters.protocols import NOT_REPORTED, Known

REPO = TESTS_DIR.parent
PLUGIN_DIR = REPO / "examples" / "plugin"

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

    Same guard as the wheel-typing tests: ``find_spec("build")``
    alone is not enough, since a stray ``build/`` directory reads
    as a namespace package.
    """
    import importlib.metadata

    try:
        importlib.metadata.version("build")
        importlib.metadata.version("setuptools")
    except importlib.metadata.PackageNotFoundError:
        return False
    return True


def _run(
    command: list[str], cwd: Path, env: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(command, cwd=cwd, capture_output=True, text=True, check=False, env=env)


def _venv_env(venv_python: Path) -> dict[str, str]:
    """Environment for the scratch venv: runtime deps come from this env's packages.

    The venv itself holds only the two installed wheels; its interpreter
    cannot see the parent environment's packages, so the parent's
    package directory rides on PYTHONPATH, after the venv's own.
    PYTHONPATH outranks site-packages, so the parent's directory
    first would shadow the installed wheel whenever the parent holds
    a non-editable DataPrune copy; the venv's own directory first
    makes the installed wheel always win, while the parent's
    directory still supplies the runtime dependencies (click,
    duckdb) the wheels were installed without. ``.pth`` files in the
    parent directory are not processed there, so an editable install
    in the parent cannot shadow the wheel either.

    The inherited PYTHONPATH and PYTHONHOME are stripped first: a
    caller that sets PYTHONPATH to the source tree (as the export
    check does) would otherwise shadow the installed wheel with the
    checkout. Only these two package directories are carried.
    """
    env = _clean_env()
    env["PYTHONPATH"] = os.pathsep.join(
        [_venv_purelib(venv_python), sysconfig.get_paths()["purelib"]]
    )
    return env


def _clean_env() -> dict[str, str]:
    """The process environment without inherited Python path settings.

    Installing the wheels into the scratch venv must run without any
    PYTHONPATH: a source-tree entry makes pip report the package as
    already installed (via the source tree's egg-info) and skip the
    wheel, leaving the venv without it.
    """
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    return env


def _venv_purelib(venv_python: Path) -> str:
    """Package directory of the scratch venv, as its own interpreter reports it."""
    located = _run(
        [
            str(venv_python),
            "-c",
            "import sysconfig; print(sysconfig.get_paths()['purelib'])",
        ],
        cwd=venv_python.parent.parent,
        env=_clean_env(),
    )
    assert located.returncode == 0, located.stdout + located.stderr
    purelib = located.stdout.strip()
    assert purelib, located.stdout
    return purelib


def _build_wheel(source: Path, outdir: Path) -> Path:
    built = _run(
        [sys.executable, "-m", "build", "--wheel", "--no-isolation", "--outdir", str(outdir)],
        cwd=source,
    )
    assert built.returncode == 0, built.stdout + built.stderr
    wheels = sorted(outdir.glob("*.whl"))
    assert len(wheels) == 1, [path.name for path in outdir.iterdir()]
    return wheels[0]


def _readme_plugin_block() -> str:
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    section = readme.split("## Scan your own table", 1)[1].split("## Architecture", 1)[0]
    block = re.search(r"```python\n(.*?)```", section, re.DOTALL)
    assert block is not None
    return block.group(1)


def test_readme_plugin_example_matches_plugin_file() -> None:
    """The shipped adapter is the README code, byte for byte."""
    body = (PLUGIN_DIR / "myduckdb_adapter.py").read_text(encoding="utf-8")
    header, _sep, code = body.partition("\n\n")
    assert header.startswith("# Copyright (c) Meta Platforms"), header
    assert code.rstrip("\n") == _readme_plugin_block().rstrip("\n")


def test_plugin_example_reports_column_types_on_schema(tmp_path: Path) -> None:
    """The shipped example reports each column's type on its schema column."""
    import duckdb

    warehouse = tmp_path / "warehouse.duckdb"
    conn = duckdb.connect(str(warehouse))
    try:
        conn.execute("CREATE TABLE orders (id INTEGER, amount DOUBLE)")
        conn.execute("CREATE TABLE query_log (query_text VARCHAR)")
        conn.execute("INSERT INTO query_log VALUES ('SELECT id FROM orders')")
        expected = dict(
            conn.execute(
                "SELECT column_name, data_type FROM information_schema.columns "
                "WHERE table_name = 'orders' ORDER BY ordinal_position"
            ).fetchall()
        )
    finally:
        conn.close()
    spec = importlib.util.spec_from_file_location(
        "myduckdb_adapter_example", PLUGIN_DIR / "myduckdb_adapter.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    adapter = module.MyDuckDBAdapter(path=str(warehouse))
    try:
        columns = adapter.get_all_columns("orders")
        assert {c.name: c.data_type for c in columns} == {
            name: Known(dtype) for name, dtype in expected.items()
        }
        reports = adapter.get_column_usage("orders", 30)
        assert [(r.name, r.data_type) for r in reports] == [
            (name, NOT_REPORTED) for name in expected
        ]
    finally:
        adapter.con.close()


@pytest.fixture(scope="session")
def plugin_venv_python(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Python of a scratch venv with the DataPrune and plugin wheels installed."""
    if not _build_backend_available():
        pytest.skip("build backend is not installed")
    scratch = tmp_path_factory.mktemp("plugin-example")
    tree = shutil.copytree(REPO, scratch / "tree", ignore=_copy_ignore(REPO))
    plugin_src = shutil.copytree(PLUGIN_DIR, scratch / "plugin")
    dist = scratch / "dist"
    dist.mkdir()
    dataprune_wheel = _build_wheel(tree, dist)
    plugin_dist = scratch / "plugin-dist"
    plugin_dist.mkdir()
    plugin_wheel = _build_wheel(plugin_src, plugin_dist)
    with zipfile.ZipFile(plugin_wheel) as archive:
        names = archive.namelist()
        entry_points = [name for name in names if name.endswith("entry_points.txt")]
        assert len(entry_points) == 1, names
        text = archive.read(entry_points[0]).decode("utf-8")
    assert "myduckdb = myduckdb_adapter:MyDuckDBAdapter" in text, text
    venv_python = scratch / "venv" / "bin" / "python"
    venv = _run(
        [sys.executable, "-m", "venv", str(scratch / "venv")],
        cwd=scratch,
    )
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
            str(dataprune_wheel),
            str(plugin_wheel),
        ],
        cwd=scratch,
        # No inherited PYTHONPATH: it would make pip skip the
        # DataPrune wheel as already installed from the source tree.
        env=_clean_env(),
    )
    assert installed.returncode == 0, installed.stdout + installed.stderr
    # The plugin module exists nowhere on the test environment's path:
    # resolving it here proves it came from the installed wheel.
    located = _run(
        [str(venv_python), "-c", "import myduckdb_adapter; print(myduckdb_adapter.__file__)"],
        cwd=scratch,
        env=_venv_env(venv_python),
    )
    assert located.returncode == 0, located.stdout + located.stderr
    assert located.stdout.strip().startswith(str(scratch / "venv")), located.stdout
    # The installed wheel supplies dataprune too: resolving it here
    # proves neither an inherited source-tree entry nor a
    # non-editable parent copy shadows the wheel.
    dataprune_located = _run(
        [str(venv_python), "-c", "import dataprune; print(dataprune.__file__)"],
        cwd=scratch,
        env=_venv_env(venv_python),
    )
    assert dataprune_located.returncode == 0, dataprune_located.stdout + dataprune_located.stderr
    assert dataprune_located.stdout.strip().startswith(str(scratch / "venv")), (
        dataprune_located.stdout
    )
    return venv_python


def test_plugin_lists_adapter(plugin_venv_python: Path) -> None:
    # A direct subprocess.run call, not the _run helper: the CLI
    # stream guard exempts subprocess streams bound this way.
    result = subprocess.run(
        [str(plugin_venv_python), "-m", "dataprune", "list-adapters"],
        cwd=plugin_venv_python.parent.parent,
        capture_output=True,
        text=True,
        check=False,
        env=_venv_env(plugin_venv_python),
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "myduckdb" in result.stdout, result.stdout


def test_plugin_scans_duckdb_file(plugin_venv_python: Path, tmp_path: Path) -> None:
    import duckdb

    # Non-default location: the default path is cwd/warehouse.duckdb,
    # so a warehouse there could not prove the path option is honoured.
    warehouse_dir = tmp_path / "elsewhere"
    warehouse_dir.mkdir()
    warehouse = warehouse_dir / "warehouse.duckdb"
    conn = duckdb.connect(str(warehouse))
    try:
        conn.execute("CREATE TABLE orders (id INTEGER, amount DOUBLE)")
        conn.execute("CREATE TABLE query_log (query_text VARCHAR)")
        conn.execute("INSERT INTO query_log VALUES ('SELECT id FROM orders')")
        conn.execute("INSERT INTO query_log VALUES ('SELECT amount FROM orders')")
    finally:
        conn.close()
    # A direct subprocess.run call, not the _run helper: the CLI
    # stream guard exempts subprocess streams bound this way.
    result = subprocess.run(
        [
            str(plugin_venv_python),
            "-m",
            "dataprune",
            "scan",
            "--adapter",
            "myduckdb",
            "--table",
            "orders",
            "--adapter-option",
            f"path={warehouse}",
            "--no-notify",
            "--store",
            str(tmp_path / "scan.db"),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
        env=_venv_env(plugin_venv_python),
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "orders" in result.stdout, result.stdout
