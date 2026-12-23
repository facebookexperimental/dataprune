# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""The CLI error boundary: unexpected errors exit 1 with one line.

`main()` is the boundary: an exception no command mapped prints
``Error: <TypeName>: <message>`` on stderr and exits 1, with the
traceback only under ``DATAPRUNE_DEBUG``. The Click group itself
still propagates raw exceptions, so in-process tests see them.
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
from pathlib import Path

import click
import pytest
from helpers import TESTS_DIR

from dataprune.cli import app as app_module

ROOT = TESTS_DIR.parent


def _raise(exc: BaseException):
    def _cli(standalone_mode: bool = False):
        raise exc

    return _cli


def _run_main(monkeypatch, exc: BaseException) -> int:
    monkeypatch.setattr(app_module, "cli", _raise(exc))
    with pytest.raises(SystemExit) as caught:
        app_module.main()
    return int(caught.value.code)


def test_click_exception_keeps_its_exit_code(monkeypatch, capsys) -> None:
    assert _run_main(monkeypatch, click.UsageError("bad usage")) == 2
    assert "bad usage" in capsys.readouterr().err


def test_system_exit_is_never_caught(monkeypatch, capsys) -> None:
    assert _run_main(monkeypatch, SystemExit(3)) == 3
    assert capsys.readouterr().err == ""


def test_keyboard_interrupt_exits_130(monkeypatch, capsys) -> None:
    assert _run_main(monkeypatch, KeyboardInterrupt()) == 130
    assert "Error:" not in capsys.readouterr().err


@pytest.mark.parametrize("debug", [False, True], ids=["plain", "debug"])
@pytest.mark.parametrize(
    "stderr_kind",
    [
        "pipe",
        "socket",
        pytest.param(
            "full",
            marks=pytest.mark.skipif(not Path("/dev/full").exists(), reason="needs /dev/full"),
        ),
    ],
)
def test_unexpected_error_with_broken_stderr_exits_1(
    tmp_path: Path, stderr_kind: str, debug: bool
) -> None:
    """A real broken stderr fd at the catch-all exits 1, not 120.

    The ``Error:`` line (and the debug traceback) cannot be written,
    so the boundary silences stderr: without that, the interpreter
    shutdown flush fails again and turns exit 1 into exit 120. The
    stdout sentinel proves the raising command ran.
    """
    script = (
        "from dataprune.cli import app\n"
        "def _boom(standalone_mode=False):\n"
        "    print('raising', flush=True)\n"
        "    raise RuntimeError('boom')\n"
        "app.cli = _boom\n"
        "from dataprune._entry import main\n"
        "main()\n"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT / "src"), str(ROOT)])
    env.pop("PYTHONWARNINGS", None)
    env.pop("DATAPRUNE_DEBUG", None)
    if debug:
        env["DATAPRUNE_DEBUG"] = "1"
    if stderr_kind == "pipe":
        err_read, err_write = os.pipe()
        os.close(err_read)
        stderr_target: int | socket.socket = err_write
    elif stderr_kind == "socket":
        parent, child = socket.socketpair()
        parent.close()
        stderr_target = child
    else:
        stderr_target = os.open("/dev/full", os.O_WRONLY)
    proc = subprocess.Popen(
        [sys.executable, "-c", script],
        stdout=subprocess.PIPE,
        stderr=stderr_target,
        text=True,
        cwd=tmp_path,
        env=env,
    )
    if isinstance(stderr_target, int):
        os.close(stderr_target)
    else:
        stderr_target.close()
    stdout, _stderr = proc.communicate(timeout=60)
    assert stdout == "raising\n"
    assert proc.returncode == 1


def _write_boom_plugin(plugin_dir: Path) -> None:
    """A `boomtest` adapter whose hooks raise on demand via the env."""
    package = plugin_dir / "boomtest_dp"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text(
        "import os\n"
        "\n"
        "from dataprune.adapters.duckdb_adapter import DuckDBAdapter\n"
        "\n"
        "\n"
        "class Boom(DuckDBAdapter):\n"
        "    def __init__(self, *args, **kwargs):\n"
        "        if os.environ.get('BOOMTEST_RAISE') == 'ctor':\n"
        "            raise RuntimeError('ctor boom')\n"
        "        super().__init__(*args, **kwargs)\n"
        "\n"
        "    def set_scan_context(self, context):\n"
        "        if os.environ.get('BOOMTEST_RAISE') == 'set_scan_context':\n"
        "            raise RuntimeError('tables boom')\n"
        "        if os.environ.get('BOOMTEST_RAISE') == 'exit7':\n"
        "            raise SystemExit(7)\n"
        "\n"
        "    @classmethod\n"
        "    def emit_refusal(cls, record, fmt, context=None):\n"
        "        if os.environ.get('BOOMTEST_RAISE') == 'emit_refusal':\n"
        "            raise RuntimeError('refusal boom')\n"
        "        return None\n"
        "\n"
        "    @classmethod\n"
        "    def keep_alive_tag_matcher(cls, options=None, for_removal=False):\n"
        "        def _match(stored_table, stored_column, table, column):\n"
        "            if os.environ.get('BOOMTEST_RAISE') == 'matcher':\n"
        "                raise RuntimeError('matcher boom')\n"
        "            return stored_table == table and stored_column == column\n"
        "\n"
        "        return _match\n"
        "\n"
        "    driver_extra = 'boomtest-driver'\n"
        "\n"
        "    @classmethod\n"
        "    def driver_available(cls):\n"
        "        if os.environ.get('BOOMTEST_RAISE') == 'driver':\n"
        "            raise ValueError('driver spec missing')\n"
        "        return True\n"
        "\n"
        "    @classmethod\n"
        "    def canonical_table_offline(cls, table, options=None):\n"
        "        count_path = os.environ.get('BOOMTEST_CANONICAL_COUNT')\n"
        "        if not count_path:\n"
        "            return table\n"
        "        try:\n"
        "            with open(count_path) as handle:\n"
        "                count = int(handle.read().strip() or '0')\n"
        "        except (OSError, ValueError):\n"
        "            count = 0\n"
        "        count += 1\n"
        "        with open(count_path, 'w') as handle:\n"
        "            handle.write(str(count))\n"
        "        if count >= 2:\n"
        "            raise ValueError('boom')\n"
        "        return table\n",
        encoding="utf-8",
    )
    dist_info = plugin_dir / "boomtest_dp-0.1.dist-info"
    dist_info.mkdir()
    (dist_info / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: boomtest-dp\nVersion: 0.1\n",
        encoding="utf-8",
    )
    (dist_info / "entry_points.txt").write_text(
        "[dataprune.adapters]\nboomtest = boomtest_dp:Boom\n",
        encoding="utf-8",
    )
    (dist_info / "top_level.txt").write_text("boomtest_dp\n", encoding="utf-8")


def _subprocess_env(plugin_dir: Path, **extra: str) -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(plugin_dir), str(ROOT / "src"), str(ROOT)])
    env.pop("PYTHONWARNINGS", None)
    env.pop("DATAPRUNE_DEBUG", None)
    env.update(extra)
    return env


def run_cli(env: dict[str, str], argv: list[str], cwd: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "dataprune", *argv],
        capture_output=True,
        text=True,
        cwd=cwd,
        env=env,
        timeout=120,
        check=False,
    )


def _write_quiet_scan_config(tmp_path: Path) -> None:
    """Config with no scan warnings before the scan-context hook."""
    (tmp_path / "dataprune.yml").write_text(
        "adapter: {type: boomtest}\n"
        "table: synthetic_wide_table\n"
        "critical_guard: {protected_columns: [user_id]}\n"
        "lineage_guard: {enabled: true}\n",
        encoding="utf-8",
    )


def test_scan_hook_error_is_one_line_without_debug(tmp_path: Path) -> None:
    plugin_dir = tmp_path / "plugin"
    _write_boom_plugin(plugin_dir)
    _write_quiet_scan_config(tmp_path)
    result = run_cli(
        _subprocess_env(plugin_dir, BOOMTEST_RAISE="set_scan_context"),
        ["scan", "--adapter", "boomtest", "--no-notify"],
        tmp_path,
    )
    assert result.returncode == 1, result.stderr
    assert "Traceback" not in result.stderr
    assert "tables boom" in result.stderr
    assert len(result.stderr.strip().splitlines()) == 1


def test_scan_hook_error_with_debug_stays_one_line(tmp_path: Path) -> None:
    # A handled hook error refuses in one line even in debug mode:
    # the traceback belongs to errors no command mapped.
    plugin_dir = tmp_path / "plugin"
    _write_boom_plugin(plugin_dir)
    _write_quiet_scan_config(tmp_path)
    result = run_cli(
        _subprocess_env(plugin_dir, BOOMTEST_RAISE="set_scan_context", DATAPRUNE_DEBUG="1"),
        ["scan", "--adapter", "boomtest", "--no-notify"],
        tmp_path,
    )
    assert result.returncode == 1, result.stderr
    assert "Traceback" not in result.stderr
    assert "tables boom" in result.stderr
    assert len(result.stderr.strip().splitlines()) == 1


def test_console_entry_reaches_the_same_boundary(tmp_path: Path) -> None:
    plugin_dir = tmp_path / "plugin"
    _write_boom_plugin(plugin_dir)
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from dataprune._entry import main; main()",
            "scan",
            "--adapter",
            "boomtest",
            "--no-notify",
        ],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        env=_subprocess_env(plugin_dir, BOOMTEST_RAISE="set_scan_context"),
        timeout=120,
        check=False,
    )
    assert result.returncode == 1, result.stderr
    assert "Traceback" not in result.stderr
    assert "tables boom" in result.stderr


def test_raising_adapter_constructor_is_one_line(tmp_path: Path) -> None:
    plugin_dir = tmp_path / "plugin"
    _write_boom_plugin(plugin_dir)
    result = run_cli(
        _subprocess_env(plugin_dir, BOOMTEST_RAISE="ctor"),
        ["scan", "--adapter", "boomtest", "--no-notify"],
        tmp_path,
    )
    assert result.returncode == 1, result.stderr
    assert "Traceback" not in result.stderr
    assert "Failed to instantiate adapter 'boomtest': ctor boom" in result.stderr


def _boom_store(tmp_path: Path, plugin_dir: Path) -> Path:
    """Scan once with the boomtest adapter and approve one column."""
    (tmp_path / "dataprune.yml").write_text(
        "adapter: {type: boomtest}\n"
        "table: synthetic_wide_table\n"
        "circuit_breaker:\n"
        "  enabled: true\n"
        "  max_prune_fraction: 0.5\n"
        "cleanup_list_guard:\n"
        "  enabled: true\n"
        "  columns: []\n"
        "lineage_guard:\n"
        "  enabled: false\n"
        "store:\n"
        "  path: dataprune.db\n",
        encoding="utf-8",
    )
    env = _subprocess_env(plugin_dir)
    scan = run_cli(env, ["scan", "--no-notify"], tmp_path)
    assert scan.returncode == 0, scan.stderr
    return tmp_path / "dataprune.db"


def _approve_one(tmp_path: Path, plugin_dir: Path) -> str:
    import sqlite3

    store_path = tmp_path / "dataprune.db"
    conn = sqlite3.connect(store_path)
    try:
        row = conn.execute(
            "SELECT column_name FROM recommendations ORDER BY column_name LIMIT 1"
        ).fetchone()
    finally:
        conn.close()
    assert row is not None
    column = str(row[0])
    approved = run_cli(
        _subprocess_env(plugin_dir),
        [
            "approve",
            "--adapter",
            "boomtest",
            "--table",
            "synthetic_wide_table",
            "--column",
            column,
            "--reason",
            "ok",
            "--force",
        ],
        tmp_path,
    )
    assert approved.returncode == 0, approved.stderr
    return column


def _corrupt_run_blob(store_path: Path) -> None:
    import sqlite3

    conn = sqlite3.connect(store_path)
    try:
        blob = conn.execute("SELECT record_gzip FROM scan_runs").fetchone()[0]
        raw = bytearray(blob)
        raw[12] ^= 0xFF
        conn.execute("UPDATE scan_runs SET record_gzip = ?", (bytes(raw),))
        conn.commit()
    finally:
        conn.close()


def test_emit_raising_refusal_hook_matrix(tmp_path: Path) -> None:
    plugin_dir = tmp_path / "plugin"
    _write_boom_plugin(plugin_dir)
    _boom_store(tmp_path, plugin_dir)
    _approve_one(tmp_path, plugin_dir)
    result = run_cli(
        _subprocess_env(plugin_dir, BOOMTEST_RAISE="emit_refusal"),
        ["emit", "--format", "ddl", "--acknowledge-unevaluated", "lineage", "--reason", "ok"],
        tmp_path,
    )
    assert result.returncode == 1, result.stderr
    assert "Traceback" not in result.stderr
    assert "refusal boom" in result.stderr
    assert "DROP" not in result.stdout


def test_runs_list_corrupt_row_matrix(tmp_path: Path) -> None:
    plugin_dir = tmp_path / "plugin"
    _write_boom_plugin(plugin_dir)
    store_path = _boom_store(tmp_path, plugin_dir)
    _corrupt_run_blob(store_path)
    result = run_cli(_subprocess_env(plugin_dir), ["runs", "list"], tmp_path)
    assert result.returncode == 1, result.stderr
    assert "Traceback" not in result.stderr
    assert "stored run record is corrupt" in result.stderr


def test_runs_export_corrupt_row_matrix(tmp_path: Path) -> None:
    plugin_dir = tmp_path / "plugin"
    _write_boom_plugin(plugin_dir)
    store_path = _boom_store(tmp_path, plugin_dir)
    _corrupt_run_blob(store_path)
    result = run_cli(_subprocess_env(plugin_dir), ["runs", "export"], tmp_path)
    assert result.returncode == 1, result.stderr
    assert result.stdout == ""
    assert "Traceback" not in result.stderr
    assert "stored run record is corrupt" in result.stderr


def test_evidence_corrupt_row_falls_back_to_fresh_scan(tmp_path: Path) -> None:
    plugin_dir = tmp_path / "plugin"
    _write_boom_plugin(plugin_dir)
    store_path = _boom_store(tmp_path, plugin_dir)
    _corrupt_run_blob(store_path)
    result = run_cli(
        _subprocess_env(plugin_dir),
        ["evidence", "--adapter", "boomtest", "--table", "synthetic_wide_table"],
        tmp_path,
    )
    assert result.returncode == 0, result.stderr
    assert "Traceback" not in result.stderr
    assert "running a fresh scan" in result.stderr


def test_approve_corrupt_row_matrix(tmp_path: Path) -> None:
    plugin_dir = tmp_path / "plugin"
    _write_boom_plugin(plugin_dir)
    store_path = _boom_store(tmp_path, plugin_dir)
    column = _approve_one(tmp_path, plugin_dir)
    _corrupt_run_blob(store_path)
    result = run_cli(
        _subprocess_env(plugin_dir),
        [
            "approve",
            "--adapter",
            "boomtest",
            "--table",
            "synthetic_wide_table",
            "--column",
            column,
            "--reason",
            "ok",
        ],
        tmp_path,
    )
    assert result.returncode == 1, result.stderr
    assert "Traceback" not in result.stderr
    assert "corrupt" in result.stderr


def test_list_adapters_raising_driver_probe_matrix(tmp_path: Path) -> None:
    plugin_dir = tmp_path / "plugin"
    _write_boom_plugin(plugin_dir)
    result = run_cli(
        _subprocess_env(plugin_dir, BOOMTEST_RAISE="driver"),
        ["list-adapters"],
        tmp_path,
    )
    assert result.returncode == 0, result.stderr
    assert "Traceback" not in result.stderr
    assert "boomtest" in result.stdout
    assert "boomtest-driver" in result.stdout


def test_hook_system_exit_passes_through(tmp_path: Path) -> None:
    plugin_dir = tmp_path / "plugin"
    _write_boom_plugin(plugin_dir)
    result = run_cli(
        _subprocess_env(plugin_dir, BOOMTEST_RAISE="exit7"),
        ["scan", "--adapter", "boomtest", "--no-notify"],
        tmp_path,
    )
    assert result.returncode == 7, result.stderr


def test_unmapped_corrupt_row_uses_the_boundary(tmp_path: Path) -> None:
    import sqlite3

    plugin_dir = tmp_path / "plugin"
    _write_boom_plugin(plugin_dir)
    store_path = _boom_store(tmp_path, plugin_dir)
    conn = sqlite3.connect(store_path)
    try:
        conn.execute("UPDATE scan_runs SET attempt = 'not-a-number'")
        conn.commit()
    finally:
        conn.close()
    result = run_cli(_subprocess_env(plugin_dir), ["runs", "list"], tmp_path)
    assert result.returncode == 1, result.stderr
    assert "Traceback" not in result.stderr
    assert result.stderr.strip().startswith("Error: ValueError:")

    debug = run_cli(_subprocess_env(plugin_dir, DATAPRUNE_DEBUG="1"), ["runs", "list"], tmp_path)
    assert debug.returncode == 1, debug.stderr
    assert "Traceback (most recent call last)" in debug.stderr


def test_decide_bug_inside_decide_reaches_the_boundary(tmp_path: Path) -> None:
    """A hook bug inside decide() prints the boundary's Error: line, exit 1."""
    from store_harness import SqliteStore

    plugin_dir = tmp_path / "plugin"
    _write_boom_plugin(plugin_dir)
    store_path = tmp_path / "store.db"
    store = SqliteStore(store_path)
    try:
        store.propose("boomtest", "t", "c", schema_fingerprint="fp", run_id="run1")
    finally:
        store.close()
    count_path = tmp_path / "canonical-count.txt"
    argv = [
        "approve",
        "--adapter",
        "boomtest",
        "--table",
        "t",
        "--column",
        "c",
        "--reason",
        "ok",
        "--actor",
        "amy",
        "--store",
        str(store_path),
    ]
    result = run_cli(
        _subprocess_env(plugin_dir, BOOMTEST_CANONICAL_COUNT=str(count_path)), argv, tmp_path
    )
    assert result.returncode == 1, result.stderr
    assert "Traceback" not in result.stderr
    assert result.stderr.strip() == "Error: ValueError: boom"
    assert count_path.read_text(encoding="utf-8") == "2"
    debug_count = tmp_path / "canonical-count-debug.txt"
    debug = run_cli(
        _subprocess_env(plugin_dir, BOOMTEST_CANONICAL_COUNT=str(debug_count), DATAPRUNE_DEBUG="1"),
        argv,
        tmp_path,
    )
    assert debug.returncode == 1, debug.stderr
    assert "Error: ValueError: boom" in debug.stderr
    assert "Traceback (most recent call last)" in debug.stderr


def test_config_show_non_utf8_profile_matrix(tmp_path: Path) -> None:
    plugin_dir = tmp_path / "plugin"
    _write_boom_plugin(plugin_dir)
    cfg = tmp_path / ".databrickscfg"
    cfg.write_bytes(b"[prod]\nhost = \xff\ntoken = secret-token-value\n")
    result = run_cli(
        _subprocess_env(plugin_dir, DATABRICKS_CONFIG_FILE=str(cfg)),
        ["config", "show", "--adapter", "databricks", "--adapter-option", "connection=prod"],
        tmp_path,
    )
    assert result.returncode == 2, result.stderr
    assert result.stderr == (
        f"Could not read Databricks connection profiles from {cfg}: file is not valid UTF-8\n"
    )
    assert "secret-token-value" not in result.stderr
