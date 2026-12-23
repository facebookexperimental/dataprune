# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""End-to-end output-safety harness: StrictCliRunner and subprocess runners.

Cases assert that captured output carries no raw terminal-active or
hidden character (line breaks and tabs excepted: they are output
structure). Bytes are decoded without newline translation, so a raw
carriage return cannot hide.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from outcomes import SubprocessPtyResult, SubprocessResult

from dataprune.core.text import _HIDDEN, _is_refuse_code_point


def assert_no_raw_dangerous(text: str) -> None:
    """Fail when ``text`` holds a raw terminal-active or hidden character."""
    assert "\x1b]" not in text, "raw OSC introducer"
    assert "\x1b[8m" not in text, "raw conceal SGR from data"
    for ch in text:
        if ch in ("\n", "\t"):
            continue
        assert not _is_refuse_code_point(ord(ch)), f"raw terminal-active {ord(ch):#x}"
        assert ord(ch) not in _HIDDEN, f"raw hidden {ord(ch):#x}"


def assert_no_refuse_chars(text: str) -> None:
    """Fail when ``text`` holds a raw terminal-active character.

    Hidden characters are allowed: exact payloads print them, with a
    revealed comment naming them.
    """
    for ch in text:
        if ch in ("\n", "\t"):
            continue
        assert not _is_refuse_code_point(ord(ch)), f"raw terminal-active {ord(ch):#x}"


def assert_no_markup_sequences(text: str) -> None:
    """Fail when ``text`` carries an interpreted Rich markup sequence.

    Separate from :func:`assert_no_raw_dangerous`: a markup payload is
    ordinary text, so only the terminal sequences it must never produce
    are checked here — an OSC 8 hyperlink or an SGR 8 conceal.
    """
    assert "\x1b]8;" not in text, "hyperlink sequence from markup payload"
    assert "\x1b[8m" not in text, "conceal sequence from markup payload"


def decode(data: bytes) -> str:
    """Decode captured bytes without newline translation."""
    return data.decode("utf-8", errors="surrogateescape")


def cli_captured(result) -> tuple[str, str]:
    """Stdout and stderr text from a CliRunner result, from bytes."""
    stdout = getattr(result, "stdout_bytes", None)
    stderr = getattr(result, "stderr_bytes", None)
    if stdout is None:
        stdout = result.stdout.encode("utf-8", errors="surrogateescape")
    if stderr is None:
        try:
            stderr = result.stderr.encode("utf-8", errors="surrogateescape")
        except ValueError:
            stderr = b""
    return decode(stdout), decode(stderr)


def seed_approved_store(tmp_path: Path, columns: list[str], table: str = "t") -> Path:
    """Store holding one approved column per name, from a seeded run."""
    from helpers import make_run_record, seed_run
    from store_harness import SqliteStore

    record = make_run_record(
        prunable=columns,
        table=table,
        run_id="r1",
        funnel={"discovered": len(columns), "final_prunable": len(columns)},
    )
    store_path = tmp_path / "rec.db"
    seed_run(store_path, record)
    store = SqliteStore(store_path)
    try:
        for col in columns:
            store.propose(
                "duckdb", table, col, schema_fingerprint="fp", run_id="r1", verdict="prune"
            )
            store.decide("duckdb", table, col, actor="u", action="approve", reason="ok")
    finally:
        store.close()
    return store_path


def subprocess_env(*, extra_path: list[Path] | None = None) -> dict[str, str]:
    """Environment for a ``python -m dataprune`` child.

    This checkout's ``src`` comes first on ``PYTHONPATH``, so the
    child never runs a dataprune installed in the environment.
    """
    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ)
    paths = [str(root / "src"), str(root)]
    paths.extend(str(p) for p in (extra_path or []))
    env["PYTHONPATH"] = os.pathsep.join(paths)
    env.pop("COLUMNS", None)
    return env


def run_subprocess(
    args: list[str],
    cwd: Path,
    *,
    lang_c: bool = False,
    extra_env: dict[str, str] | None = None,
    extra_path: list[Path] | None = None,
    force_color: bool = False,
) -> SubprocessResult:
    """Run ``python -m dataprune`` in a subprocess, capturing bytes."""
    env = subprocess_env(extra_path=extra_path)
    if lang_c:
        env["LANG"] = "C"
        env["LC_ALL"] = "C"
    if force_color:
        env["FORCE_COLOR"] = "1"
        env["TERM"] = "xterm-256color"
    env.update(extra_env or {})
    completed = subprocess.run(
        [sys.executable, "-m", "dataprune", *args],
        cwd=cwd,
        env=env,
        capture_output=True,
        timeout=60,
    )
    return SubprocessResult(
        completed.returncode, decode(completed.stdout), decode(completed.stderr)
    )


def run_subprocess_pty(
    args: list[str],
    cwd: Path,
    *,
    extra_env: dict[str, str] | None = None,
    extra_path: list[Path] | None = None,
) -> SubprocessPtyResult:
    """Run ``python -m dataprune`` attached to a pseudo-terminal.

    Rich renders hyperlinks and conceal styles only on a terminal, so
    markup-payload cases run here; stdout and stderr merge, as on a
    terminal.
    """
    import pty

    env = subprocess_env(extra_path=extra_path)
    env["TERM"] = "xterm-256color"
    env.update(extra_env or {})
    master, slave = pty.openpty()
    proc = subprocess.Popen(
        [sys.executable, "-m", "dataprune", *args],
        cwd=cwd,
        env=env,
        stdin=slave,
        stdout=slave,
        stderr=slave,
        close_fds=True,
    )
    os.close(slave)
    data = b""
    try:
        while True:
            chunk = os.read(master, 65536)
            if not chunk:
                break
            data += chunk
    except OSError:
        pass
    proc.wait(timeout=60)
    os.close(master)
    return SubprocessPtyResult(proc.returncode, decode(data))


def hostile_env(
    table: str,
    column: str,
    *,
    relation: str | None = None,
    mode: str | None = None,
) -> dict[str, str]:
    """Environment driving the fixture plugin adapter's names and mode."""
    env = {"HOSTILE_TABLE": table, "HOSTILE_COLUMN": column}
    if relation is not None:
        env["HOSTILE_RELATION"] = relation
    if mode is not None:
        env["HOSTILE_MODE"] = mode
    return env


def write_plugin_dist_info(base: Path) -> Path:
    """Directory holding the fixture adapter plus its dist-info entry point.

    The returned directory goes on ``PYTHONPATH`` so a subprocess
    discovers the ``hostile`` adapter exactly as a real plugin would.
    """
    import shutil

    base.mkdir(parents=True, exist_ok=True)
    module = Path(__file__).resolve().parent / "hostile_scan_adapter.py"
    shutil.copy(module, base / "hostile_scan_adapter.py")
    dist_info = base / "hostile_scan_adapter-0.1.dist-info"
    dist_info.mkdir(parents=True, exist_ok=True)
    (dist_info / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: hostile-scan-adapter\nVersion: 0.1\n",
        encoding="utf-8",
    )
    (dist_info / "entry_points.txt").write_text(
        "[dataprune.adapters]\nhostile = hostile_scan_adapter:HostileAdapter\n",
        encoding="utf-8",
    )
    return base


def write_import_plugin_dist_info(base: Path) -> Path:
    """Directory holding the import-time plugin adapter plus its dist-info entry point."""
    import shutil

    base.mkdir(parents=True, exist_ok=True)
    module = Path(__file__).resolve().parent / "hostile_import_adapter.py"
    shutil.copy(module, base / "hostile_import_adapter.py")
    dist_info = base / "hostile_import_adapter-0.1.dist-info"
    dist_info.mkdir(parents=True, exist_ok=True)
    (dist_info / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: hostile-import-adapter\nVersion: 0.1\n",
        encoding="utf-8",
    )
    (dist_info / "entry_points.txt").write_text(
        "[dataprune.adapters]\nhostile_import = hostile_import_adapter:HostileImportAdapter\n",
        encoding="utf-8",
    )
    return base


def write_scan_config(tmp_path: Path, *, adapter: str = "hostile") -> Path:
    """Config selecting the fixture plugin adapter.

    The prune fraction allows the single fixture column through:
    the harness asserts on the report, not on the breaker.
    """
    path = tmp_path / "cfg.yml"
    path.write_text(
        f"adapter: {{type: {adapter}}}\ncircuit_breaker: {{max_prune_fraction: 1.0}}\n",
        encoding="utf-8",
    )
    return path
