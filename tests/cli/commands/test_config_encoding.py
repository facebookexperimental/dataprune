# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Config files decode as UTF-8 whatever the locale says.

The CLI runs in a subprocess under the C locale, where the
locale encoding is ASCII: a UTF-8 config naming a non-ASCII
protected column must still load with the name intact, and a
config that is not valid UTF-8 must fail as a parse failure.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import dataprune


def _run_config_show(tmp_path: Path, config: Path) -> tuple[int, str]:
    """Run config show in a subprocess; return (exit code, combined output)."""
    src_root = Path(dataprune.__file__).resolve().parent.parent
    pythonpath = str(src_root)
    if os.environ.get("PYTHONPATH"):
        pythonpath = pythonpath + os.pathsep + os.environ["PYTHONPATH"]
    env = {
        **os.environ,
        "LC_ALL": "C",
        "LANG": "C",
        "PYTHONUTF8": "0",
        # C-locale coercion to C.UTF-8 would mask locale decoding;
        # stdio stays UTF-8 so the printed name stays readable
        # while the file locale remains C.
        "PYTHONCOERCECLOCALE": "0",
        "PYTHONIOENCODING": "utf-8",
        "COLUMNS": "200",
        "PYTHONPATH": pythonpath,
    }
    proc = subprocess.run(
        [sys.executable, "-m", "dataprune", "config", "show", "--config", str(config)],
        capture_output=True,
        cwd=tmp_path,
        env=env,
        timeout=120,
        check=False,
    )
    return proc.returncode, proc.stdout.decode("utf-8") + proc.stderr.decode("utf-8")


def test_config_show_reads_utf8_config_under_c_locale(tmp_path: Path) -> None:
    """A non-ASCII protected column survives a C-locale config load."""
    config = tmp_path / "dataprune.yml"
    config.write_text(
        "adapter:\n"
        "  type: duckdb\n"
        "tables:\n"
        "  - name: t1\n"
        "critical_guard:\n"
        "  protected_columns:\n"
        "    - prénom\n",
        encoding="utf-8",
    )
    returncode, out = _run_config_show(tmp_path, config)
    assert returncode == 0, out
    # config show renders the value JSON-escaped: é as \u00e9.
    assert "pr\\u00e9nom" in out
    # A locale misdecode of the UTF-8 bytes reads as Ã© instead.
    assert "pr\\u00c3\\u00a9nom" not in out


def test_config_show_refuses_non_utf8_config_under_c_locale(tmp_path: Path) -> None:
    """Bytes that are not UTF-8 fail as a config parse failure, cleanly."""
    config = tmp_path / "dataprune.yml"
    config.write_bytes(
        b"adapter:\n  type: duckdb\ntables:\n  - name: t1\n"
        b"critical_guard:\n  protected_columns: [\xff]\n"
    )
    returncode, out = _run_config_show(tmp_path, config)
    assert returncode == 2, out
    assert "could not be parsed" in out
    assert "Traceback" not in out
