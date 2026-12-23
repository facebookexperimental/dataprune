# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""The CI store-seeding script seeds a store emit gates on."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from helpers import TESTS_DIR

REPO_ROOT = TESTS_DIR.parent


def test_ci_seed_store_seeds_approved_column(tmp_path: Path, monkeypatch, cli_runner):
    monkeypatch.chdir(tmp_path)
    store = tmp_path / "seed.db"
    # The public-artifact job runs this step after cd "$RUNNER_TEMP",
    # so the CI spelling resolves the script through $GITHUB_WORKSPACE,
    # never through a path relative to the working directory: from a
    # directory outside the checkout, the relative path does not exist.
    assert not (tmp_path / "scripts" / "ci_seed_store.py").exists()
    env = dict(os.environ)
    env["GITHUB_WORKSPACE"] = str(REPO_ROOT)
    script = Path(env["GITHUB_WORKSPACE"]) / "scripts" / "ci_seed_store.py"
    src = str(REPO_ROOT / "src")
    env["PYTHONPATH"] = src + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.run(
        [sys.executable, str(script), str(store)],
        capture_output=True,
        text=True,
        env=env,
        cwd=tmp_path,
    )
    assert proc.returncode == 0, proc.stderr
    assert store.exists()

    from dataprune.cli.app import cli

    result = cli_runner.invoke(
        cli,
        ["emit", "--format", "ddl", "--dialect", "duckdb", "--store", str(store)],
    )
    assert result.exit_code == 0, result.stdout
    assert "DROP COLUMN" in result.stdout
    assert '"Client Org/Team"' in result.stdout
