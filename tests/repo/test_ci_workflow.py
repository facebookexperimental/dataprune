# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""CI workflow triggers: stacked PRs need CI on pull requests to any branch."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from helpers import TESTS_DIR

REPO = TESTS_DIR.parent


def _pull_request_trigger(doc: dict) -> tuple[bool, object]:
    """(present, config) for the pull_request trigger; bare means unrestricted."""
    on = doc.get("on", doc.get(True))
    if isinstance(on, dict) and "pull_request" in on:
        return True, on["pull_request"]
    if isinstance(on, list) and "pull_request" in on:
        return True, {}
    return False, None


def _assert_no_branch_restriction(path: Path) -> None:
    doc = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    present, trigger = _pull_request_trigger(doc)
    assert present, f"{path.name} has no pull_request trigger"
    if isinstance(trigger, dict):
        assert "branches" not in trigger, (
            f"{path.name} restricts pull_request to branches: {trigger['branches']}"
        )
        assert "branches-ignore" not in trigger, (
            f"{path.name} restricts pull_request with branches-ignore: {trigger['branches-ignore']}"
        )


def test_ci_runs_on_pull_requests_to_any_branch():
    path = REPO / ".github" / "workflows" / "ci.yml"
    _assert_no_branch_restriction(path)
    doc = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    on = doc.get("on", doc.get(True)) or {}
    push = on.get("push") or {}
    assert push.get("branches") == ["main", "master"]
    assert "workflow_dispatch" in on


def test_concurrency_never_cancels_non_pr_runs():
    """Non-PR runs get a unique concurrency group; only PR runs cancel.

    cancel-in-progress cancelled 25 of 92 main-push runs (27%) — their
    jobs had started and were cancelled by a higher-priority waiting
    request. With one group per ref, GitHub would still replace a
    pending run when a newer one queues even with cancel-in-progress:
    false, so the group below is per-ref for pull_request (a newer push
    still cancels its superseded PR run) and per-run (run_id) for
    everything else, so main/master pushes are never cancelled.
    """
    path = REPO / ".github" / "workflows" / "ci.yml"
    doc = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    concurrency = doc["concurrency"]
    assert concurrency["group"] == (
        "${{ github.workflow }}-"
        "${{ github.event_name == 'pull_request' && github.ref || github.run_id }}"
    )
    assert concurrency["cancel-in-progress"] == "${{ github.event_name == 'pull_request' }}"


def _ci_jobs() -> dict:
    path = REPO / ".github" / "workflows" / "ci.yml"
    doc = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return doc["jobs"]


def test_every_job_has_timeout():
    """A hung job must fail fast instead of burning runner minutes."""
    for name, job in _ci_jobs().items():
        timeout = job.get("timeout-minutes")
        assert isinstance(timeout, (int, float)) and timeout > 0, (
            f"{name} has no positive timeout-minutes"
        )


def _runs_suite(job: dict) -> bool:
    """True when a job's steps run the test suite, directly or through poe.

    The suite runs as ``pytest`` in the test jobs and as ``poe check``
    (and the other poe tasks that run the suite) wherever a job
    delegates to poe, so both spellings mark a suite job.
    """
    markers = ("pytest", "poe check", "poe test", "poe test-cov", "poe ci")
    return any(
        marker in str(step.get("run", "")) for step in job.get("steps", []) for marker in markers
    )


def test_test_job_timeouts_cover_measured_runtimes():
    """Jobs running the test suite declare a timeout of at least 30 minutes.

    The full suite with coverage takes most of a 20-minute budget on
    a slow run, so a timeout at that level cancels runs that are
    merely slow. The timeouts were set at roughly twice each job's
    measured p95 runtime; this test guards only the floor, so
    retuning a timeout does not need a test edit.
    """
    jobs = _ci_jobs()
    suite_jobs = {name for name, job in jobs.items() if _runs_suite(job)}
    assert suite_jobs == {
        "test",
        "test-adapter-extras",
        "test-lowest",
        "test-root",
        "test-moved-clock",
    }, suite_jobs
    for name in suite_jobs:
        timeout = jobs[name].get("timeout-minutes")
        assert isinstance(timeout, (int, float)) and timeout >= 30, (name, timeout)


def test_aggregator_depends_on_every_job():
    """CI Success must fail when any required job fails or is cancelled."""
    jobs = _ci_jobs()
    agg = jobs["ci-success"]
    needs = agg["needs"]
    workers = [name for name in jobs if name != "ci-success"]
    assert sorted(needs) == sorted(workers)
    # A skipped aggregator reports success to a required check, so it must
    # run even when a dependency failed or was cancelled.
    assert str(agg.get("if", "")).replace(" ", "") in ("${{always()}}", "always()")
    script = "\n".join(step.get("run", "") for step in agg["steps"])
    for name in needs:
        ref = rf"needs(?:\.{re.escape(name)}|\[['\"]{re.escape(name)}['\"]\])\.result"
        result = rf"\"\$\{{\{{\s*{ref}\s*\}}\}}\""
        assert re.search(rf"{result}\s*!=\s*\"success\"", script), (
            f"aggregator never checks {name} != success"
        )
    # No skip is accepted: every job must report success.
    assert "skipped" not in script, script
    assert "skipped" not in str(agg.get("steps")), agg["steps"]


def test_least_privilege_permissions_and_checkouts():
    """Token is contents:read; checkouts never persist credentials."""
    path = REPO / ".github" / "workflows" / "ci.yml"
    doc = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    assert doc["permissions"] == {"contents": "read"}
    checkouts = 0
    for name, job in doc["jobs"].items():
        perms = job.get("permissions")
        if perms is not None:
            assert set(perms) <= {"contents"} and perms["contents"] == "read", (
                f"{name} escalates permissions: {perms}"
            )
        for step in job.get("steps", []):
            if str(step.get("uses", "")).startswith("actions/checkout@"):
                checkouts += 1
                assert step["with"]["persist-credentials"] is False, name
    # One checkout per job: lint, typecheck, test, test-adapter-extras,
    # test-lowest, test-root, test-moved-clock, pre-commit,
    # public-artifact, docs.
    # (ci-success has no checkout step.)
    assert checkouts == 10


def _yaml_strings(node):
    """Every string scalar in a parsed YAML document (keys and values)."""
    if isinstance(node, str):
        yield node
    elif isinstance(node, dict):
        for key, value in node.items():
            yield from _yaml_strings(key)
            yield from _yaml_strings(value)
    elif isinstance(node, list):
        for item in node:
            yield from _yaml_strings(item)


def test_no_workflow_uses_ubuntu_latest():
    """Runners are pinned: ubuntu-latest moves silently (it already dropped
    Python 3.10 from the toolcache when it moved to 24.04). Scans every string
    in every workflow, so list, matrix and expression forms are caught too;
    comments are not scanned."""
    workflows = REPO / ".github" / "workflows"
    files = sorted(workflows.glob("*.yml")) + sorted(workflows.glob("*.yaml"))
    assert files
    for path in files:
        doc = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        hits = [s for s in _yaml_strings(doc) if "ubuntu-latest" in s.lower()]
        assert not hits, f"{path.name} uses ubuntu-latest: {hits}"


def test_core_only_step_asserts_exactly_four_builtins():
    """The core-only step asserts list-adapters shows exactly the four built-ins.

    The assertion is the exact line from ci.yml, executed under `sh -e`
    and `bash -e`: it passes for exactly the four built-ins (including
    a wrapped row, as the real output wraps) and fails when an adapter
    is added or missing.
    """
    raw = (REPO / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    lines = [line.strip() for line in raw.splitlines() if "names ==" in line]
    assert len(lines) == 1, f"expected one exact-built-ins assertion line, got {lines}"
    snippet = lines[0]
    assert snippet.startswith("printf ") and "python -c" in snippet, snippet
    # Run the snippet with this interpreter: bare `python` exits 127
    # where only `python3` or a non-activated venv is on PATH.
    snippet = snippet.replace("python -c", f"{sys.executable} -c", 1)
    four = (
        "Available adapters (core API v1):\n"
        "  - duckdb: dataprune.adapters.duckdb_adapter.DuckDBAdapter (api v1)\n"
        "  - dbt: dataprune.adapters.dbt_adapter.DbtAdapter (api v1)\n"
        "  - snowflake: dataprune.adapters.snowflake.SnowflakeAdapter (api v1) (driver\n"
        'not installed: pip install -e ".[snowflake]" from your DataPrune checkout)\n'
        "  - databricks: dataprune.adapters.databricks.DatabricksAdapter (api v1) (driver\n"
        'not installed: pip install -e ".[databricks]" from your DataPrune checkout)\n'
    )
    cases = [
        (four, 0),
        (four + "  - examplewh: examplewh.Adapter (api v1)\n", 1),
        (four.replace("  - dbt: dataprune.adapters.dbt_adapter.DbtAdapter (api v1)\n", ""), 1),
        ("", 1),
    ]
    for shell in ("sh", "bash"):
        for adapters, want in cases:
            env = {**os.environ, "adapters": adapters}
            result = subprocess.run(
                [shell, "-e", "-c", snippet],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            assert result.returncode == want, (
                f"{shell} with adapters={adapters!r}: got {result.returncode}, want {want}"
            )


def test_adapter_extras_job_installs_and_proves_drivers():
    """The extras job installs every adapter-driver extra and proves it.

    The importorskip driver tests skip instead of failing when a driver
    is missing, so a renamed extra or a broken install would leave the
    job green. The job must install the extras and then prove the
    drivers import and no adapter reports a missing driver.
    """
    import tomllib

    with (REPO / "pyproject.toml").open("rb") as handle:
        extras = tomllib.load(handle)["project"]["optional-dependencies"]
    for name in ("snowflake", "databricks"):
        assert extras[name], f"pyproject has an empty {name} extra"
    jobs = _ci_jobs()
    job = jobs["test-adapter-extras"]
    install = "\n".join(
        step.get("run", "") for step in job["steps"] if step.get("name") == "Install dependencies"
    )
    for name in ("snowflake", "databricks"):
        assert name in install, f"extras job does not install [{name}]"
    proof = "\n".join(
        step.get("run", "")
        for step in job["steps"]
        if step.get("name") == "Prove adapter drivers are installed"
    )
    assert "import databricks.sql, databricks.sdk, snowflake.connector" in proof
    assert 'grep -q "driver not installed"' in proof


def test_typecheck_extras_leg_installs_adapter_extras():
    """One typecheck leg installs the adapter extras through constraints.

    The dev-only legs check the package against the 3.11 floor, but
    missing driver imports read as placeholders there, so a driver
    API change would type-check clean. The extras leg installs the
    adapter and notify extras so the adapter code is checked
    against the installed driver types. It runs on 3.11 only: on
    3.12 the Databricks extra resolves NumPy stubs using 3.12
    grammar that the 3.11 mypy target cannot parse.
    """
    import tomllib

    with (REPO / "pyproject.toml").open("rb") as handle:
        declared = tomllib.load(handle)["project"]["optional-dependencies"]
    jobs = _ci_jobs()
    job = jobs["typecheck"]
    include = job["strategy"]["matrix"]["include"]
    dev_legs = [entry for entry in include if entry["install-extras"] == "dev"]
    assert sorted(entry["python-version"] for entry in dev_legs) == ["3.11", "3.12"], include
    assert all(entry["leg-label"] == "" for entry in dev_legs), include
    extras_legs = [entry for entry in include if "snowflake" in entry["install-extras"]]
    assert len(extras_legs) == 1, include
    (extras_leg,) = extras_legs
    installed = set(extras_leg["install-extras"].split(","))
    assert installed == {"dev", "snowflake", "databricks", "dbt", "notify"}, extras_leg
    for name in installed:
        assert name in declared, f"pyproject declares no {name} extra"
    assert extras_leg["python-version"] == "3.11", extras_leg
    assert "extras" in extras_leg["leg-label"], extras_leg
    assert "${{ matrix.leg-label }}" in job["name"], job["name"]
    install = "\n".join(
        step.get("run", "") for step in job["steps"] if step.get("name") == "Install dependencies"
    )
    assert "pip install -c constraints/dev.txt -e" in install, install
    assert "${{ matrix.install-extras }}" in install, install
    mypy = "\n".join(step.get("run", "") for step in job["steps"] if step.get("name") == "Mypy")
    assert "mypy src/dataprune scripts --ignore-missing-imports --show-error-codes" in mypy, mypy
    assert "typecheck" in jobs["ci-success"]["needs"], jobs["ci-success"]["needs"]


def test_all_actions_sha_pinned():
    """Every action is pinned by full commit SHA with a # vX.Y comment."""
    path = REPO / ".github" / "workflows" / "ci.yml"
    raw = path.read_text(encoding="utf-8")
    uses = re.findall(r"uses:\s*(\S+)", raw)
    assert uses
    for ref in uses:
        assert re.fullmatch(r"[^@\s]+@[0-9a-f]{40}", ref), ref
    comments = re.findall(r"@[0-9a-f]{40} # v\d", raw)
    assert len(comments) == len(uses)


def test_matrix_matches_supported_versions():
    """The test matrix, the classifiers, and the README list the same versions.

    A version added to one list and missed in another would ship a
    version CI never tests, or test a version the package does not
    claim to support.
    """
    import tomllib

    with (REPO / "pyproject.toml").open("rb") as handle:
        classifiers = tomllib.load(handle)["project"]["classifiers"]
    prefix = "Programming Language :: Python :: 3."
    versions = [c[len(prefix) :] for c in classifiers if c.startswith(prefix)]
    assert versions, "no versioned Python classifiers in pyproject.toml"
    jobs = _ci_jobs()
    matrix = jobs["test"]["strategy"]["matrix"]["python-version"]
    assert matrix == [f"3.{v}" for v in versions], (matrix, versions)
    lines = [
        line
        for line in (REPO / "README.md").read_text(encoding="utf-8").splitlines()
        if "`test` matrix (" in line
    ]
    assert len(lines) == 1, f"expected one README test-matrix line, got {lines}"
    listed = re.search(r"\(([^)]*)\)", lines[0])
    assert listed is not None, lines[0]
    assert [item.strip() for item in listed.group(1).split(",")] == matrix, lines[0]


def test_lowest_direct_job_pins_uv():
    """The lowest-direct job pins uv, so the resolver is reproducible."""
    job = _ci_jobs()["test-lowest"]
    script = "\n".join(step.get("run", "") for step in job["steps"])
    match = re.search(r"pip install uv==(\d+\.\d+\.\d+)", script)
    assert match is not None, script
    assert "uv pip install --python .venv/bin/python --resolution lowest-direct" in script


def test_public_artifact_seed_step_uses_workspace_path():
    """The seed step runs after cd $RUNNER_TEMP, so it must resolve the script via $GITHUB_WORKSPACE."""
    job = _ci_jobs()["public-artifact"]
    script = "\n".join(step.get("run", "") for step in job["steps"])
    assert 'python "$GITHUB_WORKSPACE/scripts/ci_seed_store.py"' in script, script
    assert "python scripts/ci_seed_store.py" not in script, script


def test_root_job_runs_the_suite_in_a_user_namespace():
    """The root job is the dev suite under unshare -r, not a second plain run.

    Root bypasses file permission bits, so only a suite that really
    runs as root proves the permission tests skip there. The install
    steps match the test job's, so the user is the one difference.
    """
    jobs = _ci_jobs()
    job = jobs["test-root"]
    assert job["runs-on"] == "ubuntu-24.04"
    setup = [step for step in job["steps"] if step.get("name", "").startswith("Set up Python")]
    assert [step["with"]["python-version"] for step in setup] == ["3.12"]
    installs = {
        name: [
            step.get("run", "")
            for step in jobs[name]["steps"]
            if step.get("name") == "Install dependencies"
        ]
        for name in ("test", "test-root")
    }
    assert installs["test-root"] == installs["test"]
    runs = [
        step.get("run", "")
        for step in job["steps"]
        if step.get("name") == "Run pytest as user-namespace root"
    ]
    assert len(runs) == 1, job["steps"]
    assert runs[0].strip().splitlines()[-1] == "unshare -r pytest tests/ -n 4 -v --tb=short"


def test_moved_clock_job_shifts_only_the_wall_clock():
    """The suite runs five and thirty years out, weekly and on gated PRs.

    The job carries no condition of its own: a skipped job would fail
    the strict aggregator, so a gate step decides whether the suite
    runs, from the event and the pull request diff. Only the wall
    clock moves, because sleeps and timeouts measure elapsed time,
    and the repository checks stay out, because their near-future
    window is defined against the real current date. The job builds
    the pinned package's own vendored source without its
    condition-wait wrappers, and asserts the export set, so a
    version bump that adds a wrapper fails until it is reviewed.
    """
    path = REPO / ".github" / "workflows" / "ci.yml"
    doc = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    on = doc.get("on", doc.get(True)) or {}
    assert on["schedule"] == [{"cron": "17 5 * * 1"}], on
    job = doc["jobs"]["test-moved-clock"]
    assert "if" not in job, job
    assert job["strategy"]["matrix"]["years"] == [5, 30], job
    assert job["runs-on"] == "ubuntu-24.04"
    steps = job["steps"]
    assert steps[0]["with"]["fetch-depth"] == 0, steps[0]
    by_name = {step.get("name"): step for step in steps}
    gate = by_name["Decide whether the moved clock runs"]
    assert gate["id"] == "gate"
    assert gate["env"] == {
        "EVENT_NAME": "${{ github.event_name }}",
        "BASE_SHA": "${{ github.event.pull_request.base.sha }}",
        "HEAD_SHA": "${{ github.event.pull_request.head.sha }}",
    }, gate
    for fragment in (
        '"$EVENT_NAME" = "schedule"',
        '"$EVENT_NAME" = "pull_request"',
        'git diff --name-only "$BASE_SHA...$HEAD_SHA" -- tests/ src/ constraints/ pyproject.toml)"',
        'echo "run-suite=$run_suite" >> "$GITHUB_OUTPUT"',
    ):
        assert fragment in gate["run"], gate["run"]
    # Everything after the gate runs only when the gate said so, so a
    # push and a pull request outside the gated paths end it green.
    for step in steps[2:]:
        assert step["if"] == "steps.gate.outputs.run-suite == 'true'", step
    assert by_name["Set up Python 3.12"]["with"]["python-version"] == "3.12"
    install = by_name["Install dependencies"]["run"]
    assert "python -m pip install -c constraints/dev.txt pip" in install
    assert 'pip install -c constraints/dev.txt -e ".[dev]"' in install
    library = by_name["Install libfaketime"]
    assert library["id"] == "libfaketime"
    install_script = library["run"]
    assert "pip install -c constraints/dev.txt libfaketime" in install_script
    assert "libfaketime.__file__" in install_script
    # The build: the pinned package's own vendored source, compiled
    # without its condition-wait wrappers. The bundled library is
    # never preloaded: those wrappers read the environment inside
    # every thread's timed wait.
    assert '"vendor/libfaketime/src"' in install_script, install_script
    assert 'cp -r "$src" "$work"' in install_script, install_script
    assert (
        'make -C "$work" libfaketime.so.1 '
        'FAKETIME_COMPILE_CFLAGS="-UFAKE_PTHREAD -UFAKE_STAT -UFAKE_UTIME -UFAKE_SLEEP"'
        in install_script
    ), install_script
    assert "vendor/libfaketime/src/libfaketime.so.1" not in install_script, install_script
    assert 'nm -D --defined-only "$library"' in install_script, install_script
    assert "pthread_cond_" in install_script, install_script
    assert "awk '$2 == \"T\" {print $3}'" in install_script, install_script
    assert 'diff -u "$expected" "$actual"' in install_script, install_script
    for symbol in (
        "__clock_gettime",
        "clock_gettime",
        "read_config_file",
        "timespec_get",
        "timer_settime@@GLIBC_2.3.3",
    ):
        assert symbol in install_script, install_script
    assert "pthread_cond_timedwait" not in install_script, install_script
    assert "needs_forced_monotonic_fix" not in install_script, install_script
    assert 'library="$work/libfaketime.so.1"' in install_script, install_script
    assert 'echo "library=$library" >> "$GITHUB_OUTPUT"' in install_script
    constraints = (REPO / "constraints" / "dev.txt").read_text(encoding="utf-8")
    assert re.search(r"(?m)^libfaketime==[0-9.]+$", constraints), constraints
    run = by_name["Run pytest with the clock moved"]
    assert run["env"] == {
        "FAKETIME": "+${{ matrix.years }}y",
        # Never expires in a run, so the one remaining getenv, on
        # cache expiry, never runs in a non-main thread.
        "FAKETIME_CACHE_DURATION": "1000000000",
        "FAKETIME_DONT_FAKE_MONOTONIC": "1",
        "LIBFAKETIME": "${{ steps.libfaketime.outputs.library }}",
    }, run
    assert 'export LD_PRELOAD="$LIBFAKETIME"' in run["run"]
    assert "Moved clock:" in run["run"]
    assert "pytest tests/ --ignore=tests/repo -n 4" in run["run"], run["run"]
    assert "test-moved-clock" in doc["jobs"]["ci-success"]["needs"]


@pytest.mark.skipif(
    shutil.which("git") is None or shutil.which("bash") is None,
    reason="git or bash binary not available",
)
def test_moved_clock_gate_runs_on_the_schedule_and_gated_pull_requests(tmp_path):
    """The gate script runs the suite weekly and on a gated pull request.

    Package code can add a date that lapses, and dependency pins or
    project configuration can change how dates are handled, so a pull
    request changing only tests/, src/, constraints/, or
    pyproject.toml runs the suite. A pull request changing only
    README.md or docs/ skips it. The schedule always runs it, and
    every other event skips it, whatever the diff holds.
    """
    steps = _ci_jobs()["test-moved-clock"]["steps"]
    gate = {step.get("name"): step for step in steps}["Decide whether the moved clock runs"]
    repo = tmp_path / "repo"
    repo.mkdir()
    env = {"GIT_CONFIG_NOSYSTEM": "1", "HOME": str(tmp_path), "PATH": os.environ["PATH"]}

    def git(*args: str) -> str:
        result = subprocess.run(
            [
                "git",
                "-C",
                str(repo),
                "-c",
                "user.name=Test",
                "-c",
                "user.email=test@example.invalid",
                *args,
            ],
            env=env,
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
        assert result.returncode == 0, (args, result.stdout, result.stderr)
        return result.stdout.strip()

    files = (
        "tests/test_sample.py",
        "src/dataprune/example.py",
        "constraints/dev.txt",
        "pyproject.toml",
        "README.md",
        "docs/guide.md",
    )
    for relative in files:
        target = repo / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("one\n", encoding="utf-8")
    git("init", "-q")
    git("add", ".")
    git("commit", "-q", "-m", "base")
    base = git("rev-parse", "HEAD")
    # One head per file, each changing that file alone against base.
    heads = {}
    for relative in files:
        git("checkout", "-q", base)
        (repo / relative).write_text("two\n", encoding="utf-8")
        git("add", ".")
        git("commit", "-q", "-m", relative)
        heads[relative] = git("rev-parse", "HEAD")
    cases = [
        ("tests", "pull_request", heads["tests/test_sample.py"], "true"),
        ("src", "pull_request", heads["src/dataprune/example.py"], "true"),
        ("constraints", "pull_request", heads["constraints/dev.txt"], "true"),
        ("pyproject", "pull_request", heads["pyproject.toml"], "true"),
        ("readme", "pull_request", heads["README.md"], "false"),
        ("docs-only", "pull_request", heads["docs/guide.md"], "false"),
        ("schedule", "schedule", "", "true"),
        ("schedule-docs-only", "schedule", heads["docs/guide.md"], "true"),
        ("workflow_dispatch", "workflow_dispatch", "", "false"),
        ("push", "push", "", "false"),
        ("push-src", "push", heads["src/dataprune/example.py"], "false"),
    ]
    seen = {}
    for label, event, case_head, _want in cases:
        output = tmp_path / f"github-output-{label}"
        result = subprocess.run(
            ["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", gate["run"]],
            cwd=repo,
            env={
                **env,
                "EVENT_NAME": event,
                "BASE_SHA": base if case_head else "",
                "HEAD_SHA": case_head,
                "GITHUB_OUTPUT": str(output),
            },
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
        assert result.returncode == 0, (label, result.stdout, result.stderr)
        seen[label] = output.read_text(encoding="utf-8")
    assert seen == {label: f"run-suite={want}\n" for label, _, _, want in cases}
