# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Every CI check is covered by poe ci, except listed exclusions.

Coverage is exact-command matching: a CI run line must equal a poe ci
step after removing output-only differences. Tool-name matching would
miss a narrowed scope, and substring matching would skip real commands.
"""

import copy
import re
import shlex
import tomllib

import pytest
import yaml
from helpers import TESTS_DIR

REPO_ROOT = TESTS_DIR.parent

# Steps whose run lines are deliberately not covered by poe ci.
_NEEDS_RESULT_EXPR = re.compile(r"\$\{\{\s*needs(?:\.[\w-]+|\['[^']+'\]|\"[^\"]+\")\.result\s*\}\}")
_ALWAYS_EXPR = re.compile(r"\$\{\{\s*always\(\)\s*\}\}")
# First words of the shell fragments an aggregator may run: control flow,
# echo/exit scaffolding, and test brackets. Any other first word is a
# command, so the job is not an aggregator.
_AGGREGATOR_FIRST_WORDS = frozenset(
    {
        "if",
        "then",
        "else",
        "elif",
        "fi",
        "for",
        "do",
        "done",
        "while",
        "until",
        "case",
        "esac",
        "in",
        "select",
        "echo",
        "exit",
        "test",
        "true",
        "false",
        "set",
        "break",
        "continue",
        "[",
        "[[",
        "]",
        "]]",
        "(",
        ")",
        "{",
        "}",
        "!",
    }
)
EXCLUDED_STEPS = {
    # Negative control: contaminates wheels to prove the guard rejects.
    "Prove each guard mechanism rejects on its own",
    # Runs in a fresh venv; poe ci does not run the installed-wheel checks.
    "Install core-only wheel in a fresh venv",
    # Needs the adapter-driver extras installed; poe ci runs without them.
    "Prove adapter drivers are installed",
    # Linux user namespaces only, and it lifts a runner sysctl first;
    # poe ci also runs on macOS, where unshare does not exist.
    "Run pytest as user-namespace root",
    # Reads the CI event and the pull request diff; poe ci has neither.
    "Decide whether the moved clock runs",
    # Needs libfaketime and a deliberately shifted wall clock, so it
    # stays out of the developer gate; CONTRIBUTING gives the command.
    "Run pytest with the clock moved",
}

# Steps that provision an environment poe ci cannot cover: poe ci
# runs in the developer's venv, so it cannot install a second
# lowest-direct environment or resolve a job output for a later step.
# Only the provisioning step is excluded.
EXCLUDED_SETUP_STEPS = {
    "Install lowest-direct dependencies",
    "Install libfaketime",
}

# Output-only differences between the CI spelling and the poe spelling.
_OUTPUT_ONLY_FLAGS = (" --output-format=github", " --cov-report=xml", " --cov-report=html")
_PRINT_TAIL = re.compile(r";\s*print\([^)]*\)")
_SCAFFOLD_WORDS = {
    "echo",
    "fi",
    "else",
    "then",
    "for",
    "do",
    "done",
    "exit",
    "sleep",
    "break",
    "set",
}
_ASSIGNMENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
_GH_EXPR = re.compile(r"\$\{\{.*?\}\}")


def _normalize(cmd: str) -> str:
    text = cmd
    for flag in _OUTPUT_ONLY_FLAGS:
        text = text.replace(flag, "")
    text = _PRINT_TAIL.sub("", text)
    return " ".join(text.split())


def _load_tasks():
    with (REPO_ROOT / "pyproject.toml").open("rb") as handle:
        return tomllib.load(handle)["tool"]["poe"]["tasks"]


def _expand(tasks, value, seen=frozenset()):
    if isinstance(value, str):
        if value in tasks and value not in seen:
            return _expand(tasks, tasks[value], seen | {value})
        return [value]
    if isinstance(value, list):
        steps = []
        for item in value:
            steps.extend(_expand(tasks, item, seen))
        return steps
    if isinstance(value, dict):
        if "cmd" in value:
            return [value["cmd"]]
        if "sequence" in value:
            return _expand(tasks, value["sequence"], seen)
        if "shell" in value:
            joined = re.sub(r"(?m)^(?!\s*#)(.*)\\\n", r"\1 ", str(value["shell"]))
            return [
                line.strip()
                for line in joined.splitlines()
                if line.strip() and not line.strip().startswith("#")
            ]
        return [str(value)]
    return [str(value)]


def _load_jobs():
    with (REPO_ROOT / ".github" / "workflows" / "ci.yml").open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)["jobs"]


def _is_setup(words: list[str]) -> bool:
    return words[:2] == ["pip", "install"] or words[:4] == ["python", "-m", "pip", "install"]


def _is_pure_assignment(stripped: str) -> bool:
    try:
        words = shlex.split(_GH_EXPR.sub("x", stripped), comments=True)
    except ValueError:
        return False
    return bool(words) and all(_ASSIGNMENT.match(word) for word in words)


def _is_scaffolding(stripped: str, first_word: str) -> bool:
    return (
        not stripped
        or stripped.startswith("#")
        or (
            first_word in _SCAFFOLD_WORDS
            and not (first_word == "set" and re.search(r"[;&|]", stripped))
        )
        or _is_pure_assignment(stripped)
    )


def _run_has_only_needs_checks(run: str) -> bool:
    """Run lines that only check needs results, plus echo/exit scaffolding.

    Each line is split into ``;``/``&&``/``||``/pipe fragments, and
    every fragment must start with control flow, echo/exit
    scaffolding, or a test bracket, or be a pure assignment.
    Command substitutions and process substitutions are not
    scaffolding, so they disqualify the run.
    """
    joined = re.sub(r"(?m)^(?!\s*#)(.*)\\\n", r"\1 ", run)
    for line in joined.splitlines():
        blanked = _GH_EXPR.sub("x", line)
        # Checked before dequoting: a substitution inside a quoted
        # message is still a command.
        if "$(" in blanked or "`" in blanked or "<(" in blanked or ">(" in blanked:
            return False
        dequoted = re.sub(r'"[^"\n]*"|\'[^\'\n]*\'', '""', blanked)
        for fragment in re.split(r"[;&|]+", dequoted):
            stripped = fragment.strip()
            if not stripped or stripped.startswith("#"):
                continue
            if _is_pure_assignment(stripped):
                continue
            words = stripped.split()
            if words[0] not in _AGGREGATOR_FIRST_WORDS:
                return False
    return True


def _is_aggregator(job) -> bool:
    """A job whose steps only check needs results.

    An aggregator declares ``needs``, is marked required with
    ``if: always()``, runs no action, and every expression in its
    steps' ``run`` blocks reads one ``needs.<job>.result``. Every
    run line holds only those checks plus echo/exit scaffolding. At
    least one such read must be present, so a job with no
    expressions is not an aggregator.
    """
    if not job.get("needs"):
        return False
    always = job.get("if")
    if not isinstance(always, str) or not _ALWAYS_EXPR.fullmatch(always.strip()):
        return False
    steps = job.get("steps") or []
    if not steps:
        return False
    found = False
    for step in steps:
        if "uses" in step:
            return False
        run = step.get("run")
        if run is None:
            continue
        for expr in _GH_EXPR.findall(run):
            if not _NEEDS_RESULT_EXPR.fullmatch(expr):
                return False
            found = True
        if not _run_has_only_needs_checks(run):
            return False
    return found


def _aggregator_jobs() -> set[str]:
    """Aggregator jobs in the workflow files present.

    The workflow files present decide the set: each file contributes
    its own aggregator jobs.
    """
    names = set()
    workflows = REPO_ROOT / ".github" / "workflows"
    for path in sorted(workflows.glob("*.yml")) + sorted(workflows.glob("*.yaml")):
        with path.open(encoding="utf-8") as handle:
            doc = yaml.safe_load(handle) or {}
        for name, job in (doc.get("jobs") or {}).items():
            if _is_aggregator(job):
                names.add(name)
    return names


def _analyze(jobs, poe_steps):
    """Return (uncovered lines, exclusion counts) for the given poe steps."""
    poe_commands = {_normalize(step) for step in poe_steps}
    aggregators = _aggregator_jobs()
    exclusions = {"step": 0, "negative-control": 0, "matrix": 0, "setup": 0}
    uncovered = []
    for job_name, job in jobs.items():
        for step in job.get("steps", []):
            name = step.get("name", "")
            if job_name in aggregators:
                continue
            if name in EXCLUDED_SETUP_STEPS:
                exclusions["setup"] += 1
                continue
            if name in EXCLUDED_STEPS:
                key = "negative-control" if "guard mechanism" in name else "step"
                exclusions[key] += 1
                continue
            if name.startswith("Forbid machine-specific"):
                # Negative control: forbids machine-specific paths in a
                # config file; poe ci does not run these guard checks.
                exclusions["negative-control"] += 1
                continue
            run = step.get("run")
            if run is None:
                if "matrix" in str(step):
                    exclusions["matrix"] += 1
                continue
            for line in re.sub(r"(?m)^(?!\s*#)(.*)\\\n", r"\1 ", run).splitlines():
                stripped = line.strip()
                if not stripped:
                    continue
                words = stripped.split()
                if _is_setup(words):
                    exclusions["setup"] += 1
                    continue
                if _is_scaffolding(stripped, words[0]):
                    continue
                if _normalize(line) not in poe_commands:
                    uncovered.append((job_name, name, line))
    return uncovered, exclusions


def test_every_ci_run_line_is_covered_or_excluded():
    uncovered, exclusions = _analyze(_load_jobs(), _expand(_load_tasks(), "ci"))
    assert not uncovered, uncovered
    # The five step exclusions are the venv core-only step, the
    # adapter-drivers proof, the user-namespace root suite, and the
    # moved-clock gate and suite run.
    assert exclusions["step"] == 5, exclusions
    assert all(count > 0 for key, count in exclusions.items() if key != "step"), exclusions


def test_aggregator_jobs_are_derived_from_workflows():
    """Aggregator jobs come from the workflow files, not a name list."""
    assert "ci-success" in _aggregator_jobs()
    assert not _is_aggregator({"needs": ["a"], "steps": [{"run": "echo hi"}]})
    assert not _is_aggregator({"needs": ["a"], "steps": [{"uses": "actions/checkout@v4"}]})
    assert not _is_aggregator({"needs": ["a"], "steps": [{"run": "echo ${{ github.event_name }}"}]})
    assert _is_aggregator(
        {
            "needs": ["a"],
            "if": "${{ always() }}",
            "steps": [
                {"run": 'if [[ "${{ needs[\'a\'].result }}" != "success" ]]; then exit 1; fi'}
            ],
        }
    )
    # No if: always() means the workflow does not mark the job required.
    assert not _is_aggregator(
        {
            "needs": ["a"],
            "steps": [
                {"run": 'if [[ "${{ needs[\'a\'].result }}" != "success" ]]; then exit 1; fi'}
            ],
        }
    )
    # A needs read plus another command is not an aggregator.
    assert not _is_aggregator(
        {
            "needs": ["a"],
            "if": "${{ always() }}",
            "steps": [{"run": 'echo "${{ needs.a.result }}"\ndataprune --bogus-command\n'}],
        }
    )
    # A needs read hidden in a substitution is not a plain check.
    assert not _is_aggregator(
        {
            "needs": ["a"],
            "if": "${{ always() }}",
            "steps": [{"run": 'echo "$(echo ${{ needs.a.result }})"\n'}],
        }
    )


def test_new_job_with_uncovered_command_is_not_an_aggregator():
    """A job that reads a needs result and runs a command is covered-checked."""
    jobs = copy.deepcopy(_load_jobs())
    jobs["new-check"] = {
        "needs": ["lint"],
        "if": "${{ always() }}",
        "steps": [
            {
                "name": "Check",
                "run": 'echo "${{ needs.lint.result }}"\ndataprune --bogus-command\n',
            }
        ],
    }
    uncovered, _exclusions = _analyze(jobs, _expand(_load_tasks(), "ci"))
    assert any("dataprune --bogus-command" in line for _job, _step, line in uncovered)


def _mutated_steps(old: str, new: str | None) -> list[str]:
    steps = _expand(_load_tasks(), "ci")
    for index, step in enumerate(steps):
        if old in step:
            if new is None:
                del steps[index]
            else:
                steps[index] = step.replace(old, new)
            return steps
    raise AssertionError(f"mutation target not found in poe ci steps: {old!r}")


@pytest.mark.parametrize(
    "label,old,new,missing",
    [
        (
            "ruff check narrowed",
            "ruff check .",
            "ruff check dataprune/ tests/",
            "ruff check .",
        ),
        (
            "source-root guard dropped",
            "python scripts/check_public_artifact.py --source-root src/dataprune",
            None,
            "python scripts/check_public_artifact.py --source-root src/dataprune",
        ),
        (
            "mypy narrowed",
            "mypy src/dataprune scripts",
            "mypy src/dataprune/core/config.py",
            "mypy src/dataprune scripts --ignore-missing-imports --show-error-codes",
        ),
        (
            "pytest narrowed",
            "pytest tests/",
            "pytest tests/core/guards/test_guards.py",
            "pytest tests/ -n 4 -v --tb=short --cov=dataprune --cov-report=term-missing",
        ),
        (
            "format-check narrowed",
            "ruff format --check src/ tests/ scripts/",
            "ruff format --check src/ tests/",
            "ruff format --check src/ tests/ scripts/",
        ),
        (
            "table smoke dropped",
            "dataprune scan --adapter duckdb --config dataprune.yml.example "
            "--no-notify --table synthetic_wide_table",
            None,
            "dataprune scan --adapter duckdb --config dataprune.yml.example "
            "--no-notify --table synthetic_wide_table",
        ),
        (
            "pre-commit dropped",
            "pre-commit run --all-files --show-diff-on-failure",
            None,
            "pre-commit run --all-files --show-diff-on-failure",
        ),
        (
            "format-check removed",
            "ruff format --check src/ tests/ scripts/",
            None,
            "ruff format --check src/ tests/ scripts/",
        ),
    ],
)
def test_mutated_poe_config_is_caught(label, old, new, missing):
    uncovered, _exclusions = _analyze(_load_jobs(), _mutated_steps(old, new))
    assert _normalize(missing) in {_normalize(line) for _job, _step, line in uncovered}, (
        label,
        uncovered,
    )


def test_poe_packaging_cleans_dist_before_build():
    steps = _expand(_load_tasks(), "packaging")
    assert steps[0] == "rm -rf dist", steps
    assert any("python -m build" in step for step in steps), steps
    assert any("scripts/check_public_artifact.py" in step and "dist/" in step for step in steps), (
        steps
    )


def _pytest_ci_line(jobs):
    for job in jobs.values():
        for step in job.get("steps", []):
            run = step.get("run", "")
            for line in run.splitlines():
                if "pytest tests/" in line:
                    return line.strip()
    raise AssertionError("pytest line not found in ci.yml")


def _jobs_with_replaced_pytest_line(replacement: str):
    jobs = copy.deepcopy(_load_jobs())
    for job in jobs.values():
        for step in job.get("steps", []):
            run = step.get("run", "")
            lines = run.splitlines()
            for index, line in enumerate(lines):
                if "pytest tests/" in line:
                    lines[index] = replacement
                    step["run"] = "\n".join(lines)
                    return jobs
    raise AssertionError("pytest line not found in ci.yml")


def _steps_without(fragment: str) -> list[str]:
    return [step for step in _expand(_load_tasks(), "ci") if fragment not in step]


@pytest.mark.parametrize(
    "form",
    ["env", "if", "test", "cd", "set", "set-pipefail"],
)
def test_prefixed_checks_are_not_skipped(form):
    jobs = _load_jobs()
    line = _pytest_ci_line(jobs)
    if form == "env":
        replacement = f"PYTHONWARNINGS=error {line}"
    elif form == "if":
        replacement = f"if ! {line}; then exit 1; fi"
    elif form == "test":
        replacement = f'test -z "$SKIP" && {line}'
    elif form == "set":
        replacement = f"set -e; {line}"
    elif form == "set-pipefail":
        replacement = f"set -o pipefail; {line} | tee pytest.log"
    else:
        replacement = f"cd /tmp && {line}"
    jobs = _jobs_with_replaced_pytest_line(replacement)
    uncovered, _exclusions = _analyze(jobs, _steps_without("pytest tests/"))
    assert _normalize(replacement) in {_normalize(line) for _job, _step, line in uncovered}, (
        form,
        uncovered,
    )


def test_benign_lines_and_jobs_do_not_break_coverage():
    poe_steps = _expand(_load_tasks(), "ci")
    # A continued line still matches its poe step once joined.
    jobs = _load_jobs()
    line = _pytest_ci_line(jobs)
    head, _sep, tail = line.partition(" --cov-report")
    jobs = _jobs_with_replaced_pytest_line(f"{head} \\\n  --cov-report{tail}")
    uncovered, _exclusions = _analyze(jobs, poe_steps)
    assert not uncovered, uncovered
    # The aggregator job is excluded outright.
    jobs = copy.deepcopy(_load_jobs())
    for step in jobs["ci-success"]["steps"]:
        if "run" in step:
            step["run"] = "dataprune --bogus-command\n" + step["run"]
            break
    uncovered, _exclusions = _analyze(jobs, poe_steps)
    assert not uncovered, uncovered
    # set lines are scaffolding.
    jobs = copy.deepcopy(_load_jobs())
    for step in jobs["lint"]["steps"]:
        if "run" in step:
            step["run"] = "set -euo pipefail\n" + step["run"]
            break
    uncovered, _exclusions = _analyze(jobs, poe_steps)
    assert not uncovered, uncovered
    # Pure assignments are skipped, even with quotes or spaces.
    for text in ("FOO=bar", 'A=1 B="x y"'):
        jobs = copy.deepcopy(_load_jobs())
        injected = False
        for step in jobs["test"]["steps"]:
            if step.get("name") == "Run pytest with coverage":
                step["run"] = text + "\n" + step["run"]
                injected = True
                break
        assert injected, text
        uncovered, _exclusions = _analyze(jobs, poe_steps)
        assert not uncovered, (text, uncovered)


def test_expand_handles_shell_tasks():
    tasks = {"ci": [{"shell": "ruff check .\n# note\npytest tests/"}]}
    assert _expand(tasks, "ci") == ["ruff check .", "pytest tests/"]
    tasks = {"ci": [{"shell": "ruff check \\\n  dataprune/\n# trailing \\\npytest tests/"}]}
    assert [_normalize(step) for step in _expand(tasks, "ci")] == [
        "ruff check dataprune/",
        "pytest tests/",
    ]
