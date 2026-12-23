# Contributing to DataPrune

Welcome! DataPrune is an open-source tool for automated column lifecycle
management: it discovers unused, stale columns, validates them against
safety guards, and generates evidence-backed removal recommendations.
DataPrune never deletes columns automatically. Human owners approve
removals, and teams execute them.

Project rules for humans and coding agents live in [docs/project-rules.md](docs/project-rules.md);
follow them on every change. All docs are indexed in [docs/README.md](docs/README.md).

- [Review Ground Rules Before You Contribute](#review-ground-rules-before-you-contribute)
- [Report a Problem or Propose an Idea](#report-a-problem-or-propose-an-idea)
- [Find Work](#find-work)
- [Fork and Set Up Your Workspace](#fork-and-set-up-your-workspace)
- [Make Your Change](#make-your-change)
- [Submit and Land Your Change](#submit-and-land-your-change)
- [License](#license)
- [Appendix A. Release and Versioning (maintainers only)](#appendix-a-release-and-versioning-maintainers-only)

## Review Ground Rules Before You Contribute

### Follow the Code of Conduct

This project has adopted Meta's Open Source Code of Conduct. By
participating, you agree to uphold it and help keep this community
welcoming and harassment-free.

Read the full text: [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).

Report unacceptable behavior to opensource-conduct@fb.com. All reports
will be reviewed and kept confidential by the project team.

### Know What's in Scope for This Repo

Every contribution must keep DataPrune recommend-only. DataPrune produces
evidence-backed recommendations, and humans approve and execute any
schema change.

#### In Scope: Contributions Welcome

- Bug fixes and correctness improvements to the core 5-stage pipeline:
  discover, validate, evidence, notify, and record
- Documentation, examples, and runnable samples
- Test coverage and testing infrastructure, including adapter contract tests
- New warehouse adapters and improvements to existing adapters
- New notification backends, guard rules, and report improvements

No contribution is too small. Documentation and test contributions are a
great first pull request.

#### Supported Today

- **DuckDB:** embedded and runs locally with synthetic sample data. No
  warehouse account or setup needed.
- **dbt projects:** scans a project from its `manifest.json` and
  `catalog.json` artifacts.
- **Snowflake:** reads usage from `ACCOUNT_USAGE.ACCESS_HISTORY` and schema
  from `INFORMATION_SCHEMA`. Install from a checkout with
  `pip install -e ".[snowflake]"`.
  See [docs/snowflake.md](docs/snowflake.md).
- **Databricks:** reads Unity Catalog metadata, lineage, and usage for
  managed Delta tables. Install from a checkout with
  `pip install -e ".[databricks]"`.
  See [docs/databricks.md](docs/databricks.md).

#### On the Roadmap: Discuss Before Building

- BigQuery adapter support
- dbt feature gaps and delete-functionality improvements

Open an issue and get maintainer agreement before implementing roadmap
items, so design and versioning stay consistent.

#### Out of Scope

- Automatic column deletion, automatic DDL (Data Definition Language) or
  schema execution, or any change that removes data without human approval
- Warehouse-specific business logic in the core pipeline: warehouse
  behavior belongs in an adapter

## Report a Problem or Propose an Idea

**Everything starts with an issue, not a pull request.** File or find the
issue first, discuss the approach with a maintainer, and wait for a green
light before you write code. This prevents large pull requests from being
rejected for direction, not quality.

Maintainers are the reviewers listed in
[.github/CODEOWNERS](.github/CODEOWNERS). Expect a first response on
issues and pull requests within 5 business days.

### Report a Bug

Before filing:

- Search existing issues to avoid duplicates.
- Confirm you're on the latest version: `dataprune --version`
- Try to reproduce with the smallest config possible.

#### File the Bug

File at https://github.com/facebookexperimental/dataprune/issues using
the **Bug report** template. Include:

- **Title:** a short, specific summary (for example, "dbt adapter crashes
  on models with no columns")
- **DataPrune version:** `dataprune --version`
- **Python version and OS**
- **Adapter or platform involved** (dbt, DuckDB, Snowflake, Databricks,
  other)
- **Steps to reproduce:** numbered and minimal
- **Expected behavior**
- **Actual behavior:** include the full error output or traceback in a
  code block
- **Minimal config:** the config or sample project that reproduces it.
  Redact secrets and sensitive table names.
- **Console output:** paste the full terminal output and traceback in a
  code block. DataPrune has no separate log file or verbose flag. If you
  generated a report with `--output`, attach or link it (redact sensitive
  table and column names first).

Never paste credentials, tokens, or production data into an issue.

Do not report security vulnerabilities here. See
[Report a Security Issue Privately](#report-a-security-issue-privately).

#### What Happens Next

A maintainer will triage the issue and may ask for a smaller reproduction,
logs, or version details. Once the bug is confirmed and a fix approach is
agreed, continue to [Fork and Set Up Your Workspace](#fork-and-set-up-your-workspace)
and link the issue in your pull request.

### Suggest a Feature or Enhancement

File at https://github.com/facebookexperimental/dataprune/issues using
the **Enhancement request** template, which applies the `enhancement`
label. Use `enhancement` for both:

- A new capability DataPrune does not have today, such as a new adapter
  or notification backend
- An improvement to an existing capability, such as a new option on an
  existing guard or clearer evidence reporting

Include:

- **Problem:** what are you trying to do that is hard, impossible, or
  inefficient today?
- **Proposed solution:** what would the ideal behavior look like?
- **Example:** sample config, CLI invocation, or expected output
- **Alternatives considered**
- **Scope:** is this adapter-specific, or does it affect the core pipeline?

Describe the problem first. A maintainer will discuss the design with you
before implementation begins. Do not start a large implementation until
the approach has been agreed on the issue.

#### What Happens Next

Once a maintainer confirms the use case and approach, the issue can be
claimed and implemented. See [Find Work](#find-work) to pick up an
existing approved enhancement instead.

### Propose a Major Change

File at https://github.com/facebookexperimental/dataprune/issues. Open a
proposal issue and discuss the design in the comments. Include the
motivation, proposed design, alternatives considered, migration impact,
and docs and testing impact. Wait for maintainer approval on the issue
before forking and building. Examples of changes that require discussion:

- A new pipeline stage
- A change to the adapter protocol
- A breaking change to config, CLI, or report format
- A new warehouse adapter for a post-launch platform such as BigQuery

### Report a Security Issue Privately

Do not file security vulnerabilities as public GitHub issues.

Meta has a bounty program for the safe disclosure of security bugs. Follow
the process at [Meta Bug Bounty](https://bugbounty.meta.com/). See also
[SECURITY.md](SECURITY.md).

## Find Work

Browse issues that are ready to start. Skip issues that are already
assigned, still in discussion, or blocked.

### Find an Issue to Claim

Start with unassigned issues labeled `help wanted`. If you want to work on
an issue without that label, comment on it and ask a maintainer before you
start. For GitHub's default labels, see
[Managing labels](https://docs.github.com/en/issues/using-labels-and-milestones-to-track-work/managing-labels)
in GitHub Docs.

| Label | DataPrune definition | Example |
|---|---|---|
| `help wanted` | Maintainers are actively looking for a contributor to take this issue. Only claim unassigned issues with this label. | `help wanted` + `bug`: a confirmed bug we want help fixing |
| `good first issue` | Small, self-contained, and suitable for a first contribution. | `good first issue` + `documentation`: fix a broken example or add a sample config |
| `bug` | A defect that needs a fix. | dbt adapter crashes on models with no columns |
| `enhancement` | A new feature request or an improvement to existing behavior. | Add a new notification backend, or improve an existing guard |
| `documentation` | Documentation, examples, or runnable samples need to be added or improved. | Document adapter configuration options |

### Claim an Issue Before You Code

Only claim issues labeled `help wanted` or `good first issue`. Issues
without one of those labels may be unconfirmed, still under discussion, or
already owned by a maintainer.

1. Check that the issue is unassigned and has no open linked pull request.
2. Comment on the issue: say that you'd like to work on it and briefly
   describe your planned approach.
3. Wait for a maintainer to assign it to you.
4. Continue to [Fork and Set Up Your Workspace](#fork-and-set-up-your-workspace).

If you stop working on an issue, comment on it so a maintainer can reopen
it to other contributors.

## Fork and Set Up Your Workspace

After claiming an issue and receiving maintainer approval, external
contributors work in a fork and submit changes by pull request for a
maintainer to merge. Maintainers with write access can clone the main
repository directly and skip the fork steps below.

### Confirm Prerequisites

- Your GitHub account is set up for Git over SSH or HTTPS.
- Git is installed: `git --version`
- Python 3.11 or later is installed: `python --version` (if `python` is
  not found, try `python3 --version`)

### Fork the Repository

You need a GitHub account authenticated for Git over HTTPS or SSH. If you
have not set that up yet, see GitHub's docs on
[connecting with SSH](https://docs.github.com/en/authentication/connecting-to-github-with-ssh),
or use the GitHub CLI (`gh auth login`).

1. Open the DataPrune repository: https://github.com/facebookexperimental/dataprune
2. Select **Fork** in the top-right corner.
3. Create the fork under your GitHub account.

GitHub creates your fork at `https://github.com/<your-github-username>/dataprune`.
Make your changes in your fork and submit them to the main repository by
pull request.

### Clone Your Fork

Using HTTPS:

```bash
git clone https://github.com/<your-github-username>/dataprune.git
cd dataprune
```

Or SSH:

```bash
git clone git@github.com:<your-github-username>/dataprune.git
cd dataprune
```

### Connect Your Fork to the Main Repository

Add the main repository as the `upstream` remote, using the same protocol
you cloned with.

Using HTTPS:

```bash
git remote add upstream https://github.com/facebookexperimental/dataprune.git
```

Or SSH:

```bash
git remote add upstream git@github.com:facebookexperimental/dataprune.git
```

Verify the connection with `git remote -v`. You should see:

- `origin`: your fork, `https://github.com/<your-github-username>/dataprune.git` (fetch and push)
- `upstream`: `https://github.com/facebookexperimental/dataprune.git` (fetch and push)

### Install Dependencies

Install DataPrune in a virtual environment so your system Python and other
projects are unaffected. The development environment has its own folder,
separate from any Quick Start environment holding the adapter extras.
Activate the environment in each new terminal.
Linux and macOS are supported; CI tests Linux only. Windows is not
supported.

```bash
python3 -m venv .venv-dev
source .venv-dev/bin/activate
```

Install DataPrune with development dependencies, then install the
pre-commit hooks:

```bash
python -m pip install -c constraints/dev.txt pip
pip install -c constraints/dev.txt -e ".[dev]"
pre-commit install
```

The constraints file pins the exact development tool versions CI
installs, so a local environment matches CI. To update a tool,
change its line in `constraints/dev.txt` (and its bound in
`pyproject.toml` when needed), then reinstall and run `poe ci`.

The mypy hook runs in the activated environment, against the
installed dependencies: keep the environment installed and current
for pre-commit to type-check. Keep that environment dev-only for
the checks. CI's `typecheck` job runs the same dev-only checks on
Python 3.11 and 3.12, and adds an extras leg on 3.11 that installs
the adapter and notify extras through the constraints file, so the
adapter code is checked against the installed driver types. The
extras leg stays on 3.11 because on 3.12 the extras resolve NumPy
stubs whose 3.12 grammar the 3.11 type-check target cannot parse.

To reproduce the extras leg, use a separate Python 3.11
environment, so the development environment stays dev-only:

```bash
python3.11 -m venv venv
source venv/bin/activate
python -m pip install -c constraints/dev.txt pip
pip install -c constraints/dev.txt \
  -e ".[dev,snowflake,databricks,dbt,notify]"
mypy src/dataprune scripts --ignore-missing-imports --show-error-codes
```

### Verify the Installation

```bash
# List registered adapters: confirms the CLI and adapter registry loaded
dataprune list-adapters
# Run the baseline test suite: this must pass before you make changes
pytest -q
```

### Troubleshooting

- **`dataprune: command not found`:** activate your virtual environment
  (`source .venv-dev/bin/activate`), then re-run `pip install -c constraints/dev.txt -e ".[dev]"`.
- **`No module named dataprune`:** run the install from the repository
  root, inside the activated virtual environment.
- **Python version error:** DataPrune requires Python 3.11 or later. On
  macOS, the Xcode command-line-tools `python3` is older than 3.11;
  install a newer Python (for example with Homebrew or uv), delete `.venv-dev`,
  and recreate it.
- **`dataprune list-adapters` or `pytest -q` fails before you change
  anything:** do not start work on a broken baseline. Re-run
  `pip install -c constraints/dev.txt -e ".[dev]"`, confirm `git status` shows no local changes,
  and if it still fails, file an issue with the full output.

## Make Your Change

Make all changes on a dedicated branch in your fork. Never commit directly
to `main`. Before you begin, read the architecture overview in the
[README](README.md), which covers the 5-stage pipeline and project
structure. If you add or modify an adapter, read
[Follow the Adapter Protocol](#follow-the-adapter-protocol) first.

![Contribution workflow: sync your fork, create a branch, implement your change, and add or update tests. If tests fail or requirements are not met, return to implementing; once they pass, update documentation and commit your change.](docs/images/contribution-workflow.png)

### Sync Your Fork

Start from the latest code to reduce merge conflicts:

```bash
git checkout main
git fetch upstream
git merge upstream/main
git push origin main
```

### Create a Branch in Your Fork

```bash
git checkout -b <type>/<short-description>
```

Use a branch prefix:

| Prefix | Change type | Example |
|---|---|---|
| `feat/` | New feature or new adapter | `feat/bigquery-adapter` |
| `fix/` | Bug fix | `fix/dbt-empty-model-crash` |
| `docs/` | Documentation only | `docs/adapter-config-guide` |
| `test/` | Tests only | `test/add-adapter-contract-tests` |
| `chore/` | Tooling, CI, or refactoring | `chore/update-ci-dependencies` |

### Implement Your Change

Make the smallest change that solves the issue you claimed.

- Follow the existing code structure and naming in the files you touch.
- Keep warehouse-specific behavior in an adapter. Do not add warehouse
  conditions to the core pipeline.
- Do not mix unrelated changes in one branch. For example, do not combine
  a bug fix, a refactor, and a new feature. Larger features ship as a
  stack of small, single-theme pull requests; see [docs/project-rules.md](docs/project-rules.md).

While you work, commit in small logical steps. Write commit messages in
the imperative mood and keep the first line short. Explain why the change
is needed in the body if it is not obvious from the issue.

```bash
git add <files>
git commit -m "<short summary of this step>"
```

### Follow Coding Style

Follow the style enforced by the project's tooling. `pyproject.toml` holds
the authoritative formatter and linter configuration.

- Python style: [PEP 8](https://peps.python.org/pep-0008/)
- Formatter: [Ruff format](https://docs.astral.sh/ruff/formatter/) (line
  length 100, target Python 3.11)
- Linter: [Ruff](https://docs.astral.sh/ruff/)
- Type checker: mypy

#### Write Comments and Docstrings

Code says what it does; comments say only why. If a block needs a comment
to explain what it does, rename it, extract a small function, or name a
constant instead. The full rules, with an example, are in
[docs/code-style.md](docs/code-style.md). The essentials:

- Comment only the why: safety invariants (fail closed; unknown is not
  zero; recommend, never delete), ordering dependencies, external-system
  behavior, and non-obvious trade-offs.
- Write in the present tense about current behavior. Leave out history
  ("used to", "previously"), ticket, review, or pull request labels,
  people, and dates. History belongs in issues, pull requests, and git.
- Use Google-style docstrings. Give public functions a one-line imperative
  summary, a short note when behavior is non-obvious, and `Args:`,
  `Returns:`, and `Raises:` sections. Describe what each argument means,
  not its type. Click command docstrings are the `--help` text, so they
  have no sections.
- Keep inline comments short: one or two lines, above the code they
  explain, wrapped at 100 columns.
- Treat user-facing text as product copy. This covers `--help` text,
  `Field(description=...)`, and messages: keep them accurate and short. If
  you change a `Field` description, regenerate `docs/configuration.md`
  with `poe docs`.
- No commented-out code. A TODO needs a link to an issue.
- Never silently drop a safety reason. When you shorten a comment about
  fail-closed behavior or ordering, keep its point in a short line, a
  name, or a test name.

#### Run Before Committing

```bash
# Apply lint fixes and formatting
poe fix
# Verify lint, format, type checks, tests, the config reference, and the public-source check
poe check
```

Before you open a pull request, `poe ci` runs the full local gate:
`poe check` plus packaging, pre-commit, and smoke tests.

`poe check` includes a public-source check of the package source
under `src/dataprune`: it must not contain internal ticket numbers,
incident references, or machine-specific absolute paths. The shipped
docs, examples, and scripts are scanned when the sdist is checked
(`poe ci`, `poe packaging`, and the CI public-artifact job).
`tests/` is never scanned, so keep internal identifiers out of it
yourself.

`poe check` also checks license headers: every source file carries the
Meta MIT header. To run that check on its own, use
`python scripts/check_license_headers.py --check`. It reads an optional
`.license-header-exclude` file at the repo root when present; without
it, nothing is skipped. Each exclusion line gives a path or glob and
the reason it is excluded, as `<glob> # <reason>`; a line without a
reason is an error. Blank lines and lines starting with `#` are
ignored.

### Follow the Adapter Protocol

If you're adding or modifying an adapter, start here. An adapter translates
a platform's metadata into DataPrune's evidence model; the core talks only
to provider protocols. Schema (which columns exist) and Usage (how those
columns are used) are required, while capabilities such as lineage,
ownership, and keep-alive are optional and detected at runtime. Missing
evidence must fail closed, never read as safe to prune.

DataPrune's pipeline has five stages. Only the first is platform-specific:

- **Discover:** your adapter supplies columns and usage data
- **Validate:** core safety guards
- **Evidence:** core evidence and report generation
- **Notify:** pluggable notification backends
- **Record:** saves recommendations to the store for table owner review

After a scan, people approve or reject recommendations, and `emit` prints
removal instructions for approved columns. DataPrune never runs them.

#### Implement the Protocol

Each adapter must implement two required providers:

| Provider | Method | Returns |
|---|---|---|
| `SchemaProvider` | `get_all_columns(table)` | `list[SchemaColumn]`: every column that exists in the table |
| `UsageProvider` | `get_column_usage(table, window_days)` | `list[ColumnReport]`: usage evidence for each column |

Adapters may implement optional providers (lineage, team, keep-alive,
cleanup list, recency checkpoint) when the platform can supply that
evidence honestly. Never add a stub: `Known([])` from lineage means "no
downstream consumers," not "unknown." If the platform cannot provide a
capability, leave the provider unimplemented and declare it absent in
`declared_capabilities` (for example, `{"lineage": False}`); the guard
then records NOT APPLICABLE. Without the declaration, the guard records
NOT EVALUATED or degrades as specified, and `emit` refuses a record with
a NOT EVALUATED guard. Column kind is not a provider: it comes with each
column from `get_all_columns`, and an adapter with no native/derived
distinction declares `{"column_kind": False}`.

Preserve the known/unknown distinction in everything you return.
Evidence is a source value from `dataprune.adapters.protocols`:
`Known(value)` when the source answered, `Unknown(reason)` when it has
no answer and nothing failed, and `Failed(error)` when reading that
value failed. For example, `query_count=Known(0)` only when the platform
confirms no usage, and `query_count=Unknown(reason)` when usage is
unknown. A plain value where a source value belongs is a contract error
at its site. For full method signatures, the per-site outcomes,
registration, and versioning rules, see
[docs/adapter-protocol.md](docs/adapter-protocol.md).

#### Build Within the Adapter Boundary

- Create your adapter under `src/dataprune/adapters/`.
- Instantiate platform clients inside the adapter, and keep queries,
  credentials, and wire-format parsing there.
- Return the DataPrune types from `dataprune.adapters.protocols`
  (`SchemaColumn`, `ColumnReport`, `Known`, `Unknown`, `Failed`,
  `RecencyCheckpoint`), never platform-specific objects.
- If you touch pipeline, guard, evidence, or config code, depend only on
  the provider protocols. Construct concrete adapters at the CLI/registry
  boundary instead.
- For adapters maintained outside this repository, follow the entry-point
  packaging in [docs/adapter-protocol.md](docs/adapter-protocol.md) instead
  of adding files here.

#### Represent Usage Accurately

- Build the column list from your Schema provider first, then attach usage
  evidence to those exact column names.
- Classify each column by evidence: used (the source reports use), unused
  (the source confirms no use), or unknown (the source does not say).
- Set `query_count=Known(0)` only for confirmed non-use and
  `query_count=Unknown(reason)` when usage is unknown; set `created_on`
  to `Known(date(...))`, or leave it `NOT_REPORTED` when unknown.
- When the platform does not report a team, downstream consumers, or a
  column kind, return `Unknown(reason)` (a `SchemaColumn` kind defaults
  to `NOT_REPORTED`). Do not fill gaps with guesses.

#### Handle Failures Transparently

- Raise an exception when a required query or lookup fails.
- Return an empty result only when the platform confirms that nothing is
  in scope. For `get_column_usage`, an empty list leaves every column's
  usage unknown, so the columns are kept; the contract suite expects `[]`
  when the source cannot measure usage for the table.
- Return `Failed(error)` from lineage when a lineage query fails or
  times out. The column is kept, and the scan reports a data-source
  failure.
- Return `Unknown(reason)` from lineage when your configured artifacts
  cannot answer the question and no call failed (for example, a manifest
  without compiled SQL). The column is kept, and the scan does not
  report a failure.
- Report partial results through the schema-warnings mechanism instead of
  silently dropping columns.
- Never catch a provider error and return `Known(0)`, `Known([])`, or
  `Unknown` to make a scan pass: a failed read is `Failed`, and a whole
  call that fails raises.

#### Register and Version Your Adapter

- Use a unique adapter name.
- Add `adapter_api_version` to your adapter class, set to the current
  `ADAPTER_API_VERSION`.
- Register an adapter contributed to this repository as a built-in:
  add it to `_BUILTIN_ADAPTERS` and `RESERVED_BUILTIN_ADAPTER_NAMES`
  in `src/dataprune/adapters/__init__.py`, and declare the same name
  and class under `[project.entry-points."dataprune.adapters"]` in
  `pyproject.toml`. Built-ins register lazily on first lookup, so do
  not import your adapter eagerly or call `register_adapter(...)` at
  import time.
- For adapters maintained elsewhere, declare the `dataprune.adapters` entry
  point in your distribution's packaging instead.
- Do not assign directly to `ADAPTER_REGISTRY` outside tests. That bypasses
  version and contract validation.
- Run `dataprune list-adapters` and confirm your adapter appears before
  submitting.
- Bump `ADAPTER_API_VERSION` only for breaking contract changes (signature,
  return shape, semantics, or error behavior); do not bump it for additive
  optional capabilities.
- Keep your package release version separate from `ADAPTER_API_VERSION`;
  see [docs/adapter-protocol.md](docs/adapter-protocol.md) for the full
  rules.

For an adapter contributed to this repository, declare the contract
version on the class, then wire it in as a built-in:

```python
# src/dataprune/adapters/mywarehouse_adapter.py
from dataprune.adapters.protocols import (
    ADAPTER_API_VERSION,
    ColumnReport,
    SchemaColumn,
)


class MyWarehouseAdapter:
    adapter_api_version = ADAPTER_API_VERSION

    def get_all_columns(self, table: str) -> list[SchemaColumn]:
        ...

    def get_column_usage(self, table: str, window_days: int) -> list[ColumnReport]:
        ...
```

```python
# src/dataprune/adapters/__init__.py: add one entry to each table.
_BUILTIN_ADAPTERS = {
    # ... existing entries ...
    "mywarehouse": ("dataprune.adapters.mywarehouse_adapter", "MyWarehouseAdapter"),
}
RESERVED_BUILTIN_ADAPTER_NAMES = frozenset(
    {"duckdb", "dbt", "snowflake", "databricks", "mywarehouse"}
)
# Optional: a _LAZY_EXPORTS entry ("MyWarehouseAdapter": (...)) if
# `from dataprune.adapters import MyWarehouseAdapter` should work.
```

```toml
# pyproject.toml
[project.entry-points."dataprune.adapters"]
mywarehouse = "dataprune.adapters.mywarehouse_adapter:MyWarehouseAdapter"
```

The built-in table and the entry points must name the same
adapters; a test enforces the match. Finish the wiring:

- Add a `ContractCase` for the adapter in
  `tests/adapters/test_adapter_contract.py`, built from recorded or
  deterministic data. CI fails for a registered adapter without one.
- Update the tests and checks that list the built-in names:
  `tests/repo/test_thin_adapter_boundary.py`,
  `tests/adapters/test_registry_priming.py`, and the
  public-artifact assertion in `.github/workflows/ci.yml`.
- If the adapter needs a driver, declare it as an optional extra in
  `pyproject.toml` and import it lazily, so importing the adapter
  stays safe offline.

### Write and Run Tests

All changes require tests. Bug fixes require a regression test that fails
before the fix and passes after it.

The repository tests under `tests/repo`, the shared fixtures, and CI
enforce these rules; CI fails a pull request that breaks one:

- Run the in-process CLI through the `cli_runner` fixture; assert on
  `.stdout` and `.stderr`, never on its `.output`.
- Check command outcomes with `assert_ok`, `assert_refused`, or
  `assert_usage_error` from `tests/outcomes.py`. Never rely on an
  in-process `"Traceback"` absence check, and never discard a
  subprocess's exit code.
- CI also runs the suite as root. Mark a test
  `@pytest.mark.requires_nonroot` when its `chmod` removes owner read
  or write or directory search, or uses a mode the check can't evaluate;
  a call that still passes as root may carry
  `# nonroot: not required (<reason>)` instead.
- Keep `dataprune.*` imports within the per-folder `IMPORT_RULES` in
  `tests/layering_table.py`: adapters import neither guards nor the
  CLI, and core reaches adapters only through the adapter boundary.
- Restore any working-directory change (`monkeypatch.chdir` does); the
  suite fails a test that ends in another directory or a deleted one.
- Patch an `os` function only for the call under test: record or
  fail that call and pass every other call to the original,
  because the other threads in the worker share the module. Add
  `# os-patch: <reason>` if it must be global.
- Set a known `metadata.adapter_type` in dbt manifests that reach DDL
  emit, with a matching catalog where names are not exact; otherwise
  emit can refuse because the warehouse, dialect, or names are unknown.
- Wait on events, not time: use the helpers in `tests/sync.py`.
  Never signal the test process (use `interrupt_main_when`); sleep
  0.05 s or more only inside a polling loop, or mark the call
  `# fixed-sleep: <reason>`; and give a wall-clock bound under 5 s a
  `# time-bound: <reason>`.
- Never set a trace or profile function directly; use `tracing()` or
  `profiling()` from `tests/helpers.py`, which restore the previous
  one, such as coverage's, afterwards.
- Never add to or grow a baseline under `tests/repo/`; fix the
  violation, and lower or remove any entry it makes stale.

Run one test file:

```bash
pytest tests/<path-to-test-file> -q
```

Run the full suite before you submit. It must pass on your branch:

```bash
pytest -q
```

#### Keep Tests Independent of the Date

A hard-coded date a few years out passes until the wall clock passes
it, then fails on an unrelated change. Write dates one of these ways
instead:

- **Anything that must stay live** (a hold or expiry that has not
  lapsed) comes from `_future_expiry` or `future_iso` in
  `tests/helpers.py`, which compute it from the day the test runs.
- **Exact strings** pin the clock: the `fixed_clock` fixture in
  `tests/conftest.py`, or an explicit `now=` or `today=` argument.
  `frozen_clock` pins the real instant read once, for a test that
  must not cross midnight while it runs.
- **Parse-only dates** (a use that only parses, formats, orders, or
  does calendar arithmetic, and never compares with the wall clock)
  may stay literal, with an inline `# date-literal: parse-only`
  marker on the statement. A repository test flags a near-future
  literal in a test that does none of these. The window moves with
  the real date: an unmarked literal six or more years out enters
  it later and fails then, about five years ahead of the date
  itself, so mark a parse-only date when you write it.

The far-future sentinels are intentional, and are not an exception to
fix with relative dates: expiry literals in 2098 and 2099, and
`fixed_clock` at 2098-06-01, give exact expectations that a computed
date would move. Their horizon is around 2087 to 2098, when those
expiries stop being far future; move the sentinels then, together.

CI also runs the suite with the clock moved. The `test-moved-clock`
job runs it five and thirty years out under libfaketime, weekly and
on pull requests that touch `tests/`, `src/`, `constraints/`, or
`pyproject.toml`, ignoring `tests/repo`, whose checks are defined
against the real current date. Only the wall clock moves, so sleeps
and timeouts keep measuring elapsed time. To run it locally on
Linux, build the pinned package's vendored source without its
condition-wait wrappers and preload the built file. The bundled
library is not used because its wrappers read the environment
inside every thread's timed wait. Run it with the system git on
`PATH`: some git wrappers hang under libfaketime, while a
distribution's git works.

```bash
pip install -c constraints/dev.txt libfaketime
src="$(python -c 'import libfaketime; from pathlib import Path; print(Path(libfaketime.__file__).parent / "vendor/libfaketime/src")')"
work="$(mktemp -d)/libfaketime-src"
cp -r "$src" "$work"
make -C "$work" libfaketime.so.1 FAKETIME_COMPILE_CFLAGS="-UFAKE_PTHREAD -UFAKE_STAT -UFAKE_UTIME -UFAKE_SLEEP"
export LD_PRELOAD="$work/libfaketime.so.1"
# The cache never expires: the one remaining getenv, on cache expiry, must not run in a non-main thread.
export FAKETIME_CACHE_DURATION=1000000000 FAKETIME_DONT_FAKE_MONOTONIC=1
FAKETIME=+5y pytest tests/ --ignore=tests/repo -n 4 -v --tb=short
FAKETIME=+30y pytest tests/ --ignore=tests/repo -n 4 -v --tb=short
```

### Test an Adapter

If your change adds or modifies an adapter, complete all four checks
below. An adapter pull request will not be merged without them.

- [ ] **Run the adapter tests.** They must pass before you open a pull
  request. This command runs every adapter's tests plus the provider
  wiring test:

  ```bash
  pytest tests/adapters tests/core/test_provider_wiring.py -q
  ```

  The suites every adapter change depends on:

  - `test_adapter_contract.py` runs the same boundary checks against every
    registered adapter, such as making sure unknown usage stays unknown and
    never becomes zero.
  - `test_adapter_discovery.py` covers adapter API versioning and
    entry-point discovery.
  - `test_toy_adapter.py` checks that a minimal third-party adapter,
    written only against the documented contract, is still discovered and
    scans through the pipeline and CLI.
  - `test_provider_wiring.py` checks that an adapter missing an optional
    provider is wired correctly. A missing provider is skipped, while one
    that fails makes the scan fail closed.
- [ ] **Add a contract case.** For a new adapter, add a `ContractCase` to
  `CASES` in `tests/adapters/test_adapter_contract.py`, built from
  recorded or canned data; for a changed adapter, update its case to cover
  the change. A case must never call a live backend. CI fails for any
  registered adapter without a case.
- [ ] **Unit tests.** Put them in `tests/adapters/<adapter-name>/`. Mock
  the warehouse client. Cover empty results, missing columns, and error
  responses as well as the successful case. Use fixtures in the
  platform's wire format, not the domain model.
- [ ] **End-to-end test.** Add a pipeline test modeled on
  `tests/adapters/test_toy_adapter.py`. Include used columns, unused
  columns, a protected critical column, and a recently used column.
  Confirm the pipeline flags only the expected columns, and that the
  evidence card contains the usage count, age, and lineage status.

### Document Your Change

Update documentation in the same branch as your code change. Do not open
a separate docs pull request later.

Doc updates are required if your change:

- Adds or changes a configuration option
- Adds or changes a CLI command or flag
- Changes report or evidence card output
- Adds a new adapter or notification backend

For a new or changed adapter, also document its adapter options in its own
page under `docs/`, as [docs/snowflake.md](docs/snowflake.md) and
[docs/databricks.md](docs/databricks.md) do. Do not edit
`docs/configuration.md` by hand; it is generated from the config models
with `poe docs`.

Add user-visible changes under a `## [Unreleased]` section at the top of
[CHANGELOG.md](CHANGELOG.md); add the section if there is none. Entries
move to a versioned section when that version ships. See
[docs/versioning.md](docs/versioning.md) for the release policy. Do not
rewrite past entries.

## Submit and Land Your Change

Open a pull request from your fork to send proposed changes to the main
repository. Only work on issues assigned to you, and submit code once a
maintainer approves the proposed solution on the issue.

### Prepare Your Branch

Before you push, sync your fork again and re-run your tests. This catches
conflicts introduced by other contributors.

```bash
# Sync your local copy
git checkout main
git fetch upstream
git merge upstream/main
git push origin main

# Return to your branch and bring it up to date
git checkout <your-branch>
git merge main

# Run the test suite
pytest -q
```

### Sign the Contributor License Agreement

All external contributors must sign Meta's Contributor License Agreement
(CLA) before DataPrune can accept a pull request. You only sign once, and
it covers all Meta open source projects.

Sign at https://code.facebook.com/cla.

If you have not signed, the CLA status check on your pull request blocks
merging until it passes. Follow the instructions on the pull request to
sign.

### Push Your Branch

Push your branch to your fork, not to the main repository:

```bash
git push origin <your-branch>
```

### Open a Focused Pull Request

1. Open your fork on GitHub and select **Compare & pull request**, or open
   the main repository and select **New pull request** → **compare across
   forks**.
2. Set the base to the main repository's `main` branch. In a stack
   of pull requests, only the first targets `main`; each later pull
   request targets the previous pull request's branch, and stacks
   merge bottom-up.
3. Set the compare branch to your branch in your fork.
4. Link the issue in the description with `Fixes #<issue-number>`. This
   closes the issue automatically when the pull request is merged.

#### Write the Pull Request Description

GitHub fills in the pull request template. Maintainers will ask you to
fill in any missing sections before review continues.

| Section | Description |
|---|---|
| What | What this change does |
| Why | Link the issue and explain the problem it solves |
| How | Key design choices and anything a reviewer should examine closely. If you change an adapter protocol, config schema, or report format, state it here. |
| Testing | Commands you ran and their results. List new tests added. For adapter changes, confirm contract, unit, and integration tests. |
| Docs and Config Impact | New config options or CLI flags, report changes, migration steps, and docs updated |

#### Pull Request Checklist

- [ ] This pull request links an issue with `Fixes #<issue-number>`
- [ ] This branch contains one logical change only
- [ ] `pytest -q` passes locally
- [ ] `poe check` passes
- [ ] Tests were added. Bug fixes include a regression test.
- [ ] Documentation was updated in this branch if config, CLI, report
  output, or adapters changed
- [ ] An example was added or updated if an adapter changed
- [ ] This change contains no secrets, credentials, tokens, or production
  data
- [ ] CI's package check passes
- [ ] CLA is signed

### Pass Review

Review happens in two stages:

1. **Automated checks.** CI and automated review run first. Fix any
   failing checks before asking for human review.
2. **Maintainer review.** A maintainer reviews for correctness, design,
   tests, and documentation. Only a maintainer can approve and merge.
   External contributors cannot merge their own pull requests.

Be ready to iterate. Address review comments with follow-up commits. Do
not force-push while a review is in progress unless a maintainer asks you
to.

If you disagree with a review comment, explain your reasoning and the
trade-off in a reply. Let the maintainer make the final call.

#### Review Timeline

Maintainers are a small team at launch. Clear pull request descriptions,
small focused changes, and passing tests get reviewed fastest. Expect up
to 5 business days for review.

### After Your Pull Request Is Merged

A maintainer merges your pull request with a merge commit (not a
squash), so every commit on the branch reaches `main` and must pass
`poe check` on its own. Once merged, the linked issue closes
automatically. Sync your fork to pick up your own
merged change, then delete your branch:

```bash
# Sync
git checkout main
git fetch upstream
git merge upstream/main
git push origin main

# Delete your local branch and the branch on your fork
git branch -d <your-branch>
git push origin --delete <your-branch>
```

Congratulations! You have contributed to DataPrune. Comment on your next
`help wanted` issue to start again.

## License

By contributing to DataPrune, you agree that your contributions will be
licensed under the [LICENSE](LICENSE) file in the root directory of this
source tree.

## Appendix A. Release and Versioning (maintainers only)

- Bump the package version in `pyproject.toml` for each release; this is
  the version users install and report in issues (`dataprune --version`).
- Keep `ADAPTER_API_VERSION` separate from the package version. It changes
  only for breaking adapter-contract changes (signature, return shape,
  semantics, or error behavior).
- When `ADAPTER_API_VERSION` changes, update every built-in adapter in the
  same release, note the migration impact in [CHANGELOG.md](CHANGELOG.md),
  and make sure [docs/adapter-protocol.md](docs/adapter-protocol.md)
  reflects the new contract before publishing.
