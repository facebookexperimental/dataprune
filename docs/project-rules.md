# Project rules

Project rules for humans and coding agents working in this repo; follow
them on every change. `CONTRIBUTING.md` has setup, checks, and
submission detail; `adapter-protocol.md` is the adapter contract.

## Architecture (the main rule)

- The package is laid out by layer under `src/dataprune/`: the generic,
  warehouse-agnostic pipeline is discover → validate (guards) →
  evidence → notify → record → review → emit. DataPrune recommends
  removals and never deletes anything itself.
  - `core/` is the pipeline: guards, pipeline, config, emit,
    evidence, models, runs, recommendations, hold rules.
  - `services/` holds the decision services, beside `core/`.
  - `storage/` holds storage contracts (`contracts.py`,
    `keep_alive/contract.py`) and the implementations
    (`sqlite_backend.py`).
  - `adapters/` holds the concrete adapters (`*_adapter.py` and other
    provider implementations). The adapter
    boundary is `adapters/protocols.py` plus `adapters/options.py`,
    with its private implementation in `adapters/_registry.py`,
    `adapters/_contract.py`, `adapters/_accessors.py`,
    `adapters/_seconds_options.py` and `adapters/_values.py`,
    not adapters.
  - `notifiers/` holds the notifier protocol and the built-in
    notifiers.
  - `cli/` is the command layer: `app.py` (the composition root),
    `commands/` (per-command logic and Click wiring), and the shared
    helpers (`config.py`, `context.py`, `options.py`, `output.py`,
    `protocols.py`, `store.py`). The console entry point is
    `src/dataprune/_entry.py`, outside `cli/`.
- `cli/app.py` is the composition root: it is exempt from the import
  boundary and wires the concrete pieces (adapter registry and
  discovery, the SQLite store). The
  no-name-branching rule still applies to it. `cli/commands/` holds
  the per-command logic and the Click wiring for those commands (the
  commands, groups and options), depends on services, core, storage
  contracts and boundary, the adapter boundary, and
  `notifiers/builtins.py`, and never imports `cli.app`. `cli/app.py`
  holds the Click group, the per-invocation context, adapter/store
  construction, and command registration. Flags repeated across
  commands live once in `src/dataprune/cli/options.py` as shared
  decorators (`config_option`, `table_option`, ...); a command uses
  the shared decorator, never a second inline copy.
- No module — `cli/app.py` included — branches on an adapter's
  name or keys data by adapter name. Except for `cli/app.py`, core
  never imports a concrete adapter. It reaches adapters only through
  the boundary (`adapters/protocols.py`, `adapters/options.py` and
  their private modules): the providers (`UsageProvider`,
  `SchemaProvider`, and the optional providers), the hook accessors
  and the option specs. The same discipline holds for
  the store: core (except `cli/app.py`) reaches it only through
  narrow protocols (`RecommendationGetter`, `DecisionRepo`,
  `RunQuery`), never the concrete SQLite implementation. The
  command layer reaches the store through the services bundle
  (`services/bundle.py`); the shared helpers read through the
  narrow protocols in `cli/protocols.py`.
- The import rules are per folder; `tests/layering_table.py` is the
  one table that states them (`IMPORT_RULES`), with the exemptions
  listed in `EXEMPTIONS`.
  A use outside the table, or an exemption that no longer holds or is
  no longer needed, fails.
- For the import rule, everything under `src/dataprune/adapters/` except
  the boundary files is adapter-side, including adapter registration
  (`adapters/__init__.py`), `discovery.py` and `schema_shapes.py`; the
  registry dict and `lookup_adapter_class` live in `_registry.py`;
  the package re-exports the registry, and the lookup stays private.
  `protocols.py` exports only the adapter-author surface.
- Warehouse-specific behavior lives in the adapter and reaches core
  only through the protocol: optional methods, declared capabilities
  (`declared_capabilities`), and optional attributes and methods
  probed by name. Each needs a default that preserves existing
  behavior, documented in `adapter-protocol.md`; document any
  hook you add (some existing hooks are not yet listed there).
- Adding an adapter must not require editing core. If it seems to,
  first add or extend a generic hook in its own core PR (with its
  default and tests), then use it from the adapter.
- `tests/repo/test_layering.py` enforces, via AST checks: adapters must not
  import guards; core may import adapters only via the boundary;
  core may reach the store only via narrow protocols
  (`cli/app.py` exempt); only `_entry.py` imports `cli/app.py`;
  nothing outside `cli/` imports `dataprune.cli`; Click wiring lives
  in `cli/` only; `click` is imported only by `cli/`; one shared
  Console in `cli/` (in `output.py`); no `sqlglot` import in the dbt adapter; no
  adapter-name string literal in core or `cli/app.py` or the adapter
  boundary modules in a branching or dispatch position, with an empty
  allowlist; every `dataprune.*` import fits the importer's row, and
  the exemptions are exact. The literal check is a tripwire:
  indirection (constants imported from another module, built strings,
  isinstance on concrete classes) is still enforced by review.
- `tests/repo/test_core_purity.py` enforces: core never prints or exits.

## Safety (fail closed)

- When evidence is missing, partial, stale, unauthorized, or errors
  out, the column is kept: reported as UNKNOWN or NOT EVALUATED,
  never proven unused. Unknown is not zero (an `Unknown` or `Failed`
  `query_count` is not `Known(0)`; an unknown kind is not `native`;
  unknown lineage is not "no consumers").
- Provider errors surface; they are never swallowed into a clean
  result. Do not catch an error and continue as if the check passed.
- Approval and emit gating are never weakened to make a test pass.
  If a test cannot pass with the gating intact, the test is wrong.
- Two deliberate exceptions: a capability the adapter explicitly
  declares absent (`declared_capabilities`) reads NOT APPLICABLE and
  emit proceeds with a visible warning; with no keep-alive provider
  wired, the keep-alive guard allows all columns with a warning (the
  offline demo posture). Do not change either without an issue.
- Output safety: warehouse-derived names never print raw; flag exact
  names at the source and escape once at the sink, as described in
  [docs/output-safety.md](output-safety.md).

## Naming

- One word per concept; see [glossary.md](glossary.md).
  New names must match the glossary; do not introduce a synonym for a
  concept that already has a word.

## Code quality

- Small single-purpose functions; descriptive names; type hints on
  public functions.
- No dead or commented-out code, and no speculative abstractions.
  Build only what the change needs.
- Reuse existing helpers (quoting, escaping, identifier and expiry
  handling) instead of re-implementing them; follow the patterns of
  the module you touch; keep diffs focused.
- Validate inputs at boundaries (config, CLI, adapter results):
  invalid values are errors, never silent defaults.
- Code says what it does; comments say only why. Docstrings follow
  the Google style in `code-style.md`; when a block needs a
  comment to say what it does, rename or extract instead.
- After the first release, store schema changes add a new migration
  step; migration steps must be idempotent; never edit a shipped
  step or the baseline `SCHEMA` in
  `src/dataprune/storage/sqlite_schema.py`. A store without this
  build's application_id stamp is refused, never migrated.
- A new run-record key bumps `RUN_RECORD_VERSION`
  (`core/runs.py`). Readers refuse a record newer than their
  version with an upgrade line, so an earlier build never misreads
  a newer record.
- A new evidence-payload key bumps `EVIDENCE_VERSION`. Older
  builds treat a newer payload as a cache miss and re-scan.
- A change in what a config key means bumps the config `version`
  (`CONFIG_VERSION` in `core/config.py`). Older builds refuse a
  newer config at load.

## Tests

- Every bug fix ships a regression test that fails before the fix.
- Test behavior (verdicts, exit codes, emitted output), not wording
  or internals.
- One behavior per test; never copy an existing test with a weaker
  input.
- Name tests after the behavior they protect, never after a review
  or ticket label.
- Real SQL is executed against fixtures, not just string-matched.
- Fakes use recorded real shapes: return what the real backend
  returns, including its failure modes, not a convenient subset.

## Pull requests

- Features, refactors, and multi-part fixes ship as a
  stack of small, single-theme PRs, each aiming for at
  most ~500 changed non-test lines.
- Chained bases: the first PR targets `main`, and each
  next PR targets the previous PR's branch. Titles are
  "<Topic> k/N: <theme>", and bodies link the stack.
- Every PR in the stack passes `poe check` on its own
  and is safe if merged alone: no fail-open intermediate
  state; unfinished capabilities stay unregistered or
  fail closed.
- Stacks merge bottom-up.
- PRs land as merge commits, so every commit must pass `poe check`
  on its own.
- Update docs and `CHANGELOG.md` (with migration notes for breaking
  changes) when behavior, CLI, config, or output changes; regenerate
  the config reference with `poe docs` when a config model changes.

## Hygiene (public repository)

- No secrets, credentials, internal hostnames, ticket or task
  numbers, review labels, or people's names in code, comments,
  tests, commit messages, or docs.
- Exceptions: CONTRIBUTORS.md, the README contributors list, and
  package metadata may name people.
