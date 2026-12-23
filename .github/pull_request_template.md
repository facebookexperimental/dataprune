## What

What this change does.

## Why

Link the issue and explain the problem it solves.

## How

Key design choices and anything a reviewer should examine closely. If you change an adapter protocol, config schema, or report format, state it here.

## Testing

Commands you ran and their results. List new tests added. For adapter changes, confirm contract, unit, and integration tests.

## Docs and Config Impact

New config options or CLI flags, report changes, migration steps, and docs updated.

## Checklist

- [ ] This pull request links an issue with `Fixes #<issue-number>`
- [ ] This branch contains one logical change only
- [ ] `pytest -q` passes locally
- [ ] `poe check` passes
- [ ] Tests were added. Bug fixes include a regression test.
- [ ] Documentation was updated in this branch if config, CLI, report output, or adapters changed
- [ ] An example was added or updated if an adapter changed
- [ ] This change contains no secrets, credentials, tokens, or production data
- [ ] CI's package check passes
- [ ] CLA is signed
