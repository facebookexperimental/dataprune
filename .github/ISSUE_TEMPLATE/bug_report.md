---
name: Bug report
about: Report something that is not working
title: "[Bug] "
labels: [bug]
---

Redact secrets, production data, and sensitive table and column names from everything you paste below. Do not file security issues here; report them via https://bugbounty.meta.com instead of opening a public issue.

## Describe the bug

What happened, and what did you expect instead?

## To reproduce

Commands run, config used, and input that triggers it:

```bash
dataprune scan --adapter duckdb --no-notify --max-prune-fraction 0.5
```

## Actual behavior

Paste the full terminal output (and traceback, if any), untrimmed.

## Environment

- DataPrune version (`dataprune --version`):
- Python version:
- OS:
- Install method (editable checkout, wheel built from source):
- Adapter:

## Additional context

Anything else that helps reproduce or fix it.
