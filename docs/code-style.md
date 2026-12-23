# Code style

Code says what it does; comments say only what code cannot say. When a
block needs a comment to say what it does, rename, extract a small
function, or name a constant instead.

- **Comment only the why:** safety invariants (fail closed; unknown is
  not zero; recommend, never delete), ordering dependencies,
  external-system behavior, non-obvious trade-offs.
- **Present tense, current behavior.** Leave out history ("used to",
  "previously", "as before", "no longer", "follow-up"), ticket,
  review, finding, PR, or gate labels, people, and dates.
- **Docstrings** follow the Google style:
  - Module docstring: one short paragraph covering what the module
    does and where it sits in the pipeline.
  - Public functions, methods, and classes: a one-line summary in
    the imperative; a short note paragraph when behavior is
    non-obvious (fail-closed, side effects, ordering, process exits,
    e.g. "Exits with status 1 when …"); `Args:` listing every
    parameter except self/cls, one short line each, describing
    meaning, not type; `Returns:` unless the function returns None,
    spelling out tuple parts and what None or a sentinel means;
    `Raises:` listing the exceptions a caller should handle.
  - An Args entry that only restates the parameter name is noise;
    describe meaning, units, defaults, or what None means.
  - Class docstrings document constructor arguments in `Args:` (no
    separate `__init__` docstring), plus `Attributes:` when public
    attributes are not obvious.
  - Private helpers: a one-line summary; a note or sections only
    when something is non-obvious.
  - Click command and group functions: the docstring is the `--help`
    text, so no sections. Options are documented by `help=`.
  - Click option decorators and Click parameter callbacks have
    signatures fixed by Click. They get one line naming the option
    and its meaning or default, with no sections.
  - Methods that implement a protocol or hook: one line pointing
    to it, plus a note only where behavior differs.
  - Wrap docstring lines at 100 columns; a summary that does not
    fit on one line becomes a summary plus a note paragraph.
  - Anything longer is design documentation: move it to `docs/`,
    or drop it if docs already cover it.
- **Inline comments:** one or two lines, placed above the code they
  explain, wrapped at 100 columns.
- **Public extension points** — adapter protocols and hooks, adapter
  options, storage and hold contracts, and the notifier
  protocol — state their contract (defaults, failure behavior)
  completely, but briefly.
- **User-facing text is product copy:** Click command docstrings (which
  become `--help`), `Field(description=...)`, and messages. Keep it
  accurate and short. Every `--help` change is deliberate and listed.
  If a `Field` description changes, regenerate
  `docs/configuration.md` with `python scripts/generate_config_reference.py`.
- **No commented-out code.** A TODO is allowed only with an issue link.
- **Never silently lose a safety reason.** When shortening or deleting
  a comment that explains fail-closed behavior or an ordering, keep
  its point: in one short line, in a name, or in a test name.

Google-style example:

```python
def open_store(path, *, read_only=False):
    """Open the store at path.

    A missing store reads as absent in read-only mode.

    Args:
        path: Store file to open.
        read_only: Never create or migrate the store; a missing store reads as absent.

    Returns:
        Open store handle.

    Raises:
        StoreBusyError: The store is locked by another process.
    """
```
