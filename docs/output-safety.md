# Output safety

DataPrune prints text it does not control: names from adapters and the
dbt manifest, reasons, errors, warnings, and plugin output. Terminals
act on control sequences, bidi overrides, and invisible characters, and
a copied command can silently name a different object than the one
shown. Exact names drive DDL, holds, and decisions, so names are kept
exact at the source, flagged there, and escaped once at the sink.

## The character model

| Set | Members | Display (`display_text`) | Reveal (`reveal_text`) | DDL | Source verdict | `approve --force` |
| --- | --- | --- | --- | --- | --- | --- |
| REFUSE (terminal-active) | C0, DEL, C1, U+2028/9, U+202A–E, U+2066–9, U+206A–F, lone surrogates | escape | escape | refuse the item | `keep` + `unsafe_name` blocker | refused |
| HIDDEN (invisible spoofers) | Default_Ignorable minus EXEMPT, MARKS, and REFUSE, plus U+FFF9–FFFB | escape | escape | emit + revealed comment | REVIEW | allowed |
| MARKS | LRM U+200E, RLM U+200F, ALM U+061C | unchanged | escape | emit + revealed comment | none | allowed |
| SPACES | Zs other than U+0020 | unchanged | escape | emit + revealed comment | REVIEW | allowed |
| EXEMPT | ZWJ U+200D, ZWNJ U+200C, all variation selectors | unchanged | unchanged | emit, no comment | none | allowed |

`display_text` escapes REFUSE and HIDDEN characters as visible `\n`,
`\r`, `\t`, `\uXXXX` escapes (or `\UXXXXXXXX` above the BMP, so a tag
character cannot be misread as a shorter escape plus a digit); it is
idempotent, its output is ASCII, and healthy scripts (accents, CJK,
emoji, Persian with ZWNJ, RTL text with marks, Japanese full-width
spaces) print unchanged. Only the three registry subdivision
flags (England, Scotland, Wales) pass unchanged; every other
tag sequence escapes, since a run of flag-looking sequences
can spell hidden text.
`reveal_text` also escapes MARKS and SPACES, for identifiers that must
be seen exactly. The predicates are `has_refuse_chars`,
`has_hidden_chars` (HIDDEN or SPACES), and `needs_reveal`
(`reveal_text` would change the text). The Default_Ignorable table is
hardcoded in `core/text.py` (Python's `unicodedata` has no such
property) and checked against the published list in tests. The Zs
table is hardcoded the same way, and checked against the category
scan under the running Python.

U+180E, the Mongolian vowel separator, stays HIDDEN: it has rendered
invisibly since Unicode 6.3, so it is a real look-alike vector, and
Mongolian identifiers in warehouses are rare. A name holding it is
escaped in display text and flagged to review, like any other HIDDEN
name, rather than exempted; the healthy corpus keeps one such name,
whose DROP line stays byte-identical with a revealed comment above
it, as the expected diff.

## The two output kinds

- **Exact payloads** print the real object: DDL statements and
  suggested commands. A DDL item whose name holds a REFUSE character
  is refused before anything is recorded; the other items emit
  normally and the exit code is 1. The refusal shows the name as an
  `ensure_ascii` JSON string. A name that `needs_reveal` emits exactly
  with a revealed comment line. A suggested command whose table or
  column argument `needs_reveal` uses a `<TABLE>` or `<COLUMN>`
  placeholder, with the exact name next to it — revealed, plus the
  JSON-escaped exact string — in every channel (CLI, chat text, and
  cards, as well as rekey reports); after substitution the command
  prints plainly, with no backslash doubling, so it pastes back to
  the exact argv.
- **Display text** is everything else: summaries, reports, warnings,
  and messages. Each sink escapes it through the policy:
  `display_text` for terminal text, the same policy through
  `comment_line` for comment lines in exact output (withheld,
  rejected, and cleanup-list headers included), and
  `escape_markdown_text` for report-file fields. A stream guard on
  stdout and stderr escapes anything that reaches them raw,
  including logging, warnings, and tracebacks, while passing CRLF
  through and escaping a bare carriage return. The cleanup list is
  not refused: its JSON is ASCII, which the pin test in
  `tests/repo/test_cleanup_ascii.py` enforces. The snippet is
  comment lines, then one JSON document: consumers strip the
  `#` lines and parse the rest as JSON, never as a Python
  literal, so a non-BMP name's surrogate pair joins back into
  the real character.

## Source flagging and approval

A scan flags identifiers at the source: REFUSE names get verdict
`keep` with the `unsafe_name` blocker and a reason naming the
revealed name; HIDDEN or SPACES names route to REVIEW with the
`hidden_name` blocker. An `unsafe_name` or `hidden_name` blocker
appearing on an APPROVED row supersedes the approval; the supersede
and the approval reset touch APPROVED rows only, never EMITTED ones. `approve` refuses REFUSE names even with
`--force`, checking the column and the effective table
(relation included). Lone surrogates are refused at identifier
boundaries (adapter results, identifier options, the actor,
hold-file keys, and manifest names); paths that are not UTF-8
keep working and are shown
through `display_path`, never crashing.

## Contributor rule

Never print a warehouse-derived name raw. Build exact payloads from
argv and validated lines (`shell_command`, `exact()`), decide
placeholders with `needs_reveal`, and let the guard be the backstop,
not the plan: do not add raw file-descriptor writes, a second
`Console`, or markup-parsed strings carrying data. The AST rule in
`tests/repo/test_output_guard.py` enforces the bypass and markup
rules.

## Non-goals

Confusables and normalization (NFC versus NFD, homoglyphs), and
rendering differences on TTYs and Windows consoles.
