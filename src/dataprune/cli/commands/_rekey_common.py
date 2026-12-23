# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Helpers for `hold rekey`.

Flag validation, adapter and offline-options resolution, the
store-item report lines (with the emission-places line), the
`hold rekey` re-run command, today's id-clash text, and today's
`--to` refusal.
"""

from __future__ import annotations

import sys
from typing import Any, Literal

import click
from rich.text import Text

from dataprune.adapters._contract import AdapterContractError
from dataprune.adapters.protocols import AdapterError, AmbiguousTableError
from dataprune.cli.commands._old_spellings import canonical_failure_message
from dataprune.cli.config import (
    offline_adapter_options,
    resolve_offline_hook_options,
)
from dataprune.cli.output import (
    console,
    exact,
    exit_contract_error,
    exit_message,
    exit_usage,
)
from dataprune.core.config import DataPruneConfig
from dataprune.core.keep_alive.holds import (
    RekeyItem,
    canonical_table_for_adapter,
    rekey_command,
)
from dataprune.core.recommendations import normalize_adapter_name
from dataprune.core.text import (
    display_text,
    escape_comment_text,
    needs_reveal,
    placeholder_exact_note,
)


def hold_rekey_command(
    *,
    adapter: str | None = None,
    adapter_options: tuple[str, ...] = (),
    table: str | None = None,
    from_table: str | None = None,
    to_table: str | None = None,
    dry_run: bool = False,
    store_path: str | None = None,
    config: str | None = None,
) -> str:
    """One `hold rekey` command line: the store remedy."""
    return rekey_command(
        adapter=adapter,
        adapter_options=adapter_options,
        table=table,
        from_table=from_table,
        to_table=to_table,
        dry_run=dry_run,
        store_path=store_path,
        config=config,
    )


def hold_rekey_rerun(
    adapter_name: str,
    adapter_options: tuple[str, ...],
    table: str | None,
    from_table: str | None,
    to_table: str | None,
    store_path: str | None,
    config: str | None,
) -> str:
    """The pasteable `hold rekey` command that re-runs this invocation."""
    return hold_rekey_command(
        adapter=adapter_name,
        adapter_options=adapter_options,
        table=table,
        from_table=from_table,
        to_table=to_table,
        store_path=store_path,
        config=config,
    )


def rekey_to_refusal(target: str, suggested: tuple[str, ...] = ()) -> str:
    """Today's rekey `--to` refusal for a non-canonical target.

    Byte-identical to the explicit-mapping check's text: the
    canonical spelling comes from the refusal's suggestion.
    """
    canonical = f" The canonical spelling is {suggested[0]!r}." if suggested else ""
    return (
        f"cannot rekey to {target!r}: it is not a canonical table.{canonical} "
        "rekey --to must name the canonical table a scan matches, "
        "or holds move to a key no scan matches"
    )


def rekey_id_clash_text(clash: Any) -> str:
    """Today's id-clash refusal: the store cannot be repaired automatically."""
    e = escape_comment_text
    return (
        f"could not rekey store rows: {e(clash.table)}.{e(clash.column)} cannot "
        f"move to {e(clash.target)}: its recommendation id {e(clash.rec_id)} is "
        f"already used by the row stored under {e(clash.holder_table)}."
        f"{e(clash.column)}, which an earlier DataPrune build rekeyed without "
        "changing its id. Nothing was changed. This store cannot be repaired "
        "automatically: move it aside and rescan "
        "(its decisions are not carried over)."
    )


def _rekey_explicit_lines(
    item: RekeyItem,
    *,
    adapter: str | None,
    adapter_options: tuple[str, ...] = (),
    store_path: str | None,
    config: str | None,
    commented: bool = False,
) -> list[str]:
    """Explicit-mapping lines for an ambiguous or unmappable item.

    Commented lines carry a ``#`` prefix, so pasting the
    block runs nothing: they are for a key that may be
    another adapter's or another project's, and the operator
    uncomments one only after deciding the key is theirs.
    """
    prefix = "    # " if commented else "    "

    def command(from_table: str, to_table: str) -> str:
        return hold_rekey_command(
            adapter=adapter,
            adapter_options=adapter_options,
            from_table=from_table,
            to_table=to_table,
            store_path=store_path,
            config=config,
        )

    lines: list[str] = []
    if item.candidates:
        for candidate in item.candidates:
            lines.append(prefix + command(item.table, candidate))
    else:
        lines.append(prefix + command(item.table, "<canonical>"))
    return lines


def _print_report_line(line: str) -> None:
    """Print one rekey report line, exactly even in a minimal locale.

    When stdout's encoding cannot encode the line, it goes
    out as UTF-8 bytes through the exact path instead of the
    console, so a non-ASCII spelling never raises mid-report.
    """
    encoding = getattr(sys.stdout, "encoding", None) or "utf-8"
    try:
        line.encode(encoding)
    except (UnicodeEncodeError, LookupError):
        exact([line + "\n"])
    else:
        console.print(Text(line))


def _rekey_error_text(exc: BaseException) -> str:
    """Error text ready for rekey's own re-run line.

    A trailing ``Re-run the command.`` sentence is dropped
    since rekey appends its own, and trailing periods are
    stripped before the ``. Re-run …`` join, so the message
    never doubles either.
    """
    text = escape_comment_text(str(exc)).rstrip()
    if text.endswith("Re-run the command."):
        text = text[: -len("Re-run the command.")].rstrip()
    return text.rstrip(".")


def _placeholder_note_lines(item: Any) -> list[str]:
    """Exact note for an item whose explicit command used a placeholder."""
    if needs_reveal(item.table):
        return [f"      {placeholder_exact_note('Table', item.table)}"]
    return []


def _rekey_verb(kind: str) -> str:
    """The report verb for a rekey item kind."""
    return {
        "tag": "Tag",
        "hold": "Hold",
        "rejected": "Rejection",
        "approved": "Approval",
        "proposed": "Recommendation",
        "emitted": "Emitted",
    }.get(kind, kind)


def render_rekey_item(
    item: RekeyItem,
    *,
    adapter: str | None,
    adapter_options: tuple[str, ...] = (),
    store_path: str | None,
    config: str | None,
    tense: Literal["applied", "planned"] = "applied",
) -> list[str]:
    """Report lines for one `hold rekey` item.

    Every status a store item carries. The planned tense says
    what a refused run would have done, for the pre-write
    refusal listing; a dry run keeps the applied tense.
    """
    lines: list[str] = []
    source = display_text(f"{item.table}.{item.column}")
    target = display_text(str(item.target)) if item.target is not None else None
    verb = _rekey_verb(item.kind)
    if tense == "planned" and item.status in ("move", "reset", "merge", "subsumed"):
        detail = {
            "move": "would move",
            "reset": "would move and reset the approval",
            "subsumed": "would retire: the target already decides it for at least as long",
        }.get(item.status)
        if item.status == "merge":
            detail = "would merge onto the target's proposed row"
            if item.emission_not_carried:
                detail += ", without the approval and emission"
        lines.append(f"  {verb} {source} -> {target}.{display_text(item.column)} ({detail})")
        return lines
    if item.status == "merge":
        what = {
            ("keep_alive",): "its keep-alive hold",
            ("reject",): "its rejection",
            ("reject", "keep_alive"): "its rejection and keep-alive hold",
            ("approve", "emit"): "its approval and emission",
            ("keep_alive", "approve", "emit"): "its keep-alive hold, approval and emission",
        }.get(tuple(item.carried))
        retired = "the old row is retired, its history kept"
        reset = "approval reset: needs approving again; " if item.kind == "approved" else ""
        if item.emission_not_carried:
            detail = (
                "approval and emission not carried: the canonical row is for a "
                "different relation or source; "
                + (f"merged onto the target's proposed row: {what}; " if what else "")
                + retired
            )
        elif what:
            detail = f"{reset}merged onto the target's proposed row: {what}; {retired}"
        elif reset:
            detail = f"{reset}{retired}"
        else:
            detail = f"nothing to carry; {retired}"
        lines.append(f"  {verb} {source} -> {target}.{display_text(item.column)} ({detail})")
    elif item.status == "move" and item.kind == "emitted":
        lines.append(
            f"  {verb} {source} -> {target}.{display_text(item.column)} "
            "(moved; still emitted as recorded; a later scan re-proposes it "
            "if it reads the table at a different relation)"
        )
    elif item.status == "move":
        lines.append(f"  {verb} {source} -> {target}.{display_text(item.column)} (moved)")
    elif item.status == "reset":
        lines.append(
            f"  {verb} {source} -> {target}.{display_text(item.column)} "
            "(approval reset: needs approving again)"
        )
    elif item.status == "subsumed":
        lines.append(
            f"  {verb} {source} -> {target}.{display_text(item.column)} "
            f"(already decided under {target} for at least as long; "
            "old row retired, its history kept)"
        )
    elif item.status == "conflict":
        lines.append(
            f"  {verb} {source} -> {target}.{display_text(item.column)} "
            f"(conflict: {target} already holds a different decision; left unchanged)"
        )
    elif item.status == "ambiguous":
        names = (
            ", ".join(display_text(c) for c in item.candidates)
            if item.candidates
            else "unknown tables"
        )
        if item.stale:
            owner = (
                "another adapter's or another project's"
                if item.source == "tag"
                else "another project's"
            )
            lines.append(
                f"  {verb} {source}: stale key that no single table replaces "
                f"(matches {names}); it may be {owner} "
                "key. Only if it is yours, map it explicitly:"
            )
        else:
            lines.append(
                f"  {verb} {source}: ambiguous (matches {names}); "
                "pick one with an explicit mapping:"
            )
        lines.extend(
            _rekey_explicit_lines(
                item,
                adapter=adapter,
                adapter_options=adapter_options,
                store_path=store_path,
                config=config,
                commented=item.stale,
            )
        )
        lines.extend(_placeholder_note_lines(item))
    elif item.status == "unmappable":
        if item.stale:
            owner = (
                "another adapter's or another project's"
                if item.source == "tag"
                else "another project's"
            )
            lines.append(
                f"  {verb} {source}: stale key that no table matches; it may be "
                f"{owner} key. Only if it is yours, map it with --from/--to "
                "to its table."
            )
            lines.extend(_placeholder_note_lines(item))
        else:
            lines.append(
                f"  {verb} {source}: no table matches; map it explicitly with --from/--to:"
            )
            lines.extend(
                _rekey_explicit_lines(
                    item,
                    adapter=adapter,
                    adapter_options=adapter_options,
                    store_path=store_path,
                    config=config,
                    commented=item.stale,
                )
            )
            lines.extend(_placeholder_note_lines(item))
    elif item.status == "unclassifiable":
        lines.append(
            f"  {verb} {source}: cannot map this spelling without more information; "
            "pass --config with the adapter options that resolve it"
        )
    elif item.status == "unowned":
        lines.append(
            f"  {verb} {source}: not moved: it names {target} only through the "
            "defaults or a partial spelling, so it may be another table's key; "
            "if it is this table's, map it explicitly:"
        )
        lines.extend(
            _rekey_explicit_lines(
                item,
                adapter=adapter,
                adapter_options=adapter_options,
                store_path=store_path,
                config=config,
            )
        )
        lines.extend(_placeholder_note_lines(item))
    elif item.status == "changed":
        lines.append(f"  {verb} {source}: changed since planning; re-run rekey to retry it")
    else:
        lines.append(f"  {verb} {source}: {item.status}")
    return lines


def _validate_rekey_flags(from_table: str | None, to_table: str | None, table: str | None) -> None:
    """Check the --from/--to/--table flag shape, or raise a usage error."""
    if (from_table is None) != (to_table is None):
        raise click.UsageError("rekey needs both --from and --to, or neither")
    if table is not None and from_table is not None:
        raise click.UsageError("rekey takes --table or --from/--to, not both")


def _resolve_rekey_adapter(
    adapter: str | None,
    adapter_options: tuple[str, ...],
    cfg: DataPruneConfig,
    resolved_config: str | None,
    config_source: str | None,
    command: str = "hold rekey",
) -> tuple[str, dict[str, str | None]]:
    """Resolve the adapter name and its offline hook options, or refuse."""
    adapter_name = adapter or (cfg.adapter.type if "type" in cfg.adapter.model_fields_set else None)
    if adapter_name is None:
        exit_usage("rekey needs --adapter or adapter.type in config")
    adapter_name = normalize_adapter_name(adapter_name)
    try:
        flags = offline_adapter_options(command, adapter_options, adapter_name=adapter_name)
        hook_options = resolve_offline_hook_options(
            adapter_name,
            flags=flags,
            cfg=cfg,
            config_label=resolved_config or config_source,
            explicit_adapter=True,
        )
    except AdapterContractError as exc:
        exit_contract_error(exc)
    except AdapterError as exc:
        exit_message(escape_comment_text(str(exc)), stderr=True)
    return adapter_name, hook_options


def _canonicalize_rekey_table(
    adapter_name: str, table: str | None, hook_options: dict[str, str | None]
) -> str | None:
    """Canonicalize the --table spelling, or refuse."""
    canonical_table: str | None = None
    if table is not None:
        try:
            canonical_table = canonical_table_for_adapter(adapter_name, table, hook_options)
        except AmbiguousTableError as exc:
            exit_usage(escape_comment_text(str(exc)))
        except AdapterContractError as exc:
            exit_contract_error(exc)
        except AdapterError as exc:
            exit_message(escape_comment_text(str(exc)), stderr=True)
        except ValueError as exc:
            # A raising canonical hook: refuse cleanly, never a traceback.
            exit_message(escape_comment_text(str(exc)), stderr=True)
        except Exception as exc:  # noqa: BLE001 - a raising canonical hook refuses the rekey
            exit_message(canonical_failure_message(adapter_name, table, exc), stderr=True)
    return canonical_table
