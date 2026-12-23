# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Evidence command and reuse: stored-evidence checks, overlays and rendering."""

from __future__ import annotations

import re
import sys
import warnings
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from typing import Any

import click
from rich.text import Text

from dataprune import __version__
from dataprune.adapters._contract import AdapterContractError
from dataprune.adapters.options import AdapterOptionsError, ResolvedOptions
from dataprune.adapters.protocols import AdapterError, AmbiguousTableError
from dataprune.cli.commands._old_spellings import (
    refuse_old_decision_rows,
    refuse_old_spelling_run,
)
from dataprune.cli.commands.scan import scan_tables
from dataprune.cli.config import (
    apply_lineage_guard_default,
    apply_overrides,
    load_config_auto,
    parse_adapter_options,
    refuse_adapter_block_mismatch,
    resolve_adapter_options,
)
from dataprune.cli.context import CommandContext, pass_command_context
from dataprune.cli.options import (
    HELP_CONTEXT_SETTINGS,
    adapter_name_option,
    adapter_option,
    column_filter_option,
    config_option,
    max_prune_fraction_option,
    store_option,
    table_option,
)
from dataprune.cli.output import (
    console,
    exit_contract_error,
    exit_message,
    exit_no_evidence_card,
    exit_usage,
    print_adapter_warnings,
    stderr_status,
    summarize_data_source_failures,
)
from dataprune.cli.store import resolve_store
from dataprune.core.config import DataPruneConfig
from dataprune.core.evidence import (
    format_reuse_footer,
    format_reuse_header,
    format_reuse_sources,
    format_scan_instant_seconds,
    parse_scan_instant,
    pipeline_result_from_record,
    render_funnel_console,
    render_single_card_console,
)
from dataprune.core.evidence_overlay import (
    apply_live_store_overlays,
    expired_hold_names,
)
from dataprune.core.keep_alive.holds import (
    canonical_table_for_adapter,
    remedy_adapter_options,
    spelling_set_for_adapter,
)
from dataprune.core.paths import probe_path
from dataprune.core.recommendations import (
    DecisionAction,
    Recommendation,
    normalize_adapter_name,
)
from dataprune.core.runs import RunRecord, evidence_config_values
from dataprune.core.text import display_path, escape_comment_text
from dataprune.services.bundle import Services, ServicesFactory
from dataprune.services.emit_readiness import store_read_refusal
from dataprune.services.recommendations import RecommendationService
from dataprune.services.runs import ReuseExpectations, ReuseRefusal
from dataprune.services.scan import SCAN_HALT_EXIT_CODE
from dataprune.storage.contracts import (
    StorageError,
    StoreBusyError,
    StoreTooNewError,
    StoreUnavailableError,
    StoreUnreadableError,
)


def _both_streams_are_terminals() -> bool:
    """Whether stdout and stderr are both terminals (so tests can pin the terminal path).

    The stderr copy is skipped only when both are terminals: with
    stdout on a terminal and stderr redirected to a file, the
    header must still reach the file.
    """
    return sys.stdout.isatty() and sys.stderr.isatty()


def _parse_max_age(value: str) -> timedelta:
    """Parse ``--max-age``: ``24h``, ``7d``, ``90m``, ``60s``; a bare number is seconds.

    Zero disables reuse (every record is older than zero). Raises
    ValueError on anything else; the command turns it into a usage error.
    """
    text = value.strip().lower()
    match = re.fullmatch(r"(\d+(?:\.\d+)?)\s*([smhdw])?", text)
    if match is None:
        raise ValueError(
            "expected a duration like '24h', '7d', '90m', '60s', or a bare number of seconds"
        )
    amount = float(match.group(1))
    unit = match.group(2) or "s"
    seconds = amount * {"s": 1, "m": 60, "h": 3600, "d": 86400, "w": 604800}[unit]
    try:
        return timedelta(seconds=seconds)
    except OverflowError as exc:
        raise ValueError(f"duration {value!r} is too large") from exc


def _reused_record_head(kind: str, rec: RunRecord, table: str) -> str:
    """Fallback-note prefix naming a candidate run and its time."""
    return (
        f"evidence: latest {kind} for table '{table}' "
        f"(run {rec.run_id} at {format_scan_instant_seconds(rec.recorded_at)})"
    )


def _reuse_refusal_note(
    refusal: ReuseRefusal,
    *,
    table: str,
    adapter_name: str,
    store_path: str,
    max_age_raw: str,
) -> str:
    """Today's fallback line for a reuse refusal."""
    kind = refusal.kind
    detail = refusal.detail
    if kind == "no_run":
        return (
            f"evidence: no stored run for table '{table}' "
            f"(adapter '{adapter_name}') in {store_path} — running a fresh scan"
        )
    rec = refusal.run.record if refusal.run is not None else None
    if kind == "evidence_not_saved":
        assert rec is not None
        return (
            f"evidence: run {rec.run_id} for table '{table}' has evidence "
            f"{detail['status']} — running a fresh scan"
        )
    if kind == "evidence_missing":
        assert rec is not None
        return f"evidence: no stored evidence for run {rec.run_id} — running a fresh scan"
    if kind == "evidence_undecodable":
        return f"evidence: {detail['error']} — running a fresh scan"
    if kind == "corrupt_run":
        return f"evidence: {detail['error']} — running a fresh scan"
    if kind == "unknown_build":
        return "evidence: this DataPrune build cannot identify its code — running a fresh scan"
    if kind == "unknown_adapter_code":
        return (
            f"evidence: the '{detail['adapter']}' adapter's code "
            "cannot be identified — running a fresh scan"
        )
    assert rec is not None
    head = _reused_record_head("stored run", rec, table)
    if kind == "crashed":
        return f"{head} crashed during {detail['stage']}: {detail['error']} — running a fresh scan"
    if kind == "record_version_older":
        return (
            f"{head} uses an older record version ({detail['record_version']}) "
            f"than this build supports ({detail['supported']}) — running a fresh scan"
        )
    if kind == "halted":
        return f"{head} halted: {detail['reason']} — running a fresh scan"
    if kind == "data_source_failures":
        return f"{head} has data-source failures ({detail['checks']}) — running a fresh scan"
    if kind == "version_mismatch":
        return (
            f"{head} was written by DataPrune {detail['dataprune_version']}, "
            f"this build is {detail['build']} — running a fresh scan"
        )
    if kind == "fingerprint_mismatch":
        return (
            f"{head} does not match the current adapter, config, and adapter "
            "options — running a fresh scan"
        )
    if kind == "unparsable_recorded_at":
        return f"{head} has an unparsable recorded_at — running a fresh scan"
    if kind == "reuse_disabled":
        return (
            f"{head} is not reused: --max-age {max_age_raw} disables reuse — running a fresh scan"
        )
    if kind == "too_old":
        return (
            f"{head} is {detail['age']} old, older than --max-age {max_age_raw} "
            "— running a fresh scan"
        )
    if kind == "future_recorded_at":
        return (
            f"evidence: latest stored run for table '{table}' was recorded in the future "
            f"(at {detail['recorded_at']}, {detail['ahead']} ahead of this clock) "
            "— running a fresh scan"
        )
    raise AssertionError(f"unknown reuse refusal kind {kind!r}")


def _open_evidence_reuse_services(
    store_path: str, *, open_services: ServicesFactory, busy_timeout_seconds: float | None = None
) -> tuple[Services | None, str]:
    """Open the services read-only for evidence reuse, or (None, fallback note).

    The caller closes the services. A missing or busy store falls
    back to a fresh scan with a note naming the reason; a refused
    store (unreadable, newer) propagates for the caller to refuse.
    """
    present, probe_err = probe_path(store_path)
    if not present:
        reason = f"could not be read ({probe_err})" if probe_err is not None else "not found"
        return (
            None,
            (f"evidence: store {store_path} {reason} — running a fresh scan"),
        )
    try:
        return (
            open_services(store_path, read_only=True, busy_timeout_seconds=busy_timeout_seconds),
            "",
        )
    except StoreBusyError:
        # Never leak the raw lock text into the fallback note:
        # read-only commands name the read failure, cleanly.
        return (
            None,
            (
                "evidence: store is busy "
                "(another DataPrune process is writing to it) — running a fresh scan"
            ),
        )
    except StoreUnavailableError as exc:
        return (
            None,
            (f"evidence: store {store_path} could not be read ({exc}) — running a fresh scan"),
        )


def _live_latest_by_column(
    *,
    recommendations: RecommendationService,
    adapter_name: str,
    table: str,
    store_path: str,
) -> dict[str, Recommendation]:
    """Live recommendations for the table through the services.

    A store that cannot be listed refuses instead of silently
    dropping live holds.
    """
    try:
        return recommendations.latest_by_column(adapter_name, table)
    except StorageError as exc:
        # A store error keeps its existing line, naming the store
        # path and the failure.
        exit_message(
            f"Store at {escape_comment_text(display_path(str(store_path)))} "
            f"could not be read: {escape_comment_text(str(exc))}",
            stderr=True,
        )
    except Exception as exc:
        # Live holds come from the store: a non-storage listing
        # failure refuses as a store_read, one escaped line naming
        # the table and the failure, instead of silently dropping
        # live holds.
        exit_message(store_read_refusal(table=table, exc=exc).message, stderr=True)


def _newer_human_decision_note(
    latest: dict[str, Any], rec: RunRecord, card_names: set[str]
) -> str | None:
    """Fallback note when a human decision newer than the scan has no overlay.

    Keep-alive holds and rejections are overlaid onto stored cards;
    any other human decision (approve, reopen, emit, lift) after the
    scan has no overlay semantics, so a fresh scan re-evaluates.
    Tool-recorded events (scan proposals and their carried decisions,
    expiry notes) are ignored; an event with no recorded origin counts
    as a person's decision, so reuse fails closed to a fresh scan, as are
    decisions that predate the scan (the scan already saw them). An
    event with an unparsable recorded_at is corrupt: fail closed with a
    fresh scan instead of reusing.
    """
    scan_moment = parse_scan_instant(rec.recorded_at)
    if scan_moment is None:
        return "evidence: the stored scan has an unparsable recorded_at — running a fresh scan"
    for column, recommendation in latest.items():
        if column not in card_names:
            continue
        for event in recommendation.events:
            if event.origin is not None and event.origin.tool_recorded:
                continue
            action = (
                event.action.value
                if isinstance(event.action, DecisionAction)
                else str(event.action)
            )
            if action in ("keep_alive", "reject"):
                continue
            moment = parse_scan_instant(event.recorded_at or "")
            if moment is None:
                return (
                    f"evidence: {action} decision by {event.actor} for column '{column}' "
                    "has an unparsable recorded_at — running a fresh scan"
                )
            if moment <= scan_moment:
                continue
            return (
                f"evidence: {action} decision by {event.actor} for column '{column}' "
                f"is newer than scan {rec.run_id} — running a fresh scan"
            )
    return None


def _render_reused_evidence(
    rec: RunRecord,
    payload: Any,
    *,
    table: str,
    column: str | None,
    cfg: DataPruneConfig,
    store_path: str | None,
    latest: dict[str, Any] | None,
    now: datetime | None = None,
) -> None:
    """Render stored cards without touching the warehouse.

    Overlays live store holds and rejections, warns when a
    stored hold expired, prints the reuse header (stdout lines,
    stderr copy, footer), then renders. Exits after rendering
    and never returns. Reuse only ever renders clean scans (the
    finder falls back otherwise), so this exits 0; the halted /
    data-source-failure branches stay as defense in depth.
    """
    result = pipeline_result_from_record(rec, payload)
    flipped_store = apply_live_store_overlays(result, latest=latest or {})
    if flipped_store:
        stderr_status(
            f"Warning: live decisions changed {flipped_store} card(s) since scan {rec.run_id}; "
            "funnel counts are the scan's own."
        )
    expired = expired_hold_names(result)
    if expired:
        shown = ", ".join(expired[:10])
        stderr_status(
            f"Warning: stored holds expired for {len(expired)} column(s): {shown} "
            "— use --fresh to re-evaluate."
        )

    header = format_reuse_header(rec, now=now)
    console.print(Text(header, style="bold"))
    resolved_store, _store_source = resolve_store(store_path, config=cfg, default=None)
    console.print(Text(format_reuse_sources(resolved_store)))
    # On a terminal, stdout and stderr show together, so the stderr
    # copy would show the header twice: write it only when not
    # both streams are terminals (the piped case, where stderr
    # carries the header).
    if not _both_streams_are_terminals():
        stderr_status(header)
    if column is not None:
        card = next(
            (c for c in result.evidence_cards if c.column.name == column),
            None,
        )
        if card is None:
            exit_no_evidence_card(column, table)
        parts = render_single_card_console(card, result, synthetic_data=rec.synthetic_data)
    else:
        parts = render_funnel_console(result, synthetic_data=rec.synthetic_data)
    for part in parts:
        console.print(part)
    console.print(Text(format_reuse_footer(rec, now=now), style="dim"))
    for line in summarize_data_source_failures([result], already_grouped=True):
        stderr_status(line)
    sys.exit(SCAN_HALT_EXIT_CODE if result.halted else 1 if result.data_source_failures else 0)


def reuse_stored_evidence(
    *,
    table: str,
    adapter: str | None,
    config_path: str | None,
    adapter_options: tuple[str, ...],
    column: str | None,
    max_prune_fraction: float | None,
    store_path: str | None,
    max_age: str,
    open_services: ServicesFactory,
) -> ResolvedOptions | dict[str, str]:
    """Try the stored evidence; return the resolved options for the fallback scan.

    Reuse itself exits (rendered, or a fresh scan is impossible), so
    a return means "no reusable record": the caller runs the fallback
    scan with these resolved options instead of resolving a second
    time, so the profile is read once per command.
    """
    try:
        max_age_delta = _parse_max_age(max_age)
    except ValueError as exc:
        raise click.UsageError(f"invalid --max-age {max_age!r}: {exc}") from exc
    now = datetime.now(UTC)
    cfg, config_source = load_config_auto(config_path)
    if adapter:
        # The same mismatch rule as the scan: a block typed for
        # another adapter with settings never applies to this one.
        refuse_adapter_block_mismatch(adapter_flag=adapter, cfg=cfg)
    cfg = apply_overrides(cfg, adapter_type=adapter or None, max_prune_fraction=max_prune_fraction)
    adapter_name = normalize_adapter_name(cfg.adapter.type)
    # Resolve adapter defaults the way the scan does, before
    # hashing: a config that leaves lineage_guard unset must hash
    # the same in both paths.
    cfg, _, _, _ = apply_lineage_guard_default(cfg, adapter_name)
    # Resolve the options the way the scan does, without constructing
    # the adapter: reuse must never open a connection. The fingerprint
    # inputs (non-secret resolved values) are what the scan hashed;
    # canonicalization gets the offline values (a present None means
    # no fallback), so it matches with the same defaults the scan
    # used, while the overlay matcher stays bare. Profile readers
    # raise AdapterError subclasses
    # (a missing profile, an unreadable file, a parse failure): those
    # print cleanly like any other resolution error, never as a
    # traceback. The resolution runs under the same warning capture
    # as the scan's, so a profile read warns as a Warning: line, and
    # the fallback scan below reuses this resolution instead of
    # reading the profile a second time.
    flags = parse_adapter_options(adapter_options)
    remedy_options = remedy_adapter_options(adapter_name, flags)
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            resolved = resolve_adapter_options(
                adapter_name, flags=flags, cfg=cfg, config_label=config_path or config_source
            )
    except (AdapterOptionsError, AdapterContractError, AdapterError) as exc:
        for line in str(exc).split("\n"):
            stderr_status(escape_comment_text(line))
        sys.exit(1)
    print_adapter_warnings(caught)
    options = (
        resolved.fingerprint_values() if isinstance(resolved, ResolvedOptions) else dict(resolved)
    )
    hook_options: Mapping[str, str | None] = (
        resolved.offline_values() if isinstance(resolved, ResolvedOptions) else dict(resolved)
    )
    store_path = resolve_store(store_path, config=cfg, default=None)[0]
    payload = None
    services = None
    try:
        if store_path is not None:
            try:
                services, open_note = _open_evidence_reuse_services(
                    store_path,
                    open_services=open_services,
                    busy_timeout_seconds=cfg.store.busy_timeout_seconds,
                )
            except (StoreUnreadableError, StoreTooNewError) as exc:
                # A refused store (unsupported, foreign, newer,
                # corrupt) refuses first: no fallback note, no scan.
                exit_message(
                    f"Store at {escape_comment_text(display_path(store_path))} "
                    f"could not be opened: {escape_comment_text(str(exc))}"
                )
            if services is None:
                rec, payload, note = None, None, open_note
            else:
                try:
                    canonical = canonical_table_for_adapter(adapter_name, table, hook_options)
                except AmbiguousTableError as exc:
                    # An ambiguous name refuses here, not after a
                    # wasted fresh scan: the reuse lookup cannot
                    # tell which table's run to reuse.
                    exit_usage(escape_comment_text(str(exc)))
                except Exception:
                    canonical = table
                try:
                    decision = services.runs.latest_reusable(
                        adapter_name,
                        {table, canonical},
                        expect=ReuseExpectations(
                            dataprune_version=__version__,
                            adapter_options=options,
                            config_values=evidence_config_values(cfg.to_dict()),
                            max_age=max_age_delta,
                        ),
                        now=now,
                    )
                except StoreBusyError:
                    rec, payload, note = (
                        None,
                        None,
                        (
                            "evidence: store is busy "
                            "(another DataPrune process is writing to it) — running a fresh scan"
                        ),
                    )
                except StoreUnavailableError as exc:
                    rec, payload, note = (
                        None,
                        None,
                        (
                            f"evidence: store {store_path} could not be read ({exc}) "
                            "— running a fresh scan"
                        ),
                    )
                else:
                    if decision.refusal is not None:
                        rec, payload, note = (
                            None,
                            None,
                            _reuse_refusal_note(
                                decision.refusal,
                                table=table,
                                adapter_name=adapter_name,
                                store_path=store_path,
                                max_age_raw=max_age,
                            ),
                        )
                    else:
                        assert decision.run is not None and decision.evidence is not None
                        rec, payload, note = decision.run.record, decision.evidence.payload, ""
        else:
            rec, note = (
                None,
                (
                    "evidence: no store configured "
                    "(pass --store or set store.path in config) "
                    "— running a fresh scan"
                ),
            )
        if (
            rec is not None
            and payload is not None
            and column is not None
            and column not in {c.column.name for c in payload.evidence_cards}
        ):
            note = (
                f"evidence: column '{column}' is not in the stored evidence — running a fresh scan"
            )
            rec = None
        latest: dict[str, Recommendation] | None = None
        if rec is not None and payload is not None and services is not None:
            # Services exist only when a store path resolved.
            assert store_path is not None
            latest = _live_latest_by_column(
                recommendations=services.recommendations,
                adapter_name=adapter_name,
                table=rec.table,
                store_path=store_path,
            )
            decision_note = _newer_human_decision_note(
                latest,
                rec,
                {c.column.name for c in payload.evidence_cards},
            )
            if decision_note is not None:
                note = decision_note
                rec = None
        try:
            if rec is not None and payload is not None:
                # A run recorded under an old spelling refuses: trusting
                # the stored table as the one key would render cards for
                # the wrong table. When it returns, the run is canonical.
                refuse_old_spelling_run(
                    rec,
                    cfg=cfg,
                    config_label=config_path or config_source,
                    store_path=store_path,
                )
            if rec is not None and payload is not None and services is not None:
                # Old spellings refuse: no stored cards render while a
                # decision sits under another spelling of this table
                # in the store. Before the services close, since the
                # store check reads them.
                refuse_old_decision_rows(
                    adapter_name,
                    rec.table,
                    spelling_set=spelling_set_for_adapter(
                        adapter_name, rec.table, options=hook_options
                    ),
                    recommendations=services.recommendations,
                    store_path=store_path,
                    config=config_path or config_source,
                    options=hook_options,
                    adapter_options=remedy_options,
                )
        except AdapterContractError as exc:
            exit_contract_error(exc)
        except AdapterError as exc:
            # A typed adapter failure (a missing dbt manifest,
            # say) refuses in one line, never a traceback.
            exit_message(str(exc), stderr=True)
    finally:
        # The single close: every store read above (lookup, live
        # decisions, old-spelling decision rows) runs before it.
        if services is not None:
            services.close()
    if rec is not None and payload is not None:
        _render_reused_evidence(
            rec,
            payload,
            table=table,
            column=column,
            cfg=cfg,
            store_path=store_path,
            latest=latest,
            now=now,
        )
    stderr_status(note)
    return resolved


@click.command(name="evidence", context_settings=HELP_CONTEXT_SETTINGS)
@table_option
@adapter_name_option(help="Adapter name (default: the config's adapter)")
@config_option
@adapter_option
@column_filter_option(
    help="Show only this column's evidence card, from the stored scan or a fresh scan."
)
@max_prune_fraction_option("Circuit-breaker threshold as a fraction 0-1 (same as scan).")
@store_option(
    help="Read stored evidence and keep-alive decisions from the SQLite store at PATH (never written)."
)
@click.option(
    "--fresh",
    "fresh",
    is_flag=True,
    default=False,
    help="Ignore stored evidence; run a fresh read-only scan.",
)
@click.option(
    "--max-age",
    "max_age",
    default="24h",
    help="Reuse stored evidence at most this old (e.g. 24h, 7d, 90m; a bare number is seconds; 0 disables reuse).",
)
@pass_command_context
def evidence(
    command_ctx: CommandContext,
    table: str,
    adapter: str | None,
    config_path: str | None,
    adapter_options: tuple[str, ...],
    column: str | None,
    max_prune_fraction: float | None,
    store_path: str | None,
    fresh: bool,
    max_age: str,
):
    """Show evidence cards for a single table.

    By default reuses the newest scan's stored evidence from the
    store when it is a clean scan whose verdict
    inputs (adapter, table, config, adapter options) still match
    and it is within --max-age:
    no warehouse access, no adapter construction. Use --fresh for a
    fresh read-only scan, or when the store has no reusable record.
    Read-only: the store is read, never written. Reuse shows the
    owning team only (no live contact); live store decisions
    still apply.
    """
    resolved_options: ResolvedOptions | dict[str, str] | None = None
    if not fresh:
        resolved_options = reuse_stored_evidence(
            table=table,
            adapter=adapter,
            config_path=config_path,
            adapter_options=adapter_options,
            column=column,
            max_prune_fraction=max_prune_fraction,
            store_path=store_path,
            max_age=max_age,
            open_services=command_ctx.open_services,
        )
    # Keep the flag value: the fresh scan below re-resolves the
    # store the same way (flag → env → config), and must see the
    # flag, not the resolved path (which would read as "flag").
    return scan_tables(
        command_ctx,
        adapter=adapter,
        config_path=config_path,
        table=table,
        output=None,
        no_notify=True,
        adapter_options=adapter_options,
        max_prune_fraction=max_prune_fraction,
        store_path=store_path,
        max_cards=None,
        all_cards=False,
        column_filter=column,
        read_only=True,
        show_notify_note=False,
        resolved_options=resolved_options,
    )
