# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Evidence generation: funnel report + per-column evidence cards."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from rich.console import ConsoleRenderable
from rich.panel import Panel
from rich.table import Table as RichTable
from rich.text import Text

from dataprune.adapters._contract import SYNTHETIC_DATA_NOTE
from dataprune.core.file_output import WriteResult, write_atomically
from dataprune.core.guards import scheduled_source_key
from dataprune.core.models import (
    ColumnMetadata,
    EvidenceCard,
    GuardCheckDetail,
    KeptOnRequestColumn,
    PipelineResult,
    Verdict,
    age_display,
    effective_age,
)
from dataprune.core.text import display_path, escape_comment_text, escape_markdown_text

if TYPE_CHECKING:
    from dataprune.core.guards.base import GuardResult
    from dataprune.core.runs import EvidencePayload, RunRecord


def _report_text(value: object) -> str:
    """Keep report field data on one line."""
    return escape_comment_text(str(value))


def _cell(value: object) -> Text:
    """Console table cell: data, never markup; control characters visible."""
    return Text(escape_comment_text(str(value)))


def _file_text(value: object) -> str:
    """File-report fields: one line, no HTML, links, or images."""
    return escape_markdown_text(str(value))


def _file_cell(value: object) -> str:
    """File-report cells: escaped, then kept inside the cell."""
    return _file_text(value).replace("|", "\\|")


def _is_lineage_not_evaluated(card: EvidenceCard) -> bool:
    """Return whether lineage lacks an evaluated result, using structural metadata.

    A missing ``evaluated`` flag means not evaluated (fail closed).
    """
    lineage_check = next((check for check in card.checks if check.guard == "lineage"), None)
    if lineage_check is None:
        return True
    return lineage_check.metadata.get("evaluated") is not True


def _is_lineage_not_applicable(card: EvidenceCard) -> bool:
    """Return whether lineage had no capability to check against (NOT APPLICABLE)."""
    lineage_check = next((check for check in card.checks if check.guard == "lineage"), None)
    return bool(
        lineage_check is not None and lineage_check.metadata.get("applicable") is False,
    )


def _format_age(col: ColumnMetadata, suffix: str = "") -> str:
    """Render age honestly — exact, lower-bound, or unknown."""
    return age_display(col, suffix=suffix)


def _format_age_for_card_detail(col: ColumnMetadata) -> str:
    """Render age for markdown card detail line: '42d', '>=90d', or 'unknown'."""
    return _format_age(col, suffix="d")


def _format_query_count(col: ColumnMetadata) -> str:
    """Render query_count honestly — int, 0, or unknown when None.

    Distinguishes 'source says zero' (0) from "source didn't mention it" (unknown).
    """
    if col.query_count is None:
        return "unknown"
    return str(col.query_count)


def _find_check(card: EvidenceCard, guard: str) -> GuardCheckDetail | None:
    return next((check for check in card.checks if check.guard == guard), None)


def _check_was_evaluated(check: GuardCheckDetail) -> bool:
    """Distinguish a real guard result from a placeholder after an earlier stop.

    Cards always carry the ``evaluated`` flag; a missing flag reads as
    not evaluated (fail closed), never from the reason text. Only an
    exact ``True`` counts: a non-bool value (even a truthy one) is
    not evaluated.
    """
    return check.metadata.get("evaluated") is True


def _format_guard_state(card: EvidenceCard, guard: str, *, esc: Callable[[object], str]) -> str:
    check = _find_check(card, guard)
    if check is None:
        return f"ABSENT — no {guard} guard result was recorded"
    if check.metadata.get("unavailable"):
        return f"UNAVAILABLE — {esc(check.reason)}"
    if check.metadata.get("applicable") is False:
        return f"NOT APPLICABLE — {esc(check.reason)}"
    if not _check_was_evaluated(check):
        if check.metadata.get("skip_reason") == "earlier_guard":
            return "SKIPPED — column was stopped by an earlier guard"
        return f"NOT EVALUATED — {esc(check.reason)}"
    flow = "continues toward pruning" if check.passed else "stops pruning"
    status = "PASS" if check.passed else "FAIL"
    return f"{status} — {esc(check.reason)} ({flow})"


def _format_downstream(card: EvidenceCard, *, esc: Callable[[object], str]) -> str:
    lineage_check = _find_check(card, "lineage")
    if lineage_check is None:
        return "NOT EVALUATED — no lineage guard result was recorded (see docs/configuration.md, lineage_guard)"
    if lineage_check.metadata.get("unavailable"):
        return f"UNAVAILABLE — {esc(lineage_check.reason)} (see docs/adapter-protocol.md, LineageProvider)"
    if lineage_check.metadata.get("applicable") is False:
        return f"NOT APPLICABLE — {esc(lineage_check.reason)} (see docs/adapter-protocol.md, LineageProvider)"
    if not _check_was_evaluated(lineage_check):
        if lineage_check.metadata.get("skip_reason") == "earlier_guard":
            return "NOT EVALUATED — column was stopped before lineage"
        return f"NOT EVALUATED — {esc(lineage_check.reason)} (see docs/configuration.md, lineage_guard)"
    return ", ".join(esc(c) for c in card.downstream_consumers) or "none"


def _format_decision(
    card: EvidenceCard, result: PipelineResult, *, esc: Callable[[object], str]
) -> str:
    stopping_check = next(
        (check for check in card.checks if check.metadata.get("final_decision")),
        None,
    )
    if stopping_check is None:
        stopping_check = next(
            (check for check in card.checks if _check_was_evaluated(check) and not check.passed),
            None,
        )

    if card.verdict == Verdict.PRUNE:
        not_applicable = [
            esc(check.guard) for check in card.checks if check.metadata.get("applicable") is False
        ]
        unevaluated = [
            esc(check.guard)
            for check in card.checks
            if not _check_was_evaluated(check) and check.metadata.get("applicable") is not False
        ]
        parts = ["PRUNE — all evaluated guards passed"]
        if not_applicable:
            parts.append(f"{', '.join(not_applicable)} not applicable (no capability to check)")
        if unevaluated:
            parts.append(f"{', '.join(unevaluated)} not evaluated")
        if len(parts) > 1:
            return "; ".join(parts) + "; the column continued to pruning"
        return "PRUNE — all evaluated guards passed, so the column continued to pruning"

    if card.verdict == Verdict.REVIEW:
        if stopping_check is None:
            return "REVIEW — decision guard was not recorded"
        return (
            f"REVIEW — {esc(stopping_check.guard)} guard sent this column for review: "
            f"{esc(stopping_check.reason)}"
        )

    if card.verdict == Verdict.ALREADY_SCHEDULED:
        if stopping_check is None:
            return "ALREADY SCHEDULED — decision guard was not recorded"
        source = stopping_check.metadata.get("scheduled_source")
        scheduled_by = f" by {esc(source)}" if source else ""
        return (
            f"ALREADY SCHEDULED — {esc(stopping_check.guard)} found this column "
            f"already scheduled for removal{scheduled_by}: {esc(stopping_check.reason)}"
        )

    if result.halted and stopping_check is None:
        reason = result.halt_reason or "circuit breaker halted pruning"
        return f"KEEP — circuit_breaker guard kept this column: {esc(reason)}"

    if stopping_check is None:
        return "KEEP — decision guard was not recorded"
    return (
        f"KEEP — {esc(stopping_check.guard)} guard kept this column: {esc(stopping_check.reason)}"
    )


def _scheduled_source(card: EvidenceCard) -> str:
    """List path or manual-list source behind a scheduled verdict."""
    for check in card.checks:
        source = check.metadata.get("scheduled_source")
        if isinstance(source, str) and source.strip():
            return source
    return "unknown source"


def _review_reason(card: EvidenceCard) -> str:
    """Short REVIEW reason for table cells, mirroring the card Decision line.

    REVIEW columns usually pass every guard (lineage evaluated clean), so the
    first failing check is absent and tables rendered a blank Reason. The
    decision check recorded at build time names the routing source instead.
    """
    decision = next(
        (chk for chk in card.checks if chk.metadata.get("final_decision")),
        None,
    )
    if decision is None:
        decision = next((chk for chk in card.checks if not chk.passed), None)
    if decision is None:
        return ""
    return f"{decision.guard}: {decision.reason}"


def _format_check_status(check: GuardCheckDetail) -> str:
    if check.metadata.get("unavailable"):
        return "UNAVAILABLE"
    if check.metadata.get("applicable") is False:
        return "NOT APPLICABLE"
    if _check_was_evaluated(check):
        return "PASS" if check.passed else "FAIL"
    if check.metadata.get("skip_reason") == "earlier_guard":
        return "SKIPPED"
    return "NOT EVALUATED"


def _guard_lookups(
    guard_results: dict[str, GuardResult],
) -> tuple[
    dict[str, dict[str, str]],
    dict[str, set[str]],
    dict[str, set[str]],
    dict[str, dict[str, Any]],
]:
    """Per-guard reason, pass, fail, and metadata lookups."""
    guard_reasons: dict[str, dict[str, str]] = {}
    guard_pass_lookup: dict[str, set[str]] = {}
    guard_fail_lookup: dict[str, set[str]] = {}
    guard_meta_lookup: dict[str, dict[str, Any]] = {}
    for gname, gresult in guard_results.items():
        if hasattr(gresult, "reasons"):
            guard_reasons[gname] = gresult.reasons
            guard_pass_lookup[gname] = {c.name for c in gresult.passed}
            guard_fail_lookup[gname] = {c.name for c in gresult.failed}
            guard_meta_lookup[gname] = getattr(gresult, "metadata", {}) or {}
        else:
            guard_reasons[gname] = {}
            guard_pass_lookup[gname] = set()
            guard_fail_lookup[gname] = set()
            guard_meta_lookup[gname] = {}
    return guard_reasons, guard_pass_lookup, guard_fail_lookup, guard_meta_lookup


def _evidence_verdict(
    col: ColumnMetadata,
    prunable_names: set[str],
    review_names: set[str],
    scheduled_names: set[str],
) -> Verdict:
    """Verdict for a column from its membership in the result lists."""
    if col.name in prunable_names:
        return Verdict.PRUNE
    if col.name in review_names:
        return Verdict.REVIEW
    if col.name in scheduled_names:
        return Verdict.ALREADY_SCHEDULED
    return Verdict.KEEP


def _card_checks_for_column(
    col: ColumnMetadata,
    guard_results: dict[str, GuardResult],
    guard_reasons: dict[str, dict[str, str]],
    guard_pass_lookup: dict[str, set[str]],
    guard_fail_lookup: dict[str, set[str]],
    guard_meta_lookup: dict[str, dict[str, Any]],
) -> list[GuardCheckDetail]:
    """Guard checks for one column: one check per guard, in guard order."""
    checks: list[GuardCheckDetail] = []
    for gname in guard_results:
        passed = col.name in guard_pass_lookup.get(gname, set())
        failed = col.name in guard_fail_lookup.get(gname, set())
        reached_guard = passed or failed
        reason = guard_reasons.get(gname, {}).get(col.name, "")
        gmeta = guard_meta_lookup.get(gname, {})

        # Consume structural `evaluated` metadata as authoritative primary source.
        # Priority:
        # 1. evaluated_per_column per-column bool if present
        # 2. top-level evaluated bool if present
        # 3. a missing evaluated key means NOT EVALUATED (fail closed).
        guard_not_evaluated = False

        epc = gmeta.get("evaluated_per_column")
        if isinstance(epc, dict) and col.name in epc:
            per_val = epc[col.name]
            # Per-column authoritative: only an exact True counts
            # as evaluated; False or any non-bool means NOT EVALUATED.
            guard_not_evaluated = per_val is not True
        elif "evaluated" in gmeta:
            # Use identity check: only an exact True counts as evaluated.
            # Do not use general truthiness: a non-bool truthy value
            # (e.g. the string "false") is NOT EVALUATED, fail closed.
            guard_not_evaluated = gmeta["evaluated"] is not True
        else:
            guard_not_evaluated = True

        evaluated = reached_guard and not guard_not_evaluated
        check_metadata: dict[str, Any] = {"evaluated": evaluated}
        # Guard-level N/A does not mark this column: a column the
        # guard did evaluate (per-column True, e.g. manual-blocked
        # on an uncovered table) was checked, not not-applicable.
        per_col_evaluated = isinstance(epc, dict) and epc.get(col.name) is True
        if gmeta.get("applicable") is False and not per_col_evaluated:
            check_metadata["applicable"] = False
            if gmeta.get("not_applicable_reason"):
                check_metadata["not_applicable_reason"] = gmeta["not_applicable_reason"]
        if not reached_guard:
            check_metadata["skip_reason"] = "earlier_guard"
        elif guard_not_evaluated and gmeta.get("applicable") is not False:
            check_metadata["skip_reason"] = "disabled"
            if gmeta.get("not_evaluated"):
                check_metadata["not_evaluated"] = True
            if "enabled" in gmeta:
                check_metadata["enabled"] = gmeta["enabled"]
        else:
            if "enabled" in gmeta:
                check_metadata["enabled"] = gmeta["enabled"]
            if gname == "circuit_breaker":
                for key in (
                    "tripped",
                    "ratio",
                    "threshold",
                    "total_columns",
                    "prunable_count",
                    "halt_reason",
                ):
                    if key in gmeta:
                        check_metadata[key] = gmeta[key]
        # Outage is orthogonal to evaluated: a lineage outage fails the column
        # closed (evaluated, not passed) while the source was unknown. Record
        # it on every path so renderers can tag UNAVAILABLE distinctly from
        # disabled (NOT EVALUATED) and from checked-and-failed (FAIL).
        if gmeta.get("route") == "downstream" and col.name in (gmeta.get("unavailable") or []):
            check_metadata["unavailable"] = True
        # The scheduled verdict's source rides the scheduled check so
        # the Decision line can name the list without new plumbing.
        if gmeta.get("route") == "scheduled":
            source_map = gmeta.get("already_cleaned_source")
            if isinstance(source_map, dict):
                source = source_map.get(scheduled_source_key(col.table, col.name))
                if isinstance(source, str) and source.strip():
                    check_metadata["scheduled_source"] = source

        checks.append(
            GuardCheckDetail(
                guard=gname,
                passed=passed,
                reason=reason or ("blocked by earlier guard" if not reached_guard else "passed"),
                metadata=check_metadata,
            ),
        )
    return checks


def _decision_check_for_card(
    checks: list[GuardCheckDetail],
    verdict: Verdict,
    halted: bool,
    guard_meta_lookup: dict[str, dict[str, Any]],
) -> GuardCheckDetail | None:
    """Decision check for a non-prunable card, or None when none applies."""
    decision_check = next(
        (
            check
            for check in checks
            if not check.passed
            and check.metadata.get("skip_reason") != "earlier_guard"
            and (
                verdict != Verdict.KEEP
                or guard_meta_lookup.get(check.guard, {}).get("route") != "review"
            )
        ),
        None,
    )
    if decision_check is None and not halted:
        # No guard failed, yet the column is not prunable. Name the
        # lineage check as the decision: REVIEW means lineage was
        # evaluated clean, KEEP means it never evaluated (fail-closed).
        # Halted runs keep the breaker text, never this fallback.
        # Exception: a REVIEW column whose usage guard carries a
        # review reason was routed by partial usage evidence, so
        # the usage check — which names the reason — is the decision.
        if verdict == Verdict.REVIEW:
            usage_meta = guard_meta_lookup.get("usage", {})
            review_reason = usage_meta.get("review_reason")
            if isinstance(review_reason, str) and review_reason.strip():
                decision_check = next(
                    (check for check in checks if check.guard == "usage"),
                    None,
                )
            if decision_check is None:
                decision_check = next(
                    (
                        check
                        for check in checks
                        if check.guard == "lineage" and check.metadata.get("evaluated")
                    ),
                    None,
                )
        elif verdict == Verdict.KEEP:
            decision_check = next(
                (
                    check
                    for check in checks
                    if check.guard == "lineage" and not check.metadata.get("evaluated")
                ),
                None,
            )
    return decision_check


def _evidence_sort_key(c: EvidenceCard) -> tuple[int, int, int]:
    """Sort key: PRUNE first, then REVIEW, then rest; fewer queries, then older."""
    eff_age = effective_age(c.column)
    age_sort = -(10**9) if eff_age is None else -eff_age
    qc = c.column.query_count
    qc_sort = 10**9 if qc is None else qc
    return (
        0 if c.verdict == Verdict.PRUNE else (1 if c.verdict == Verdict.REVIEW else 2),
        qc_sort,
        age_sort,
    )


def build_evidence_cards(
    prunable: list[ColumnMetadata],
    kept: list[ColumnMetadata],
    guard_results: dict[str, GuardResult],
    downstream_map: dict[str, list[str]],
    owner_team_map: dict[str, str | None],
    needs_review: list[ColumnMetadata] | None = None,
    halted: bool = False,
    already_scheduled: list[ColumnMetadata] | None = None,
    usage_as_of: str | None = None,
    checkpoint_max_as_of: str | None = None,
) -> list[EvidenceCard]:
    """Build per-column evidence cards for a scan.

    Cards carry each column's verdict, guard checks, downstream
    consumers, and owner team, sorted PRUNE first, then REVIEW, then
    the rest.

    Args:
        prunable: Columns that passed every guard.
        kept: Columns kept by a guard.
        guard_results: Guard results keyed by guard name.
        downstream_map: Downstream consumers keyed by column name.
        owner_team_map: Owning team keyed by column name.
        needs_review: Columns routed to human review; None reads as empty.
        halted: Whether the run halted on the circuit breaker.
        already_scheduled: Columns already scheduled for removal; None reads as empty.
        usage_as_of: Newest usage partition the counts came from; None when unknown.
        checkpoint_max_as_of: Newest usage partition the recency checkpoint observed.

    Returns:
        Evidence cards, sorted PRUNE first, then REVIEW, then the rest.
    """
    needs_review = needs_review or []
    already_scheduled = already_scheduled or []
    all_columns = prunable + kept + needs_review + already_scheduled
    guard_reasons, guard_pass_lookup, guard_fail_lookup, guard_meta_lookup = _guard_lookups(
        guard_results
    )

    cards: list[EvidenceCard] = []
    prunable_names = {c.name for c in prunable}
    review_names = {c.name for c in needs_review}
    scheduled_names = {c.name for c in already_scheduled}

    for col in all_columns:
        verdict = _evidence_verdict(col, prunable_names, review_names, scheduled_names)
        checks = _card_checks_for_column(
            col,
            guard_results,
            guard_reasons,
            guard_pass_lookup,
            guard_fail_lookup,
            guard_meta_lookup,
        )
        if verdict != Verdict.PRUNE:
            decision_check = _decision_check_for_card(checks, verdict, halted, guard_meta_lookup)
            if decision_check is not None:
                decision_check.metadata["final_decision"] = True

        card = EvidenceCard(
            column=col,
            verdict=verdict,
            checks=checks,
            downstream_consumers=downstream_map.get(col.name, []),
            # No column.owner fallback: ColumnMetadata.owner rides usage rows
            # and can be person-shaped. Unset stays None and renders as
            # "unknown" — never a row-carried user name on a team field.
            owner_team=owner_team_map.get(col.name),
            usage_as_of=usage_as_of,
            checkpoint_max_as_of=checkpoint_max_as_of,
        )
        cards.append(card)

    cards.sort(key=_evidence_sort_key)
    return cards


def pipeline_result_from_record(rec: RunRecord, payload: EvidencePayload) -> PipelineResult:
    """Rebuild the scan result a run record's evidence renders from.

    The record carries the outcome fields (warnings, halt, kept on request,
    total); the payload carries the cards, funnel stages, and kept
    list. Per-card usage partitions come from the record level (the
    payload loader restores them). Stored evidence always carries its
    stage list.
    """
    cards = list(payload.evidence_cards)
    stages = list(payload.funnel_stages)
    return PipelineResult(
        table=rec.table,
        total_columns=rec.total_columns if rec.total_columns is not None else len(cards),
        funnel=stages,
        evidence_cards=cards,
        prunable=list(rec.prunable),
        kept=list(payload.kept),
        needs_review=list(rec.needs_review),
        already_scheduled=list(rec.already_scheduled),
        already_scheduled_sources=dict(rec.already_scheduled_sources),
        halted=rec.halted,
        halt_reason=rec.halt_reason,
        warnings=dict(rec.warnings),
        relation_name=rec.relation_name,
        kept_on_request=list(rec.kept_on_request),
        usage_as_of=rec.usage_as_of,
        checkpoint_max_as_of=rec.checkpoint_max_as_of,
        data_source_failures=list(rec.data_source_failures),
    )


def parse_scan_instant(recorded_at: str) -> datetime | None:
    """Parse a recorded instant to an aware UTC instant; None when unparsable."""
    try:
        moment = datetime.fromisoformat(recorded_at.replace("Z", "+00:00"))
        if moment.tzinfo is None:
            moment = moment.replace(tzinfo=UTC)
        return moment.astimezone(UTC)
    except (ValueError, OverflowError):
        # OverflowError: a boundary instant whose UTC conversion
        # leaves the representable range reads as unparsable.
        return None


# A run recorded up to this far ahead of the clock still counts as
# just recorded (clock skew between the scanner and this host); past
# it, the run is refused as recorded in the future.
FUTURE_TOLERANCE = 300


def format_age_span(seconds: int) -> str:
    """Human span for an age in seconds: 'just now', '5m', '3h 12m', '2d'."""
    if seconds < 60:
        return "just now"
    if seconds < 3600:
        return f"{seconds // 60}m"
    if seconds < 48 * 3600:
        return f"{seconds // 3600}h {(seconds % 3600) // 60}m"
    return f"{seconds // 86400}d"


def scan_age_seconds(recorded_at: str, *, now: datetime | None = None) -> int | None:
    """Signed seconds between a recorded instant and now; None when unparsable.

    Negative when the instant is ahead of the clock: callers decide
    what the future means instead of reading every future run as new.
    """
    moment = parse_scan_instant(recorded_at)
    if moment is None:
        return None
    ref = now if now is not None else datetime.now(UTC)
    return int((ref - moment).total_seconds())


def format_relative_age(recorded_at: str, *, now: datetime | None = None) -> str:
    """Human age of a recorded instant: 'just now', '5m ago', '3h 12m ago', '2d ago'.

    Near-future instants within the tolerance read as just now; past
    the tolerance the instant reads as in the future.
    """
    age = scan_age_seconds(recorded_at, now=now)
    if age is None:
        return "unknown age"
    if age < -FUTURE_TOLERANCE:
        return "in the future"
    span = format_age_span(age)
    return "just now" if span == "just now" else f"{span} ago"


def format_scan_instant_seconds(recorded_at: str) -> str:
    """Timestamp at seconds precision (``2026-01-01T00:00:00+00:00``).

    Recorded instants carry microseconds; the header shows seconds so
    it wraps less badly at narrow widths. Unparsable input reads back
    verbatim rather than crashing the header.
    """
    moment = parse_scan_instant(recorded_at)
    if moment is None:
        return recorded_at
    return moment.strftime("%Y-%m-%dT%H:%M:%S+00:00")


def format_reuse_header(rec: RunRecord, *, now: datetime | None = None) -> str:
    """Reuse header, stdout line 1: run id, time, how long ago.

    It must never read as a fresh scan: it names the stored run and
    says the evidence is stored, not freshly computed. The store line
    follows separately (see ``format_reuse_sources``); the same text
    also goes to stderr, and the provenance repeats after the table.
    """
    return (
        f"Reused evidence from scan {rec.run_id} at {format_scan_instant_seconds(rec.recorded_at)} "
        f"({format_relative_age(rec.recorded_at, now=now)}) — stored evidence, not a fresh scan."
    )


def format_reuse_sources(store: str | None) -> str:
    """Reuse header, stdout line 2: the store the output was read from, home-relative."""
    return f"Store: {display_path(store) if store else 'none'}. Use --fresh to rescan."


def format_reuse_footer(rec: RunRecord, *, now: datetime | None = None) -> str:
    """Provenance repeated after the table, so it cannot scroll away."""
    return (
        f"Reused evidence from scan {rec.run_id} "
        f"({format_relative_age(rec.recorded_at, now=now)}) — stored evidence, not a fresh scan."
    )


def _display_team(
    card: EvidenceCard,
    person_resolver: Callable[[str], str | None] | None = None,
) -> str:
    """Owning-team cell for interactive console display, with live person hint.

    person_resolver maps column name -> current oncall individual (or None).
    It is called only here, at render time, for a human reading a terminal —
    the person must never be persisted (not on the card, not in markdown, not
    in notification payloads). With no resolver the cell is just the team.
    """
    team = card.owner_team or "unknown"
    if person_resolver is None:
        return team
    try:
        person = person_resolver(card.column.name)
    except Exception:
        # A failing resolver must not break rendering: fall back to the team.
        return team
    if not person or str(person).strip() == team:
        return team
    return f"{team} (oncall now: {str(person).strip()})"


def _kept_on_request_why(kept: KeptOnRequestColumn) -> str:
    """Why a column is kept on request: keep-alive or rejection, with its expiry."""
    verb = {"keep-alive": "keep-alive", "rejection": "rejected"}.get(kept.source, kept.source)
    if kept.expires_at:
        return f"{verb} until {kept.expires_at}"
    return f"{verb} (no expiry)"


def _kept_on_request_table(result: PipelineResult, column: str | None = None) -> RichTable | None:
    """Kept-on-request table, optionally only for one column (single-card view)."""
    kept = [h for h in result.kept_on_request if column is None or h.name == column]
    if not kept:
        return None
    kept_table = RichTable(title="Kept on request")
    kept_table.add_column("Column", style="bold", overflow="fold")
    kept_table.add_column("Why", overflow="fold")
    for h in kept:
        kept_table.add_row(_cell(h.name), _cell(_kept_on_request_why(h)))
    return kept_table


def _warnings_table(result: PipelineResult) -> RichTable | None:
    if not result.warnings:
        return None
    warn_table = RichTable(title="Guard Warnings", style="yellow")
    warn_table.add_column("Guard", style="bold yellow", overflow="fold")
    warn_table.add_column("Warning", style="yellow", overflow="fold")
    for gname, wmsg in result.warnings.items():
        warn_table.add_row(_cell(gname), _cell(wmsg))
    return warn_table


def _summary_renderable(result: PipelineResult) -> Text:
    return Text.assemble(
        Text("\nSummary:", style="bold"),
        Text(
            f" total={result.total_columns} "
            f"prunable={len(result.prunable)} kept={len(result.kept)} "
            f"review={len(result.needs_review)} scheduled={len(result.already_scheduled)} "
            f"halted={result.halted}"
        ),
    )


def _funnel_table(result: PipelineResult) -> RichTable:
    """Funnel report table."""
    table = RichTable(title="Funnel Report")
    table.add_column("Stage", style="bold", overflow="fold")
    table.add_column("Count", justify="right", overflow="fold")
    table.add_column("Sample Columns (first 20)", style="dim", overflow="fold")

    for stage in result.funnel:
        sample = ", ".join(stage.columns[:20])
        # Stages rebuilt from a run record keep only the first 20
        # column names; the stage count still carries the full total,
        # so derive the overflow suffix from it (fresh runs store the
        # full list, where count == len(columns), so this is identical).
        total = max(stage.count, len(stage.columns))
        if total > 20:
            sample += f" ... (+{total - 20} more)"
        table.add_row(stage.name, str(stage.count), _cell(sample))

    return table


def _prunable_renderable(
    result: PipelineResult,
    person_resolver: Callable[[str], str | None] | None,
) -> ConsoleRenderable:
    """Prunable-columns table, or the no-columns line."""
    prune_table = RichTable(title="Prunable Columns")
    prune_table.add_column("Column", style="bold green", overflow="fold")
    prune_table.add_column("Queries", justify="right", overflow="fold")
    prune_table.add_column("Age (days)", justify="right", overflow="fold")
    prune_table.add_column("Owner team", overflow="fold")
    prune_table.add_column("Downstream", overflow="fold")

    for card in result.evidence_cards:
        if card.verdict == Verdict.PRUNE:
            if _is_lineage_not_applicable(card):
                downstream_display = "NOT APPLICABLE"
            elif _is_lineage_not_evaluated(card):
                downstream_display = "NOT EVALUATED"
            else:
                downstream_display = str(len(card.downstream_consumers))
            prune_table.add_row(
                _cell(card.column.name),
                _format_query_count(card.column),
                _format_age(card.column),
                _cell(_display_team(card, person_resolver)),
                downstream_display,
            )
    if result.prunable:
        return prune_table
    return Text("No columns flagged as prunable.", style="yellow")


def _review_table(
    result: PipelineResult,
    person_resolver: Callable[[str], str | None] | None,
) -> RichTable | None:
    """Needs-review table, only when columns need review."""
    if not result.needs_review:
        return None
    review_table = RichTable(title="Needs Review Columns")
    review_table.add_column("Column", style="bold yellow", overflow="fold")
    review_table.add_column("Queries", justify="right", overflow="fold")
    review_table.add_column("Age (days)", justify="right", overflow="fold")
    review_table.add_column("Owner team", overflow="fold")
    review_table.add_column("Reason", style="dim", overflow="fold")
    for card in result.evidence_cards:
        if card.verdict == Verdict.REVIEW:
            reason = _review_reason(card)
            review_table.add_row(
                _cell(card.column.name),
                _format_query_count(card.column),
                _format_age(card.column),
                _cell(_display_team(card, person_resolver)),
                _cell(reason),
            )
    return review_table


def _scheduled_table(
    result: PipelineResult,
    person_resolver: Callable[[str], str | None] | None,
) -> RichTable | None:
    """Already-scheduled table, only when columns are scheduled."""
    if not result.already_scheduled:
        return None
    scheduled_table = RichTable(title="Already Scheduled Columns")
    scheduled_table.add_column("Column", style="bold blue", overflow="fold")
    scheduled_table.add_column("Queries", justify="right", overflow="fold")
    scheduled_table.add_column("Age (days)", justify="right", overflow="fold")
    scheduled_table.add_column("Owner team", overflow="fold")
    scheduled_table.add_column("Scheduled by", style="dim", overflow="fold")
    for card in result.evidence_cards:
        if card.verdict == Verdict.ALREADY_SCHEDULED:
            scheduled_table.add_row(
                _cell(card.column.name),
                _format_query_count(card.column),
                _format_age(card.column),
                _cell(_display_team(card, person_resolver)),
                _cell(_scheduled_source(card)),
            )
    return scheduled_table


def render_funnel_console(
    result: PipelineResult,
    *,
    person_resolver: Callable[[str], str | None] | None = None,
    synthetic_data: bool = False,
) -> list[ConsoleRenderable]:
    """Build the funnel report and evidence tables, in print order.

    Returns the funnel, kept-on-request, and warnings tables, then the
    per-verdict tables; a halted run returns the summary instead of the
    per-verdict tables. The caller prints each renderable, in order,
    on its own console: core never prints.

    Args:
        result: Scan result to render.
        person_resolver: Maps column name to the current oncall individual, or None.
        synthetic_data: Show the synthetic-data banner when True.

    Returns:
        Renderables in the order they print.
    """
    parts: list[ConsoleRenderable] = []
    if synthetic_data:
        parts.append(Text(SYNTHETIC_DATA_NOTE, style="bold yellow"))
    title = Text(f"DataPrune Scan Results — Table: {escape_comment_text(result.table)}")
    parts.append(Panel(title, style="bold cyan"))

    if result.halted:
        parts.append(
            Panel(
                Text.assemble(
                    ("HALTED: ", "bold red"),
                    escape_comment_text(str(result.halt_reason)),
                ),
                style="red",
            )
        )

    parts.append(_funnel_table(result))
    for table in (_kept_on_request_table(result), _warnings_table(result)):
        if table is not None:
            parts.append(table)

    if result.halted:
        parts.append(_summary_renderable(result))
        return parts

    parts.append(_prunable_renderable(result, person_resolver))
    for table in (
        _review_table(result, person_resolver),
        _scheduled_table(result, person_resolver),
    ):
        if table is not None:
            parts.append(table)
    parts.append(_summary_renderable(result))
    return parts


SYNTHETIC_DATA_BANNER = f"> **{SYNTHETIC_DATA_NOTE}**\n\n"


DEFAULT_CARD_BUDGET = 50


def _card_detail_lines(
    card: EvidenceCard, result: PipelineResult, *, esc: Callable[[object], str]
) -> list[str]:
    """Markdown detail block for one evidence card."""
    lines = [
        f"### {esc(card.column.name)} — {card.verdict.value}",
        f"- Table: {esc(card.column.table)}",
        f"- Queries: {_format_query_count(card.column)}, Age: {_format_age_for_card_detail(card.column)}, Type: {esc(card.column.data_type or 'unknown')}",
        f"- Owner team: {esc(card.owner_team or 'unknown')}",
        f"- Downstream: {_format_downstream(card, esc=esc)}",
        f"- Lineage status: {_format_guard_state(card, 'lineage', esc=esc)}",
        f"- Keep-alive state: {_format_guard_state(card, 'keep_alive', esc=esc)}",
        f"- Decision: {_format_decision(card, result, esc=esc)}",
        "- Guard checks (PASS means the column continues toward pruning):",
    ]
    if card.usage_as_of is not None or card.checkpoint_max_as_of is not None:
        lines.insert(
            5,
            f"- Usage partition: {esc(card.usage_as_of or 'unknown')} "
            f"(checkpoint max partition: {esc(card.checkpoint_max_as_of or 'unknown')})",
        )
    for chk in card.checks:
        status = _format_check_status(chk)
        lines.append(f"  - [{status}] {esc(chk.guard)}: {esc(chk.reason)}")
    lines.append("")
    return lines


def format_single_card_markdown(card: EvidenceCard, result: PipelineResult) -> str:
    """Markdown detail for one column's evidence card."""
    return "\n".join(_card_detail_lines(card, result, esc=_report_text))


def render_single_card_console(
    card: EvidenceCard,
    result: PipelineResult,
    *,
    synthetic_data: bool = False,
) -> list[ConsoleRenderable]:
    """Build one column's evidence card renderables, in print order.

    Only this column's holds are included: the single-card view is about
    one column, and other columns' holds would read as if they applied
    to it. The caller prints each renderable, as in
    :func:`render_funnel_console`.

    Returns:
        Renderables in the order they print.
    """
    # Card text is data, not markup: Text keeps regexes and brackets literal.
    parts: list[ConsoleRenderable] = []
    if synthetic_data:
        parts.append(Text(SYNTHETIC_DATA_NOTE, style="bold yellow"))
    parts.append(
        Panel(
            Text(format_single_card_markdown(card, result)),
            title=Text(
                f"Evidence Card — {escape_comment_text(card.column.name)} ({card.verdict.value})"
            ),
            style="cyan",
        ),
    )
    for table in (
        _kept_on_request_table(result, column=card.column.name),
        _warnings_table(result),
    ):
        if table is not None:
            parts.append(table)
    return parts


def _report_warnings_lines(result: PipelineResult) -> list[str]:
    """Guard-warnings section, empty when there are no warnings."""
    if not result.warnings:
        return []
    lines = ["## Guard Warnings", ""]
    for gname, wmsg in result.warnings.items():
        lines.append(f"- **{_file_text(gname)}**: {_file_text(wmsg)}")
    lines.append("")
    return lines


def _report_funnel_lines(result: PipelineResult) -> list[str]:
    """Funnel section."""
    lines = ["## Funnel", "", "| Stage | Count | Sample |", "|---|---|---|"]
    for stage in result.funnel:
        sample = ", ".join(_file_cell(c) for c in stage.columns[:10])
        lines.append(f"| {_file_cell(stage.name)} | {stage.count} | {sample} |")
    lines.append("")
    return lines


def _report_kept_on_request_lines(result: PipelineResult) -> list[str]:
    """Kept-on-request section, empty when nothing is held."""
    if not result.kept_on_request:
        return []
    lines = ["## Kept on request", "", "| Column | Why |", "|---|---|"]
    for kept in result.kept_on_request:
        lines.append(f"| {_file_cell(kept.name)} | {_file_cell(_kept_on_request_why(kept))} |")
    lines.append("")
    return lines


def _report_prunable_lines(result: PipelineResult) -> list[str]:
    """Prunable-columns section."""
    lines = [
        "## Prunable Columns",
        "",
        "| Column | Queries | Age (days) | Type | Owner team | Downstream |",
        "|---|---|---|---|---|---|",
    ]
    for card in result.evidence_cards:
        if card.verdict == Verdict.PRUNE:
            if _is_lineage_not_applicable(card):
                downstream_cell = (
                    "NOT APPLICABLE — lineage NOT APPLICABLE — no provider "
                    "(see docs/adapter-protocol.md, LineageProvider)"
                )
            elif _is_lineage_not_evaluated(card):
                downstream_cell = "NOT EVALUATED — lineage guard disabled (see docs/configuration.md, lineage_guard)"
            else:
                downstream_cell = str(len(card.downstream_consumers))
            lines.append(
                f"| {_file_cell(card.column.name)} | {_format_query_count(card.column)} | {_format_age(card.column)} "
                f"| {_file_cell(card.column.data_type or 'unknown')} | {_file_cell(card.owner_team or 'unknown')} | {downstream_cell} |",
            )
    lines.append("")
    return lines


def _report_review_lines(result: PipelineResult) -> list[str]:
    """Needs-review section, empty when nothing needs review."""
    if not result.needs_review:
        return []
    lines = [
        f"## Needs Review ({len(result.needs_review)})",
        "",
        "| Column | Queries | Age (days) | Type | Owner team | Reason |",
        "|---|---|---|---|---|---|",
    ]
    for card in result.evidence_cards:
        if card.verdict == Verdict.REVIEW:
            reason = _file_cell(_review_reason(card))
            lines.append(
                f"| {_file_cell(card.column.name)} | {_format_query_count(card.column)} | {_format_age(card.column)} "
                f"| {_file_cell(card.column.data_type or 'unknown')} | {_file_cell(card.owner_team or 'unknown')} | {reason} |",
            )
    lines.append("")
    return lines


def _report_scheduled_lines(result: PipelineResult) -> list[str]:
    """Already-scheduled section, empty when nothing is scheduled."""
    if not result.already_scheduled:
        return []
    lines = [
        f"## Already Scheduled ({len(result.already_scheduled)})",
        "",
        "These columns are already scheduled for removal and need no further action:",
        "",
        "| Column | Queries | Age (days) | Type | Owner team | Scheduled by |",
        "|---|---|---|---|---|---|",
    ]
    for card in result.evidence_cards:
        if card.verdict == Verdict.ALREADY_SCHEDULED:
            lines.append(
                f"| {_file_cell(card.column.name)} | {_format_query_count(card.column)} | {_format_age(card.column)} "
                f"| {_file_cell(card.column.data_type or 'unknown')} | {_file_cell(card.owner_team or 'unknown')} "
                f"| {_file_cell(_scheduled_source(card))} |",
            )
    lines.append("")
    return lines


def _report_evidence_lines(
    result: PipelineResult,
    card_budget: int | None,
) -> list[str]:
    """Evidence-cards section: all review cards, then the budgeted rest."""
    if card_budget is not None and card_budget < 0:
        raise ValueError(f"card_budget must be >= 0 or None (uncapped), got {card_budget}")
    review_cards = [c for c in result.evidence_cards if c.verdict == Verdict.REVIEW]
    others = [c for c in result.evidence_cards if c.verdict != Verdict.REVIEW]
    rest = others if card_budget is None else others[:card_budget]

    lines: list[str] = []
    if card_budget is None:
        lines.append("## Evidence Cards (all review + all others)")
        lines.append("")
    else:
        lines.append(f"## Evidence Cards (all review + first {card_budget} others)")
        lines.append("")
        if len(others) > card_budget:
            lines.append(f"_... (+{len(others) - card_budget} more non-review cards truncated)_")
            lines.append("")
    # Show review first (uncapped), then rest in sort order (PRUNE then KEEP)
    for card in review_cards + rest:
        lines.extend(_card_detail_lines(card, result, esc=_file_text))
    return lines


def generate_markdown_report(
    result: PipelineResult,
    is_synthetic_demo: bool = False,
    card_budget: int | None = DEFAULT_CARD_BUDGET,
) -> str:
    """Render the full markdown report for a scan result.

    Args:
        result: Scan result to render.
        is_synthetic_demo: Prepend the synthetic-data banner when True.
        card_budget: Max non-review cards to render; None renders all.

    Returns:
        Markdown report text.

    Raises:
        ValueError: card_budget is negative.
    """
    lines: list[str] = []
    if is_synthetic_demo:
        lines.append(SYNTHETIC_DATA_BANNER.rstrip())
        lines.append("")
    lines.append(f"# DataPrune Report — {_file_text(result.table)}")
    lines.append("")
    if result.halted:
        lines.append(f"> **HALTED**: {_file_text(result.halt_reason)}")
        lines.append("")
    lines.extend(_report_warnings_lines(result))
    lines.extend(_report_funnel_lines(result))
    lines.extend(_report_kept_on_request_lines(result))
    lines.extend(_report_prunable_lines(result))
    lines.extend(_report_review_lines(result))
    lines.extend(_report_scheduled_lines(result))
    lines.extend(_report_evidence_lines(result, card_budget))

    # Safety net: fields escape above, so no raw < should remain; this
    # keeps the emailed artifact safe if a literal ever slips through.
    return "\n".join(lines).replace("<", "&lt;")


@dataclass(frozen=True)
class ReportWrite:
    """A written scan report: where, what text, and how durable.

    Args:
        path: Report file the text landed at.
        text: Exact report text written, before any notes.
        result: The atomic write's outcome.
    """

    path: Path
    text: str
    result: WriteResult


def write_report(
    result: PipelineResult,
    output_path: Path | None = None,
    is_synthetic_demo: bool = False,
    card_budget: int | None = DEFAULT_CARD_BUDGET,
) -> ReportWrite | None:
    """Write the markdown report to a file, or do nothing without a path.

    The report renders, then lands through the atomic writer
    in UTF-8: a failed write keeps the target's old bytes and
    leaves no temp file.

    Args:
        result: Scan result to render.
        output_path: File to write, or None to write nothing.
        is_synthetic_demo: Prepend the synthetic-data banner when True.
        card_budget: Max non-review cards to render; None renders all.

    Returns:
        The written report, or None when output_path is None.

    Raises:
        ValueError: card_budget is negative.
    """
    if output_path is None:
        return None
    p = Path(output_path)
    text = generate_markdown_report(
        result,
        is_synthetic_demo=is_synthetic_demo,
        card_budget=card_budget,
    )
    return ReportWrite(p, text, write_atomically(p, text, allow_in_place=True))
