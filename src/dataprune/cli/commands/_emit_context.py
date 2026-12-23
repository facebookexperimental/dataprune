# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Run selection, currency gates, holds and store queries shared by emit and checklist."""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterator, Mapping
from contextlib import contextmanager
from functools import partial
from typing import Any, NamedTuple, NoReturn

from dataprune.adapters._contract import AdapterContractError
from dataprune.adapters.protocols import AmbiguousTableError
from dataprune.cli.commands._old_spellings import (
    check_old_decision_rows,
    read_recorded_relations,
    refuse_old_spelling_run,
)
from dataprune.cli.config import resolve_offline_hook_options
from dataprune.cli.output import exit_message, exit_refusal, exit_usage, stderr_status
from dataprune.cli.protocols import RecommendationReader, RunQueryReader
from dataprune.cli.store import (
    BUSY_MESSAGE,
    BUSY_READ_MESSAGE,
    exit_store_read_error,
    exit_store_read_failed,
    latest_by_column,
    open_services_or_exit,
    require_store_present,
)
from dataprune.core.config import DataPruneConfig
from dataprune.core.keep_alive.holds import (
    RecordedRelations,
    canonical_table_for_adapter,
    spelling_set_for_adapter,
    store_evidence_reader,
)
from dataprune.core.recommendations import (
    DecisionAction,
    RecommendationState,
    normalized_place,
    original_hold_parts,
    places_match,
)
from dataprune.core.runs import RunRecord, StoredRun, StoredRunError
from dataprune.core.text import (
    comment_line,
    display_path,
    escape_comment_text,
    escape_markdown_text,
    neutralize_coding_cookie,
    shell_command,
    substitute_placeholders,
)
from dataprune.errors import DataPruneError
from dataprune.services.bundle import Services, ServicesFactory
from dataprune.services.emit_readiness import (
    EmitLoaded,
    EmitRefusal,
    check_old_spellings,
    recommendations_read_refusal,
    store_read_refusal,
)
from dataprune.services.errors import DecisionTargetReadError
from dataprune.storage.contracts import (
    StorageError,
    StoreBusyError,
    StoreTooNewError,
    StoreUnavailableError,
    StoreUnreadableError,
)


def _kept_on_request_prefix(output_format: str) -> str:
    return {"cleanup-list": "#", "markdown": ">"}.get(output_format, "--")


def kept_on_request_lines(output_format: str, kept_on_request: dict[str, str]) -> list[str]:
    """Withheld lines, rendered but not echoed (callers place them)."""
    prefix = _kept_on_request_prefix(output_format)
    lines = []
    for column, detail in sorted(kept_on_request.items()):
        text = f"Withheld {column}: {detail}"
        if output_format == "markdown":
            lines.append(f"{prefix} {escape_markdown_text(text)}")
        else:
            lines.append(comment_line(prefix, neutralize_coding_cookie(text)))
    return lines


def withheld_only_output(output_format: str, kept_on_request: dict[str, str]) -> str:
    """Payload when holds swallow every candidate: a count, never 'clean'."""
    return (
        comment_line(
            _kept_on_request_prefix(output_format), f"{len(kept_on_request)} withheld by live holds"
        )
        + "\n"
    )


def is_withheld_only(
    kept_on_request: dict[str, str], emit_rec: RunRecord, refusal: str | None
) -> bool:
    """True when holds remove every candidate and no other refusal fired."""
    return (
        refusal is None
        and bool(kept_on_request)
        and not emit_rec.prunable
        and not emit_rec.needs_review
    )


def _read_latest_by_column(store: Any, adapter: str, table: str) -> dict[str, Any]:
    """``latest_by_column`` with a non-storage listing failure as ``DecisionTargetReadError``.

    A storage failure always passes through to the existing
    store-error mapping (the CLI group's busy/read-only lines, or
    the load context's store-error lines); only a non-storage
    listing failure becomes a ``store_read`` refusal.
    """
    try:
        return latest_by_column(store, adapter, table)
    except StorageError:
        raise
    except Exception as exc:
        raise DecisionTargetReadError(table, exc) from exc


def schema_reset_columns_from_history(
    store: RecommendationReader | None, adapter: str, table: str
) -> list[str]:
    """Columns whose standing approval a schema change reset.

    An earlier generation that ended APPROVED, superseded by a later
    generation with a different fingerprint, while the latest
    generation is not approved: that approval was reset and needs
    re-approval. Reappearances (same fingerprint) do not count.
    """
    if store is None:
        return []
    try:
        rows = store.list(adapter=adapter, table=table)
    except StorageError:
        raise
    except Exception as exc:
        raise DecisionTargetReadError(table, exc) from exc
    by_column: dict[str, list[Any]] = {}
    for rec in rows:
        by_column.setdefault(rec.column, []).append(rec)
    out = []
    for column, recs in by_column.items():
        ordered = sorted(recs, key=lambda r: r.generation)
        latest = ordered[-1]
        if latest.state == RecommendationState.APPROVED:
            continue
        for older in ordered[:-1]:
            if (
                older.state == RecommendationState.APPROVED
                and older.schema_fingerprint != latest.schema_fingerprint
            ):
                out.append(column)
                break
    return sorted(out)


def _column_states(store: RecommendationReader, adapter: str, table: str) -> dict[str, str]:
    """Latest recommendation state per column, for override guidance."""
    return {
        column: rec.state.value
        for column, rec in _read_latest_by_column(store, adapter, table).items()
    }


def _emitted_info(
    store: RecommendationReader, adapter: str, table: str
) -> dict[str, tuple[str, str]]:
    """Latest EMIT (date, actor) per EMITTED column, for re-emit comments."""
    latest = _read_latest_by_column(store, adapter, table)
    info: dict[str, tuple[str, str]] = {}
    for column, rec in latest.items():
        if rec.state != RecommendationState.EMITTED:
            continue
        for event in reversed(rec.events):
            if event.action == DecisionAction.EMIT:
                actor, _reason, placed = original_hold_parts(event)
                info[column] = (placed[:10], actor)
                break
    return info


class EmitContext(NamedTuple):
    """Shared emit/checklist context: store, approvals, holds, and record sans kept-on-request.

    ``matcher_context`` is the one resolved matcher context: the
    adapter's resolved options (never profiles), from which the
    spelling set and the DDL refusal hook read. ``recorded_relations``
    carries the relations the precondition checks read.
    """

    services: Services | None
    approved: Collection[str] | None
    keep: Collection[str] | None
    scheduled: Collection[str] | None
    states: dict[str, str] | None
    emitted_info: dict[str, tuple[str, str]] | None
    kept_on_request: dict[str, str]
    emit_rec: RunRecord
    rejected: dict[str, str | None]
    approved_keep: Collection[str]
    versions: dict[str, tuple[int, int | None]]
    selected_seq: int | None = None
    matcher_context: Mapping[str, str | None] | None = None
    recorded_relations: RecordedRelations | None = None
    store_evidence: Callable[[str], bool | None] | None = None


@contextmanager
def hold_publication_boundary(
    services: Services,
) -> Iterator[None]:
    """Hold the publication boundary across the final check and line assembly.

    The store write transaction blocks concurrent decision
    writers, so no decision can commit between the check and
    the assembled lines. The boundary does not cover printing:
    the lines print after the transaction releases, and the
    caller re-checks protection live once they are written.
    Callers enter it only with services present.

    Raises:
        StoreBusyError: The store is held by another writer past
            the busy timeout. The caller refuses cleanly, with the
            already-recorded line.
    """
    with services.recommendations.publication_transaction():
        yield


def newer_store_run_ids(store: Any, rec: RunRecord, approved: Any) -> list[str]:
    """Store run ids differing from the record, for columns it would emit.

    The store's ``last_seen_run_id`` is stamped by the scan that last
    observed each column, so any value other than the record's run id
    means a different scan observed the column. Run ids carry no
    ordering, so "differs" is the test; whether the store is newer
    than the record is decided separately (see ``_has_store_seen_run``).
    Only columns emit would act on are checked here: a column the newer
    scan kept is withheld by its KEEP verdict, and its force guidance
    is withheld separately instead of refusing the whole emit for a
    column that emits nothing.
    """
    if store is None or not approved:
        return []
    by_column = _read_latest_by_column(store, rec.adapter, rec.table)
    candidates = set(rec.prunable) | set(rec.needs_review)
    newer: list[str] = []
    for column in approved:
        if column not in candidates:
            continue
        latest = by_column.get(column)
        if latest is None:
            continue
        seen = latest.last_seen_run_id
        if isinstance(seen, str) and seen and seen != rec.run_id and seen not in newer:
            newer.append(seen)
    return sorted(newer)


def _has_store_seen_run(store: Any, rec: RunRecord) -> bool:
    """True when the store holds any observation from the record's own run.

    Run ids carry no ordering, so a differing ``last_seen_run_id`` alone
    cannot say which side is newer. When the store holds a row created
    or last seen in the record's run, the differing values are from a
    later scan. When it holds none, the store never saw this scan (a
    scan run without the store), and the message must not claim the
    store has newer observations.
    """
    if store is None:
        return False
    try:
        rows = store.list(adapter=rec.adapter, table=rec.table)
    except (StorageError, ValueError):
        # A listing failure reads as "the store never saw this scan":
        # the caller refuses with the differing-run message, never
        # claiming newer observations it never read.
        return False
    return any(
        getattr(row, "run_id", None) == rec.run_id
        or getattr(row, "last_seen_run_id", None) == rec.run_id
        for row in rows
    )


def refuse_place_mismatch(store: Any, rec: RunRecord, approved: Any) -> None:
    """Refuse (exit 1) when an approval's place differs from the record's.

    The generation gate alone cannot catch a record stitched to an
    approval given for another physical table: the latest generation
    may still be APPROVED while the record names another relation or
    another warehouse source. The refusal names the differing aspect
    (relation or source) and the column, never the values. Columns
    with no approval need no check.
    """
    if store is None or not approved:
        return
    record_place = normalized_place(rec.relation_name, rec.source_digest)
    by_column = _read_latest_by_column(store, rec.adapter, rec.table)
    for column in sorted(approved):
        latest = by_column.get(column)
        if latest is None:
            continue
        if places_match((latest.relation_name, latest.source_digest), record_place):
            continue
        aspect = (
            "physical relation"
            if normalized_place(latest.relation_name, None)[0] != record_place[0]
            else "warehouse source"
        )
        exit_message(
            "Refusing: approval for column "
            f"{escape_comment_text(column)} on table "
            f"{escape_comment_text(rec.table)} was given for a different "
            f"{aspect} than this run's record. Re-scan and re-approve "
            "for this place.",
            stderr=True,
        )


def refuse_stale_record(store: Any, rec: RunRecord, approved: Any) -> None:
    """Refuse (exit 1) when the store's latest observation differs from the record.

    Emitting the older record would re-print instructions a later scan
    superseded. The message names the differing run so the operator can
    find it; it offers no override guidance for the stale record.
    """
    newer = newer_store_run_ids(store, rec, approved)
    if not newer:
        return
    differing = ", ".join(escape_comment_text(r) for r in newer)
    if _has_store_seen_run(store, rec):
        message = (
            "Refusing: the store has newer observations for table "
            f"{escape_comment_text(rec.table)}: last_seen_run_id "
            f"{differing} differ(s) from this "
            f"record's run {escape_comment_text(rec.run_id)}. This record is superseded; "
            "re-scan to emit from the latest run."
        )
    else:
        message = (
            "Refusing: the store hasn't seen run "
            f"{escape_comment_text(rec.run_id)} for table "
            f"{escape_comment_text(rec.table)}: last_seen_run_id "
            f"{differing} differ(s) from this record's run. "
            "The store and record come from different runs; "
            "re-scan with --store so the store sees this run."
        )
    exit_message(message, stderr=True)


def _refuse_unfinished_run(stored: StoredRun, *, allow_superseded: bool = False) -> None:
    """Refuse (exit 1) when a selected run's recommendations are not saved.

    Applies to a selected run whose recommendations are not saved.
    Readers never act on an unfinished run — emit would re-print
    instructions a later scan superseded, or miss recommendations that
    never landed.
    A superseded run is allowed when the caller renders it read-only
    (checklist with an explicit --run-id); its remedy is never
    "scan again" — a rescan changes nothing, the newer run stands.
    """
    if stored.proposals_status == "saved":
        return
    status = stored.proposals_status
    if status == "superseded" and allow_superseded:
        return
    if status == "pending":
        reason = " — saving did not finish"
        remedy = "scan again"
    elif status == "failed":
        reason = " — saving failed"
        remedy = "scan again"
    elif status == "skipped":
        if any(f.check == "usage" for f in stored.record.data_source_failures):
            reason = " — usage source failed, recommendations were not refreshed"
        elif stored.record.error is not None:
            reason = " — the scan crashed"
        else:
            reason = " — recommendations were skipped"
        remedy = "scan again"
    elif status == "superseded":
        reason = " — a newer run's recommendations stand"
        remedy = "use the latest run"
    else:
        reason = ""
        remedy = "scan again"
    exit_message(
        "Refusing: run "
        f"{escape_comment_text(stored.record.run_id)} for table "
        f"'{escape_comment_text(stored.record.table)}' has recommendations "
        f"{status}{reason}; {remedy}.",
        stderr=True,
    )


def refuse_unfinished_or_unreadable_run(
    store: RunQueryReader | None, rec: RunRecord, *, allow_superseded: bool = False
) -> None:
    """Refuse (exit 1) when a selected run's recommendations are not saved.

    A corrupt stored run row fails closed with one line, not a
    traceback: the selection already succeeded, so the store read
    itself is what failed.
    """
    if store is None:
        return
    try:
        stored = store.run_by_id(rec.run_id, table=rec.table)
    except StoredRunError as exc:
        exit_message(f"Store could not be read: {exc}", stderr=True)
    if stored is not None:
        _refuse_unfinished_run(stored, allow_superseded=allow_superseded)


class RunSelectionError(DataPruneError):
    """A run selection the caller must fix: no run, no table, or not the latest.

    Not a corrupt stored record: the message is the whole refusal
    line and names its own remedy, so callers print it as is.
    """


def _resolve_store_table(store: RunQueryReader, table: str | None, *, store_path: str) -> str:
    """Table for a store-backed record: given, or the store's only table.

    Mirrors the file rule: a store holding runs for several tables
    refuses and lists them.
    """
    if table is not None:
        return table
    tables = store.run_tables()
    if not tables:
        scan = shell_command(["dataprune", "scan", "--store", store_path])
        raise RunSelectionError(f"no recorded runs in {store_path}: run `{scan}` first")
    if len(tables) > 1:
        raise RunSelectionError(
            f"the store holds runs for several tables: {', '.join(tables)}; "
            "pass --table <name> to select one"
        )
    return tables[0]


def _resolve_emit_table(
    store: RunQueryReader,
    table: str,
    *,
    cfg: DataPruneConfig | None,
    config_label: str | None,
) -> str:
    """Resolve a typed ``--table`` against the store, canonicalizing an alias.

    A typed table with a run is used as given. Otherwise, when the
    config names an adapter, the spelling canonicalizes through
    that adapter: an alias selects its canonical table's run, and
    an ambiguous name refuses. Any other canonicalization failure
    keeps the typed spelling, so the selection error names what
    was typed. A canonical table with no run also keeps the typed
    spelling.
    """
    if store.list_runs(table=table, limit=1):
        return table
    if cfg is None or "type" not in cfg.adapter.model_fields_set:
        return table
    adapter_name = (cfg.adapter.type or "").strip().lower()
    if not adapter_name:
        return table
    options = resolve_offline_hook_options(
        adapter_name,
        flags={},
        cfg=cfg,
        config_label=config_label,
        explicit_adapter=True,
        # Emit and checklist never read profiles.
        read_profiles=False,
    )
    try:
        canonical = canonical_table_for_adapter(adapter_name, table, options)
    except AmbiguousTableError:
        raise
    except Exception:  # noqa: BLE001 - any other failure keeps the typed spelling
        return table
    if canonical != table and store.list_runs(table=canonical, limit=1):
        return canonical
    return table


def select_store_run(
    store: RunQueryReader,
    *,
    table: str | None,
    run_id: str | None,
    require_latest: bool,
    store_path: str,
    cfg: DataPruneConfig | None = None,
    config_label: str | None = None,
) -> tuple[RunRecord, dict[str, Any], int]:
    """Select a stored run for emit/checklist.

    Returns (record, raw, seq). The seq identifies the selected
    *attempt*: the store distinguishes attempts by seq, and a newer
    attempt may share the run id (a re-run with the same --run-id),
    so run_id alone cannot tell whether the selected attempt is
    still the latest. ``require_latest`` (emit) refuses a selected
    run that is not the latest for its table; checklist allows
    older runs (banner). The run's own table is checked
    against the canonical form: a run recorded under an old
    spelling refuses with a re-scan under the canonical key,
    and the canonical table is what detection reads against.
    """
    if table is not None:
        table = _resolve_emit_table(store, table, cfg=cfg, config_label=config_label)
    table = _resolve_store_table(store, table, store_path=store_path)
    if run_id is not None:
        stored = store.run_by_id(run_id, table=table)
        if stored is None:
            listing = shell_command(
                substitute_placeholders(["dataprune", "runs", "list", "--table", table])
            )
            raise RunSelectionError(
                f"no stored run for run {run_id!r} for table {table!r} in {store_path}; "
                f"see `{listing}`. Check --run-id and --table."
            )
        if require_latest:
            latest = store.list_runs(table=table, limit=1)
            if latest and latest[0].record.run_id != run_id:
                raise RunSelectionError(
                    f"run {run_id!r} is not the latest run for table {table!r}; "
                    f"latest run is {latest[0].record.run_id!r}. Emitting an older run "
                    "can re-print instructions for columns a later scan kept. "
                    "Emit without --run-id to use the latest run."
                )
    else:
        latest = store.list_runs(table=table, limit=1)
        if not latest:
            scan = shell_command(["dataprune", "scan", "--store", store_path])
            raise RunSelectionError(
                f"no recorded run for table {table!r} in {store_path}: run `{scan}` first"
            )
        stored = latest[0]
    raw = stored.record.to_dict()
    if cfg is not None:
        # A run recorded under an old spelling refuses: trusting
        # the stored table as the one key would let an old
        # approval through. When it returns, the run is
        # canonical, so detection reads against the right key.
        # Emit and checklist never read profiles: resolve
        # without them, so a stale profile name cannot break
        # the selection or leak into the output.
        refuse_old_spelling_run(
            stored.record,
            cfg=cfg,
            config_label=config_label,
            store_path=store_path,
            read_profiles=False,
        )
    return stored.record, raw, stored.seq


def open_run_services(
    store_path: str, *, open_services: ServicesFactory, busy_timeout_seconds: float | None = None
) -> Services:
    """Open a services bundle read-only for run selection (the caller closes it).

    Missing or unreadable stores fail with the same messages the
    emit/checklist context loader uses, on stderr: emit/checklist
    stdout must stay clean output.
    """
    require_store_present(store_path, stderr=True, not_found_suffix=None)
    return open_services_or_exit(
        store_path,
        read_only=True,
        stderr=True,
        open_services=open_services,
        busy_timeout_seconds=busy_timeout_seconds,
    )


def is_force_guidance_allowed(store: Any, rec: RunRecord, keep_columns: Any) -> bool:
    """True only when the record is at least as new as the KEEP verdicts.

    A KEEP column whose store observation comes from a newer run than
    the record must not invite a force override on the stale record.
    """
    if store is None or not keep_columns:
        return True
    by_column = _read_latest_by_column(store, rec.adapter, rec.table)
    for column in keep_columns:
        latest = by_column.get(column)
        if latest is None:
            continue
        seen = latest.last_seen_run_id
        if isinstance(seen, str) and seen and seen != rec.run_id:
            return False
    return True


def _withheld_without_store(rec: RunRecord) -> tuple[dict[str, str], RunRecord]:
    """Withholds for a record with no store, and the record without them.

    No store means no holds withhold, and the approval list is
    untouched, so the no-store path cannot invent approvals for
    review columns.
    """
    return {}, rec


def _render_precondition_refusal(refusal: EmitRefusal) -> NoReturn:
    """Exit on a precondition refusal, rendering it as the exiting helpers did."""
    if refusal.exit_code == 2:
        exit_usage(refusal.message)
    if "\n" in refusal.message:
        exit_refusal(refusal.message)
    exit_message(refusal.message, stderr=True)


def _check_emit_preconditions(
    cfg: DataPruneConfig | None,
    rec: RunRecord,
    *,
    config_label: str | None,
    services: Services | None,
    store_path: str | None,
) -> tuple[
    Mapping[str, str | None],
    set[str] | None,
    RecordedRelations | None,
    Callable[[str], bool | None] | None,
]:
    """Run the precondition checks, in order, or exit on the first refusal."""
    # Resolved matcher inputs, once: the old-spelling
    # detection reads through the same resolution, never the
    # config block alone (a flag, env, or profile value would
    # be missed).
    hook_options: Mapping[str, str | None] = (
        resolve_offline_hook_options(
            rec.adapter,
            flags={},
            cfg=cfg,
            config_label=config_label,
            explicit_adapter=True,
            read_profiles=False,
        )
        if cfg is not None
        else {}
    )
    # Relations once, before the checks: the decision check
    # builds its own from the same rows. Store errors map as
    # below; a non-storage listing failure refuses like the
    # decision check's.
    try:
        recorded_relations = read_recorded_relations(
            services.recommendations if services is not None else None,
            rec.adapter,
            rec.table,
            extra_relations=(rec.relation_name,),
            options=hook_options,
        )
    except DecisionTargetReadError as exc:
        _render_precondition_refusal(EmitRefusal(kind="old_decision_rows", message=str(exc)))
    except StorageError as exc:
        try:
            exit_store_read_error(store_path or "", exc)
        except StorageError:
            exit_store_read_failed(store_path or "", exc)
    # One evidence reader for the load check, reusing the
    # relations read. No store readers means none, so no
    # recorded adapter is honoured.
    store_evidence = (
        store_evidence_reader(
            rec.adapter,
            runs=services.runs,
            recommendations=services.recommendations,
            known_tables=recorded_relations.by_table.keys(),
        )
        if services is not None and recorded_relations is not None
        else None
    )
    # Old spellings refuse: no emission while a hold or
    # decision sits under another spelling of this table in
    # the store.
    spelling_set = spelling_set_for_adapter(
        rec.adapter,
        rec.table,
        options=hook_options,
    )
    tag_spelling_checks: list[Any] = []
    if services is not None:
        decision_spelling_check = partial(
            check_old_decision_rows,
            rec.adapter,
            rec.table,
            spelling_set=spelling_set,
            recommendations=services.recommendations,
            store_path=store_path,
            config=config_label,
            require_manifest=True,
            options=hook_options,
        )
    else:
        decision_spelling_check = None
    try:
        refusal = check_old_spellings(
            tag_spelling_checks=tag_spelling_checks,
            decision_spelling_check=decision_spelling_check,
        )
    except StorageError as exc:
        # A storage failure listing decision rows maps through the
        # store-read error, as the exiting check mapped it.
        try:
            exit_store_read_error(store_path or "", exc)
        except StorageError:
            exit_store_read_failed(store_path or "", exc)
    if refusal is not None:
        _render_precondition_refusal(refusal)
    return hook_options, spelling_set, recorded_relations, store_evidence


def _load_emit_selection(
    *,
    services: Services | None,
    rec: RunRecord,
) -> EmitLoaded:
    """Load approvals, verdicts, states and emitted info."""
    keep: Collection[str] | None = None
    scheduled: Collection[str] | None = None
    states: dict[str, str] | None = None
    emitted_info: dict[str, tuple[str, str]] | None = None
    kept_on_request: dict[str, str] = {}
    emit_rec = rec
    rejected: dict[str, str | None] = {}
    approved_keep: Collection[str] = []
    versions: dict[str, tuple[int, int | None]] = {}
    if services is not None:
        recommendations = services.recommendations
        # States and emitted info read before the selection: a
        # lock taken during their read must surface as this
        # context's read failure, not escape to the backstop.
        states = _column_states(recommendations, rec.adapter, rec.table)
        emitted_info = _emitted_info(recommendations, rec.adapter, rec.table)

        selection = recommendations.select_for_emit(
            rec,
            schema_fingerprint=None,
            include_emitted=True,
        )
        approved = selection.approved
        keep = selection.keep
        scheduled = selection.scheduled
        kept_on_request = selection.kept_on_request
        emit_rec = selection.emit_record
        rejected = selection.rejected
        approved_keep = selection.approved_keep
        versions = selection.versions
        for column in selection.approved_unproven:
            stderr_status(
                f"{escape_comment_text(column)} withheld because the latest scan could not "
                "prove its evidence; the approval stands"
            )
    else:
        kept_on_request, emit_rec = _withheld_without_store(rec)
    return EmitLoaded(
        approved=approved,
        keep=keep,
        scheduled=scheduled,
        states=states,
        emitted_info=emitted_info,
        kept_on_request=kept_on_request,
        emit_rec=emit_rec,
        rejected=rejected,
        approved_keep=approved_keep,
        versions=versions,
    )


def load_emit_context(
    rec: RunRecord,
    store_path: str | None,
    *,
    read_only: bool,
    cfg: DataPruneConfig | None = None,
    open_services: ServicesFactory,
    selected_seq: int | None = None,
    config_label: str | None = None,
) -> EmitContext:
    """Open the services (if any) and load approvals, verdicts, states, and holds.

    Shared by emit (read-write) and checklist (read-only).
    """
    services: Services | None = None
    approved: Collection[str] | None = None
    if store_path is not None:
        # The caller already resolved the store; use it as given.
        require_store_present(store_path, stderr=True, not_found_suffix=None)
        services = open_services_or_exit(
            store_path,
            read_only=read_only,
            stderr=True,
            open_services=open_services,
            busy_timeout_seconds=cfg.store.busy_timeout_seconds if cfg is not None else None,
        )
    try:
        hook_options, spelling_set, recorded_relations, store_evidence = _check_emit_preconditions(
            cfg,
            rec,
            config_label=config_label,
            services=services,
            store_path=store_path,
        )
        loaded = _load_emit_selection(
            services=services,
            rec=rec,
        )
        approved = loaded.approved
        keep = loaded.keep
        scheduled = loaded.scheduled
        states = loaded.states
        emitted_info = loaded.emitted_info
        kept_on_request = loaded.kept_on_request
        emit_rec = loaded.emit_rec
        rejected = loaded.rejected
        approved_keep = loaded.approved_keep
        versions = loaded.versions
    except AdapterContractError as exc:
        # A malformed hook result is a clean refusal, never a
        # traceback: emit and checklist print nothing on stdout.
        # (exit_message escapes; do not escape twice.) The store
        # opened above closes here: the caller never sees the
        # context on these paths.
        if services is not None:
            services.close()
        exit_message(str(exc), stderr=True)
    except StoreUnavailableError as e:
        # A busy or otherwise unavailable store: the operational-error
        # line, with the busy wording only for a busy store.
        detail = (
            (BUSY_READ_MESSAGE if read_only else BUSY_MESSAGE)
            if isinstance(e, StoreBusyError)
            else str(e)
        )
        if services is not None:
            services.close()
        exit_message(recommendations_read_refusal(detail).message, stderr=True)
    except (StoreUnreadableError, StoreTooNewError) as e:
        # A corrupt stored value (e.g. an unknown action): one clean
        # line on stderr, never a traceback, nothing on stdout.
        if services is not None:
            services.close()
        exit_message(f"Store at {display_path(store_path)} could not be read: {e}", stderr=True)
    except DecisionTargetReadError as exc:
        # A non-storage listing failure in the load reads: one
        # escaped line naming the table and the failure, exit 1,
        # nothing recorded. Storage failures passed through above.
        if services is not None:
            services.close()
        exit_message(store_read_refusal(table=exc.table, exc=exc.wrapped).message, stderr=True)
    except BaseException:
        if services is not None:
            services.close()
        raise
    return EmitContext(
        services=services,
        approved=approved,
        keep=keep,
        scheduled=scheduled,
        states=states,
        emitted_info=emitted_info,
        kept_on_request=kept_on_request,
        emit_rec=emit_rec,
        rejected=rejected,
        approved_keep=approved_keep,
        versions=versions,
        selected_seq=selected_seq,
        matcher_context=hook_options,
        recorded_relations=recorded_relations,
        store_evidence=store_evidence,
    )
