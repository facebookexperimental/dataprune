# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""`tables[].owner_team` is the fallback owner team.

The adapter's value wins; the configured team applies only when the
adapter reports no owner for a column, and the card shows where it
came from. With no owner from either source the card still says
`unknown (not in config)`.
"""

from __future__ import annotations

from pathlib import Path

from dataprune.adapters import ADAPTER_REGISTRY
from dataprune.adapters.duckdb_adapter import DuckDBAdapter
from dataprune.adapters.protocols import Known, SourceValue, Unknown
from dataprune.cli.app import cli
from dataprune.core.adapter_values import KeepAliveView
from dataprune.core.config import DataPruneConfig, TableConfig
from dataprune.core.evidence import _card_detail_lines, escape_markdown_text
from dataprune.core.pipeline import DataPrunePipeline

TABLE = "synthetic_wide_table"


def _config(owner_team: str | None, tables: list[TableConfig] | None = None) -> DataPruneConfig:
    if tables is None and owner_team is not None:
        tables = [TableConfig(name=TABLE, owner_team=owner_team)]
    config = DataPruneConfig(table=TABLE, tables=tables or [])
    config.circuit_breaker.max_prune_fraction = 1.0
    config.critical_guard.protected_columns = []
    config.critical_guard.protected_patterns = []
    return config


def _run(config: DataPruneConfig, *, owner_provider="adapter"):
    """Run the pipeline; the owner provider defaults to the scan adapter."""
    adapter = DuckDBAdapter(table_name=TABLE, num_columns=50, seed=42)
    if owner_provider == "adapter":
        owner_provider = adapter
    pipeline = DataPrunePipeline(
        usage_provider=adapter,
        schema_provider=adapter,
        lineage_provider=adapter,
        owner_provider=owner_provider,
        keep_alive_provider=KeepAliveView(adapter, "duckdb"),
        cleanup_list_provider=adapter,
        config=config,
    )
    return pipeline.run(TABLE), adapter


def test_adapter_owner_wins_over_configured_fallback() -> None:
    result, adapter = _run(_config("team-orders"))
    assert result.evidence_cards
    for card in result.evidence_cards:
        assert card.owner_team is not None
        assert "(config)" not in card.owner_team
    first = result.evidence_cards[0]
    assert first.owner_team == adapter.resolve_owner(TABLE, first.column.name).value


def test_config_fallback_when_no_provider() -> None:
    result, _ = _run(_config("team-orders"), owner_provider=None)
    assert result.evidence_cards
    assert {card.owner_team for card in result.evidence_cards} == {"team-orders (config)"}
    detail = _card_detail_lines(result.evidence_cards[0], result, esc=escape_markdown_text)
    assert "- Owner team: team-orders (config)" in detail


def test_config_fallback_when_provider_returns_none() -> None:
    class _NoOwner:
        def resolve_owner(self, table: str, column: str) -> SourceValue[str]:
            return Unknown("no team reported for this column")

    result, _ = _run(_config("team-orders"), owner_provider=_NoOwner())
    assert result.evidence_cards
    assert {card.owner_team for card in result.evidence_cards} == {"team-orders (config)"}


def test_owner_warning_appends_to_provider_owner_warning() -> None:
    """A failing lookup appends to a provider's own owner warning instead of overwriting it."""

    class _FailingWithWarning:
        def resolve_owner(self, table: str, column: str) -> SourceValue[str]:
            raise RuntimeError("owner store down")

        def get_owner_warnings(self) -> dict[str, str]:
            return {"owner": "provider-level owner warning"}

    result, _ = _run(_config("team-orders"), owner_provider=_FailingWithWarning())
    warning = result.warnings["owner"]
    assert "provider-level owner warning" in warning
    assert "resolve_owner failed" in warning


def test_lookup_failed_cause_capped_in_card() -> None:
    """A long failure cause is capped at 200 characters in the card; an empty one falls back to the type."""

    class _LongFailing:
        def resolve_owner(self, table: str, column: str) -> SourceValue[str]:
            raise RuntimeError("x" * 300)

    result, _ = _run(_config("team-orders"), owner_provider=_LongFailing())
    assert {card.owner_team for card in result.evidence_cards} == {
        "unknown (owner lookup failed: " + "x" * 200 + "…)"
    }

    class _EmptyFailing:
        def resolve_owner(self, table: str, column: str) -> SourceValue[str]:
            raise RuntimeError("")

    result, _ = _run(_config("team-orders"), owner_provider=_EmptyFailing())
    assert {card.owner_team for card in result.evidence_cards} == {
        "unknown (owner lookup failed: RuntimeError)"
    }


def test_provider_failure_is_not_masked_by_config() -> None:
    """A failing owner lookup reports lookup-failed; config never masks it."""

    class _Failing:
        def resolve_owner(self, table: str, column: str) -> SourceValue[str]:
            raise RuntimeError("directory down")

    result, _ = _run(_config("team-orders"), owner_provider=_Failing())
    assert result.evidence_cards
    assert {card.owner_team for card in result.evidence_cards} == {
        "unknown (owner lookup failed: directory down)"
    }


def test_provider_none_without_config_says_not_in_config() -> None:
    """Provider None + no config owner: the card says 'unknown (not in config)'."""

    class _NoOwner:
        def resolve_owner(self, table: str, column: str) -> SourceValue[str]:
            return Unknown("no team reported for this column")

    result, _ = _run(_config(None), owner_provider=_NoOwner())
    assert result.evidence_cards
    assert {card.owner_team for card in result.evidence_cards} == {"unknown (not in config)"}


def test_not_in_config_text_is_shown_as_given() -> None:
    """A Known text is shown as given; only Unknown is absence."""

    class _SentinelProvider:
        def resolve_owner(self, table: str, column: str) -> SourceValue[str]:
            return Known("unknown (not in config)")

    result, _ = _run(_config("team-orders"), owner_provider=_SentinelProvider())
    assert result.evidence_cards
    assert {card.owner_team for card in result.evidence_cards} == {"unknown (not in config)"}


def test_lookup_failed_sentinel_does_not_fall_back() -> None:
    """A provider returning the 'lookup failed' sentinel is a failure: config never masks it."""

    class _SentinelProvider:
        def resolve_owner(self, table: str, column: str) -> SourceValue[str]:
            return Known("unknown (owner lookup failed)")

    result, _ = _run(_config("team-orders"), owner_provider=_SentinelProvider())
    assert result.evidence_cards
    assert {card.owner_team for card in result.evidence_cards} == {"unknown (owner lookup failed)"}


def test_neither_source_stays_unknown() -> None:
    result, _ = _run(_config(None), owner_provider=None)
    assert result.evidence_cards
    assert {card.owner_team for card in result.evidence_cards} == {"unknown (not in config)"}


def test_non_matching_entry_stays_unknown() -> None:
    """An entry for another table never supplies the fallback."""
    config = _config(None, tables=[TableConfig(name="other_table", owner_team="team-orders")])
    result, _ = _run(config, owner_provider=None)
    assert result.evidence_cards
    assert {card.owner_team for card in result.evidence_cards} == {"unknown (not in config)"}


def test_ambiguous_entries_stay_unknown() -> None:
    """Two entries for one table with different teams are never a guess."""

    class _NoOwner:
        def resolve_owner(self, table: str, column: str) -> SourceValue[str]:
            return Unknown("no team reported for this column")

    config = _config(
        None,
        tables=[
            TableConfig(name=TABLE, owner_team="team-a"),
            TableConfig(name=TABLE, owner_team="team-b"),
        ],
    )
    result, _ = _run(config, owner_provider=_NoOwner())
    assert result.evidence_cards
    assert {card.owner_team for card in result.evidence_cards} == {"unknown (not in config)"}


def _write_scan_config(tmp_path: Path, adapter_type: str, tables: str) -> None:
    (tmp_path / "dataprune.yml").write_text(
        f"adapter:\n  type: {adapter_type}\ntables:\n{tables}"
        "circuit_breaker:\n  enabled: true\n  max_prune_fraction: 1.0\n",
        encoding="utf-8",
    )


class _CanonicalAdapter(DuckDBAdapter):
    """DuckDB data with a canonicalizing table spelling and no owners."""

    def canonical_table(self, table: str) -> str:
        return f"main.{table.split('.')[-1]}"

    def resolve_owner(self, table: str, column: str) -> SourceValue[str]:
        return Unknown("no team reported for this column")


def _scan_report(tmp_path, cli_runner, args: list[str]) -> str:
    """Run a scan writing the markdown report, returning the report text.

    A multi-table scan writes one file per table (`out_<table>.md`);
    read them all.
    """
    result = cli_runner.invoke(cli, ["scan", *args, "--no-notify", "--output", "out.md"])
    assert result.exit_code == 0, result.output
    parts = [path.read_text(encoding="utf-8") for path in sorted(tmp_path.glob("out*.md"))]
    assert parts, "scan wrote no report"
    return "\n".join(parts)


def test_scan_table_override_keeps_configured_owner(tmp_path, monkeypatch, cli_runner) -> None:
    """`scan --table T` finds the configured owner team for T."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(ADAPTER_REGISTRY, "canonical", _CanonicalAdapter)
    _write_scan_config(
        tmp_path,
        "canonical",
        "  - name: orders\n    owner_team: team-orders\n",
    )
    report = _scan_report(tmp_path, cli_runner, ["--table", "orders"])
    assert "team-orders (config)" in report


def test_scan_non_canonical_config_spelling_matches(tmp_path, monkeypatch, cli_runner) -> None:
    """A config entry written as `orders` matches the canonical `main.orders`."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(ADAPTER_REGISTRY, "canonical", _CanonicalAdapter)
    _write_scan_config(
        tmp_path,
        "canonical",
        "  - name: orders\n    owner_team: team-orders\n",
    )
    report = _scan_report(tmp_path, cli_runner, [])
    assert "team-orders (config)" in report


def test_scan_ambiguous_canonical_spellings_stay_unknown(tmp_path, monkeypatch, cli_runner) -> None:
    """Two entries canonicalizing to one table with different teams never guess."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(ADAPTER_REGISTRY, "canonical", _CanonicalAdapter)
    _write_scan_config(
        tmp_path,
        "canonical",
        "  - name: orders\n    owner_team: team-a\n  - name: main.orders\n    owner_team: team-b\n",
    )
    report = _scan_report(tmp_path, cli_runner, [])
    assert "team-a (config)" not in report
    assert "team-b (config)" not in report
    assert "- Owner team: unknown" in report
