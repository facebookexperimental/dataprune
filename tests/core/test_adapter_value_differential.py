# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Typed scan outcome pins and raw-value refusals."""

from __future__ import annotations

import hashlib
from datetime import date
from typing import Any

import pytest

from dataprune.adapters._contract import LineageUnavailableError, LineageUndeterminableError
from dataprune.adapters.protocols import (
    ColumnAge,
    ColumnReport,
    Failed,
    Known,
    ProvenAge,
    RecencyCheckpoint,
    SchemaColumn,
    Unknown,
)
from dataprune.core import adapter_values
from dataprune.core.config import DataPruneConfig
from dataprune.core.models import ColumnMetadata
from dataprune.core.pipeline import DataPrunePipeline
from dataprune.core.recommendations import schema_fingerprint_for_table


def _typed_checkpoint(columns: Any = None, **overrides: Any) -> Any:
    values = {
        "checkpoint_as_of": Known(date(2098, 1, 1)),
        "max_as_of": Known(date(2098, 4, 1)),
    }
    return RecencyCheckpoint(
        Known({"cold": Known(ColumnAge(True))}) if columns is None else columns,
        **{**values, **overrides},
    )


def _typed_row(**overrides: Any) -> Any:
    values = {
        "name": "cold",
        "table": "t",
        "query_count": Known(0),
        "created_on": Known(date(2020, 1, 1)),
        "data_type": Known("INT"),
    }
    return ColumnReport(**{**values, **overrides})


class _Fake:
    def __init__(self, overrides: dict[str, Any]) -> None:
        self.answers = {
            "kind": Known(" Native "),
            "type": Known("INT"),
            "usage": [_typed_row()],
            "checkpoint": _typed_checkpoint(),
            "relation": Known("db.s.t"),
            "usage_as_of": Known(date(2098, 4, 1)),
            "lineage": Known([]),
            "non_blocking": Known([]),
            "team": Known("team-a"),
            "keep": Known(False),
            "tags": Known([]),
            "cleanup": Known(False),
            "version": Known("v1"),
            "covers": Known(True),
        }
        self.answers.update(overrides)

    def _answer(self, name: str) -> Any:
        value = self.answers[name]
        if isinstance(value, Exception):
            raise value
        return value

    def get_all_columns(self, table: str) -> list[SchemaColumn]:
        return [SchemaColumn("cold", self._answer("kind"), self._answer("type"))]

    def get_column_usage(self, table: str, window_days: int) -> Any:
        return self._answer("usage")

    def get_recency_checkpoint_columns(self, table: str, min_age_days: int) -> Any:
        return self._answer("checkpoint")

    def get_relation_name(self, table: str) -> Any:
        return self._answer("relation")

    def usage_as_of(self, table: str) -> Any:
        return self._answer("usage_as_of")

    def get_downstream_consumers(self, table: str, column: str) -> Any:
        return self._answer("lineage")

    def get_non_blocking_consumers(self, table: str, column: str) -> Any:
        return self._answer("non_blocking")

    def resolve_owner(self, table: str, column: str) -> Any:
        return self._answer("team")

    def is_keep_alive(self, table: str, column: str) -> Any:
        return self._answer("keep")

    def get_keep_alive_tags(self, table: str, column: str) -> Any:
        return self._answer("tags")

    def is_on_cleanup_list(self, table: str, column: str) -> Any:
        return self._answer("cleanup")

    def get_cleanup_list_version(self, table: str, column: str) -> Any:
        return self._answer("version")

    def covers_table(self, table: str) -> Any:
        return self._answer("covers")

    def coverage_warning(self, table: str) -> str:
        return "not covered"


def _scan(overrides: dict[str, Any]) -> tuple[Any, ...]:
    fake = _Fake(overrides)
    config = DataPruneConfig(table="t", adapter={"type": "fake"})
    config.circuit_breaker.max_prune_fraction = 1.0
    config.lineage_guard.enabled = True
    config.cleanup_list_guard.enabled = True
    result = DataPrunePipeline(
        usage_provider=fake,
        schema_provider=fake,
        lineage_provider=adapter_values.LineageView(fake, "fake"),
        owner_provider=adapter_values.OwnerView(fake, "fake"),
        keep_alive_provider=adapter_values.KeepAliveView(fake, "fake"),
        cleanup_list_provider=adapter_values.CleanupView(fake, "fake"),
        config=config,
    ).run("t")
    return (
        result.prunable,
        result.warnings,
        result.data_source_failures,
        result.guard_metadata,
        [card.to_dict() for card in result.evidence_cards],
        schema_fingerprint_for_table(
            {card.column.name: card.column.data_type for card in result.evidence_cards}
        ),
    )


# Digest of the full scan outcome the former encoding produced on the base.
_SCENARIOS: list[tuple[str, dict[str, Any], str]] = [
    ("known", {}, "96bd56ea0e75c4380770cb27dfb5fb110b6d35ea45ad109793e5c6388864b788"),
    (
        "kind-unknown",
        {"kind": Unknown(reason="gap")},
        "7f8909843161c99cd702b675cb4e10028cc258936eafefa5d1d67bbc205963f8",
    ),
    (
        "kind-failed",
        {"kind": Failed(error="down", code=None)},
        "7f8909843161c99cd702b675cb4e10028cc258936eafefa5d1d67bbc205963f8",
    ),
    (
        "query-unknown",
        {
            "usage": [
                ColumnReport(
                    name="cold",
                    table="t",
                    query_count=Unknown(reason="gap"),
                    created_on=Known(value=date(2020, 1, 1)),
                    data_type=Known(value="INT"),
                    proven_age=Unknown(reason="not reported by the adapter"),
                )
            ]
        },
        "65f016d4954ee85d60704e6129c7709803351322d404ff0ba7a289ab589655c9",
    ),
    (
        "query-failed",
        {
            "usage": [
                ColumnReport(
                    name="cold",
                    table="t",
                    query_count=Failed(error="down", code=None),
                    created_on=Known(value=date(2020, 1, 1)),
                    data_type=Known(value="INT"),
                    proven_age=Unknown(reason="not reported by the adapter"),
                )
            ]
        },
        "65f016d4954ee85d60704e6129c7709803351322d404ff0ba7a289ab589655c9",
    ),
    (
        "created-unknown",
        {
            "usage": [
                ColumnReport(
                    name="cold",
                    table="t",
                    query_count=Known(value=0),
                    created_on=Unknown(reason="gap"),
                    data_type=Known(value="INT"),
                    proven_age=Unknown(reason="not reported by the adapter"),
                )
            ]
        },
        "c4c99dc3a1c20addbac11405a47cd7f3722880c2ab1694685d9a044dcc13bd1c",
    ),
    (
        "type-empty",
        {
            "type": Known(value=""),
            "usage": [
                ColumnReport(
                    name="cold",
                    table="t",
                    query_count=Known(value=0),
                    created_on=Known(value=date(2020, 1, 1)),
                    data_type=Known(value=""),
                    proven_age=Unknown(reason="not reported by the adapter"),
                )
            ],
        },
        "59b4fd20689f7e0eeee6a3878b233069df4e2282ec1a562bab764538f189dd9d",
    ),
    (
        "type-unknown",
        {
            "type": Unknown(reason="gap"),
            "usage": [
                ColumnReport(
                    name="cold",
                    table="t",
                    query_count=Known(value=0),
                    created_on=Known(value=date(2020, 1, 1)),
                    data_type=Unknown(reason="gap"),
                    proven_age=Unknown(reason="not reported by the adapter"),
                )
            ],
        },
        "59b4fd20689f7e0eeee6a3878b233069df4e2282ec1a562bab764538f189dd9d",
    ),
    (
        "proven",
        {
            "usage": [
                ColumnReport(
                    name="cold",
                    table="t",
                    query_count=Known(value=0),
                    created_on=Known(value=date(2020, 1, 1)),
                    data_type=Known(value="INT"),
                    proven_age=Known(value=ProvenAge(ge_days=90, as_of=date(2098, 1, 1))),
                )
            ],
            "checkpoint": RecencyCheckpoint(
                columns=Known(value={}),
                checkpoint_as_of=Known(value=date(2098, 1, 1)),
                max_as_of=Known(value=date(2098, 4, 1)),
            ),
        },
        "71d6bd7cf61c8c173b86dd02a2d9d90d0da28e0a6d00b1531a45f498de209744",
    ),
    (
        "checkpoint-absent",
        {
            "checkpoint": RecencyCheckpoint(
                columns=Known(value={}),
                checkpoint_as_of=Known(value=date(2098, 1, 1)),
                max_as_of=Known(value=date(2098, 4, 1)),
            )
        },
        "f26281e93613887a10eb93b5331a2bcc0a24feb733e66e1238dd0ef0908d472f",
    ),
    (
        "checkpoint-too-recent",
        {
            "checkpoint": RecencyCheckpoint(
                columns=Known(value={"cold": Known(value=ColumnAge(old_enough=False, note="3d"))}),
                checkpoint_as_of=Known(value=date(2098, 1, 1)),
                max_as_of=Known(value=date(2098, 4, 1)),
            )
        },
        "62b00cd7b94026e6e032e73ecd212b77a615326ccb1dacca99c2f0cb1dc1f7a2",
    ),
    (
        "checkpoint-column-unknown",
        {
            "checkpoint": RecencyCheckpoint(
                columns=Known(value={"cold": Unknown(reason="no catalog")}),
                checkpoint_as_of=Known(value=date(2098, 1, 1)),
                max_as_of=Known(value=date(2098, 4, 1)),
            )
        },
        "8723cd33e29fd5c74f99ecfa47bc8a3b2c1b08da503f782567e3c7e71b8ca403",
    ),
    (
        "checkpoint-not-applicable",
        {
            "checkpoint": RecencyCheckpoint(
                columns=Unknown(reason="n/a"),
                checkpoint_as_of=Known(value=date(2098, 1, 1)),
                max_as_of=Known(value=date(2098, 4, 1)),
            )
        },
        "663dde32b55cbe88b679096dacfe91f8218c783c9b591803d7b2965f062d298a",
    ),
    (
        "checkpoint-dates-unknown",
        {
            "checkpoint": RecencyCheckpoint(
                columns=Known(value={"cold": Known(value=ColumnAge(old_enough=True, note=None))}),
                checkpoint_as_of=Unknown(reason="gap"),
                max_as_of=Failed(error="down", code=None),
            )
        },
        "f87e2afe0710534fa179633746a9a294020ecd4f92c72251f55f065dabbf1337",
    ),
    (
        "lineage-known",
        {"lineage": Known(value=["model"])},
        "021320ac7f584eb67f4e6cb26ea4332b0efbe107ff641c4740cd0e442a8a8645",
    ),
    (
        "lineage-unknown",
        {"lineage": Unknown(reason="gap")},
        "335f283a7ee6d6ea7d6eb1724d9634863873c35c203aae91af8848720705056e",
    ),
    (
        "lineage-failed",
        {"lineage": Failed(error="down", code=None)},
        "c5e5756c4243c167cbf65ef91b1dd6ec787bece04c1b6dd7a450bb6f14e2308f",
    ),
    (
        "non-blocking-unknown",
        {"non_blocking": Unknown(reason="gap")},
        "7db204e82fd0c289780d5e4cbc91e05b906cb9ef3b1b7188d486dda3940ec549",
    ),
    (
        "non-blocking-failed",
        {"non_blocking": Failed(error="down", code=None)},
        "400b547e7e8503817ce6fc5db397ac17be96272ecc5e027e01dae662dba5d58b",
    ),
    (
        "team-blank",
        {"team": Known(value=" ")},
        "97bd0a2025f3b8cd0bf00a98df6c29436423fafa57a1685e55a3de27497627a9",
    ),
    (
        "team-unknown",
        {"team": Unknown(reason="gap")},
        "97bd0a2025f3b8cd0bf00a98df6c29436423fafa57a1685e55a3de27497627a9",
    ),
    (
        "team-failed",
        {"team": Failed(error="down", code=None)},
        "e50009c53b4a02ae6e04d8ae722795c6be4dca4c32c6e7a2bbda9b7d48e3f6da",
    ),
    (
        "keep-known",
        {"keep": Known(value=True), "tags": Known(value=["keep"])},
        "94c827aa7cd78b5c1e39e5815718147ea47d66e4c20f44b1ae181ea41a1bffb0",
    ),
    (
        "keep-unknown",
        {"keep": Unknown(reason="gap")},
        "2fb21bbb142025f5621905054e2dd2c52b5e61d77cfc610c4934664b4abaf3d2",
    ),
    (
        "tags-failed",
        {"keep": Known(value=True), "tags": Failed(error="down", code=None)},
        "c866c5abd7484282b4c2734d5669d9acc30da1633e70fe5a3af8c03fbf2cdd3a",
    ),
    (
        "cleanup-known",
        {"cleanup": Known(value=True)},
        "821b458bc0aa4c0162d88d12b714bf9caf112f31ef29fa509b5ecd980ea518a4",
    ),
    (
        "cleanup-unknown",
        {"cleanup": Unknown(reason="gap")},
        "0282d929447f9a97e65e0913181003b56082252c39e62fbd6bc5cd4e4760d3ee",
    ),
    (
        "version-unknown",
        {"cleanup": Known(value=True), "version": Unknown(reason="gap")},
        "9a07b54d1ffcb545e254adb6e89e15e29d1d0dbe55f78badf809446ce94143ed",
    ),
    (
        "version-failed",
        {"cleanup": Known(value=True), "version": Failed(error="down", code=None)},
        "fb4843d25ac1c4ec882ee17ab69666d37d9445119dbb1276c29b5b6ffce12739",
    ),
    (
        "coverage-false",
        {"covers": Known(value=False)},
        "b7920b3e7ad03bf47fca5e79b3942c37e2d4b1d817257eaa0630e761d17f8180",
    ),
    (
        "coverage-unknown",
        {"covers": Unknown(reason="gap")},
        "c4d7e7a8d5913131d1194c09b441bb963eaa2a0d9c44cced94794e5d354d03b5",
    ),
    (
        "coverage-failed",
        {"covers": Failed(error="down", code=None)},
        "b9421684b3d7a5f41b98acc36e8a9528d56bc89a09984b12295eda2e898d16a8",
    ),
    (
        "relation-unknown",
        {"relation": Unknown(reason="gap")},
        "96bd56ea0e75c4380770cb27dfb5fb110b6d35ea45ad109793e5c6388864b788",
    ),
    (
        "usage-date-unknown",
        {"usage_as_of": Unknown(reason="gap")},
        "96bd56ea0e75c4380770cb27dfb5fb110b6d35ea45ad109793e5c6388864b788",
    ),
    (
        "usage-date-failed",
        {"usage_as_of": Failed(error="down", code=None)},
        "96bd56ea0e75c4380770cb27dfb5fb110b6d35ea45ad109793e5c6388864b788",
    ),
    (
        "checkpoint-max_query_failed",
        {
            "checkpoint": RecencyCheckpoint(
                columns=Failed(error="down", code="max_query_failed"),
                checkpoint_as_of=Known(value=date(2098, 1, 1)),
                max_as_of=Known(value=date(2098, 4, 1)),
            )
        },
        "0342f5a2830385cc605e26257bf6ce38c0bc011eb0628ae4433599f4696c14f6",
    ),
    (
        "checkpoint-max_empty",
        {
            "checkpoint": RecencyCheckpoint(
                columns=Failed(error="down", code="max_empty"),
                checkpoint_as_of=Known(value=date(2098, 1, 1)),
                max_as_of=Known(value=date(2098, 4, 1)),
            )
        },
        "18bc2b9ef53ea6227086c822a5e3257e4d494187a19c6cc26191cc2fe870b5e6",
    ),
    (
        "checkpoint-max_unparsable",
        {
            "checkpoint": RecencyCheckpoint(
                columns=Failed(error="down", code="max_unparsable"),
                checkpoint_as_of=Known(value=date(2098, 1, 1)),
                max_as_of=Known(value=date(2098, 4, 1)),
            )
        },
        "54df05a5e0ee53d0d57ee05a1742742da2fb6682637adacda76fc7469d789dc3",
    ),
    (
        "checkpoint-checkpoint_query_failed",
        {
            "checkpoint": RecencyCheckpoint(
                columns=Failed(error="down", code="checkpoint_query_failed"),
                checkpoint_as_of=Known(value=date(2098, 1, 1)),
                max_as_of=Known(value=date(2098, 4, 1)),
            )
        },
        "8540c14180069dda5922cdbdf2e663f16965ca54fbcc0155fa99a4afc17d866c",
    ),
    (
        "checkpoint-checkpoint_empty",
        {
            "checkpoint": RecencyCheckpoint(
                columns=Failed(error="down", code="checkpoint_empty"),
                checkpoint_as_of=Known(value=date(2098, 1, 1)),
                max_as_of=Known(value=date(2098, 4, 1)),
            )
        },
        "5b3578fecd1ecaa925ef5a1ea991aff422ffe9cc4459f4a84de06c59cc97e2f1",
    ),
    (
        "checkpoint-stale_max_ds",
        {
            "checkpoint": RecencyCheckpoint(
                columns=Failed(error="down", code="stale_max_ds"),
                checkpoint_as_of=Known(value=date(2098, 1, 1)),
                max_as_of=Known(value=date(2098, 4, 1)),
            )
        },
        "e9779b38aae3aef6c556d1dafa1b961bf5377ca00e43ac155a374801e69997f0",
    ),
]


@pytest.mark.parametrize(
    ("overrides", "digest"), [(t, d) for _, t, d in _SCENARIOS], ids=[n for n, _, _ in _SCENARIOS]
)
def test_typed_scan_outcomes_are_pinned(overrides: dict, digest: str, fixed_clock) -> None:
    assert hashlib.sha256(repr(_scan(overrides)).encode()).hexdigest() == digest


@pytest.mark.parametrize(
    ("overrides", "stem"),
    [
        ({"kind": "native"}, "get_all_columns returned str for kind"),
        (
            {"usage": [ColumnMetadata("cold", "t", 0, "")]},
            "get_column_usage returned ColumnMetadata for row",
        ),
    ],
)
def test_raw_table_values_fail_the_table(overrides: dict, stem: str) -> None:
    with pytest.raises(Exception, match="expected a source value") as caught:
        _scan(overrides)
    assert stem in str(caught.value)


@pytest.mark.parametrize(
    ("overrides", "check"),
    [
        ({"checkpoint": None}, "recency"),
        ({"relation": "db.s.t"}, "relation"),
        ({"lineage": []}, "lineage"),
        ({"non_blocking": []}, "lineage"),
        ({"cleanup": False}, "cleanup_list"),
        ({"keep": False}, "keep_alive"),
        ({"tags": []}, "keep_alive"),
    ],
)
def test_raw_provider_values_are_refused(overrides: dict, check: str) -> None:
    result = _scan(overrides)
    assert [failure.check for failure in result[2]] == [check]
    assert "expected a source value" in result[2][0].cause


def test_raw_cleanup_version_and_coverage_are_provider_errors() -> None:
    assert "expected a source value" in repr(_scan({"cleanup": Known(True), "version": "v1"})[1])
    assert "expected a source value" in repr(_scan({"covers": True})[1])


def test_raw_team_contact_and_usage_date() -> None:
    result = _scan({"team": "team-a", "usage_as_of": "2098-04-01"})
    assert "owner lookup failed: adapter fake: resolve_owner returned str" in repr(result)
    assert adapter_values.usage_as_of("2098-04-01", "fake") is None

    class _Contact:
        def resolve_owner_contact(self, table: str, column: str) -> Any:
            return "person"

    assert adapter_values.owner_contact_resolver(_Contact(), "t", "fake")("cold") is None


def test_lineage_unknown_is_undeterminable_before_unavailable() -> None:
    """Unknown records no failure: the subclass is checked first."""
    result = _scan({"lineage": Unknown("gap")})
    assert result[2] == []
    assert issubclass(LineageUndeterminableError, LineageUnavailableError)


def test_contact_differential() -> None:
    class _Contact:
        def __init__(self, answer: Any) -> None:
            self.answer = answer

        def resolve_owner_contact(self, table: str, column: str) -> Any:
            return self.answer

    for legacy, typed in (
        ("person", Known("person")),
        (None, Unknown("gap")),
        (None, Failed("down")),
    ):
        assert adapter_values.owner_contact_resolver(_Contact(typed), "t", "fake")("cold") == legacy
