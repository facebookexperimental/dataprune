# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Config models for dataprune.yml."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import IO, Any, Literal, Self

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictInt,
    field_validator,
    model_validator,
)
from pydantic_core import PydanticCustomError

from dataprune.adapters._accessors import DEFAULT_ADAPTER_NAME
from dataprune.core.guards.circuit_breaker import CircuitBreakerConfig
from dataprune.core.guards.cleanup_list import CleanupListGuardConfig
from dataprune.core.guards.column_kind import ColumnKindGuardConfig
from dataprune.core.guards.critical import CriticalGuardConfig
from dataprune.core.guards.keep_alive import KeepAliveGuardConfig
from dataprune.core.guards.lineage import LineageGuardConfig
from dataprune.core.guards.pii import PIIGuardConfig
from dataprune.core.guards.recency import RecencyGuardConfig
from dataprune.core.guards.usage import UsageGuardConfig
from dataprune.core.paths import probe_path
from dataprune.core.recommendations import normalize_adapter_name
from dataprune.core.text import expand_path, refuse_tilde_user
from dataprune.core.types import StrictFloatAllowingInt, StrictModel

_MERGE_TAG = "tag:yaml.org,2002:merge"


def _mapping_nodes(root: yaml.Node) -> list[yaml.MappingNode]:
    """Every mapping in a composed node tree, each once, in document order.

    Aliases share node objects, so nodes are tracked by identity: a
    shared mapping is checked once, and a recursive alias ends the
    walk instead of looping it.
    """
    mappings: list[yaml.MappingNode] = []
    seen: set[int] = set()
    stack = [root]
    while stack:
        node = stack.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        if isinstance(node, yaml.MappingNode):
            mappings.append(node)
            children = [child for pair in node.value for child in pair]
            stack.extend(reversed(children))
        elif isinstance(node, yaml.SequenceNode):
            stack.extend(reversed(node.value))
    return mappings


def _merge_sources(node: yaml.Node) -> list[yaml.MappingNode]:
    """Mapping nodes a ``<<`` merges; other shapes keep the stock loader's error."""
    if isinstance(node, yaml.MappingNode):
        return [node]
    if isinstance(node, yaml.SequenceNode):
        return [item for item in node.value if isinstance(item, yaml.MappingNode)]
    return []


class _NoDuplicateKeysLoader(yaml.SafeLoader):
    """SafeLoader that rejects duplicated keys and ambiguous merges at any level.

    The stock loader keeps the last value, so a repeated section would
    silently drop the protections in the first one. The checks run on
    the composed node tree before construction, because merge
    flattening mutates mappings in construction order: a duplicated
    key is judged on the keys its own mapping writes, so flattening
    can neither invent one nor hide a real one, and a ``<<`` whose
    source mapping carries a ``<<`` of its own refuses instead of
    loading a value that depends on that order. A second ``<<`` in
    one mapping is a duplicated key, and sources of one merge
    sequence that share a key refuse too, because which source wins
    depends on the YAML loader version. An explicit key still wins
    over a merged one. Scalar handling is otherwise the stock
    SafeLoader's, so YAML 1.1 booleans and the like are unchanged.
    """

    def construct_document(self, node: yaml.Node) -> Any:
        """Check the composed document, then construct it the stock way."""
        mappings = _mapping_nodes(node)
        for mapping in mappings:
            self._check_duplicate_keys(mapping)
        for mapping in mappings:
            self._check_nested_merges(mapping)
        for mapping in mappings:
            self._check_merge_sequences(mapping)
        return super().construct_document(node)

    def _scalar_keys(self, node: yaml.MappingNode) -> Iterator[tuple[yaml.ScalarNode, Any]]:
        """Scalar keys the mapping writes, in order, ``<<`` aside."""
        for key_node, _value_node in node.value:
            if isinstance(key_node, yaml.ScalarNode) and key_node.tag != _MERGE_TAG:
                yield key_node, self.construct_object(key_node)

    def _check_duplicate_keys(self, node: yaml.MappingNode) -> None:
        """Refuse a key the mapping writes twice, a second ``<<`` included."""
        seen: set[Any] = set()
        merge_seen = False
        for key_node, _value_node in node.value:
            if key_node.tag == _MERGE_TAG:
                if merge_seen:
                    mark = key_node.start_mark
                    raise yaml.constructor.ConstructorError(
                        "while constructing a mapping",
                        node.start_mark,
                        f"found duplicate key '<<' at line {mark.line + 1}, "
                        f"column {mark.column + 1}: use one '<<' with a "
                        "sequence, '<<: [*A, *B]'",
                        mark,
                    )
                merge_seen = True
                continue
            if not isinstance(key_node, yaml.ScalarNode):
                continue
            key = self.construct_object(key_node)
            if not isinstance(key, (str, int, float, bool, type(None))):
                continue
            if key in seen:
                raise yaml.constructor.ConstructorError(
                    "while constructing a mapping",
                    node.start_mark,
                    f"found duplicate key {key!r} at line {key_node.start_mark.line + 1}",
                    key_node.start_mark,
                )
            seen.add(key)

    @staticmethod
    def _check_nested_merges(node: yaml.MappingNode) -> None:
        """Refuse a ``<<`` whose source mapping carries a ``<<`` of its own."""
        for key_node, value_node in node.value:
            if key_node.tag != _MERGE_TAG:
                continue
            for source in _merge_sources(value_node):
                inner = next(
                    (key for key, _value in source.value if key.tag == _MERGE_TAG),
                    None,
                )
                if inner is None:
                    continue
                mark = inner.start_mark
                raise yaml.constructor.ConstructorError(
                    "while constructing a mapping",
                    node.start_mark,
                    f"nested YAML merge ('<<') at line {mark.line + 1}, "
                    f"column {mark.column + 1} is not supported: write the values "
                    "out, or merge a mapping that has no '<<' of its own",
                    mark,
                )

    def _check_merge_sequences(self, node: yaml.MappingNode) -> None:
        """Refuse sources of one merge sequence that share a key.

        An explicit key in the merging mapping does not settle the
        sources: they still conflict with each other.
        """
        for key_node, value_node in node.value:
            if key_node.tag != _MERGE_TAG or not isinstance(value_node, yaml.SequenceNode):
                continue
            seen: set[Any] = set()
            for source in _merge_sources(value_node):
                keys = [key for _key_node, key in self._scalar_keys(source)]
                for key in keys:
                    if key in seen:
                        mark = key_node.start_mark
                        raise yaml.constructor.ConstructorError(
                            "while constructing a mapping",
                            node.start_mark,
                            f"YAML merge sequence at line {mark.line + 1}, "
                            f"column {mark.column + 1} merges sources that share "
                            f"the key {key!r}: which source wins depends on the "
                            "YAML loader version; remove it from all but one "
                            "source, or from every source and write it out "
                            "explicitly in the merging mapping",
                            mark,
                        )
                seen.update(keys)


def load_config_yaml(stream: IO[str]) -> Any:
    """Load one config YAML document through the strict config loader.

    Every config-like read goes through here, so a duplicated key or an
    ambiguous merge refuses the same way wherever the file is read.

    Args:
        stream: The open config file.

    Returns:
        The constructed document, or None for an empty one.

    Raises:
        yaml.YAMLError: The document is not valid YAML, writes a key
            twice, merges a mapping that carries a ``<<``, or merges
            sequence sources that share a key.
    """
    return yaml.load(stream, Loader=_NoDuplicateKeysLoader)


# ---------------------------------------------------------------------------
# Non-guard configs — these live here (not in guard modules)
# ---------------------------------------------------------------------------


class TableConfig(StrictModel):
    """One table to scan, with its fallback owner team.

    Args:
        name: Name of the table to scan.
        owner_team: Fallback owner team when the adapter reports no owner.
    """

    model_config = ConfigDict(extra="forbid")

    name: str = Field(description="Name of the table to scan")
    owner_team: str | None = Field(
        default=None,
        description=(
            "Fallback owner team for this table's columns when the adapter reports no owner "
            "(rendered as '<team> (config)'); the adapter's value wins"
        ),
    )


# Owner values that name no team. Kept to placeholders seen in owner data or in common use, so
# an unusual but real team name is never mistaken for one.
_NO_TEAM_PLACEHOLDERS = frozenset(
    {"unknown", "unknown_team", "unknown_oncall", "n/a", "none", "null", "tbd", "-"}
)


def route_team(owner: str | None) -> str | None:
    """Owner team a route can match, or None when the owner is unknown.

    The ``(config)`` source tag is dropped, so a configured fallback owner routes like an
    adapter-reported one. ``unknown (...)`` sentinels, including failed lookups, and common
    placeholders (``unknown_team``, ``n/a``, ``TBD``, ...) are unknown: their columns go to the
    top-level destination instead of a team route.

    Args:
        owner: Owner team as shown on an evidence card.
    """
    if owner is None:
        return None
    team = owner.strip()
    if team.endswith(" (config)"):
        team = team[: -len(" (config)")].strip()
    folded = team.casefold()
    if not team or folded in _NO_TEAM_PLACEHOLDERS or folded.startswith("unknown ("):
        return None
    return team


class NotificationRoute(StrictModel):
    """Destination for one owner team's columns: a notification type plus its settings.

    Like the notification block, only ``owner_team`` and ``type`` are declared here; the
    type's own settings ride as extra keys, validated against the type's registered options
    model when the notifier is built.

    Args:
        owner_team: Owner team as shown on evidence cards; matched case-insensitively.
        type: Notification channel for this team: stdout, slack, gchat, or a plugin type.
    """

    model_config = ConfigDict(extra="allow")

    owner_team: str = Field(
        description="Owner team as shown on evidence cards; matched case-insensitively",
    )
    type: str = Field(description="stdout | slack | gchat, or a registered plugin type")

    @field_validator("owner_team")
    @classmethod
    def _owner_team_is_a_team(cls, value: str) -> str:
        """A route names a real team; unknown owners always go to the top-level destination."""
        team = value.strip()
        if route_team(team) is None:
            raise ValueError(
                "notification.routes owner_team must name a team; columns with an unknown "
                "owner go to the top-level notification destination",
            )
        if team.endswith("(config)"):
            raise ValueError(
                "notification.routes owner_team takes the team name without the '(config)' "
                "source tag shown on evidence cards",
            )
        return team


class NotificationDefaultRoute(StrictModel):
    """Destination for every known owner team without a route of its own.

    Only ``type`` is declared here; the type's own settings ride as extra keys, as in a
    route. Columns with an unknown owner never take it: they go to the top-level destination.

    Args:
        type: Notification channel for those teams: stdout, slack, gchat, or a plugin type.
    """

    model_config = ConfigDict(extra="allow")

    type: str = Field(description="stdout | slack | gchat, or a registered plugin type")


class NotificationConfig(StrictModel):
    """How scan results are notified.

    Only ``type`` is declared here: the type's own settings ride as
    raw extra keys, validated against the registered options model
    for that type when the notifier is built (``get_notifier``,
    ``config show``), so a plugin notifier can declare its own
    settings without this model knowing them. Parsing never imports
    notifiers or plugin code.

    ``notify_on``, ``routes`` and ``default_route`` apply to every type, so they are declared
    here rather than in a type's options model.

    Args:
        type: Notification channel: stdout, slack, gchat, or a registered plugin type.
        notify_on: ``new_recommendations`` notifies a table only when its scan flags a column
            the store has not already flagged; ``every_scan`` notifies on every scan.
        routes: Per-team destinations; other columns go to ``default_route`` or the top-level
            destination.
        default_route: Destination for every known owner team without a route; None sends
            those teams' columns to the top-level destination.
    """

    model_config = ConfigDict(extra="allow")

    type: str = Field(
        default="stdout",
        description="stdout | slack | gchat, or a registered plugin type",
    )
    notify_on: Literal["new_recommendations", "every_scan"] = Field(
        default="new_recommendations",
        description=(
            "new_recommendations: notify a table only when its scan flags a column the store "
            "has not already flagged (a halted run, or a scan without a store, always notifies). "
            "every_scan: notify on every scan"
        ),
    )
    routes: list[NotificationRoute] = Field(
        default_factory=list,
        description=(
            "Per-team destinations: owner_team, type, and that type's settings. Columns of "
            "teams without a route go to default_route when it is set; those of an unknown "
            "owner, and of teams without a route when it is not, go to the destination above"
        ),
    )
    default_route: NotificationDefaultRoute | None = Field(
        default=None,
        description=(
            "Destination for every known owner team without a route: type and that type's "
            "settings. Columns with an unknown owner still go to the destination above"
        ),
    )

    @field_validator("routes")
    @classmethod
    def _one_route_per_team(cls, routes: list[NotificationRoute]) -> list[NotificationRoute]:
        """Two routes for one team would make the destination ambiguous."""
        seen: set[str] = set()
        for route in routes:
            key = route.owner_team.casefold()
            if key in seen:
                raise ValueError(f"notification.routes has two routes for {route.owner_team!r}")
            seen.add(key)
        return routes


class AdapterConfig(StrictModel):
    """The adapter block: which adapter, its connection profile, and non-secret option overrides.

    Extra keys are adapter options, keyed like ``--adapter-option``; they
    are checked when the adapter is resolved, not at load, because
    ``--adapter`` can override the type and plugin adapters register only
    at discovery. The string form is refused: the block is always a mapping.
    """

    model_config = ConfigDict(extra="allow")

    @field_validator("type")
    @classmethod
    def _normalize_type(cls, value: str) -> str:
        """Adapter names are store keys: normalize at the config boundary."""
        return normalize_adapter_name(value) if isinstance(value, str) else value

    @model_validator(mode="before")
    @classmethod
    def _refuse_string_form(cls, data: Any) -> Any:
        """A bare adapter name names no block: point at the mapping form.

        The typed name never echoes: the error names the field only.
        """
        if isinstance(data, str):
            raise PydanticCustomError(
                "adapter_string_form",
                "write `adapter: {target}` (the string form is not supported)",
                {"target": "{type: <name>}"},
            )
        return data

    type: str = Field(
        default=DEFAULT_ADAPTER_NAME, description="Adapter name; see `dataprune list-adapters`"
    )
    connection: str | None = Field(
        default=None, description="Connection profile in the adapter's native profile file"
    )

    @model_validator(mode="after")
    def _scalar_options(self) -> Self:
        """Extra option values must be strings or integers; a bool is neither."""
        for key, value in (self.model_extra or {}).items():
            if isinstance(value, bool) or not isinstance(value, (str, int)):
                raise ValueError(
                    f"{key}: expected a string or an integer, got {type(value).__name__}",
                )
        return self

    def option_values(self) -> dict[str, str]:
        """The block's keys beyond ``type``: connection plus extras, as strings, blanks dropped.

        Values are left unstripped here; resolution coerces them, so
        stripping happens once, at the layer that consumes them.
        """
        values: dict[str, str] = {}
        if self.connection is not None and self.connection.strip():
            values["connection"] = self.connection
        for key, value in (self.model_extra or {}).items():
            text = str(value) if isinstance(value, int) else value
            if text.strip():
                values[key] = text
        return values


class StoreConfig(StrictModel):
    """The single store: scans record runs, evidence, and recommendations here."""

    model_config = ConfigDict(extra="forbid")

    type: str = Field(default="sqlite", description="Store backend type (only sqlite)")

    path: str | None = Field(default=None, description="SQLite store file")

    busy_timeout_seconds: StrictFloatAllowingInt | None = Field(
        default=None,
        ge=0.1,
        le=3600,
        description=(
            "Seconds a store connection waits for a lock before failing; "
            "DATAPRUNE_STORE_BUSY_TIMEOUT overrides it"
        ),
    )

    @field_validator("type")
    @classmethod
    def _only_sqlite(cls, value: str) -> str:
        if value.lower().strip() != "sqlite":
            raise ValueError("Unknown store.type. Valid types: ['sqlite']")
        return "sqlite"

    @field_validator("path")
    @classmethod
    def _expand_home(cls, value: str | None) -> str | None:
        """A leading ``~/`` expands to the home directory at the config boundary."""
        if value is not None:
            refuse_tilde_user(value)
            return expand_path(value)
        return None


#: Config file schema version this DataPrune reads. A config
#: naming anything else refuses at load: newer with an upgrade
#: line, older as unsupported.
CONFIG_VERSION = 1


class _DataPruneConfigBase(BaseModel):
    """Core fields; the guard sections are declared on DataPruneConfig."""

    version: StrictInt = Field(
        default=CONFIG_VERSION, description="Config file schema version (only 1 loads)"
    )
    adapter: AdapterConfig = Field(
        default_factory=AdapterConfig,
        description="Adapter block: which adapter, its connection profile, and non-secret option overrides.",
    )
    tables: list[TableConfig] = Field(
        default_factory=list,
        description="Tables to scan (multi-table mode; takes precedence over `table`)",
    )
    table: str | None = Field(default=None, description="Single table name (shorthand)")
    notification: NotificationConfig = Field(
        default_factory=NotificationConfig,
        description="How scan results are notified (stdout, slack, gchat, or a plugin type)",
    )
    store: StoreConfig = Field(
        default_factory=StoreConfig,
        description="The single store: runs, evidence, and recommendations",
    )

    model_config = ConfigDict(extra="forbid")

    @field_validator("version")
    @classmethod
    def _version_supported(cls, value: int) -> int:
        """Only the current config version loads.

        A custom error, not a ValueError, so the config-error
        path renders the message without pydantic's prefix.
        """
        if value > CONFIG_VERSION:
            raise PydanticCustomError(
                "config_version_newer",
                f"config version {value} was written for a newer DataPrune "
                f"(this DataPrune reads version {CONFIG_VERSION}): upgrade DataPrune",
                {},
            )
        if value < CONFIG_VERSION:
            raise PydanticCustomError(
                "config_version_unsupported",
                f"config version {value} is not supported "
                f"(this DataPrune reads version {CONFIG_VERSION})",
                {},
            )
        return value

    def resolved_tables(self) -> list[str]:
        if self.tables:
            return [t.name for t in self.tables]
        if self.table:
            return [self.table]
        return []

    @classmethod
    def from_yaml(cls, path: str | Path) -> Self:
        """Load config from a YAML file.

        An empty or null document loads as empty config. A document
        whose root is not a mapping is an error, never silent defaults.
        The file decodes as UTF-8 whatever the locale, so non-ASCII
        names load intact and invalid bytes fail instead of changing
        meaning under a non-UTF-8 locale.

        Args:
            path: The config file to read.

        Returns:
            The validated config.

        Raises:
            FileNotFoundError: The file does not exist.
            OSError: The file exists but cannot be probed or
                opened (permission denied, a dangling symlink,
                a symlink loop).
            ValueError: The document root is not a mapping.
            UnicodeDecodeError: The file is not valid UTF-8.
        """
        p = Path(path)
        present, err = probe_path(p)
        if isinstance(err, NotADirectoryError):
            # A parent component is a regular file: the
            # config file cannot exist there, so ENOTDIR
            # counts as absence.
            present, err = False, None
        if err is not None:
            raise err
        if not present:
            raise FileNotFoundError(f"Config file not found: {p}")
        with p.open(encoding="utf-8") as f:
            data = load_config_yaml(f)
        return cls.from_mapping(data, path=p)

    @classmethod
    def from_mapping(cls, data: Any, *, path: str | Path) -> Self:
        """Validate a config from a decoded mapping, as ``from_yaml`` would.

        The one seam for callers that adjust the raw mapping before
        validation (dropping a retired key): the same empty-document,
        mapping-shape and field errors ``from_yaml`` raises.

        Args:
            data: Decoded config document, or None for an empty one.
            path: The config file the mapping was read from, for errors.

        Returns:
            The validated config.

        Raises:
            ValueError: The document root is not a mapping.
        """
        p = Path(path)
        if data is None:
            data = {}
        if not isinstance(data, dict):
            raise ValueError(f"Config file {p} must contain a mapping, got {type(data).__name__}")
        return cls.model_validate(data)

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump()


# ---------------------------------------------------------------------------
# Top-level config — core fields plus the declared guard sections.
# ---------------------------------------------------------------------------

#: Guard section keys, in config order. Guards have no plugin mechanism:
#: the nine sections are ordinary declared fields of DataPruneConfig.
GUARD_SECTION_NAMES: tuple[str, ...] = (
    "circuit_breaker",
    "cleanup_list_guard",
    "column_kind_guard",
    "critical_guard",
    "keep_alive_guard",
    "lineage_guard",
    "pii_guard",
    "recency_guard",
    "usage_guard",
)


class DataPruneConfig(_DataPruneConfigBase):
    """Top-level config: core fields plus one section per guard.

    Error rendering hides input values: a mistyped value may be a
    secret, and the location plus message name the field without
    echoing it.

    The sections are strict models; this level is frozen instead.
    Its cleanup rule describes the config as written, while a scan
    resolves the tables it runs (dedupe, canonical names, adapter
    defaults) and cleanup entries keep the listed spelling, so
    validating this level on every write would refuse valid scans.
    Refusing reassignment keeps an unvalidated value out without
    re-running that rule: resolved values build a new config, each
    changed section validated through its own model, and a section
    itself still validates assignment.
    """

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True, frozen=True)

    circuit_breaker: CircuitBreakerConfig = Field(
        default_factory=CircuitBreakerConfig,
        description=(
            "Circuit breaker settings — halts the run if more than "
            "max_prune_fraction of columns would be pruned"
        ),
    )
    cleanup_list_guard: CleanupListGuardConfig = Field(
        default_factory=CleanupListGuardConfig,
        description="Cleanup-list guard settings — skips columns already on the cleanup list",
    )
    column_kind_guard: ColumnKindGuardConfig = Field(
        default_factory=ColumnKindGuardConfig,
        description=(
            "Column-kind guard settings — only physically stored columns are prunable "
            "(derived columns excluded)"
        ),
    )
    critical_guard: CriticalGuardConfig = Field(
        default_factory=CriticalGuardConfig,
        description="Critical guard settings — protects columns via explicit list and patterns",
    )
    keep_alive_guard: KeepAliveGuardConfig = Field(
        default_factory=KeepAliveGuardConfig,
        description="Keep-alive guard settings — keeps columns carrying explicit keep-alive tags",
    )
    lineage_guard: LineageGuardConfig = Field(
        default_factory=LineageGuardConfig,
        description=(
            "Lineage guard settings — columns with downstream consumers are kept "
            "(fails closed when unavailable)"
        ),
    )
    pii_guard: PIIGuardConfig = Field(
        default_factory=PIIGuardConfig,
        description="PII guard settings — flags columns matching PII patterns for manual review",
    )
    recency_guard: RecencyGuardConfig = Field(
        default_factory=RecencyGuardConfig,
        description="Recency guard settings — columns must be older than min_age_days to be prunable",
    )
    usage_guard: UsageGuardConfig = Field(
        default_factory=UsageGuardConfig,
        description=(
            "Usage guard settings — flags columns queried at most max_queries times in the window"
        ),
    )

    @model_validator(mode="after")
    def _cleanup_entries_name_their_table(self) -> Self:
        """Multi-table configs qualify every cleanup-list entry with its table.

        A bare entry would otherwise match that column in every
        scanned table; refusing it (and a table typo, which would
        otherwise silently match nothing) keeps the exclusion
        explicit. Matching is by prefix, never by splitting on
        dots, so multi-part table names work.
        """
        tables = self.resolved_tables()
        if len(tables) <= 1:
            return self
        prefixes = [name.strip().casefold() for name in tables]
        for entry in self.cleanup_list_guard.columns:
            folded = entry.strip().casefold()
            if not folded:
                continue
            if any(
                folded.startswith(prefix + ".") and len(folded) > len(prefix) + 1
                for prefix in prefixes
                if prefix
            ):
                continue
            shown = ", ".join(tables[:5])
            if len(tables) > 5:
                shown += ", …"
            raise PydanticCustomError(
                "cleanup_list_entry_unscoped",
                "cleanup_list_guard.columns entry {entry} must name its table "
                "when the config lists more than one table: write it as "
                "<table>.<column> with a table from tables: ({tables})",
                {"entry": repr(entry.strip()), "tables": shown},
            )
        return self
