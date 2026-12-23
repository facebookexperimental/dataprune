# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Notifier protocol."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from difflib import get_close_matches
from types import MappingProxyType
from typing import Any, Generic, Protocol, TypeVar

from pydantic import BaseModel, ConfigDict, ValidationError

from dataprune.core.config import route_team
from dataprune.core.models import PipelineResult
from dataprune.errors import DataPruneError

# The stable surface (docs/adapter-protocol.md).
__all__ = [
    "BaseNotifier",
    "NotifyError",
    "NotifyNoTeamDestination",
    "NOTIFIER_API_VERSION",
    "PipelineResult",
    "owner_team_by_column",
]


NOTIFIER_API_VERSION: int = 1
"""Contract version. Bump on breaking changes; factories declare it."""


class NotifierDiscoveryWarning(UserWarning):
    """A notifier-discovery warning: the CLI routes it to stderr by category, not by text."""


class NotifyError(RuntimeError):
    """Notifier failure."""

    def __init__(
        self,
        message: str,
        *,
        print_text: str = "",
        undelivered: tuple[str, ...] | None = None,
    ) -> None:
        """Build the failure.

        Args:
            message: Failure message (recorded verbatim).
            print_text: Line for the CLI to print, with trailing newline; "" prints nothing.
            undelivered: Columns whose send failed, when only some sends failed; None
                means every flagged column.
        """
        super().__init__(message)
        self.print_text = print_text
        self.undelivered = undelivered


class NotifyNoTeamDestination(NotifyError):
    """The notifier has no destination for this team, such as a team with no on-call rotation.

    Raise it from ``notify_team``: core then sends that team's columns to the top-level
    destination, with a line naming the team, instead of counting a failure. Anywhere
    else, including the top-level destination's ``notify``, it is an ordinary ``NotifyError``.
    A lookup that failed, rather than found nothing, raises ``NotifyError`` instead, so
    the send is retried on the next scan.
    """


def owner_team_by_column(result: PipelineResult) -> dict[str, str | None]:
    """Map each column name to the team that owns it.

    Reads the owner team from each evidence card and normalizes it the same way
    ``notification.routes`` matches teams: surrounding whitespace and the ``(config)``
    source tag are dropped, and an unknown owner, including a failed owner lookup,
    becomes None. A column without an evidence card has no entry, so look a column up
    with ``.get(column)``: None means its owner is unknown.

    Only team names are returned, never a person.

    Example:
        A card owned by ``"analytics (config)"`` maps to ``"analytics"``; a card owned by
        ``"unknown (owner lookup failed: timeout)"`` maps to None.

    Args:
        result: Scan result whose evidence cards are read.

    Returns:
        Owner team keyed by column name; None where the owner is unknown.
    """
    return {card.column.name: route_team(card.owner_team) for card in result.evidence_cards}


def _column_lists(result: PipelineResult) -> dict[str, list[str]]:
    """The column lists of the notifier contract, by field name, in contract order."""
    return {
        "prunable": result.prunable,
        "needs_review": result.needs_review,
        "kept": result.kept,
        "already_scheduled": result.already_scheduled,
    }


def _is_name(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _is_column_name(value: object) -> bool:
    """A column name is any non-empty string; channels escape names themselves."""
    return isinstance(value, str) and len(value) > 0


def notify_input_violations(result: PipelineResult) -> list[str]:
    """Input rules of the notifier contract that ``result`` breaks.

    The rules cover the stable fields only (docs/adapter-protocol.md): their types, a halted
    run having a reason and recommending nothing, the column lists never sharing a column,
    and ``total_columns`` covering every listed column. Messages name the rule, never a
    warehouse name, so they are safe to print.

    Args:
        result: Scan result about to be passed to a notifier.

    Returns:
        One message per broken rule; [] when the result follows every rule.
    """
    broken: list[str] = []
    if not _is_name(result.table):
        broken.append("table is not a non-empty string")
    total_is_count = type(result.total_columns) is int and result.total_columns >= 0
    if not total_is_count:
        broken.append("total_columns is not an int >= 0")
    columns: dict[str, set[str]] = {}
    for name, value in _column_lists(result).items():
        if isinstance(value, list) and all(_is_column_name(column) for column in value):
            columns[name] = set(value)
        else:
            broken.append(f"{name} is not a list of non-empty strings")
    if type(result.halted) is not bool:
        broken.append("halted is not a bool")
    if result.halt_reason is not None and not _is_name(result.halt_reason):
        broken.append("halt_reason is neither None nor a non-empty string")
    if result.halted != (result.halt_reason is not None):
        broken.append("halted and halt_reason disagree: only a halted run has a halt_reason")
    if result.halted and result.prunable:
        broken.append("a halted run recommends no column, but prunable is not empty")
    names = list(columns)
    for index, first in enumerate(names):
        for second in names[index + 1 :]:
            if columns[first] & columns[second]:
                broken.append(f"a column is in both {first} and {second}")
    if total_is_count and result.total_columns < len(set().union(*columns.values())):
        broken.append("total_columns is less than the number of listed columns")
    return broken


_NON_TEXT_NOTE = "[notify] the notifier returned something other than text; nothing to print\n"


def enforce_notify_contract(
    result: PipelineResult, send: Callable[[PipelineResult], object]
) -> str:
    """Run one notifier send with the notifier contract checked before it.

    Before the send, ``result`` must follow every input rule (``notify_input_violations``),
    so a broken rule refuses the send before anything goes out. The notifier gets its own
    copy of the contract's column lists, so it cannot change what another send sees. After
    the send the message is already delivered, so nothing there fails it: text without a
    trailing newline gets one, and a return value that is not text is replaced by
    ``_NON_TEXT_NOTE``.

    Args:
        result: Scan result to send.
        send: Calls the notifier with the result it is given and returns what it returned.

    Returns:
        The text for the CLI to print: empty, or ending with a newline.

    Raises:
        NotifyError: An input rule is broken, or the send itself failed. The message
            names the rule, never a warehouse name.
    """
    broken = notify_input_violations(result)
    if broken:
        raise NotifyError(f"notify input breaks the notifier contract: {'; '.join(broken)}")
    own = replace(
        result,
        prunable=list(result.prunable),
        needs_review=list(result.needs_review),
        kept=list(result.kept),
        already_scheduled=list(result.already_scheduled),
    )
    text = send(own)
    if not isinstance(text, str):
        return _NON_TEXT_NOTE
    return text if not text or text.endswith("\n") else f"{text}\n"


class NotifierApiVersionError(DataPruneError):
    """Raised when a notifier factory declares a missing or incompatible API version."""


class BaseNotifier(ABC):
    """Notifier contract: send a result, scrub secrets from text."""

    @abstractmethod
    def notify(self, result: PipelineResult) -> str:
        """Send a notification for a scan result; raises NotifyError on failure.

        Treat the result as read-only. It is a copy of the scan's
        outcome with this send's own column lists, so a change cannot
        reach the run record or another send's column lists, but the
        table's sends share the other fields.

        Returns:
            Text for the CLI to print, with trailing newline.
        """
        ...

    def notify_team(self, result: PipelineResult, team: str) -> str:
        """Send one owner team's columns on a team route; the default calls ``notify``.

        Core calls this, not ``notify``, for each team on ``notification.routes`` or
        ``notification.default_route``. ``result`` holds only that team's prunable and
        needs-review columns. ``team`` is the team's name: the route's ``owner_team`` when
        the team has its own route, else the alphabetically first spelling of it on the
        table's evidence cards, without the ``(config)`` tag. A spelling that appears on a
        later scan can change it, so key any state kept across scans on
        ``team.casefold()``. It is never None: columns with an unknown owner, and every
        halted run, go to the top-level destination's ``notify``. Override it to use the team.

        Returns:
            Text for the CLI to print, with trailing newline.
        """
        return self.notify(result)

    def scrub(self, text: str) -> str:
        """Redact this notifier's secrets from ``text``; default is identity."""
        return text


_OptionsT = TypeVar("_OptionsT", bound=BaseModel, contravariant=True)


class NotifierFactory(Protocol, Generic[_OptionsT]):
    """Build a notifier from its validated settings and the configured type spelling."""

    def __call__(self, options: _OptionsT, type_name: str) -> BaseNotifier:
        """Build the notifier.

        Args:
            options: Settings validated against the type's registered model.
            type_name: Configured type spelling, for failure messages.

        Returns:
            Configured notifier.
        """
        ...


class EmptyNotifierOptions(BaseModel):
    """Settings for a notifier that takes none: any key is an error."""

    model_config = ConfigDict(extra="forbid")


@dataclass(frozen=True)
class NotifierEntry:
    """A registered notifier type: factory plus its settings model."""

    factory: NotifierFactory[Any]
    options_model: type[BaseModel]


# Registry lives here (not in ``builtins``) so lookup can resolve a
# type without importing the built-in notifiers. The mutable dict is
# private; the public name is a read-only view, so a plugin that
# writes into it at import gets a TypeError instead of first-wins.
_NOTIFIER_REGISTRY: dict[str, NotifierEntry] = {}
NOTIFIER_REGISTRY: MappingProxyType[str, NotifierEntry] = MappingProxyType(_NOTIFIER_REGISTRY)

# Built-in names, recorded here so discovery can tell a built-in from
# anything written during plugin import. Must match the registrations
# in ``builtins.py``; the built-in tests fail if they drift.
BUILTIN_NOTIFIER_TYPES: frozenset[str] = frozenset({"stdout", "slack", "gchat"})


# Built-in entries as registered by the built-in module at import:
# the source of truth for restoring built-ins overwritten during
# plugin loading. Empty until the built-in module is imported.
_BUILTIN_ENTRIES: dict[str, NotifierEntry] = {}


def _record_builtin_entries() -> None:
    """Snapshot the built-in entries just registered by the built-in module."""
    _BUILTIN_ENTRIES.clear()
    _BUILTIN_ENTRIES.update(
        {
            name: entry
            for name, entry in _NOTIFIER_REGISTRY.items()
            if name in BUILTIN_NOTIFIER_TYPES
        }
    )


def _drop_non_builtin_notifiers() -> list[str]:
    """Drop registry entries that are not built-ins, returning the dropped names.

    Only entry-point discovery (re-)registers non-built-in names,
    so anything else in the registry was written during plugin
    import and must not win a name.
    """
    dropped = [key for key in _NOTIFIER_REGISTRY if key not in BUILTIN_NOTIFIER_TYPES]
    for name in dropped:
        del _NOTIFIER_REGISTRY[name]
    return dropped


def normalized_notifier_api_version(factory: object) -> int | None:
    """Strict-int API version for display, else None.

    Registration rejects non-ints, but entries written straight into
    the registry bypass it — rendering must not print (api vTrue).
    """
    declared = getattr(factory, "notifier_api_version", None)
    if isinstance(declared, bool) or not isinstance(declared, int):
        return None
    return declared


def check_notifier_api_version(type_name: str, factory: object) -> None:
    """Fail closed unless ``factory`` declares the current API version.

    A missing attribute counts as a mismatch: a factory that predates
    the version symbol cannot prove it implements this contract. The
    check is a strict int: ``True`` and ``1.0`` both equal ``1`` in
    Python, so an equality test alone would admit them.
    """
    declared = getattr(factory, "notifier_api_version", None)
    if normalized_notifier_api_version(factory) != NOTIFIER_API_VERSION:
        raise NotifierApiVersionError(
            f"Notifier {type_name!r} declares notifier_api_version={declared!r}, "
            f"expected {NOTIFIER_API_VERSION}",
        )


def _register_notifier(
    type_name: str,
    factory: NotifierFactory[_OptionsT],
    options_model: type[_OptionsT] | None = None,
) -> None:
    """Register a notifier factory under a type name.

    Private: called only by the built-in module
    (``dataprune.notifiers.builtins``) and entry-point discovery
    (``dataprune.notifiers.discovery``). Entry points are the only
    public way to add a notifier.

    Args:
        type_name: Notification type, normalized (stripped, lowercased).
        factory: Callable building a notifier from its validated settings.
        options_model: Settings model for the type; unknown keys are
            rejected unless the model sets ``extra="allow"``. None
            means the type takes no settings. Registering the same
            factory again stores the entry.

    Raises:
        TypeError: The type name is not a string, the factory is not callable,
            or the options model is not a model class.
        ValueError: The type name is blank, or the name is already registered with another factory.
        NotifierApiVersionError: The factory does not declare the current API version.
    """
    if not isinstance(type_name, str):
        raise TypeError("notifier type name must be a string")
    key = type_name.strip().lower()
    if not key:
        raise ValueError("notifier type name must not be blank")
    if not callable(factory):
        raise TypeError(f"notifier factory for {key!r} must be callable")
    if options_model is not None and not (
        isinstance(options_model, type) and issubclass(options_model, BaseModel)
    ):
        raise TypeError(f"notifier options model for {key!r} must be a model class")
    check_notifier_api_version(key, factory)
    existing = _NOTIFIER_REGISTRY.get(key)
    if existing is not None and existing.factory is not factory:
        raise ValueError(f"notifier type {key!r} is already registered")
    model = EmptyNotifierOptions if options_model is None else options_model
    _NOTIFIER_REGISTRY[key] = NotifierEntry(factory=factory, options_model=model)


def _accepted_setting_keys(model: type[BaseModel]) -> set[str]:
    """Field names plus accepted aliases for a settings model."""
    keys: set[str] = set()
    for name, field in model.model_fields.items():
        keys.add(name)
        alias = field.validation_alias or field.alias
        if isinstance(alias, str):
            keys.add(alias)
            continue
        if alias is None:
            continue
        choices = getattr(alias, "choices", None)
        if choices is not None:
            keys.update(choice for choice in choices if isinstance(choice, str))
            continue
        path = getattr(alias, "path", None)
        if path and isinstance(path[0], str):
            keys.add(path[0])
    return keys


def _join_names(names: list[str]) -> str:
    """English list: one, two, or one, two, and three."""
    if len(names) == 1:
        return names[0]
    if len(names) == 2:
        return f"{names[0]} and {names[1]}"
    return f"{', '.join(names[:-1])}, and {names[-1]}"


def _unknown_setting_hint(key: str, *, type_name: str, model: type[BaseModel]) -> str:
    """One-line hint for an unknown key: moved, or did-you-mean."""
    others = [
        name
        for name, entry in NOTIFIER_REGISTRY.items()
        if name != type_name and key in _accepted_setting_keys(entry.options_model)
    ]
    if others:
        return f" (applies only to {_join_names(others)})"
    # The block's own declared key is a candidate too: a mistyped
    # ``typ`` almost certainly means ``type``.
    close = get_close_matches(key, [*model.model_fields, "type"], n=1, cutoff=0.8)
    if close:
        return f". Did you mean {close[0]!r}?"
    return ""


def _error_detail(err: Mapping[str, Any]) -> str:
    """One validation error as ``field: message``, never echoing the value."""
    loc = ".".join(str(part) for part in err.get("loc", ()))
    msg = str(err.get("msg", ""))
    return f"{loc}: {msg}" if loc else msg


def validate_notifier_settings(
    entry: NotifierEntry,
    settings: Mapping[str, Any],
    *,
    type_name: str,
) -> BaseModel:
    """Validate settings against a registered type's options model.

    An unknown key is an error naming the type and the key, with a
    hint when the key moved to another type, or mistyped; a value
    error names the type and the field. The
    message never echoes a setting value: a mistyped value may be
    a secret.

    Args:
        entry: Registered type entry holding the options model.
        settings: Type-specific keys from the notification block.
        type_name: Configured type spelling, for messages.

    Returns:
        The validated options model.

    Raises:
        ValueError: An unknown key, or a value the model rejects.
    """
    if entry.options_model.model_config.get("extra") != "allow":
        known = _accepted_setting_keys(entry.options_model)
        unknown = sorted(set(settings) - known)
        if unknown:
            key = unknown[0]
            hint = _unknown_setting_hint(key, type_name=type_name, model=entry.options_model)
            raise ValueError(f"Unknown notification setting {key!r} for type {type_name!r}{hint}")
    try:
        return entry.options_model.model_validate(settings)
    except ValidationError as exc:
        detail = "; ".join(_error_detail(err) for err in exc.errors())
        raise ValueError(f"Invalid notification settings for type {type_name!r}: {detail}") from exc
