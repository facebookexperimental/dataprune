# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Built-in notifiers."""

from __future__ import annotations

import copy
import functools
import html
import os
import re
import urllib.parse
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from dataprune.core.config import (
    NotificationConfig,
    NotificationDefaultRoute,
    NotificationRoute,
    route_team,
)
from dataprune.core.models import PipelineResult
from dataprune.core.text import (
    display_text,
    install_command,
    needs_reveal,
    placeholder_exact_note,
    shell_command,
)
from dataprune.notifiers.discovery import register_discovered_notifiers
from dataprune.notifiers.protocol import (
    NOTIFIER_API_VERSION,
    NOTIFIER_REGISTRY,
    BaseNotifier,
    NotifierEntry,
    NotifyNoTeamDestination,
    _record_builtin_entries,
    _register_notifier,
    enforce_notify_contract,
    validate_notifier_settings,
)
from dataprune.notifiers.protocol import (
    NotifyError as NotifyError,
)


def _build_keep_alive_url(base: str, table: str, column: str) -> str:
    """Build a keep-alive URL with properly encoded query params."""
    qs = urllib.parse.urlencode({"table": table, "column": column})
    sep = "&" if "?" in base else "?"
    return f"{base}{sep}{qs}"


def _scrub_webhook_url(text: str, url: str, env_name: str | None) -> str:
    """Replace a webhook URL and its parts with a placeholder naming the variable.

    Request errors can carry the URL's path, so the full URL, the host,
    the host-plus-path, the path, and the query are all replaced: no
    part of the URL may reach output.
    """
    placeholder = f"<webhook URL from {env_name}>" if env_name else "<webhook URL>"
    parsed = urllib.parse.urlparse(url)
    parts = {url}
    if parsed.netloc:
        parts.add(parsed.netloc)
        if parsed.path:
            parts.add(parsed.netloc + parsed.path)
    if parsed.path:
        parts.add(parsed.path)
    if parsed.query:
        parts.add(parsed.query)
    redacted = text
    for part in sorted(parts, key=len, reverse=True):
        if part:
            redacted = redacted.replace(part, placeholder)
    return redacted


class StdoutNotifier(BaseNotifier):
    """Notifier that prints the scan summary to stdout."""

    def notify(self, result: PipelineResult) -> str:
        """Return the scan summary text for the CLI to print."""
        parts = [
            "\n[notify:stdout] Notification summary:",
            f"  Table: {display_text(result.table)}",
            f"  Prunable: {len(result.prunable)} columns",
            f"  Kept: {len(result.kept)}",
            f"  Needs Review: {len(result.needs_review)}",
        ]
        if result.halted:
            parts.append(f"  HALTED: {display_text(str(result.halt_reason))}")
        if result.needs_review:
            review = ", ".join(display_text(c) for c in result.needs_review[:10])
            parts.append(f"  Review columns: {review}")
        return "".join(part + "\n" for part in parts)


def _load_requests(channel: str):
    """Import requests or raise with actionable message naming extra and stdout alternative."""
    try:
        import requests

        return requests
    except ImportError as e:
        raise RuntimeError(
            f"requests is required for {channel} notifications but is not installed. "
            f"Install with `{install_command('dataprune[notify]')}` from your DataPrune "
            "checkout or use notification type 'stdout'.",
        ) from e


def _owner_team_map(result: PipelineResult) -> dict[str, str]:
    """Column name -> owning-team string.

    Teams only, never individuals — no person resolution here, so
    no user name enters a payload.
    """
    m: dict[str, str] = {}
    for card in result.evidence_cards:
        # No column.owner fallback: usage-joined and possibly person-shaped.
        team = card.owner_team
        if team is None:
            team = "unknown (not in config)"
        m[card.column.name] = team
    # Defensive: cover columns missing from evidence_cards.
    for name in list(result.prunable) + list(result.needs_review):
        if name not in m:
            m[name] = "unknown (not in config)"
    return m


def _format_column_with_team(col: str, team: str) -> str:
    """Format 'col (team)' — team may be 'unknown (not in config)' which we keep as-is."""
    return f"{col} ({team})"


def _escape_slack_text(value: str) -> str:
    """Escape Slack control characters so a warehouse name stays inert text.

    Slack parses ``&``, ``<`` and ``>`` for mentions, links and other
    special parsing; escape them in data-derived values before
    interpolating. The message's own ``*`` and backtick formatting is
    left alone. The channel escape runs first, then the display
    escape, so a hidden character cannot survive inside an entity.
    """
    escaped = value.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return display_text(escaped)


def _escape_gchat_text(value: str) -> str:
    """Neutralize brackets and ampersands so a warehouse name stays inert text.

    The plain ``text`` field parses ``<users/...>`` mentions and
    ``<url|text>`` links. Entity decoding is undocumented, so an
    entity-encoded token must not survive to be decoded: the
    ampersand goes fullwidth too. Fullwidth characters read the
    same and form no token. The channel escape runs first, then the
    display escape, so a hidden character cannot survive inside
    a fullwidth token.
    """
    escaped = value.replace("&", "\uff06").replace("<", "\uff1c").replace(">", "\uff1e")
    return display_text(escaped)


def _hold_add_command(
    table: str, reason: str, expires_at: str, extra_args: Sequence[str] = ()
) -> str:
    """Suggested hold command, built from argv.

    The column stays a placeholder for the reader to replace, and
    the reason and expiry are fixed template text. Extra args
    (the scan's store or config) ride at the end, quoted like the
    rest. Escape the result for the platform before displaying it.
    """
    return shell_command(
        [
            "dataprune",
            "hold",
            "add",
            "--table",
            table,
            "--column",
            "<COLUMN>",
            "--reason",
            reason,
            "--expires-at",
            expires_at,
            *extra_args,
        ]
    )


def _gchat_text_command(table: str, extra_args: Sequence[str] = ()) -> tuple[str, bool]:
    """Plain-text hint command, with a placeholder when the name cannot copy exactly."""
    reason, expires_at = "I still need this for X", "YYYY-MM-DD"
    command = _hold_add_command(table, reason, expires_at, extra_args)
    if _escape_gchat_text(table) == table and not needs_reveal(table):
        return _escape_gchat_text(command), False
    # The fullwidth escape would change the table the shell receives,
    # or a control character would split the line: show no copyable
    # command naming the table. The caller adds the exact name next
    # to the placeholder.
    placeholder = _escape_gchat_text(_hold_add_command("<TABLE>", reason, expires_at, extra_args))
    return placeholder.replace("'\uff1cTABLE\uff1e'", "<TABLE>", 1), True


def _gchat_card_command(
    table: str, reason: str, expires_at: str, extra_args: Sequence[str] = ()
) -> str:
    """Card example command, HTML-escaped, with a placeholder when needed.

    Only a table that cannot copy exactly becomes ``<TABLE>``:
    the card renders HTML, so the channel escape unescapes on copy
    and the shell still receives the exact table.
    """
    if not needs_reveal(table):
        return html.escape(_hold_add_command(table, reason, expires_at, extra_args))
    placeholder = html.escape(_hold_add_command("<TABLE>", reason, expires_at, extra_args))
    return placeholder.replace("&#x27;&lt;TABLE&gt;&#x27;", "&lt;TABLE&gt;", 1)


@dataclass(frozen=True)
class TeamColumns:
    """One owner team's flagged columns in a table.

    Args:
        team: Owner team a route can match, or None when the owner is unknown.
        prunable: The team's prunable columns, in scan order.
        needs_review: The team's needs-review columns, in scan order.
    """

    team: str | None
    prunable: list[str] = field(default_factory=list)
    needs_review: list[str] = field(default_factory=list)


def columns_by_team(
    result: PipelineResult, names: Mapping[str, str] | None = None
) -> list[TeamColumns]:
    """Flagged columns grouped by owner team; team names match case-insensitively.

    Every prunable and needs-review column lands in exactly one group. Known teams come first,
    sorted by name; columns with an unknown owner come last, under team None. A team is named
    by ``names`` when listed there, else by the alphabetically first spelling of it on the
    table's evidence cards, so column order never changes which spelling a send gets.

    Args:
        result: Scan result for one table.
        names: Team name to use, keyed by case-folded team, such as each route's owner_team.
    """
    owners = _owner_team_map(result)
    spelling: dict[str, str] = {}
    for owner in owners.values():
        name = route_team(owner)
        if name is not None:
            spelling[name.casefold()] = min(spelling.get(name.casefold(), name), name)
    spelling.update(names or {})
    groups: dict[str | None, TeamColumns] = {}
    for kind in ("prunable", "needs_review"):
        for column in getattr(result, kind):
            team = route_team(owners.get(column))
            key = team.casefold() if team is not None else None
            group = groups.setdefault(key, TeamColumns(spelling[key] if key else None))
            getattr(group, kind).append(column)
    return sorted(groups.values(), key=lambda g: (g.team is None, (g.team or "").casefold()))


def _scan_summary_text(
    result: PipelineResult,
    *,
    escape: Callable[[str], str],
    header: str,
    halted_prefix: str,
    scope: TeamColumns | None = None,
    note_line: str = "",
) -> str:
    """Scan summary shared by the Slack and Google Chat text builders.

    The header, counts line, halted line and the two 20-item team
    lists are the same; only the channel escape and the header and
    halted wording differ. The returned text ends without a trailing
    newline after the review list.

    Args:
        result: Scan result for one table.
        escape: Channel escape for warehouse text.
        header: First line, already escaped.
        halted_prefix: Label before the halt reason.
        scope: Limit the lists and counts to these columns; None covers the whole table. A
            team scope drops the per-column owner, which the header already names.
        note_line: Line under the halted line, already escaped, or empty.
    """
    summary = result.summary()
    if scope is None:
        prunable, needs_review = result.prunable, result.needs_review
        counts = (
            f"Total: {summary['total_columns']} | "
            f"Prunable: {summary['prunable_count']} | "
            f"Kept: {summary['kept_count']} | "
            f"Review: {summary['review_count']}\n"
        )
    else:
        prunable, needs_review = scope.prunable, scope.needs_review
        counts = (
            f"Prunable: {len(prunable)} | Review: {len(needs_review)} | "
            f"Table columns: {summary['total_columns']}\n"
        )
    text = f"{header}{counts}"
    if result.halted:
        text += f"{halted_prefix}{escape(str(result.halt_reason))}\n"
    text += note_line
    owner_team_map = _owner_team_map(result)
    team_scoped = scope is not None and scope.team is not None

    def label(column: str) -> str:
        if team_scoped:
            return escape(column)
        owner = owner_team_map.get(column, "unknown (not in config)")
        return _format_column_with_team(escape(column), escape(owner))

    if prunable:
        text += f"Prunable columns: {', '.join(label(c) for c in prunable[:20])}"
        if len(prunable) > 20:
            text += f" ... (+{len(prunable) - 20} more)"
        text += "\n"
    if needs_review:
        text += f"Needs Review: {', '.join(label(c) for c in needs_review[:20])}"
        if len(needs_review) > 20:
            text += f" ... (+{len(needs_review) - 20} more)"
    return text


class SlackNotifier(BaseNotifier):
    """Notifier that sends the scan summary to Slack via webhook."""

    def __init__(
        self,
        webhook_url: str,
        env_name: str | None = None,
        *,
        channel: str = "slack",
    ):
        self.webhook_url = webhook_url
        self._webhook_env_name = env_name
        # Channel name for failure messages: the configured spelling, so
        # a failure echoes the type the user configured ("Slack", not "slack").
        self.channel = channel

    def scrub(self, text: str) -> str:
        """Redact the webhook URL from text."""
        return _scrub_webhook_url(text, self.webhook_url, self._webhook_env_name)

    def _build_slack_text(
        self,
        result: PipelineResult,
        scope: TeamColumns | None = None,
        note: str | None = None,
    ) -> str:
        """Slack message text for a result, or for one team's columns in it.

        Args:
            result: Scan result for one table.
            scope: Limit the message to these columns; None covers the whole table. A
                scope without a team is labelled unrouted.
            note: Extra line shown under the header, such as an unrouted-team flag.
        """
        header = f"*DataPrune Scan* — `{_escape_slack_text(result.table)}`"
        if scope is not None:
            team = _escape_slack_text(scope.team) if scope.team else "unrouted"
            header += f" — team `{team}`"
        return _scan_summary_text(
            result,
            escape=_escape_slack_text,
            header=f"{header}\n",
            halted_prefix=":rotating_light: *HALTED*: ",
            scope=scope,
            note_line=f":warning: {_escape_slack_text(note)}\n" if note else "",
        )

    def notify(
        self,
        result: PipelineResult,
        *,
        scope: TeamColumns | None = None,
        note: str | None = None,
    ) -> str:
        """Send the scan summary to Slack; return the text for the CLI to print.

        Args:
            result: Scan result for one table.
            scope: Limit the message to these columns; None covers the whole table.
            note: Extra line shown under the header.

        Raises:
            NotifyError: Building or sending failed.
        """
        requests = _load_requests("slack")

        # Provider boundary: a build failure is a send failure, reported by raising NotifyError.
        try:
            text = self._build_slack_text(result, scope, note)
        except Exception as e:
            raise NotifyError(
                f"{self.channel} notification failed to send: {self.scrub(str(e))}",
                print_text=f"[notify:slack] Failed to build slack text: {e}\n",
            ) from None

        payload = {"text": text}
        # Provider boundary: a POST failure is a failed send, reported by raising NotifyError.
        try:
            resp = requests.post(self.webhook_url, json=payload, timeout=10)
            resp.raise_for_status()
        except Exception as e:
            raise NotifyError(
                f"{self.channel} notification failed to send: {self.scrub(str(e))}",
                print_text=f"[notify:slack] Failed to send: {self.scrub(str(e))}\n",
            ) from None
        target = "" if scope is None else f" for team {scope.team or 'unrouted'}"
        return f"[notify:slack] Sent notification{target}, status={resp.status_code}\n"

    def notify_team(self, result: PipelineResult, team: str) -> str:
        """Send a team-scoped message: the header names the team, the lists drop the owner."""
        scope = TeamColumns(team, list(result.prunable), list(result.needs_review))
        return self.notify(result, scope=scope)


class GChatNotifier(BaseNotifier):
    """Google Chat notifier with an actionable keep-alive path.

    Sends text instructions plus cardsV2 buttons when configured.
    """

    def __init__(
        self,
        webhook_url: str,
        action_url_base: str | None = None,
        env_name: str | None = None,
        *,
        channel: str = "gchat",
    ):
        self.webhook_url = webhook_url
        self.action_url_base = action_url_base
        self._webhook_env_name = env_name
        # Channel name for failure messages: the configured spelling, so
        # a failure echoes the type the user configured ("GChat", not "gchat").
        self.channel = channel
        # Extra argv for the suggested hold command (the scan's store
        # or config), set by notify_all; empty prints today's command.
        self.remedy_args: tuple[str, ...] = ()

    def scrub(self, text: str) -> str:
        """Redact the webhook URL from text."""
        return _scrub_webhook_url(text, self.webhook_url, self._webhook_env_name)

    def _build_gchat_text(self, result: PipelineResult) -> str:
        text = _scan_summary_text(
            result,
            escape=_escape_gchat_text,
            header=f"DataPrune Scan — {_escape_gchat_text(result.table)}\n",
            halted_prefix="HALTED: ",
        )
        if result.needs_review:
            text += "\n"
        if result.prunable:
            command, placeholder = _gchat_text_command(result.table, self.remedy_args)
            text += (
                "\nIf you still need a column, push back by adding a hold "
                "with a reason and expiry:\n"
                f"  {command}\n"
            )
            if placeholder:
                text += f"{_escape_gchat_text(placeholder_exact_note('Table', result.table))}\n"
            text += "An unparsable or past expiry is refused — use a future ISO date YYYY-MM-DD.\n"
        return text

    def _build_gchat_cards(self, result: PipelineResult) -> list[dict]:
        """cardsV2 payload with keep-alive buttons; unknown teams kept as-is (nobody paged)."""
        summary = result.summary()
        # Escape HTML: textParagraph supports it.
        summary_md = (
            f"Total: {summary['total_columns']} | "
            f"Prunable: {summary['prunable_count']} | "
            f"Kept: {summary['kept_count']} | "
            f"Review: {summary['review_count']}"
        )
        if result.halted:
            halt_reason = (
                display_text(html.escape(str(result.halt_reason))) if result.halt_reason else ""
            )
            summary_md += f"\nHALTED: {halt_reason}"

        owner_team_map = _owner_team_map(result)

        prunable_text = "None"
        if result.prunable:
            formatted = []
            for col in result.prunable[:20]:
                team = owner_team_map.get(col, "unknown (not in config)")
                esc_col = display_text(html.escape(col))
                esc_team = display_text(html.escape(team))
                formatted.append(f"{esc_col} ({esc_team})")
            prunable_text = ", ".join(formatted)
            if len(result.prunable) > 20:
                prunable_text += f" ... (+{len(result.prunable) - 20} more)"

        review_text = "None"
        if result.needs_review:
            formatted_review = []
            for col in result.needs_review[:20]:
                team = owner_team_map.get(col, "unknown (not in config)")
                esc_col = display_text(html.escape(col))
                esc_team = display_text(html.escape(team))
                formatted_review.append(f"{esc_col} ({esc_team})")
            review_text = ", ".join(formatted_review)
            if len(result.needs_review) > 20:
                review_text += f" ... (+{len(result.needs_review) - 20} more)"

        sections: list[dict] = [
            {
                "header": "Summary",
                "widgets": [{"textParagraph": {"text": summary_md}}],
            },
            {
                "header": "Prunable columns",
                "widgets": [{"textParagraph": {"text": prunable_text}}],
            },
        ]

        if result.needs_review:
            sections.append(
                {
                    "header": "Needs Review",
                    "widgets": [{"textParagraph": {"text": review_text}}],
                },
            )

        if result.prunable:
            command = _gchat_card_command(
                result.table, "needed for Q2 report", "YYYY-MM-DD", self.remedy_args
            )
            action_widgets: list[dict] = [
                {
                    "textParagraph": {
                        "text": (
                            "If you still need a column, add a hold with "
                            "a reason and expiry. Example:<br>"
                            f'<font color="#80868b">{command}</font>'
                        ),
                    },
                },
            ]

            if needs_reveal(result.table):
                action_widgets.append(
                    {
                        "textParagraph": {
                            "text": display_text(
                                html.escape(placeholder_exact_note("Table", result.table))
                            )
                        }
                    }
                )

            # Per-column buttons, capped at chat limits.
            if self.action_url_base:
                buttons = []
                for col in result.prunable[:5]:
                    url = _build_keep_alive_url(self.action_url_base, result.table, col)
                    # Button text is neutralized like other chat text: most
                    # card fields are formatted, so it must not be trusted
                    # as plain text. The URL is urlencode'd.
                    buttons.append(
                        {
                            "text": f"Keep {_escape_gchat_text(col)}",
                            "onClick": {"openLink": {"url": url}},
                        },
                    )
                buttons.append(
                    {
                        "text": "Add keep-alive (docs)",
                        "onClick": {"openLink": {"url": self.action_url_base}},
                    },
                )
                action_widgets.append({"buttonList": {"buttons": buttons}})
            # No base URL: no button — a fallback would misdirect the owner's only pushback route.
            sections.append({"header": "Take action — keep-alive", "widgets": action_widgets})

        card = {
            "cardId": "dataprune-scan",
            "card": {
                "header": {
                    # The title is neutralized like other chat text: most
                    # card fields are formatted, so it must not be
                    # trusted as plain text.
                    "title": f"DataPrune Scan — {_escape_gchat_text(result.table)}",
                    "subtitle": f"{summary['prunable_count']} prunable, {summary['review_count']} need review",
                },
                "sections": sections,
            },
        }
        return [card]

    def _build_gchat_payload(self, result: PipelineResult) -> tuple[dict, list[str]]:
        text = self._build_gchat_text(result)
        # Pin the chat markup syntax: under Markdown, a bracketed link
        # in a warehouse name would render as a link. The field is the
        # Message resource's markupSyntax; webhooks default to the chat
        # syntax, but the pin holds whatever the app configures.
        payload = {"text": text, "markupSyntax": "MARKUP_SYNTAX_CHAT"}
        try:
            cards = self._build_gchat_cards(result)
            return (
                {
                    **payload,
                    "cardsV2": [{"cardId": c["cardId"], "card": c["card"]} for c in cards],
                },
                [],
            )
        except Exception as e:
            # Text-only fallback (build bug, not POST failure).
            return payload, [f"[notify:gchat] Failed to build gchat cards: {e}"]

    def notify(self, result: PipelineResult) -> str:
        """Send the scan summary to Google Chat; return the text for the CLI to print.

        Raises:
            NotifyError: Building or sending failed.
        """
        requests = _load_requests("gchat")

        # Provider boundary: a build failure is a send failure, reported by raising NotifyError.
        try:
            payload, notes = self._build_gchat_payload(result)
        except Exception as e:
            raise NotifyError(
                f"{self.channel} notification failed to send: {self.scrub(str(e))}",
                print_text=f"[notify:gchat] Failed to build gchat text: {e}\n",
            ) from None
        notes_text = "".join(note + "\n" for note in notes)

        # Provider boundary: a POST failure is a failed send, reported by raising NotifyError.
        try:
            resp = requests.post(self.webhook_url, json=payload, timeout=10)
            resp.raise_for_status()
        except Exception as e:
            raise NotifyError(
                f"{self.channel} notification failed to send: {self.scrub(str(e))}",
                # The card-build failure line prints too: the payload fell back
                # to text-only before the POST failed.
                print_text=notes_text + f"[notify:gchat] Failed to send: {self.scrub(str(e))}\n",
            ) from None
        return notes_text + (f"[notify:gchat] Sent notification, status={resp.status_code}\n")


class StdoutNotifierOptions(BaseModel):
    """Settings for the built-in ``stdout`` notifier: none."""

    model_config = ConfigDict(extra="forbid")


class _WebhookNotifierOptions(BaseModel):
    """Shared settings for the webhook notifiers: the env var naming the URL."""

    model_config = ConfigDict(extra="forbid")

    webhook_url_env: str | None = Field(
        default=None,
        description="Name of the env var holding the webhook URL",
        # An env var name, not a value: safe to show. Every other
        # setting masks unless its own model marks it showable.
        json_schema_extra={"showable": True},
    )

    @field_validator("webhook_url_env")
    @classmethod
    def _webhook_url_env_is_name(cls, value: str | None) -> str | None:
        """The key takes an env var name, never the URL itself."""
        if value is None:
            return None
        if "://" in value:
            raise ValueError(
                "notification.webhook_url_env takes the name of an environment variable, "
                "not the URL itself (a value containing '://' looks like a URL)",
            )
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", value):
            raise ValueError(
                "notification.webhook_url_env must be an environment variable name, "
                "never the value itself",
            )
        return value


class SlackNotifierOptions(_WebhookNotifierOptions):
    """Settings for the built-in ``slack`` notifier."""


class GChatNotifierOptions(_WebhookNotifierOptions):
    """Settings for the built-in ``gchat`` notifier."""

    gchat_action_url_base: str | None = Field(
        default=None,
        description="Base URL for keep-alive action buttons in Google Chat cards",
    )


def _webhook_url_from_env(options: _WebhookNotifierOptions, *, channel: str) -> str:
    """The webhook URL from the variable named by ``webhook_url_env``.

    The URL itself never goes in the config file: the key takes the
    variable's name, and the value is read here, at send time.
    """
    name = options.webhook_url_env
    if name is None:
        raise ValueError(
            f"{channel} notifications need notification.webhook_url_env "
            "(the name of an environment variable holding the webhook URL)",
        )
    url = os.environ.get(name, "").strip()
    if not url:
        raise ValueError(f"{name} (named by notification.webhook_url_env) is not set")
    return url


def _stdout_factory(options: BaseModel, type_name: str) -> BaseNotifier:
    """Build a stdout notifier; the config carries no stdout settings."""
    return StdoutNotifier()


def _slack_factory(options: BaseModel, type_name: str) -> BaseNotifier:
    """Build a Slack notifier from the webhook env var."""
    if not isinstance(options, SlackNotifierOptions):
        raise TypeError(
            f"slack notifier expects SlackNotifierOptions, got {type(options).__name__}"
        )
    url = _webhook_url_from_env(options, channel="Slack")
    _load_requests("slack")
    return SlackNotifier(url, env_name=options.webhook_url_env, channel=type_name)


def _gchat_factory(options: BaseModel, type_name: str) -> BaseNotifier:
    """Build a Google Chat notifier from the webhook env var."""
    if not isinstance(options, GChatNotifierOptions):
        raise TypeError(
            f"gchat notifier expects GChatNotifierOptions, got {type(options).__name__}"
        )
    url = _webhook_url_from_env(options, channel="Google Chat")
    _load_requests("gchat")
    return GChatNotifier(
        url,
        action_url_base=options.gchat_action_url_base,
        env_name=options.webhook_url_env,
        channel=type_name,
    )


def registered_notification_types() -> list[str]:
    """Names in the notifier registry, in registration order."""
    return list(NOTIFIER_REGISTRY)


def resolve_notification_options(
    config: NotificationConfig,
) -> tuple[NotifierEntry, BaseModel] | None:
    """Resolve a notification config to its entry and validated settings.

    Third-party entry points are discovered on first call. Returns
    None when the type is unknown; invalid settings raise.

    Args:
        config: Notification config.

    Returns:
        Entry plus validated settings, or None for an unknown type.

    Raises:
        ValueError: The settings fail validation against the type's model.
    """
    return _resolve_type(config.type, config.model_extra)


def resolve_route_options(
    route: NotificationRoute | NotificationDefaultRoute,
) -> tuple[NotifierEntry, BaseModel] | None:
    """Resolve one route to its entry and validated settings; None for an unknown type.

    Args:
        route: Route from ``notification.routes``, or ``notification.default_route``.

    Returns:
        Entry plus validated settings, or None for an unknown type.

    Raises:
        ValueError: The settings fail validation against the type's model.
    """
    return _resolve_type(route.type, route.model_extra)


def _resolve_type(
    type_name: str, settings: Mapping[str, Any] | None
) -> tuple[NotifierEntry, BaseModel] | None:
    """Registered entry for a type plus its settings validated against the type's model."""
    register_discovered_notifiers()
    key = type_name.lower().strip()
    entry = NOTIFIER_REGISTRY.get(key)
    if entry is None:
        return None
    options = validate_notifier_settings(entry, dict(settings or {}), type_name=key)
    return entry, options


def get_notifier(config: NotificationConfig) -> BaseNotifier:
    """Build the notifier for a notification config.

    Third-party entry points are discovered on first call. The
    settings are validated against the type's registered model
    here, since parsing keeps them raw.

    Args:
        config: Notification config.

    Returns:
        Configured notifier.

    Raises:
        ValueError: The notification type is unknown, the settings fail validation,
            or a webhook env var is unset.
        RuntimeError: The requests package is not installed for a webhook notifier.
    """
    resolved = resolve_notification_options(config)
    if resolved is None:
        # Unknown types fail closed (a silent stdout fallback would notify nobody).
        raise ValueError(
            f"Unknown notification type {config.type!r}. Valid types: {list(NOTIFIER_REGISTRY)}",
        )
    entry, options = resolved
    notifier = entry.factory(options, config.type)
    # Build the routes too, so a bad route fails the scan at startup, not midway through sending.
    _route_notifiers(config)
    _default_route_notifier(config)
    return notifier


def _route_notifiers(config: NotificationConfig) -> dict[str, BaseNotifier]:
    """Notifier for each routed team, keyed by case-folded team name.

    Raises:
        ValueError: A route's type is unknown, its settings fail validation, or a webhook env
            var is unset.
        RuntimeError: The requests package is not installed for a webhook notifier.
    """
    return {
        route.owner_team.casefold(): _build_route(
            route, f"notification.routes for {route.owner_team!r}"
        )
        for route in config.routes
    }


def _default_route_notifier(config: NotificationConfig) -> BaseNotifier | None:
    """Notifier for known teams without a route, or None when no default route is set.

    Raises:
        ValueError: The default route's type is unknown, its settings fail validation, or a
            webhook env var is unset.
        RuntimeError: The requests package is not installed for a webhook notifier.
    """
    if config.default_route is None:
        return None
    return _build_route(config.default_route, "notification.default_route")


def _build_route(route: NotificationRoute | NotificationDefaultRoute, label: str) -> BaseNotifier:
    """Build one route's notifier; ``label`` names the route in error messages."""
    resolved = resolve_route_options(route)
    if resolved is None:
        raise ValueError(
            f"Unknown notification type {route.type!r} in {label}. "
            f"Valid types: {list(NOTIFIER_REGISTRY)}",
        )
    entry, options = resolved
    try:
        return entry.factory(options, route.type)
    except ValueError as exc:
        # Name the route: the type's own message reads as if it were the top-level block.
        raise ValueError(f"{label}: {exc}") from None


def _send(
    notifier: BaseNotifier, result: PipelineResult, scope: TeamColumns, note: str | None = None
) -> str:
    """Send one team's (or the unrouted) columns through any notifier type.

    Every type gets the result narrowed to the scope's columns. A team's send goes through
    ``notify_team`` with the team's name. The unrouted columns go through ``notify``: Slack
    shows the note in a team-scoped message; other types have no slot for it, so it goes to
    the console output.
    """
    narrowed = replace(result, prunable=scope.prunable, needs_review=scope.needs_review)
    team = scope.team
    if team is not None:
        return enforce_notify_contract(narrowed, lambda own: notifier.notify_team(own, team))
    if isinstance(notifier, SlackNotifier):
        return enforce_notify_contract(
            result, lambda own: notifier.notify(own, scope=scope, note=note)
        )
    printed = f"[notify:routing] {note}\n" if note else ""
    return printed + enforce_notify_contract(narrowed, notifier.notify)


def _notify_routed(
    result: PipelineResult,
    fallback: BaseNotifier,
    routes: dict[str, BaseNotifier],
    default: BaseNotifier | None,
    due: frozenset[str] | None,
    names: Mapping[str, str],
) -> str:
    """Send each routed team its own columns and everything else to the fallback.

    A known team without a route of its own is routed to ``default`` when one is set.
    ``names`` holds each route's owner_team by case-folded team, so a team's sends use it. A
    team whose notifier raises ``NotifyNoTeamDestination`` joins the fallback's columns instead.

    Every destination is attempted before failures are raised together, so one bad webhook
    never silences another team. The fallback gets the unrouted columns, flagged by team. A
    halted run, or one that flags nothing, sends only the whole table to the fallback: a
    halt means the scan's evidence is suspect, so no team is told about its columns. A
    destination none of whose columns is due is skipped, so a delivered message is not sent
    again when another team's send failed or another team has a new column.

    Raises:
        NotifyError: One or more sends failed; the message names each and is scrubbed, and
            ``undelivered`` lists the columns of the failed sends.
    """
    sent: list[str] = []
    failed: list[str] = []
    undelivered: list[str] = []
    no_destination: list[TeamColumns] = []

    def attempt(
        label: str, notifier: BaseNotifier, columns: TeamColumns, send: Callable[[], str]
    ) -> None:
        if due is not None and due.isdisjoint((*columns.prunable, *columns.needs_review)):
            return
        try:
            sent.append(send())
            return
        except NotifyNoTeamDestination as e:
            if columns.team is not None:
                no_destination.append(columns)
                return
            failed.append(f"{label}: {e}")
            sent.append(e.print_text)
        except NotifyError as e:
            failed.append(f"{label}: {e}")
            sent.append(e.print_text)
        except Exception as e:
            failed.append(f"{label}: {notifier.scrub(str(e))}")
        undelivered.extend((*columns.prunable, *columns.needs_review))

    groups = [] if result.halted else columns_by_team(result, names)
    unrouted = TeamColumns(None)
    no_route: list[str] = []
    for group in groups:
        target = routes.get(group.team.casefold(), default) if group.team is not None else None
        if target is None:
            unrouted.prunable.extend(group.prunable)
            unrouted.needs_review.extend(group.needs_review)
            no_route.append(group.team or "unknown owner")
            continue
        attempt(
            f"team {group.team!r}", target, group, functools.partial(_send, target, result, group)
        )
    for group in no_destination:
        unrouted.prunable.extend(group.prunable)
        unrouted.needs_review.extend(group.needs_review)

    if not groups:
        whole_table = TeamColumns(None, list(result.prunable), list(result.needs_review))
        attempt(
            "fallback",
            fallback,
            whole_table,
            lambda: enforce_notify_contract(result, fallback.notify),
        )
    elif no_route or no_destination:
        notes = []
        if no_route:
            notes.append(f"No notification route for: {', '.join(no_route)}")
        if no_destination:
            teams = ", ".join(str(group.team) for group in no_destination)
            notes.append(f"No team destination for: {teams}")
        note = "; ".join(notes)
        attempt(
            "fallback",
            fallback,
            unrouted,
            functools.partial(_send, fallback, result, unrouted, note),
        )

    if failed:
        raise NotifyError(
            f"{len(failed)} notification(s) failed to send: {'; '.join(failed)}",
            print_text="".join(sent),
            undelivered=tuple(undelivered),
        )
    return "".join(sent)


def _apply_remedy_args(notifiers: Sequence[BaseNotifier], remedy_args: Sequence[str]) -> None:
    """Point each Google Chat notifier's suggested hold command at the scan's store."""
    for candidate in notifiers:
        if isinstance(candidate, GChatNotifier):
            candidate.remedy_args = tuple(remedy_args)


def notify_all(
    result: PipelineResult,
    config: NotificationConfig,
    due: frozenset[str] | None = None,
    *,
    remedy_args: Sequence[str] | None = None,
) -> str:
    """Send notification; returns the text for the CLI to print.

    The failure message preserves the (scrubbed) cause text, but the
    raw exception is not chained: it may carry the webhook URL, and
    a traceback or ``__cause__`` would leak it.

    Notifiers get one deep copy of ``result`` per call, so nothing a
    notifier changes reaches the run record. Each send also gets its own
    column lists (``enforce_notify_contract``); the deep copy is shared,
    since a wide table with many routed teams would otherwise be copied
    once per team.

    Args:
        result: Scan result to notify about.
        config: Notification config.
        due: Columns a notification is due for, or None when the whole table is. With
            routes, a destination with no due column is skipped; without routes, the one
            destination sends whenever it is called.
        remedy_args: Extra argv for the Google Chat suggested hold
            command (the scan's store or config), or None for
            today's command. Third-party notifiers never see it.

    Returns:
        Text for the CLI to print, with trailing newline.

    Raises:
        NotifyError: Sending failed; the message is scrubbed.
    """
    notifier = get_notifier(config)
    result = copy.deepcopy(result)
    if config.routes or config.default_route is not None:
        names = {route.owner_team.casefold(): route.owner_team for route in config.routes}
        routes = _route_notifiers(config)
        default = _default_route_notifier(config)
        if remedy_args is not None:
            _apply_remedy_args(
                (notifier, *routes.values(), *((default,) if default is not None else ())),
                remedy_args,
            )
        return _notify_routed(result, notifier, routes, default, due, names)
    if remedy_args is not None and isinstance(notifier, GChatNotifier):
        notifier.remedy_args = tuple(remedy_args)
    try:
        return enforce_notify_contract(result, notifier.notify)
    except NotifyError:
        raise
    except Exception as e:
        raise NotifyError(
            f"{config.type} notification failed to send: {notifier.scrub(str(e))}",
        ) from None


# The version declaration registration checks, mirroring adapters:
# a factory predating the version symbol fails closed at registration.
# (A function has no declared attribute for the checker; the ignore
# is load-bearing under --strict.)
_stdout_factory.notifier_api_version = NOTIFIER_API_VERSION  # type: ignore[attr-defined]
_slack_factory.notifier_api_version = NOTIFIER_API_VERSION  # type: ignore[attr-defined]
_gchat_factory.notifier_api_version = NOTIFIER_API_VERSION  # type: ignore[attr-defined]
_register_notifier("stdout", _stdout_factory, StdoutNotifierOptions)
_register_notifier("slack", _slack_factory, SlackNotifierOptions)
_register_notifier("gchat", _gchat_factory, GChatNotifierOptions)
_record_builtin_entries()
