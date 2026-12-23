# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Webhook URLs come from environment-variable references, never the config file.

`notification.webhook_url_env` names the variable; `get_notifier` reads
it. A URL in the key is refused at load, the old keys fail as unknown,
and a failed send never prints any part of the URL.
"""

from __future__ import annotations

import pytest
from store_harness import SqliteStore
from strict_cli_runner import StrictCliRunner

import dataprune.notifiers.builtins as notify_module
from dataprune.cli.app import cli
from dataprune.core.config import DataPruneConfig, NotificationConfig
from dataprune.core.models import PipelineResult
from dataprune.notifiers.builtins import GChatNotifier, SlackNotifier, get_notifier, notify_all
from dataprune.notifiers.protocol import NotifyError

SLACK_URL = "https://hooks.slack.com/services/T000/B000/SECRET-SLACK-PATH"
GCHAT_URL = "https://chat.googleapis.com/v1/spaces/AAA/messages?key=SECRET-GCHAT-KEY"


def _make_result() -> PipelineResult:
    return PipelineResult(
        table="test_table",
        total_columns=10,
        prunable=["col_a"],
        kept=["col_c"],
        needs_review=[],
        halted=False,
    )


class _FakeResp:
    status_code = 200

    def raise_for_status(self) -> None:
        return None


class _FakeRequests:
    def __init__(self) -> None:
        self.posts: list[tuple[str, dict]] = []

    def post(self, url, json=None, timeout=None):
        self.posts.append((url, json))
        return _FakeResp()


@pytest.mark.parametrize(
    ("ntype", "var", "url", "notifier_cls"),
    [
        ("slack", "DATAPRUNE_SLACK_WEBHOOK_URL", SLACK_URL, SlackNotifier),
        ("gchat", "DATAPRUNE_GCHAT_WEBHOOK_URL", GCHAT_URL, GChatNotifier),
    ],
)
def test_send_goes_to_url_in_variable(monkeypatch, ntype, var, url, notifier_cls):
    """Slack and gchat send to the URL in the named variable."""
    monkeypatch.setenv(var, url)
    fake = _FakeRequests()
    monkeypatch.setattr(notify_module, "_load_requests", lambda channel: fake)
    notifier = get_notifier(NotificationConfig(type=ntype, webhook_url_env=var))
    assert isinstance(notifier, notifier_cls)
    text = notifier.notify(_make_result())
    assert "Sent notification, status=" in text
    assert fake.posts[0][0] == url


@pytest.mark.parametrize("ntype", ["slack", "gchat"])
def test_unset_variable_fails_scan_with_config_error(monkeypatch, tmp_path, ntype):
    """An unset variable: the scan exits 1 naming the variable and the key."""
    var = "DATAPRUNE_MISSING_WEBHOOK_URL"
    monkeypatch.delenv(var, raising=False)
    cfg_path = tmp_path / "dataprune.yml"
    cfg_path.write_text(
        "adapter: {type: duckdb}\ntable: test_table\n"
        f"notification:\n  type: {ntype}\n  webhook_url_env: {var}\n"
    )
    monkeypatch.chdir(tmp_path)
    result = StrictCliRunner().invoke(cli, ["scan", "--config", str(cfg_path)])
    assert result.exit_code == 2, result.output
    assert "Notification config could not be used" in result.output
    assert var in result.output
    assert "notification.webhook_url_env" in result.output


def test_url_in_webhook_url_env_refused_at_load():
    with pytest.raises(ValueError, match="not the URL itself"):
        get_notifier(NotificationConfig(type="slack", webhook_url_env="https://hooks.slack.com/x"))


@pytest.mark.parametrize(
    "value",
    ["hooks.slack.com/services/T000/B000/SECRET-PATH", "xoxb-SECRET-TOKEN"],
)
def test_non_name_webhook_value_names_only_the_variable(value):
    # A value typed into the field never echoes: the error names
    # the variable, not the value. Assert on the message, which is
    # what the CLI prints, not on the full error string.
    with pytest.raises(ValueError) as caught:
        get_notifier(NotificationConfig(type="slack", webhook_url_env=value))
    msg = str(caught.value)
    assert "notification.webhook_url_env" in msg
    assert value not in msg


@pytest.mark.parametrize("bad", ["has space", "has-dash", "9lives", "", "://x"])
def test_bad_variable_name_refused_at_load(bad):
    with pytest.raises(ValueError):
        get_notifier(NotificationConfig(type="slack", webhook_url_env=bad))


@pytest.mark.parametrize(
    "old",
    [
        {"slack_webhook_url": "https://hooks.slack.com/x"},
        {"gchat_webhook_url": "https://chat.googleapis.com/x"},
    ],
)
def test_old_keys_refused_as_unknown(old):
    # Parsing keeps the keys raw; building the notifier refuses them.
    with pytest.raises(ValueError) as caught:
        get_notifier(NotificationConfig(type="slack", **old))
    assert "Unknown notification setting" in str(caught.value)
    assert "'slack'" in str(caught.value)
    assert list(old)[0] in str(caught.value)
    full = DataPruneConfig.model_validate({"notification": {"type": "slack", **old}})
    with pytest.raises(ValueError) as caught:
        get_notifier(full.notification)
    assert "Unknown notification setting" in str(caught.value)
    assert "'slack'" in str(caught.value)
    assert list(old)[0] in str(caught.value)


@pytest.mark.parametrize(
    ("ntype", "var", "url", "host", "path", "query"),
    [
        (
            "slack",
            "DATAPRUNE_SLACK_WEBHOOK_URL",
            "https://hooks.slack.com/services/T000/B000/SECRET-SLACK-PATH?x=SECRET-QUERY",
            "hooks.slack.com",
            "/services/T000/B000/SECRET-SLACK-PATH",
            "x=SECRET-QUERY",
        ),
        (
            "gchat",
            "DATAPRUNE_GCHAT_WEBHOOK_URL",
            "https://chat.googleapis.com/v1/spaces/AAA/messages?key=SECRET-GCHAT-KEY",
            "chat.googleapis.com",
            "/v1/spaces/AAA/messages",
            "key=SECRET-GCHAT-KEY",
        ),
    ],
)
def test_failed_send_prints_no_part_of_url(monkeypatch, capsys, ntype, var, url, host, path, query):
    """A failed send prints the placeholder, never any part of the URL.

    The fake raises the real `requests` shape: the host and the
    path-plus-query separately, never the whole URL. A scrubber that
    only replaced the whole URL would leave the path behind.
    """
    monkeypatch.setenv(var, url)

    class _Boom(Exception):
        pass

    def _boom_post(url_arg, json=None, timeout=None):
        raise _Boom(
            f"HTTPSConnectionPool(host='{host}', port=443): Max retries exceeded "
            f"with url: {path}?{query} (Caused by NewConnectionError)"
        )

    class _BoomRequests:
        def post(self, url_arg, json=None, timeout=None):
            return _boom_post(url_arg, json=json, timeout=timeout)

    monkeypatch.setattr(notify_module, "_load_requests", lambda channel: _BoomRequests())
    config = NotificationConfig(type=ntype, webhook_url_env=var)
    notifier = get_notifier(config)
    with pytest.raises(NotifyError) as caught:
        notifier.notify(_make_result())
    out = caught.value.print_text
    assert f"<webhook URL from {var}>" in out
    # Neither the host, the host-qualified path, the bare path, nor the
    # query may appear; SECRET is the shared secret fragment.
    for part in (host, host + path, path, query, "SECRET"):
        assert part not in out
    with pytest.raises(RuntimeError) as caught:
        notify_all(_make_result(), config)
    assert f"<webhook URL from {var}>" in str(caught.value)
    for part in (host, host + path, path, query, "SECRET"):
        assert part not in str(caught.value)
    # The raw error is not chained: a traceback or __cause__ cannot leak it.
    assert caught.value.__cause__ is None


def test_notify_all_suppresses_cause_chain(monkeypatch):
    """A notifier that raises still yields an error with no chained cause."""
    url = "https://hooks.slack.com/services/T000/B000/SECRET"
    monkeypatch.setenv("DATAPRUNE_SLACK_WEBHOOK_URL", url)
    monkeypatch.setattr(notify_module, "_load_requests", lambda channel: object())

    def _boom(self, result):
        raise RuntimeError(f"boom {url}")

    monkeypatch.setattr(SlackNotifier, "notify", _boom)
    config = NotificationConfig(type="slack", webhook_url_env="DATAPRUNE_SLACK_WEBHOOK_URL")
    with pytest.raises(RuntimeError) as caught:
        notify_all(_make_result(), config)
    assert caught.value.__cause__ is None
    assert "SECRET" not in str(caught.value)


def test_failed_send_real_error_shape_hides_path_in_record(monkeypatch, tmp_path):
    """A failing notify stores a run record with no URL part in it."""
    var = "DATAPRUNE_SLACK_WEBHOOK_URL"
    url = "https://hooks.slack.com/services/T000/B000/SECRET-PATH?x=SECRET-QUERY"
    monkeypatch.setenv(var, url)
    store_path = tmp_path / "rec.db"
    cfg_path = tmp_path / "dataprune.yml"
    cfg_path.write_text(
        "adapter: {type: duckdb}\ntable: test_table\n"
        "circuit_breaker:\n  enabled: true\n  max_prune_fraction: 0.99\n"
        f"notification:\n  type: slack\n  webhook_url_env: {var}\n"
        f"store:\n  path: {store_path}\n"
    )

    def _boom_post(url_arg, json=None, timeout=None):
        raise ConnectionError(
            "HTTPSConnectionPool(host='hooks.slack.com', port=443): Max retries exceeded "
            "with url: /services/T000/B000/SECRET-PATH?x=SECRET-QUERY (Caused by NewConnectionError)"
        )

    class _BoomRequests:
        def post(self, url_arg, json=None, timeout=None):
            return _boom_post(url_arg, json=json, timeout=timeout)

    monkeypatch.setattr(notify_module, "_load_requests", lambda channel: _BoomRequests())
    monkeypatch.chdir(tmp_path)
    result = StrictCliRunner().invoke(cli, ["scan", "--config", str(cfg_path)])
    assert result.exit_code == 3, result.output
    for part in (
        "hooks.slack.com",
        "hooks.slack.com/services/",
        "/services/",
        "SECRET",
        "x=SECRET",
    ):
        assert part not in result.output
    store = SqliteStore(store_path, read_only=True)
    try:
        stored = store.latest_run("duckdb", "test_table")
    finally:
        store.close()
    assert stored is not None
    assert stored.notify_error is not None
    for part in (
        "hooks.slack.com",
        "hooks.slack.com/services/",
        "/services/",
        "SECRET",
        "x=SECRET",
    ):
        assert part not in stored.notify_error
