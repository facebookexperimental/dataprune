# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Browser sign-in for the Snowflake adapter.

Covers the ``authenticator`` option (password / externalbrowser /
oauth_authorization_code), the connect kwargs each mode sends to the
connector, option/env validation, the error mapping, the
one-prompt-per-run guarantee (concurrent connects share one connection;
a concurrent CLI scan authenticates once), and Ctrl-C during the
browser wait.
"""

from __future__ import annotations

import errno
import json
import logging
import os
import queue
import signal
import subprocess
import sys
import threading
import time
from collections import Counter
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest
import snowflake_semantic_fake
import yaml
from helpers import TESTS_DIR

import dataprune.core.clock as _product_clock
from dataprune.adapters.protocols import ScanContext
from dataprune.adapters.snowflake import (
    SnowflakeAdapter,
    SnowflakeAdapterError,
)
from dataprune.adapters.snowflake.connection import _WARNED_IGNORED_OPTIONS
from dataprune.cli.app import cli

# Live at import: the adapter binds this instant into its time bounds,
# which the fakes judge against their own live server time.
_SCAN_NOW = datetime.now(UTC)
_SCAN_TODAY = _SCAN_NOW.astimezone().date()


ROOT = TESTS_DIR.parent
DB = "DATAPRUNE_DEMO"
SCH = "DEMO"
TABLE = "WIDE_EVENTS"
FQN = f"{DB}.{SCH}.{TABLE}"
KEY = f"{DB}\x1f{SCH}\x1f{TABLE}"
_MARKER = b"BROWSER_AUTH_READY"
_READY_TIMEOUT = 60.0
_EXIT_TIMEOUT = 30.0

_ENV_VARS = (
    "SNOWFLAKE_ACCOUNT",
    "SNOWFLAKE_USER",
    "SNOWFLAKE_PASSWORD",
    "SNOWFLAKE_DATABASE",
    "SNOWFLAKE_SCHEMA",
    "SNOWFLAKE_ROLE",
    "SNOWFLAKE_WAREHOUSE",
    "SNOWFLAKE_AUTHENTICATOR",
    "SNOWFLAKE_OAUTH_REDIRECT_URI",
    "SNOWFLAKE_EXTERNAL_BROWSER_TIMEOUT",
    "SNOWFLAKE_LOGIN_TIMEOUT",
    "SNOWFLAKE_NETWORK_TIMEOUT",
    "SNOWFLAKE_STATEMENT_TIMEOUT",
    "SNOWFLAKE_MAX_CONCURRENCY",
)


def _set_env(monkeypatch, **values):
    """Set exactly the given ``SNOWFLAKE_*`` vars (the rest are cleared)."""
    for var in _ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    for var, value in values.items():
        monkeypatch.setenv(var, value)


def _fake_driver(monkeypatch, connect, version=None):
    driver = SimpleNamespace(connect=connect)
    if version is not None:
        driver.VERSION = version
    monkeypatch.setitem(sys.modules, "snowflake", SimpleNamespace(connector=driver))
    monkeypatch.setitem(sys.modules, "snowflake.connector", driver)


class _ConnectorError(Exception):
    """Connector ``Error`` shape: errno, msg, sqlstate, formatted str.

    Matches ``snowflake.connector.errors.Error``: the message carries
    the ``errno: msg`` prefix at the default log level, and ``msg``,
    ``errno``, and ``sqlstate`` are attributes. The real classes are
    used where the connector is installed (see the real-error tests).
    """

    def __init__(self, message, errno, sqlstate="n/a"):
        super().__init__(message)
        self.msg = message
        self.errno = errno
        self.sqlstate = sqlstate

    def __str__(self):
        return f"{self.errno:06d}: {self.msg}"


def _driver_error(message, errno):
    return _ConnectorError(message, errno)


class _FakeCursor:
    """Real connector cursor shape: description, request/query ids, close."""

    def __init__(self):
        self.description = []
        self._request_id = None
        self._sfqid = None
        self.executed = []

    def _preprocess_pyformat_query(self, sql, params=None):
        return sql

    def execute(self, sql, params=None):
        self.executed.append(sql)

    def fetchall(self):
        if self.executed and self.executed[-1].startswith("SELECT CURRENT_TIMESTAMP()"):
            # The warehouse clock agrees with the product clock.
            return [(_product_clock.datetime.now(UTC),)]
        return []

    def close(self):
        pass


class _FakeConnection:
    """Real connector connection shape: pyformat, cursor, close, cancel."""

    is_pyformat = True

    def __init__(self):
        self.cursor_obj = _FakeCursor()
        self.closed = False

    def cursor(self):
        return self.cursor_obj

    def close(self):
        self.closed = True

    def _cancel_query(self, sql, request_id):
        return {"success": True}


def _connect_kwargs(monkeypatch, adapter, *, keyring=False, version=None, platform=None):
    """Connect kwargs captured from one ``_connect()`` call.

    ``keyring`` fixes the answer of the keyring gate, so the captured
    kwargs do not depend on whether the test env has keyring installed.
    ``version`` sets the fake connector's ``VERSION`` tuple for the
    OAuth version gate (unset means uncheckable, so it proceeds).
    ``platform`` overrides ``sys.platform`` for the caching gate.
    """
    captured: dict = {}

    def fake_connect(**kwargs):
        captured.update(kwargs)
        return _FakeConnection()

    _fake_driver(monkeypatch, fake_connect, version=version)
    monkeypatch.setattr(
        "dataprune.adapters.snowflake.connection._keyring_importable", lambda: keyring
    )
    if platform is not None:
        monkeypatch.setattr(sys, "platform", platform)
    adapter._connect()
    return captured


def _from_options(monkeypatch, **env):
    """``from_options({})`` under the given env, driver stubbed present."""
    _set_env(monkeypatch, **env)
    monkeypatch.setattr(SnowflakeAdapter, "driver_available", classmethod(lambda cls: True))
    return SnowflakeAdapter.from_options({}, table_name=TABLE)


def test_password_mode_connect_kwargs_unchanged(monkeypatch):
    """Default mode sends exactly today's kwargs: no authenticator key.

    The browser timeout is set on purpose: it is passed only in OAuth
    mode, so password-mode kwargs stay exactly today's.
    """
    kwargs = _connect_kwargs(
        monkeypatch,
        SnowflakeAdapter(
            table_name=TABLE,
            account="a",
            user="u",
            password="p",
            warehouse="w",
            database="d",
            schema="s",
            role="r",
            external_browser_timeout=90,
        ),
    )
    assert kwargs == {
        "account": "a",
        "user": "u",
        "password": "p",
        "warehouse": "w",
        "database": "d",
        "schema": "s",
        "role": "r",
        "paramstyle": "pyformat",
    }


def test_externalbrowser_connect_kwargs(monkeypatch):
    kwargs = _connect_kwargs(
        monkeypatch,
        SnowflakeAdapter(
            table_name=TABLE,
            account="a",
            user="u",
            password="stale",
            authenticator="externalbrowser",
            external_browser_timeout=90,
        ),
    )
    assert kwargs["authenticator"] == "EXTERNALBROWSER"
    assert kwargs["user"] == "u"
    assert "password" not in kwargs
    # The browser timeout is set on purpose: it is passed only in OAuth
    # mode, so externalbrowser kwargs do not carry it either.
    assert "external_browser_timeout" not in kwargs
    assert "oauth_redirect_uri" not in kwargs
    assert kwargs["client_store_temporary_credential"] is False


def test_externalbrowser_timeout_omitted_when_unset(monkeypatch):
    kwargs = _connect_kwargs(
        monkeypatch,
        SnowflakeAdapter(table_name=TABLE, account="a", user="u", authenticator="externalbrowser"),
    )
    assert "external_browser_timeout" not in kwargs


def test_oauth_connect_kwargs_defaults_omitted(monkeypatch):
    """OAuth with no user/options: only the connector values are passed."""
    kwargs = _connect_kwargs(
        monkeypatch,
        SnowflakeAdapter(table_name=TABLE, account="a", authenticator="oauth_authorization_code"),
    )
    assert kwargs["authenticator"] == "OAUTH_AUTHORIZATION_CODE"
    assert "user" not in kwargs
    assert "password" not in kwargs
    assert "oauth_redirect_uri" not in kwargs


def test_oauth_connect_kwargs_with_values(monkeypatch):
    """OAuth passes the redirect URI; no client id is ever sent.

    The connector replaces any client id with LOCAL_APPLICATION when
    no client secret is given, so DataPrune passes none.
    """
    kwargs = _connect_kwargs(
        monkeypatch,
        SnowflakeAdapter(
            table_name=TABLE,
            account="a",
            user="hint",
            authenticator="oauth_authorization_code",
            oauth_redirect_uri="http://127.0.0.1:5678",
            external_browser_timeout=30,
        ),
    )
    assert kwargs["user"] == "hint"
    assert "oauth_client_id" not in kwargs
    assert kwargs["oauth_redirect_uri"] == "http://127.0.0.1:5678"
    assert kwargs["external_browser_timeout"] == 30
    assert kwargs["client_store_temporary_credential"] is False


class _NoticeRecorder(logging.Handler):
    """A logging handler that records sign-in notices in event order."""

    def __init__(self, events: list[str]):
        super().__init__()
        self._events = events

    def emit(self, record: logging.LogRecord) -> None:
        if "Signed in to Snowflake" in record.getMessage():
            self._events.append("notice")


def _connect_with_prompt(monkeypatch, adapter, *, fail=None, events=None):
    """Connect through a fake driver that prints the connector's prompt first."""
    prompt = (
        "Initiating login request with your identity provider. A "
        "browser window should have opened for you to complete the login."
    )

    def fake_connect(**kwargs):
        print(prompt)
        if events is not None:
            events.append("prompt")
        if fail is not None:
            raise fail
        return _FakeConnection()

    _fake_driver(monkeypatch, fake_connect)
    adapter._connect()


def test_browser_sign_in_notice_after_prompt(monkeypatch, capsys, caplog):
    """externalbrowser logs one confirmation to stderr after the connector's prompt."""
    events: list[str] = []
    handler = _NoticeRecorder(events)
    snowflake_logger = logging.getLogger("dataprune.adapters.snowflake")
    snowflake_logger.addHandler(handler)
    try:
        adapter = SnowflakeAdapter(
            table_name=TABLE,
            account="acct-123",
            user="alice",
            role="ANALYST",
            authenticator="externalbrowser",
        )
        with caplog.at_level(logging.WARNING):
            _connect_with_prompt(monkeypatch, adapter, events=events)
    finally:
        snowflake_logger.removeHandler(handler)
    assert events == ["prompt", "notice"]
    assert "Signed in to Snowflake as alice with role ANALYST; continuing." in caplog.text
    assert "acct-123" not in caplog.text
    # Nothing on stdout: the confirmation goes to stderr through the logger.
    assert "Signed in to Snowflake" not in capsys.readouterr().out
    # A cached connect and a close-then-reconnect log nothing more.
    caplog.clear()
    adapter._connect()
    adapter.close()
    adapter._connect()
    assert "Signed in to Snowflake" not in caplog.text
    assert "Signed in to Snowflake" not in capsys.readouterr().out


@pytest.mark.parametrize(
    ("authenticator", "user", "role", "expected"),
    [
        (
            "oauth_authorization_code",
            "hint",
            None,
            "Signed in to Snowflake as hint; continuing.",
        ),
        (
            "oauth_authorization_code",
            None,
            None,
            "Signed in to Snowflake; continuing.",
        ),
        (
            "oauth_authorization_code",
            None,
            "ANALYST",
            "Signed in to Snowflake with role ANALYST; continuing.",
        ),
    ],
)
def test_browser_sign_in_notice_wording(
    monkeypatch, capsys, caplog, authenticator, user, role, expected
):
    """The notice names the user and role only when known."""
    adapter = SnowflakeAdapter(
        table_name=TABLE,
        account="a",
        user=user,
        role=role,
        authenticator=authenticator,
    )
    with caplog.at_level(logging.WARNING):
        _connect_with_prompt(monkeypatch, adapter)
    assert expected in caplog.text
    assert caplog.text.count("Signed in to Snowflake") == 1
    assert "Signed in to Snowflake" not in capsys.readouterr().out


def test_browser_sign_in_notice_escapes_user_and_role(monkeypatch, capsys, caplog):
    """User-controlled names stay on one line: controls are escaped."""
    adapter = SnowflakeAdapter(
        table_name=TABLE,
        account="a",
        user="a\nb",
        role="r\tc",
        authenticator="externalbrowser",
    )
    with caplog.at_level(logging.WARNING):
        _connect_with_prompt(monkeypatch, adapter)
    assert "Signed in to Snowflake as a\\nb with role r\\tc; continuing." in caplog.text
    assert "Signed in to Snowflake" not in capsys.readouterr().out


def test_password_mode_shows_no_sign_in_notice(monkeypatch, capsys, caplog):
    """Password mode has no sign-in wait, so no confirmation."""
    with caplog.at_level(logging.WARNING):
        _connect_kwargs(
            monkeypatch,
            SnowflakeAdapter(table_name=TABLE, account="a", user="u", password="p"),
        )
    assert "Signed in to Snowflake" not in caplog.text
    assert "Signed in to Snowflake" not in capsys.readouterr().out


def test_failed_connect_shows_no_sign_in_notice(monkeypatch, capsys, caplog):
    """A failed connect prints no confirmation."""
    adapter = SnowflakeAdapter(
        table_name=TABLE, account="a", user="u", authenticator="externalbrowser"
    )
    with (
        caplog.at_level(logging.WARNING),
        pytest.raises(SnowflakeAdapterError),
    ):
        _connect_with_prompt(monkeypatch, adapter, fail=Exception("boom"))
    assert "Signed in to Snowflake" not in caplog.text
    assert "Signed in to Snowflake" not in capsys.readouterr().out


def test_interrupt_during_sign_in_notice_closes_connection(monkeypatch):
    """A Ctrl-C during the sign-in notice closes the opened connection.

    The notice runs inside setup now, under the session's single
    try: the interrupt closes the local connection, publishes
    nothing, remembers nothing, and a second connect opens again.
    """
    made: list[_FakeConnection] = []

    def fake_connect(**kwargs):
        conn = _FakeConnection()
        made.append(conn)
        return conn

    _fake_driver(monkeypatch, fake_connect)
    adapter = SnowflakeAdapter(
        table_name=TABLE, account="acct-123", user="alice", authenticator="externalbrowser"
    )
    log = logging.getLogger("dataprune.adapters.snowflake.connection")
    real_warning = log.warning
    calls: list[str] = []

    def flaky_warning(msg, *args, **kwargs):
        calls.append(msg)
        if len(calls) == 1:
            raise KeyboardInterrupt
        return real_warning(msg, *args, **kwargs)

    monkeypatch.setattr(log, "warning", flaky_warning)
    with pytest.raises(KeyboardInterrupt):
        adapter._connect()
    assert made[0].closed is True
    assert adapter._connection is None
    assert adapter._session.failure is None
    assert adapter._connect() is made[1]
    assert adapter._connection is made[1]


@pytest.mark.parametrize(
    ("platform", "keyring", "expected"),
    [
        ("linux", True, False),
        ("linux", False, False),
        ("darwin", True, True),
        ("darwin", False, False),
        ("win32", True, True),
        ("win32", False, False),
    ],
)
def test_credential_caching_gate(monkeypatch, platform, keyring, expected):
    """Caching is requested only on macOS/Windows with keyring importable; never on Linux."""
    kwargs = _connect_kwargs(
        monkeypatch,
        SnowflakeAdapter(table_name=TABLE, account="a", user="u", authenticator="externalbrowser"),
        keyring=keyring,
        platform=platform,
    )
    assert kwargs["client_store_temporary_credential"] is expected


def test_password_mode_omits_caching_flag(monkeypatch):
    """Password-mode kwargs stay byte-identical even with keyring installed."""
    kwargs = _connect_kwargs(
        monkeypatch,
        SnowflakeAdapter(table_name=TABLE, account="a", user="u", password="p"),
        keyring=True,
        platform="darwin",
    )
    assert "client_store_temporary_credential" not in kwargs


def test_keyring_importable_reports_missing(monkeypatch):
    """The keyring gate is False when the package is absent or unfindable."""
    import dataprune.adapters.snowflake.connection as adapter_module

    monkeypatch.setattr(adapter_module.importlib.util, "find_spec", lambda name: None)
    assert adapter_module._keyring_importable() is False

    def _raise(name):
        raise ValueError("bad spec")

    monkeypatch.setattr(adapter_module.importlib.util, "find_spec", _raise)
    assert adapter_module._keyring_importable() is False


def test_linux_keyring_does_not_enable_disk_cache(tmp_path, monkeypatch):
    """Linux + keyring: caching is not requested, and no token file is written."""
    cache_dir = tmp_path / "cache"
    monkeypatch.setenv("SF_TEMPORARY_CREDENTIAL_CACHE_DIR", str(cache_dir))
    kwargs = _connect_kwargs(
        monkeypatch,
        SnowflakeAdapter(table_name=TABLE, account="a", authenticator="oauth_authorization_code"),
        keyring=True,
        platform="linux",
    )
    # DataPrune's only influence on cache writes is the flag: with it
    # False, the connector performs no cache read or write, so the
    # cache dir stays empty (or is never created).
    assert kwargs["client_store_temporary_credential"] is False
    assert not cache_dir.exists() or not any(cache_dir.rglob("*"))


def test_from_options_rejects_unknown_authenticator(monkeypatch):
    with pytest.raises(SnowflakeAdapterError) as caught:
        _from_options(monkeypatch, SNOWFLAKE_ACCOUNT="acct", SNOWFLAKE_AUTHENTICATOR="bogus")
    message = str(caught.value)
    assert "password" in message
    assert "externalbrowser" in message
    assert "oauth_authorization_code" in message


def test_from_options_authenticator_case_insensitive(monkeypatch):
    adapter = _from_options(
        monkeypatch,
        SNOWFLAKE_ACCOUNT="acct",
        SNOWFLAKE_USER="user",
        SNOWFLAKE_AUTHENTICATOR=" ExternalBrowser ",
    )
    assert adapter.authenticator == "externalbrowser"


@pytest.mark.parametrize(
    ("authenticator", "extra"),
    [
        ("externalbrowser", {"SNOWFLAKE_USER": "user"}),
        ("oauth_authorization_code", {}),
    ],
)
def test_from_options_browser_modes_need_no_password(monkeypatch, authenticator, extra):
    # A stale SNOWFLAKE_PASSWORD is set on purpose: a browser-mode
    # adapter must not hold it, via from_options or direct construction.
    adapter = _from_options(
        monkeypatch,
        SNOWFLAKE_ACCOUNT="acct",
        SNOWFLAKE_PASSWORD="stale",
        SNOWFLAKE_AUTHENTICATOR=authenticator,
        **extra,
    )
    assert adapter.authenticator == authenticator
    assert adapter.password is None


def test_from_options_oauth_mode_user_optional(monkeypatch):
    adapter = _from_options(
        monkeypatch,
        SNOWFLAKE_ACCOUNT="acct",
        SNOWFLAKE_USER="hint",
        SNOWFLAKE_AUTHENTICATOR="oauth_authorization_code",
    )
    assert adapter.user == "hint"


def test_from_options_externalbrowser_needs_user(monkeypatch):
    with pytest.raises(SnowflakeAdapterError) as caught:
        _from_options(
            monkeypatch, SNOWFLAKE_ACCOUNT="acct", SNOWFLAKE_AUTHENTICATOR="externalbrowser"
        )
    assert "SNOWFLAKE_USER" in str(caught.value)
    assert "SNOWFLAKE_PASSWORD" not in str(caught.value)


def test_from_options_password_mode_still_needs_password(monkeypatch):
    with pytest.raises(SnowflakeAdapterError) as caught:
        _from_options(monkeypatch, SNOWFLAKE_ACCOUNT="acct", SNOWFLAKE_USER="user")
    message = str(caught.value)
    assert "SNOWFLAKE_PASSWORD" in message
    assert "SNOWFLAKE_ACCOUNT" not in message
    assert "SNOWFLAKE_USER" not in message


@pytest.mark.parametrize("raw", ["soon", "0", "-1", "1.5"])
def test_from_options_rejects_bad_browser_timeout(monkeypatch, raw):
    with pytest.raises(SnowflakeAdapterError, match="external_browser_timeout"):
        _from_options(
            monkeypatch,
            SNOWFLAKE_ACCOUNT="acct",
            SNOWFLAKE_USER="user",
            SNOWFLAKE_AUTHENTICATOR="oauth_authorization_code",
            SNOWFLAKE_EXTERNAL_BROWSER_TIMEOUT=raw,
        )


@pytest.mark.parametrize(
    "uri",
    [
        "ftp://127.0.0.1",
        "https://127.0.0.1",
        # Uppercase scheme: urlparse lowercases it, but the connector's
        # check is case-sensitive, so it must fail here.
        "HTTP://127.0.0.1",
        "Http://127.0.0.1",
        "http://localhost:5678",
        "http://example.com/callback",
        "http://127.0.0.1:99999",
        "http://127.0.0.1:5678/callback?x=1",
        "http://user:pass@127.0.0.1:5678",
    ],
)
def test_from_options_rejects_bad_redirect_uri(monkeypatch, uri):
    with pytest.raises(SnowflakeAdapterError, match="oauth_redirect_uri"):
        _from_options(
            monkeypatch,
            SNOWFLAKE_ACCOUNT="acct",
            SNOWFLAKE_AUTHENTICATOR="oauth_authorization_code",
            SNOWFLAKE_OAUTH_REDIRECT_URI=uri,
        )


@pytest.mark.parametrize("uri", ["http://127.0.0.1", "http://127.0.0.1:5678/callback"])
def test_from_options_accepts_loopback_redirect_uri(monkeypatch, uri):
    adapter = _from_options(
        monkeypatch,
        SNOWFLAKE_ACCOUNT="acct",
        SNOWFLAKE_AUTHENTICATOR="oauth_authorization_code",
        SNOWFLAKE_OAUTH_REDIRECT_URI=uri,
    )
    assert adapter.oauth_redirect_uri == uri


def test_from_options_rejects_unknown_oauth_client_id_option(monkeypatch):
    """An option the adapter does not declare is rejected."""
    with pytest.raises(SnowflakeAdapterError, match="oauth_client_id"):
        SnowflakeAdapter.from_options({"oauth_client_id": "client-1"}, table_name=TABLE)
    monkeypatch.setenv("SNOWFLAKE_OAUTH_CLIENT_ID", "client-1")
    adapter = _from_options(
        monkeypatch,
        SNOWFLAKE_ACCOUNT="acct",
        SNOWFLAKE_AUTHENTICATOR="oauth_authorization_code",
    )
    assert adapter.oauth_redirect_uri is None


def test_from_options_redirect_uri_ignored_outside_oauth_mode(monkeypatch, caplog):
    _WARNED_IGNORED_OPTIONS.clear()
    with caplog.at_level(logging.WARNING):
        adapter = _from_options(
            monkeypatch,
            SNOWFLAKE_ACCOUNT="acct",
            SNOWFLAKE_USER="user",
            SNOWFLAKE_PASSWORD="secret",
            SNOWFLAKE_OAUTH_REDIRECT_URI="http://127.0.0.1:9999",
        )
    assert adapter.oauth_redirect_uri is None
    assert "oauth_redirect_uri is ignored" in caplog.text


def test_from_options_browser_timeout_warns_outside_oauth_mode(monkeypatch, caplog):
    _WARNED_IGNORED_OPTIONS.clear()
    with caplog.at_level(logging.WARNING):
        adapter = _from_options(
            monkeypatch,
            SNOWFLAKE_ACCOUNT="acct",
            SNOWFLAKE_USER="user",
            SNOWFLAKE_AUTHENTICATOR="externalbrowser",
            SNOWFLAKE_EXTERNAL_BROWSER_TIMEOUT="90",
        )
    assert adapter.external_browser_timeout == 90
    assert "only bounds the OAuth callback wait" in caplog.text


def test_from_options_browser_timeout_warns_in_password_mode(monkeypatch, caplog):
    """In password mode the timeout warning names OAuth mode, not externalbrowser."""
    _WARNED_IGNORED_OPTIONS.clear()
    with caplog.at_level(logging.WARNING):
        _from_options(
            monkeypatch,
            SNOWFLAKE_ACCOUNT="acct",
            SNOWFLAKE_USER="user",
            SNOWFLAKE_PASSWORD="secret",
            SNOWFLAKE_EXTERNAL_BROWSER_TIMEOUT="90",
        )
    assert (
        "external_browser_timeout applies only to "
        "authenticator=oauth_authorization_code; it is ignored in password mode." in caplog.text
    )


def test_from_options_password_mode_ignores_an_invalid_redirect_uri(monkeypatch, caplog):
    _WARNED_IGNORED_OPTIONS.clear()
    env = {
        "SNOWFLAKE_ACCOUNT": "acct",
        "SNOWFLAKE_USER": "user",
        "SNOWFLAKE_PASSWORD": "secret",
        "SNOWFLAKE_OAUTH_REDIRECT_URI": "http://localhost:8080/",
    }
    with caplog.at_level(logging.WARNING):
        adapter = _from_options(monkeypatch, **env)
        again = _from_options(monkeypatch, **env)
    assert adapter.oauth_redirect_uri is None
    assert again.oauth_redirect_uri is None
    warnings = [
        record.getMessage()
        for record in caplog.records
        if "oauth_redirect_uri is ignored" in record.getMessage()
    ]
    assert len(warnings) == 1
    report = adapter.describe_connection()
    assert report is not None
    assert "oauth_redirect_uri" not in {entry.key for entry in report.entries}
    assert "oauth_redirect_uri" not in _connect_kwargs(monkeypatch, adapter)


def test_from_options_password_mode_ignores_an_invalid_browser_timeout(monkeypatch, caplog):
    _WARNED_IGNORED_OPTIONS.clear()
    env = {
        "SNOWFLAKE_ACCOUNT": "acct",
        "SNOWFLAKE_USER": "user",
        "SNOWFLAKE_PASSWORD": "secret",
        "SNOWFLAKE_EXTERNAL_BROWSER_TIMEOUT": "2m",
    }
    with caplog.at_level(logging.WARNING):
        adapter = _from_options(monkeypatch, **env)
        again = _from_options(monkeypatch, **env)
    assert adapter.external_browser_timeout is None
    assert again.external_browser_timeout is None
    warnings = [
        record.getMessage()
        for record in caplog.records
        if "external_browser_timeout applies only to" in record.getMessage()
    ]
    assert len(warnings) == 1
    report = adapter.describe_connection()
    assert report is not None
    assert "external_browser_timeout" not in {entry.key for entry in report.entries}
    assert "external_browser_timeout" not in _connect_kwargs(monkeypatch, adapter)


def test_browser_timeout_with_too_many_digits_is_mode_aware(monkeypatch, caplog):
    _WARNED_IGNORED_OPTIONS.clear()
    raw = "9" * 5000
    with caplog.at_level(logging.WARNING):
        adapter = _from_options(
            monkeypatch,
            SNOWFLAKE_ACCOUNT="acct",
            SNOWFLAKE_USER="user",
            SNOWFLAKE_PASSWORD="secret",
            SNOWFLAKE_EXTERNAL_BROWSER_TIMEOUT=raw,
        )
    assert adapter.external_browser_timeout is None
    with pytest.raises(SnowflakeAdapterError, match="external_browser_timeout"):
        _from_options(
            monkeypatch,
            SNOWFLAKE_ACCOUNT="acct",
            SNOWFLAKE_AUTHENTICATOR="oauth_authorization_code",
            SNOWFLAKE_EXTERNAL_BROWSER_TIMEOUT=raw,
        )


def test_from_options_externalbrowser_ignores_invalid_oauth_options(monkeypatch, caplog):
    _WARNED_IGNORED_OPTIONS.clear()
    with caplog.at_level(logging.WARNING):
        adapter = _from_options(
            monkeypatch,
            SNOWFLAKE_ACCOUNT="acct",
            SNOWFLAKE_USER="user",
            SNOWFLAKE_AUTHENTICATOR="externalbrowser",
            SNOWFLAKE_OAUTH_REDIRECT_URI="http://localhost:8080/",
            SNOWFLAKE_EXTERNAL_BROWSER_TIMEOUT="2m",
        )
    assert adapter.oauth_redirect_uri is None
    assert adapter.external_browser_timeout is None
    assert "oauth_redirect_uri is ignored" in caplog.text
    assert "only bounds the OAuth callback wait" in caplog.text
    report = adapter.describe_connection()
    assert report is not None
    assert not {"oauth_redirect_uri", "external_browser_timeout"} & {
        entry.key for entry in report.entries
    }
    kwargs = _connect_kwargs(monkeypatch, adapter)
    assert "oauth_redirect_uri" not in kwargs
    assert "external_browser_timeout" not in kwargs


@pytest.mark.parametrize(
    ("errno", "authenticator", "needle"),
    [
        (390100, "password", "SNOWFLAKE_PASSWORD"),
        (390100, "externalbrowser", "oauth_authorization_code"),
        (390100, "oauth_authorization_code", "integration is enabled"),
        (390123, "externalbrowser", "no SAML identity provider"),
        (390123, "oauth_authorization_code", "Snowflake OAuth sign-in failed (390123)"),
        (250008, "externalbrowser", "no browser could be opened"),
        (251016, "oauth_authorization_code", "SNOWFLAKE_EXTERNAL_BROWSER_TIMEOUT"),
        (251015, "oauth_authorization_code", "integration is enabled"),
        (251014, "oauth_authorization_code", "state changed"),
        (250006, "oauth_authorization_code", "did not return a usable token"),
        (250003, "oauth_authorization_code", "access-token request failed"),
        (251007, "oauth_authorization_code", "upgrade snowflake-connector-python to ≥ 3.16.0"),
        (251013, "oauth_authorization_code", "upgrade snowflake-connector-python to ≥ 3.16.0"),
        (251007, "externalbrowser", "the SSO URL from the identity provider is invalid"),
        (251013, "externalbrowser", "Snowflake connection failed: 251013: driver said no"),
        (251013, "password", "Snowflake connection failed: 251013: driver said no"),
        (250003, "externalbrowser", "Snowflake connection failed: 250003: driver said no"),
        (250001, "password", "Snowflake connection failed: 250001: driver said no"),
        (250001, "externalbrowser", "SNOWFLAKE_ACCOUNT"),
        (251011, "oauth_authorization_code", "connection timed out"),
        # OAuth-only codes in another mode, and browser codes in password
        # mode, keep the generic text: the mapping is gated on mode.
        (251016, "externalbrowser", "Snowflake connection failed: 251016: driver said no"),
        (251015, "externalbrowser", "Snowflake connection failed: 251015: driver said no"),
        (250006, "externalbrowser", "Snowflake connection failed: 250006: driver said no"),
        (250003, "password", "Snowflake connection failed: 250003: driver said no"),
        (250008, "password", "Snowflake connection failed: 250008: driver said no"),
        (251011, "password", "Snowflake connection failed: 251011: driver said no"),
    ],
)
def test_connect_error_mapping(monkeypatch, errno, authenticator, needle):
    def failing_connect(**kwargs):
        raise _driver_error("driver said no", errno)

    _fake_driver(monkeypatch, failing_connect)
    adapter = SnowflakeAdapter(
        table_name=TABLE, account="a", user="u", password="p", authenticator=authenticator
    )
    with pytest.raises(SnowflakeAdapterError) as caught:
        adapter._connect()
    assert needle in str(caught.value)


def test_upgrade_remap_keeps_connector_detail(monkeypatch):
    """251007/251013 remedies keep the connector's detail; the upgrade hint is OAuth-only."""

    def failing_connect(**kwargs):
        raise _driver_error("SSO says no", 251007)

    _fake_driver(monkeypatch, failing_connect)
    adapter = SnowflakeAdapter(
        table_name=TABLE, account="a", authenticator="oauth_authorization_code"
    )
    with pytest.raises(SnowflakeAdapterError) as caught:
        adapter._connect()
    assert "upgrade snowflake-connector-python to ≥ 3.16.0" in str(caught.value)
    assert "SSO says no" in str(caught.value)

    adapter = SnowflakeAdapter(
        table_name=TABLE, account="a", user="u", authenticator="externalbrowser"
    )
    with pytest.raises(SnowflakeAdapterError) as caught:
        adapter._connect()
    assert "the SSO URL from the identity provider is invalid" in str(caught.value)
    assert "SSO says no" in str(caught.value)
    assert "upgrade snowflake-connector-python" not in str(caught.value)


@pytest.mark.parametrize(
    ("authenticator", "needle"),
    [
        (
            "oauth_authorization_code",
            "the redirect port is in use; free it or choose another port in the redirect URI",
        ),
        ("password", "Snowflake connection failed: [Errno 98] Address already in use"),
    ],
)
def test_busy_redirect_port(monkeypatch, authenticator, needle):
    """A busy redirect port (EADDRINUSE, after the connector's retries) names the remedy."""

    def busy_connect(**kwargs):
        raise OSError(errno.EADDRINUSE, "Address already in use")

    _fake_driver(monkeypatch, busy_connect)
    adapter = SnowflakeAdapter(
        table_name=TABLE, account="a", user="u", password="p", authenticator=authenticator
    )
    with pytest.raises(SnowflakeAdapterError) as caught:
        adapter._connect()
    assert needle in str(caught.value)


def test_connect_error_mapping_uses_code_not_message(monkeypatch):
    """Same message text, different errnos: the code picks the remedy."""

    def failing_connect(**kwargs):
        raise _driver_error("identical driver text", 251016)

    _fake_driver(monkeypatch, failing_connect)
    adapter = SnowflakeAdapter(
        table_name=TABLE, account="a", authenticator="oauth_authorization_code"
    )
    with pytest.raises(SnowflakeAdapterError) as caught:
        adapter._connect()
    assert "timed out (251016)" in str(caught.value)


class _FailingCursor(_FakeCursor):
    """Cursor whose execute raises the configured driver error."""

    def __init__(self, exc):
        super().__init__()
        self._exc = exc

    def execute(self, sql, params=None):
        raise self._exc


class _FailingConnection(_FakeConnection):
    """Connection whose cursors fail at execute (a mid-query failure)."""

    def __init__(self, exc):
        super().__init__()
        self._exc = exc

    def cursor(self):
        return _FailingCursor(self._exc)


@pytest.mark.parametrize(
    ("errno", "template"),
    [
        (
            390100,
            "Snowflake authentication failed (390100): check SNOWFLAKE_USER and SNOWFLAKE_PASSWORD: {detail}",
        ),
        (
            2003,
            "Snowflake object not found or not authorized (002003): for ACCOUNT_USAGE views the role needs IMPORTED PRIVILEGES on the SNOWFLAKE database, or GOVERNANCE_VIEWER. The same error fires when the database, schema, or table itself is missing: {detail}",
        ),
        (
            630,
            "Snowflake statement timed out (000630): narrow the window or raise SNOWFLAKE_STATEMENT_TIMEOUT: {detail}",
        ),
        (604, "Snowflake statement canceled (000604): {detail}"),
        (250003, "Snowflake connection failed: {detail}"),
        (250001, "Snowflake connection failed: {detail}"),
        (251011, "Snowflake connection failed: {detail}"),
        (250008, "Snowflake connection failed: {detail}"),
        (251015, "Snowflake connection failed: {detail}"),
        (999999, "Snowflake connection failed: {detail}"),
    ],
)
def test_password_mode_connect_messages_byte_identical(monkeypatch, errno, template):
    """Password-mode connect text is exactly the pre-browser-sign-in text."""

    def failing_connect(**kwargs):
        raise _driver_error("driver said no", errno)

    _fake_driver(monkeypatch, failing_connect)
    adapter = SnowflakeAdapter(table_name=TABLE, account="a", user="u", password="p")
    with pytest.raises(SnowflakeAdapterError) as caught:
        adapter._connect()
    assert str(caught.value) == template.format(detail=f"{errno:06d}: driver said no")


@pytest.mark.parametrize(
    ("errno", "authenticator", "template"),
    [
        (250003, "password", "Snowflake query failed: {detail}"),
        (250001, "password", "Snowflake query failed: {detail}"),
        (251011, "password", "Snowflake query failed: {detail}"),
        (251015, "password", "Snowflake query failed: {detail}"),
        (250003, "oauth_authorization_code", "Snowflake query failed: {detail}"),
        (251015, "externalbrowser", "Snowflake query failed: {detail}"),
        (
            390100,
            "password",
            "Snowflake authentication failed (390100): check SNOWFLAKE_USER and SNOWFLAKE_PASSWORD: {detail}",
        ),
    ],
)
def test_query_errors_keep_base_text(errno, authenticator, template):
    """Mid-query errors use the base mapping in every mode: no browser remedies."""
    expected = template.format(detail=f"{errno:06d}: driver said no")
    adapter = SnowflakeAdapter(
        table_name=TABLE,
        connection=_FailingConnection(_driver_error("driver said no", errno)),
        account="a",
        user="u",
        password="p",
        authenticator=authenticator,
    )
    with pytest.raises(SnowflakeAdapterError) as caught:
        adapter.get_all_columns(FQN)
    assert str(caught.value) == expected


def test_password_mode_250003_query_keeps_old_text_real_error():
    """A real connector 250003 at query time in password mode keeps the old text."""
    pytest.importorskip("snowflake.connector")
    from snowflake.connector.errors import OperationalError

    err = OperationalError(
        "Failed to execute request", errno=250003, send_telemetry=False, done_format_msg=True
    )
    adapter = SnowflakeAdapter(
        table_name=TABLE,
        connection=_FailingConnection(err),
        account="a",
        user="u",
        password="p",
    )
    with pytest.raises(SnowflakeAdapterError) as caught:
        adapter.get_all_columns(FQN)
    assert str(caught.value) == "Snowflake query failed: Failed to execute request"


def test_oauth_251015_connect_real_error():
    """A real connector 251015 at connect in OAuth mode gets the OAuth remedy."""
    pytest.importorskip("snowflake.connector")
    from snowflake.connector.errors import OperationalError

    err = OperationalError(
        "OAuth callback returned an access_denied error",
        errno=251015,
        send_telemetry=False,
        done_format_msg=True,
    )
    adapter = SnowflakeAdapter(
        table_name=TABLE, account="a", authenticator="oauth_authorization_code"
    )
    message = adapter._driver_error_text(
        err, "connection", authenticator="oauth_authorization_code"
    )
    assert "Snowflake OAuth sign-in failed (251015)" in message
    assert "integration is enabled" in message


@pytest.mark.parametrize("raw", ["snowflake", "Snowflake", "SNOWFLAKE", " snowflake "])
def test_authenticator_snowflake_alias_is_password(monkeypatch, raw):
    """`snowflake` is the connector's own name for password auth: an alias, not a shim."""
    adapter = _from_options(
        monkeypatch,
        SNOWFLAKE_ACCOUNT="acct",
        SNOWFLAKE_USER="user",
        SNOWFLAKE_PASSWORD="secret",
        SNOWFLAKE_AUTHENTICATOR=raw,
    )
    assert adapter.authenticator == "password"


@pytest.mark.parametrize(
    "raw",
    [
        "SNOWFLAKE_JWT",
        "PROGRAMMATIC_ACCESS_TOKEN",
        "USERNAME_PASSWORD_MFA",
        "OAUTH_CLIENT_CREDENTIALS",
        "WORKLOAD_IDENTITY",
        "oauth",
    ],
)
def test_authenticator_unsupported_connector_values_fail_fast(monkeypatch, raw):
    with pytest.raises(SnowflakeAdapterError) as caught:
        _from_options(monkeypatch, SNOWFLAKE_ACCOUNT="acct", SNOWFLAKE_AUTHENTICATOR=raw)
    message = str(caught.value)
    assert raw in message
    assert "does not support" in message
    assert "password (or snowflake)" in message
    assert "shared with other Snowflake tools" in message


def test_external_browser_timeout_only_in_oauth_mode(monkeypatch):
    """The timeout is passed only for OAuth: other modes keep base kwargs."""
    kwargs = _connect_kwargs(
        monkeypatch,
        SnowflakeAdapter(
            table_name=TABLE,
            account="a",
            user="u",
            authenticator="externalbrowser",
            external_browser_timeout=90,
        ),
    )
    assert "external_browser_timeout" not in kwargs
    kwargs = _connect_kwargs(
        monkeypatch,
        SnowflakeAdapter(
            table_name=TABLE,
            account="a",
            user="u",
            password="p",
            external_browser_timeout=90,
        ),
    )
    assert "external_browser_timeout" not in kwargs


def test_stale_password_in_browser_mode_warns_once(monkeypatch, caplog):
    _WARNED_IGNORED_OPTIONS.clear()
    with caplog.at_level(logging.WARNING):
        _from_options(
            monkeypatch,
            SNOWFLAKE_ACCOUNT="acct",
            SNOWFLAKE_USER="user",
            SNOWFLAKE_PASSWORD="stale",
            SNOWFLAKE_AUTHENTICATOR="externalbrowser",
        )
        _from_options(
            monkeypatch,
            SNOWFLAKE_ACCOUNT="acct",
            SNOWFLAKE_USER="user",
            SNOWFLAKE_PASSWORD="stale",
            SNOWFLAKE_AUTHENTICATOR="externalbrowser",
        )
        _from_options(
            monkeypatch,
            SNOWFLAKE_ACCOUNT="acct",
            SNOWFLAKE_USER="user",
            SNOWFLAKE_PASSWORD="secret",
        )
    assert caplog.text.count("SNOWFLAKE_PASSWORD is set but ignored") == 1


@pytest.mark.parametrize("authenticator", ["externalbrowser", "oauth_authorization_code"])
def test_eof_error_maps_to_headless_message(monkeypatch, authenticator):
    """EOFError from the headless paste path: one message per run, then remembered."""
    calls = Counter()

    def headless_connect(**kwargs):
        calls["connect"] += 1
        raise EOFError

    _fake_driver(monkeypatch, headless_connect)
    adapter = SnowflakeAdapter(table_name=TABLE, account="a", user="u", authenticator=authenticator)
    with pytest.raises(SnowflakeAdapterError) as first:
        adapter._connect()
    assert (
        "browser sign-in needs a browser or an interactive terminal; "
        "for unattended runs use password mode with a token" in str(first.value)
    )
    with pytest.raises(SnowflakeAdapterError) as second:
        adapter._connect()
    assert str(second.value) == str(first.value)
    assert calls["connect"] == 1


def test_eof_error_in_password_mode_keeps_generic_text(monkeypatch):
    def raising_connect(**kwargs):
        raise EOFError

    _fake_driver(monkeypatch, raising_connect)
    adapter = SnowflakeAdapter(table_name=TABLE, account="a", user="u", password="p")
    with pytest.raises(SnowflakeAdapterError) as caught:
        adapter._connect()
    assert str(caught.value) == "Snowflake connection failed: "


def test_oauth_old_connector_fails_fast(monkeypatch):
    """An OAuth sign-in on a pre-3.16 connector fails before any browser prompt."""

    def old_connect(**kwargs):
        raise AssertionError("must not connect with an old connector")

    _fake_driver(monkeypatch, old_connect, version=(3, 0, 0, None))
    adapter = SnowflakeAdapter(
        table_name=TABLE, account="a", authenticator="oauth_authorization_code"
    )
    with pytest.raises(SnowflakeAdapterError) as caught:
        adapter._connect()
    assert "upgrade snowflake-connector-python to ≥ 3.16.0" in str(caught.value)


def test_oauth_minimum_connector_version_allowed(monkeypatch):
    kwargs = _connect_kwargs(
        monkeypatch,
        SnowflakeAdapter(table_name=TABLE, account="a", authenticator="oauth_authorization_code"),
        version=(3, 16, 0, None),
    )
    assert kwargs["authenticator"] == "OAUTH_AUTHORIZATION_CODE"


def test_password_mode_ignores_connector_version(monkeypatch):
    """Password users keep the extra's floor: no version gate."""
    _fake_driver(monkeypatch, lambda **kwargs: _FakeConnection(), version=(3, 0, 0, None))
    adapter = SnowflakeAdapter(table_name=TABLE, account="a", user="u", password="p")
    assert adapter._connect() is not None


def test_setup_failure_never_publishes_connection(monkeypatch):
    """Thread B waits while thread A is in setup; A's setup failure is remembered, not handed to B.

    B blocks until A's setup settles, then re-raises A's error: the
    failed connection is closed unpublished, and no second open
    happens.
    """
    entered = threading.Event()
    proceed = threading.Event()
    calls = Counter()
    created: list = []

    class _SetupCursor(_FakeCursor):
        def __init__(self, fail):
            super().__init__()
            self._fail = fail

        def execute(self, sql, params=None):
            if "STATEMENT_TIMEOUT" in sql:
                entered.set()
                if not proceed.wait(timeout=10):
                    raise TimeoutError("no proceed signal")
                if self._fail:
                    raise RuntimeError("setup failed")
            self.executed.append(sql)

    class _SetupConnection(_FakeConnection):
        def __init__(self, fail):
            super().__init__()
            self._fail = fail

        def cursor(self):
            return _SetupCursor(self._fail)

    def setup_connect(**kwargs):
        calls["connect"] += 1
        conn = _SetupConnection(fail=calls["connect"] == 1)
        created.append(conn)
        return conn

    _fake_driver(monkeypatch, setup_connect)
    adapter = SnowflakeAdapter(
        table_name=TABLE, account="a", user="u", password="p", statement_timeout=60
    )
    results: dict = {}

    def run_a():
        try:
            results["a"] = adapter._connect()
        except BaseException as exc:  # noqa: BLE001 - collected and asserted below
            results["a_error"] = exc

    def run_b():
        try:
            results["b"] = adapter._connect()
        except BaseException as exc:  # noqa: BLE001 - collected and asserted below
            results["b_error"] = exc

    thread_a = threading.Thread(target=run_a)
    thread_a.start()
    assert entered.wait(timeout=10)
    thread_b = threading.Thread(target=run_b)
    thread_b.start()
    time.sleep(0.2)
    # B must still be waiting: with publish-last the connection is not
    # visible before setup finishes, so B cannot return a half-set-up one.
    assert thread_b.is_alive()
    assert adapter._connection is None
    proceed.set()
    thread_a.join(timeout=10)
    thread_b.join(timeout=10)
    assert not thread_a.is_alive()
    assert not thread_b.is_alive()
    assert isinstance(results.get("a_error"), SnowflakeAdapterError)
    assert isinstance(results.get("b_error"), SnowflakeAdapterError)
    assert str(results["b_error"]) == str(results["a_error"])
    assert created[0].closed is True
    assert adapter._connection is None
    assert calls["connect"] == 1
    adapter.close()


def test_scrub_text_redacts_tokens_codes_and_redirect_queries():
    adapter = SnowflakeAdapter(table_name=TABLE, account="acct", user="u", password="p")
    scrubbed = adapter._scrub_text(
        "callback https://127.0.0.1/?code=SECRETCODE&state=SECRETSTATE "
        "token=SECRETTOKEN proof_key=SECRETKEY"
    )
    assert "SECRETCODE" not in scrubbed
    assert "SECRETSTATE" not in scrubbed
    assert "SECRETTOKEN" not in scrubbed
    assert "SECRETKEY" not in scrubbed
    assert "https://127.0.0.1/?<redacted>" in scrubbed


def test_scrub_text_keeps_quoted_sql_literal():
    adapter = SnowflakeAdapter(table_name=TABLE, account="acct", user="u", password="p")
    assert adapter._scrub_text("WHERE state = 'keep'") == "WHERE state = 'keep'"


def test_concurrent_connect_authenticates_once(monkeypatch):
    """Eight threads connecting at once: one connector call, one connection."""
    calls = Counter()
    proceed = threading.Event()
    conn = _FakeConnection()

    def slow_connect(**kwargs):
        # The first caller blocks here (the browser wait) while the
        # others pile up on the connect lock; none may connect again.
        if not proceed.wait(timeout=10):
            raise TimeoutError("no proceed signal")
        calls["connect"] += 1
        return conn

    _fake_driver(monkeypatch, slow_connect)
    adapter = SnowflakeAdapter(
        table_name=TABLE, account="a", user="u", authenticator="externalbrowser"
    )
    results: list = []
    errors: list = []

    def run():
        try:
            results.append(adapter._connect())
        except BaseException as exc:  # noqa: BLE001 - collected and asserted below
            errors.append(exc)

    threads = [threading.Thread(target=run) for _ in range(8)]
    for thread in threads:
        thread.start()
    time.sleep(0.5)
    proceed.set()
    for thread in threads:
        # Bounded join: a leaked connect lock must fail this test
        # within seconds instead of hanging the suite.
        thread.join(timeout=5)
        assert not thread.is_alive()
    assert not errors
    assert calls["connect"] == 1
    assert all(result is conn for result in results)


@pytest.mark.parametrize(
    ("authenticator", "errno", "needle"),
    [
        ("externalbrowser", 250008, "no browser could be opened"),
        ("oauth_authorization_code", 251015, "Snowflake OAuth sign-in failed (251015)"),
    ],
)
def test_browser_connect_failure_remembered(monkeypatch, authenticator, errno, needle):
    """A failed browser sign-in prompts once: later calls re-raise the same error."""
    calls = Counter()

    def failing_connect(**kwargs):
        calls["connect"] += 1
        raise _driver_error("browser sign-in failed", errno)

    _fake_driver(monkeypatch, failing_connect)
    adapter = SnowflakeAdapter(table_name=TABLE, account="a", user="u", authenticator=authenticator)
    with pytest.raises(SnowflakeAdapterError) as first:
        adapter._connect()
    with pytest.raises(SnowflakeAdapterError) as second:
        adapter._connect()
    assert str(second.value) == str(first.value)
    assert needle in str(second.value)
    assert calls["connect"] == 1


def test_password_connect_failure_is_remembered(monkeypatch):
    """Password mode remembers a failed login: later calls re-raise the same error."""
    calls = Counter()

    def failing_connect(**kwargs):
        calls["connect"] += 1
        raise _driver_error("unreachable", 250001)

    _fake_driver(monkeypatch, failing_connect)
    adapter = SnowflakeAdapter(table_name=TABLE, account="a", user="u", password="p")
    with pytest.raises(SnowflakeAdapterError) as first:
        adapter._connect()
    # Second call on a thread with a bounded join: a never-released
    # lock must fail this test within seconds instead of hanging it.
    outcome: dict = {}

    def retry():
        try:
            adapter._connect()
        except BaseException as exc:  # noqa: BLE001 - collected and asserted below
            outcome["error"] = exc

    thread = threading.Thread(target=retry)
    thread.start()
    thread.join(timeout=5)
    assert not thread.is_alive()
    assert isinstance(outcome.get("error"), SnowflakeAdapterError)
    assert str(outcome["error"]) == str(first.value)
    assert calls["connect"] == 1


def test_password_connect_failure_clears_on_close_and_new_scan(monkeypatch):
    """A remembered login failure clears on close() and on a new scan: both retry."""
    calls = Counter()

    def flaky_connect(**kwargs):
        calls["connect"] += 1
        if calls["connect"] == 1:
            raise _driver_error("unreachable", 250001)
        return _FakeConnection()

    _fake_driver(monkeypatch, flaky_connect)
    adapter = SnowflakeAdapter(table_name=TABLE, account="a", user="u", password="p")
    with pytest.raises(SnowflakeAdapterError):
        adapter._connect()
    assert calls["connect"] == 1
    adapter.close()
    adapter._connect()
    assert calls["connect"] == 2

    # A new scan context retries too.
    failing_calls = Counter()

    def failing_connect(**kwargs):
        failing_calls["connect"] += 1
        raise _driver_error("unreachable", 250001)

    _fake_driver(monkeypatch, failing_connect)
    adapter2 = SnowflakeAdapter(table_name=TABLE, account="a", user="u", password="p")
    with pytest.raises(SnowflakeAdapterError):
        adapter2._connect()
    adapter2.set_scan_context(
        ScanContext(
            tables=(FQN,),
            usage_window_days=30,
            min_age_days=30,
            lineage_enabled=True,
            now=_SCAN_NOW,
            today=_SCAN_TODAY,
        )
    )
    with pytest.raises(SnowflakeAdapterError):
        adapter2._connect()
    assert failing_calls["connect"] == 2


def test_password_connect_failure_remembered_across_tables(monkeypatch):
    """A password failure over 3 tables gives 1 connect and the same error."""
    calls = Counter()

    def failing_connect(**kwargs):
        calls["connect"] += 1
        raise _driver_error("unreachable", 250001)

    _fake_driver(monkeypatch, failing_connect)
    adapter = SnowflakeAdapter(table_name=TABLE, account="a", user="u", password="p")
    errors: list[str] = []
    for _ in range(3):
        with pytest.raises(SnowflakeAdapterError) as excinfo:
            adapter._connect()
        errors.append(str(excinfo.value))
    assert calls["connect"] == 1
    assert errors[0] == errors[1] == errors[2]


def test_factory_connect_failure_is_remembered_with_cursor_text(monkeypatch):
    """A failing factory over 3 tables gives 1 call, with the cursor-open text."""
    calls = Counter()

    def factory():
        calls["factory"] += 1
        raise RuntimeError("boom")

    adapter = SnowflakeAdapter(table_name=TABLE, connection_factory=factory)
    errors: list[str] = []
    for _ in range(3):
        with pytest.raises(SnowflakeAdapterError) as excinfo:
            adapter._connect()
        errors.append(str(excinfo.value))
    assert calls["factory"] == 1
    assert errors[0] == "Failed to open a Snowflake cursor: boom"
    assert errors[0] == errors[1] == errors[2]


class _InterruptAlterCursor(_FakeCursor):
    """A cursor raising KeyboardInterrupt on ALTER SESSION (setup paths)."""

    def execute(self, sql, params=None):
        if sql.startswith("ALTER SESSION"):
            raise KeyboardInterrupt("interrupted in setup")
        super().execute(sql, params)


class _InterruptAlterConnection(_FakeConnection):
    """A connection whose cursors raise KeyboardInterrupt on ALTER SESSION."""

    def cursor(self):
        self.cursor_obj = _InterruptAlterCursor()
        return self.cursor_obj


def test_keyboard_interrupt_during_alter_session_closes_and_retries(monkeypatch):
    """A KeyboardInterrupt during ALTER SESSION closes the local connection and is not sticky."""
    conns: list[_InterruptAlterConnection] = []

    def factory():
        conn = _InterruptAlterConnection()
        conns.append(conn)
        return conn

    adapter = SnowflakeAdapter(table_name=TABLE, connection_factory=factory, statement_timeout=60)
    with pytest.raises(KeyboardInterrupt, match="interrupted in setup"):
        adapter._connect()
    assert conns[0].closed is True
    assert adapter._connection is None
    # Not sticky: the next connect opens again.
    with pytest.raises(KeyboardInterrupt, match="interrupted in setup"):
        adapter._connect()
    assert len(conns) == 2


class _RetryCloseConnection(_FakeConnection):
    """A connection modelling connector 4.8.1: close(retry=True) sleeps 4 s."""

    def __init__(self):
        super().__init__()
        self.retry_arg = "unset"

    def close(self, retry=True):
        self.retry_arg = retry
        if retry:
            time.sleep(4)
        self.closed = True


class _SlowRetryCloseConnection(_RetryCloseConnection):
    """A connection whose close(retry=False) wedges until released."""

    def __init__(self):
        super().__init__()
        self.release_close = threading.Event()
        self.close_thread = None

    def close(self, retry=True):
        self.retry_arg = retry
        self.close_thread = threading.current_thread()
        # Wedged until the test lets it go, after the deadline has
        # passed; the bound only keeps a failing test from parking it.
        self.release_close.wait(timeout=30)
        self.closed = True


def test_close_uses_retry_false_and_returns_promptly(monkeypatch):
    """close() calls conn.close(retry=False): a 4 s retry loop is skipped."""
    conn = _RetryCloseConnection()
    adapter = SnowflakeAdapter(table_name=TABLE, connection_factory=lambda: conn)
    adapter._connect()
    started_at = time.monotonic()
    adapter.close()
    assert time.monotonic() - started_at < 1
    assert conn.retry_arg is False
    assert conn.closed is True


def test_slow_close_returns_within_deadline(monkeypatch):
    """A wedged connector close returns from adapter.close() in under 8 s."""
    conn = _SlowRetryCloseConnection()
    adapter = SnowflakeAdapter(table_name=TABLE, connection_factory=lambda: conn)
    adapter._connect()
    try:
        started_at = time.monotonic()
        adapter.close()
        assert time.monotonic() - started_at < 8
        assert adapter._connection is None
    finally:
        # The product abandons the close at its deadline; the test
        # owns stopping it.
        conn.release_close.set()
    assert conn.close_thread is not None
    conn.close_thread.join(timeout=10)
    assert not conn.close_thread.is_alive()
    assert conn.closed is True


def test_injected_connection_survives_close(monkeypatch):
    """An injected connection fetches, survives close(), and fetches again unclosed."""
    conn = _FakeConnection()
    adapter = SnowflakeAdapter(table_name=TABLE, connection=conn)
    assert adapter._fetch("SELECT 1") == []
    adapter.close()
    assert conn.closed is False
    assert adapter._fetch("SELECT 1") == []
    assert conn.closed is False


def test_close_clears_remembered_connect_failure(monkeypatch):
    calls = Counter()
    conn = _FakeConnection()

    def flaky_connect(**kwargs):
        calls["connect"] += 1
        if calls["connect"] == 1:
            raise _driver_error("OAuth callback returned an access_denied error", 251015)
        return conn

    _fake_driver(monkeypatch, flaky_connect)
    adapter = SnowflakeAdapter(
        table_name=TABLE, account="a", user="u", authenticator="oauth_authorization_code"
    )
    with pytest.raises(SnowflakeAdapterError):
        adapter._connect()
    assert calls["connect"] == 1
    adapter.close()
    # Retry on a thread with a bounded join: a never-released lock
    # must fail this test within seconds instead of hanging it.
    outcome: dict = {}

    def retry():
        try:
            outcome["conn"] = adapter._connect()
        except BaseException as exc:  # noqa: BLE001 - collected and asserted below
            outcome["error"] = exc

    thread = threading.Thread(target=retry)
    thread.start()
    thread.join(timeout=5)
    assert not thread.is_alive()
    assert outcome.get("conn") is conn
    assert calls["connect"] == 2


def test_keyboard_interrupt_during_connect_propagates(monkeypatch):
    """Ctrl-C in the browser wait is a KeyboardInterrupt, not an adapter error."""

    def interrupting_connect(**kwargs):
        raise KeyboardInterrupt

    _fake_driver(monkeypatch, interrupting_connect)
    adapter = SnowflakeAdapter(
        table_name=TABLE, account="a", user="u", authenticator="externalbrowser"
    )
    with pytest.raises(KeyboardInterrupt):
        adapter._connect()
    assert adapter._connection is None
    # The lock was released: a later connect can proceed. On a thread
    # with a bounded join, so a leaked lock fails fast instead of
    # hanging the suite.
    _fake_driver(monkeypatch, lambda **kwargs: _FakeConnection())
    outcome: dict = {}

    def retry():
        try:
            outcome["conn"] = adapter._connect()
        except BaseException as exc:  # noqa: BLE001 - collected and asserted below
            outcome["error"] = exc

    thread = threading.Thread(target=retry)
    thread.start()
    thread.join(timeout=5)
    assert not thread.is_alive()
    assert outcome.get("conn") is not None


def _happy_scenario():
    return {
        "tables": {
            KEY: {
                "type": "BASE TABLE",
                "columns": [["A", "TEXT"], ["B", "NUMBER"]],
                "created_days_ago": 400,
            }
        },
        "access_history": [
            {
                "days_ago": 5.0,
                "query_id": "q1",
                "base": [
                    {
                        "objectDomain": "TABLE",
                        "objectId": 7,
                        "objectName": FQN,
                        "columns": [{"columnName": "A", "columnId": 1}],
                    }
                ],
            }
        ],
        "dependencies": [],
        "views": {DB: []},
    }


def test_concurrent_cli_scan_authenticates_once(tmp_path, monkeypatch, cli_runner):
    """A concurrent CLI scan in a browser mode: exactly one connector connect."""
    calls = Counter()

    def counting_connect(**kwargs):
        calls["connect"] += 1
        return snowflake_semantic_fake.connect()

    _fake_driver(monkeypatch, counting_connect)
    monkeypatch.setattr(SnowflakeAdapter, "driver_available", classmethod(lambda cls: True))
    _set_env(
        monkeypatch,
        SNOWFLAKE_ACCOUNT="acct",
        SNOWFLAKE_USER="user",
        SNOWFLAKE_AUTHENTICATOR="externalbrowser",
        SNOWFLAKE_DATABASE=DB,
        SNOWFLAKE_SCHEMA=SCH,
    )
    scenario_path = tmp_path / "scenario.json"
    scenario_path.write_text(json.dumps(_happy_scenario()), encoding="utf-8")
    monkeypatch.setenv("FAKE_SF_SCENARIO", str(scenario_path))
    monkeypatch.delenv("FAKE_SF_SHOW_STRICT", raising=False)
    monkeypatch.chdir(tmp_path)
    config_path = tmp_path / "dataprune.yml"
    config_path.write_text(
        yaml.safe_dump({"adapter": {"type": "snowflake"}, "tables": [{"name": FQN}]}),
        encoding="utf-8",
    )
    result = cli_runner.invoke(
        cli,
        ["scan", "--no-notify", "--config", str(config_path), "--max-prune-fraction", "1.0"],
    )
    assert result.exit_code == 0, result.output
    assert calls["connect"] == 1


def test_denied_consent_prompts_once_across_three_tables(tmp_path, monkeypatch, cli_runner):
    """A 3-table scan with denied consent: one prompt, every table reports the failure."""
    calls = Counter()

    def denied_connect(**kwargs):
        calls["connect"] += 1
        raise _driver_error("OAuth callback returned an access_denied error", 251015)

    _fake_driver(monkeypatch, denied_connect)
    monkeypatch.setattr(SnowflakeAdapter, "driver_available", classmethod(lambda cls: True))
    _set_env(
        monkeypatch,
        SNOWFLAKE_ACCOUNT="acct",
        SNOWFLAKE_AUTHENTICATOR="oauth_authorization_code",
        SNOWFLAKE_DATABASE=DB,
        SNOWFLAKE_SCHEMA=SCH,
    )
    monkeypatch.chdir(tmp_path)
    config_path = tmp_path / "dataprune.yml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "adapter": {"type": "snowflake"},
                "tables": [
                    {"name": f"{DB}.{SCH}.FIRST_EVENTS"},
                    {"name": f"{DB}.{SCH}.SECOND_EVENTS"},
                    {"name": f"{DB}.{SCH}.THIRD_EVENTS"},
                ],
            }
        ),
        encoding="utf-8",
    )
    result = cli_runner.invoke(
        cli,
        ["scan", "--no-notify", "--config", str(config_path), "--max-prune-fraction", "1.0"],
    )
    assert calls["connect"] == 1
    # Each table reports the failure once in its own line (the CLI also
    # reprints all three in a final failed-tables summary).
    failed_lines = [
        line
        for line in (result.stdout + result.stderr).splitlines()
        if "Pipeline failed for table" in line
    ]
    assert len(failed_lines) == 3
    assert all("Snowflake OAuth sign-in failed (251015)" in line for line in failed_lines)
    assert result.exit_code == 1, result.output


@pytest.mark.parametrize(
    "setup_env",
    [
        {"SNOWFLAKE_STATEMENT_TIMEOUT": "60"},
        {"SNOWFLAKE_ROLE": "R"},
    ],
)
def test_setup_cursor_failure_signs_in_once_and_leaks_nothing(
    tmp_path, monkeypatch, cli_runner, setup_env
):
    """A connector error from cursor() during setup: 1 sign-in, 0 leaked connections.

    Both setup paths: the statement-timeout path and the secondary-roles
    path (role set, no timeout), where the setup guard is the only
    protection.
    """
    calls = Counter()
    created: list = []

    class _DyingConnection(_FakeConnection):
        def cursor(self):
            raise _ConnectorError("Connection is closed", 250002)

    def dying_connect(**kwargs):
        calls["connect"] += 1
        conn = _DyingConnection()
        created.append(conn)
        return conn

    _fake_driver(monkeypatch, dying_connect)
    monkeypatch.setattr(SnowflakeAdapter, "driver_available", classmethod(lambda cls: True))
    _set_env(
        monkeypatch,
        SNOWFLAKE_ACCOUNT="acct",
        SNOWFLAKE_AUTHENTICATOR="oauth_authorization_code",
        SNOWFLAKE_DATABASE=DB,
        SNOWFLAKE_SCHEMA=SCH,
        **setup_env,
    )
    monkeypatch.chdir(tmp_path)
    config_path = tmp_path / "dataprune.yml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "adapter": {"type": "snowflake"},
                "tables": [
                    {"name": f"{DB}.{SCH}.FIRST_EVENTS"},
                    {"name": f"{DB}.{SCH}.SECOND_EVENTS"},
                    {"name": f"{DB}.{SCH}.THIRD_EVENTS"},
                ],
            }
        ),
        encoding="utf-8",
    )
    result = cli_runner.invoke(
        cli,
        ["scan", "--no-notify", "--config", str(config_path), "--max-prune-fraction", "1.0"],
    )
    assert calls["connect"] == 1
    assert len(created) == 1
    assert created[0].closed is True
    failed_lines = [
        line
        for line in (result.stdout + result.stderr).splitlines()
        if "Pipeline failed for table" in line
    ]
    assert len(failed_lines) == 3
    assert all("Snowflake connection failed: 250002:" in line for line in failed_lines)
    assert result.exit_code == 1, result.output


def _spawn_reader(proc: subprocess.Popen) -> tuple[queue.Queue[bytes], threading.Thread]:
    lines: queue.Queue[bytes] = queue.Queue()

    def _read() -> None:
        assert proc.stdout is not None
        try:
            for line in proc.stdout:
                lines.put(line)
        finally:
            # The reader owns the pipe once it starts: closing it here
            # leaves no unclosed stream when the child is gone.
            proc.stdout.close()

    thread = threading.Thread(target=_read, daemon=True)
    thread.start()
    return lines, thread


def _wait_for_marker(
    lines: queue.Queue[bytes], marker: bytes, timeout: float
) -> tuple[list[bytes], bool]:
    out: list[bytes] = []
    deadline = time.monotonic() + timeout
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return out, False
        try:
            line = lines.get(timeout=remaining)
        except queue.Empty:
            return out, False
        out.append(line)
        if marker in line:
            return out, True


def _drain(lines: queue.Queue[bytes]) -> list[bytes]:
    out: list[bytes] = []
    while True:
        try:
            out.append(lines.get_nowait())
        except queue.Empty:
            return out


def _reset_sigint() -> None:
    """Reset SIGINT to its default disposition in the child (POSIX)."""
    signal.signal(signal.SIGINT, signal.SIG_DFL)


def test_ctrl_c_during_browser_wait_exits_130(tmp_path):
    """Ctrl-C while the connector waits for the browser: exit 130, no traceback.

    Drives the real entry point in a subprocess. The fake connector on
    PYTHONPATH blocks in the browser wait (timed slices, like the real
    connector's callback wait) instead of signing in.
    """
    plugin_dir = tmp_path / "plugin"
    snowflake_dir = plugin_dir / "snowflake"
    snowflake_dir.mkdir(parents=True)
    (snowflake_dir / "__init__.py").write_text("", encoding="utf-8")
    (snowflake_dir / "connector.py").write_text(
        "import os\n"
        "import time\n"
        "\n"
        "\n"
        "def connect(**kwargs):\n"
        "    os.write(1, b'BROWSER_AUTH_READY\\n')\n"
        "    # The browser wait: timed slices, so SIGINT raises promptly.\n"
        "    deadline = time.monotonic() + 60\n"
        "    while time.monotonic() < deadline:\n"
        "        time.sleep(0.05)\n"
        "    raise TimeoutError('browser wait expired')\n",
        encoding="utf-8",
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(plugin_dir), str(ROOT / "src"), str(ROOT)])
    env.pop("PYTHONWARNINGS", None)
    env["SNOWFLAKE_ACCOUNT"] = "acct"
    env["SNOWFLAKE_USER"] = "user"
    env["SNOWFLAKE_AUTHENTICATOR"] = "externalbrowser"
    env["SNOWFLAKE_DATABASE"] = DB
    env["SNOWFLAKE_SCHEMA"] = SCH
    env.pop("SNOWFLAKE_PASSWORD", None)
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "dataprune",
            "scan",
            "--adapter",
            "snowflake",
            "--table",
            "WIDE_EVENTS",
            "--no-notify",
            "--max-prune-fraction",
            "1.0",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        cwd=tmp_path,
        env=env,
        preexec_fn=_reset_sigint if os.name == "posix" else None,
    )
    lines, thread = _spawn_reader(proc)
    out, found = _wait_for_marker(lines, _MARKER, _READY_TIMEOUT)
    if not found:
        proc.kill()
        proc.wait(timeout=10)
        thread.join(timeout=10)
        out += _drain(lines)
        pytest.fail(
            "fake connector never entered the browser wait within "
            f"{_READY_TIMEOUT}s; output so far: {b''.join(out)!r}"
        )
    proc.send_signal(signal.SIGINT)
    try:
        proc.wait(timeout=_EXIT_TIMEOUT)
    except subprocess.TimeoutExpired:
        proc.kill()
        pytest.fail("child did not exit after SIGINT")
    thread.join(timeout=10)
    out += _drain(lines)
    assert proc.returncode == 130, b"".join(out)
    assert b"Traceback" not in b"".join(out)
