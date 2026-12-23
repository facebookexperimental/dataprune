# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Error types for the Snowflake adapter."""

from __future__ import annotations

import errno
import re

from dataprune.adapters.protocols import AdapterError


class SnowflakeAdapterError(AdapterError):
    """Snowflake is unreachable, misconfigured, or returned unusable data."""


class SnowflakeUsageUnavailableError(SnowflakeAdapterError):
    """Usage data could not be read; the scan must not proceed on guesses."""


# Connector ``authenticator`` values for the browser modes. Password
# mode passes no ``authenticator`` at all, so its connect kwargs stay
# exactly today's.
_CONNECTOR_AUTHENTICATORS = {
    "externalbrowser": "EXTERNALBROWSER",
    "oauth_authorization_code": "OAUTH_AUTHORIZATION_CODE",
}


# Credential-looking ``key=value`` pairs in driver text: authorization
# codes, tokens, CSRF state, proof keys, client secrets, passwords.
# Quoted values never match (the value class excludes quotes), so a SQL
# literal like ``state = 'x'`` passes through; an unquoted secret is
# redacted fail-closed.
_SECRET_KV_RE = re.compile(
    r"(?i)\b(code|access_token|refresh_token|id_token|token|state|proof_key|client_secret|password|authorization)\s*=\s*[^\s&\"']+",
)


_SNOWFLAKE_HOST_RE = re.compile(
    r"[A-Za-z0-9_.-]+\.snowflakecomputing\.(?:com|cn|mil)(?![A-Za-z0-9])",
    re.IGNORECASE,
)


# A URL's query string (redirect URLs carry the authorization code and
# state): keep the base URL, drop the query.
_URL_QUERY_RE = re.compile(r"(https?://[^\s\"']*?)\?[^\s\"']*")


class ErrorMixin:
    """Driver-error text mapping. Host attribute: account, scrubbed from driver text."""

    account: str | None

    def _scrub_text(self, text: str) -> str:
        """Redact the account host, bare account, and credentials from driver text.

        Console, warnings and run records all derive from raised
        messages, so scrubbing at the raise sites covers every sink.
        Besides the host and account, credential-looking ``key=value``
        pairs (authorization codes, tokens, state, proof keys, client
        secrets) and URL query strings (a redirect URL carries the
        authorization code and state) are redacted: no token, code, or
        redirect query string ever reaches a log or message.
        """
        redacted = _SNOWFLAKE_HOST_RE.sub("*.snowflakecomputing.com", text)
        redacted = _URL_QUERY_RE.sub(r"\1?<redacted>", redacted)
        redacted = _SECRET_KV_RE.sub(r"\1=<redacted>", redacted)
        account = self.account or ""
        if len(account) >= 4:
            redacted = re.sub(
                rf"\b{re.escape(account)}\b", "<account>", redacted, flags=re.IGNORECASE
            )
        return redacted

    def _driver_error_text(
        self, exc: Exception, what: str, authenticator: str | None = None
    ) -> str:
        """Fixed cause-and-remedy text for known driver errnos.

        Keyed on the error type/code (``errno``), the authenticator,
        and the phase, never on message text alone. The browser
        remedies apply only to connect-time errors in browser modes;
        everything else — password mode at any phase, and browser
        modes mid-query — keeps exactly the pre-browser-sign-in
        text, so the default path is byte-identical to base.
        Unknown errnos keep the generic shape; every message carries
        only scrubbed driver detail.
        """
        code = getattr(exc, "errno", None)
        try:
            code = int(code) if code is not None else None
        except (TypeError, ValueError):
            code = None
        detail = " ".join(self._scrub_text(str(exc)).split())
        browser_connect = what == "connection" and authenticator in _CONNECTOR_AUTHENTICATORS
        oauth_connect = browser_connect and authenticator == "oauth_authorization_code"
        # Headless or non-interactive: the connector's input() for the
        # pasted redirect URL raises EOFError with no message. Only at
        # browser connect; password mode keeps the generic text.
        if isinstance(exc, EOFError) and browser_connect:
            return (
                "Snowflake browser sign-in needs a browser or an interactive "
                "terminal; for unattended runs use password mode with a token."
            )
        reason = self._driver_error_auth(
            code, detail, browser_connect, oauth_connect, authenticator
        )
        if reason is not None:
            return reason
        if code == 2003:
            return (
                "Snowflake object not found or not authorized (002003): for "
                "ACCOUNT_USAGE views the role needs IMPORTED PRIVILEGES on the "
                "SNOWFLAKE database, or GOVERNANCE_VIEWER. The same error fires "
                f"when the database, schema, or table itself is missing: {detail}"
            )
        if code == 630:
            return (
                "Snowflake statement timed out (000630): narrow the window or "
                f"raise SNOWFLAKE_STATEMENT_TIMEOUT: {detail}"
            )
        if code == 604:
            return f"Snowflake statement canceled (000604): {detail}"
        reason = self._driver_error_browser(
            exc, code, detail, browser_connect, oauth_connect, authenticator
        )
        if reason is not None:
            return reason
        return f"Snowflake {what} failed: {detail}"

    def _driver_error_auth(
        self,
        code: int | None,
        detail: str,
        browser_connect: bool,
        oauth_connect: bool,
        authenticator: str | None,
    ) -> str | None:
        """390100 authentication failure text, or None for other codes."""
        if code != 390100:
            return None
        if browser_connect and authenticator == "externalbrowser":
            return (
                "Snowflake authentication failed (390100): check SNOWFLAKE_ACCOUNT "
                "and SNOWFLAKE_USER, and that the user exists in the account with "
                "the SAML identity provider configured for it. If the account has "
                "no SAML identity provider, use "
                f"authenticator=oauth_authorization_code instead: {detail}"
            )
        if oauth_connect:
            return (
                "Snowflake authentication failed (390100): check SNOWFLAKE_ACCOUNT, "
                "and that the user exists in the account. If the sign-in used an "
                "OAuth integration, check that the integration is enabled: "
                f"{detail}"
            )
        return (
            "Snowflake authentication failed (390100): check SNOWFLAKE_USER "
            f"and SNOWFLAKE_PASSWORD: {detail}"
        )

    def _driver_error_browser(
        self,
        exc: Exception,
        code: int | None,
        detail: str,
        browser_connect: bool,
        oauth_connect: bool,
        authenticator: str | None,
    ) -> str | None:
        """Browser sign-in failures, by connector errno (errorcode.py).

        The connector prints the sign-in URL itself and, with no
        browser, asks for the redirect URL to be pasted, so these
        remedies point at that flow rather than repeating the URL.
        All of them apply only at connect in a browser mode; the
        OAuth-only codes apply only in OAuth mode.
        """
        if not browser_connect:
            return None
        reason = self._driver_error_browser_port(exc, detail)
        if reason is not None:
            return reason
        reason = self._driver_error_browser_oauth(code, detail, oauth_connect)
        if reason is not None:
            return reason
        return self._driver_error_browser_common(code, detail, authenticator)

    def _driver_error_browser_port(self, exc: Exception, detail: str) -> str | None:
        """Busy redirect port after the connector's bind retries, or None."""
        # A busy redirect port, after the connector's bind retries:
        # a raw OSError, not a connector errno.
        if isinstance(exc, OSError) and exc.errno == errno.EADDRINUSE:
            return (
                "Snowflake browser sign-in failed: the redirect port is "
                "in use; free it or choose another port in the redirect "
                f"URI: {detail}"
            )
        return None

    def _driver_error_browser_oauth(
        self, code: int | None, detail: str, oauth_connect: bool
    ) -> str | None:
        """OAuth-only sign-in failures, or None."""
        if not oauth_connect:
            return None
        # 251007/251013 at browser connect: on a current connector
        # these are not age symptoms. In OAuth mode an old connector
        # reports them instead of signing in, so only there is the
        # upgrade hint given (the VERSION gate already catches old
        # connectors). The connector's detail is kept in both.
        if code in (251007, 251013):
            return (
                f"Snowflake OAuth sign-in failed ({code:06d}): the installed "
                "snowflake-connector-python is too old for the OAuth code "
                "flow with the built-in client: upgrade "
                f"snowflake-connector-python to ≥ 3.16.0: {detail}"
            )
        if code == 251016:
            return (
                "Snowflake OAuth sign-in timed out (251016): no OAuth callback "
                "arrived within the browser wait. Complete the browser sign-in "
                "faster, or raise SNOWFLAKE_EXTERNAL_BROWSER_TIMEOUT "
                f"(option external_browser_timeout): {detail}"
            )
        if code == 251015:
            return (
                "Snowflake OAuth sign-in failed (251015): the authorization server "
                "refused the request. Check that the OAuth integration is enabled "
                "(for the built-in local-application client, the account must "
                "allow OAuth for local applications) and that oauth_redirect_uri "
                "is an http://127.0.0.1[:port][/path] URL: "
                f"{detail}"
            )
        if code == 251014:
            return (
                "Snowflake OAuth sign-in failed (251014): the state changed during "
                "the OAuth flow. Retry the run, and do not reuse a stale redirect "
                f"URL from an earlier attempt: {detail}"
            )
        if code == 250006:
            return (
                "Snowflake OAuth sign-in failed (250006): the token request did "
                "not return a usable token. Retry the sign-in; if it keeps "
                "failing, check that the OAuth integration is enabled: "
                f"{detail}"
            )
        if code == 250003:
            return (
                "Snowflake OAuth sign-in failed (250003): the access-token request "
                "failed. Check the network path to the token endpoint and that "
                f"the OAuth integration is enabled: {detail}"
            )
        return None

    def _driver_error_browser_common(
        self, code: int | None, detail: str, authenticator: str | None
    ) -> str | None:
        """Browser sign-in failures shared across browser modes, or None."""
        if authenticator == "externalbrowser" and code == 251007:
            return (
                "Snowflake browser sign-in failed (251007): the SSO URL from "
                f"the identity provider is invalid: {detail}"
            )
        if code == 250008:
            return (
                "Snowflake browser sign-in failed (250008): no browser could be "
                "opened, and no redirect URL was pasted. Run on a machine with a "
                "browser, or open the sign-in URL the connector printed and paste "
                f"the URL you are redirected to: {detail}"
            )
        if code == 250001:
            return (
                "Snowflake connection failed (250001): could not reach the account. "
                "Check SNOWFLAKE_ACCOUNT (the account locator or "
                f"orgname-account_name): {detail}"
            )
        if code == 251011:
            return (
                "Snowflake connection timed out (251011): the account did not answer "
                f"in time. Check SNOWFLAKE_ACCOUNT and the network path: {detail}"
            )
        # Any other server-side auth-family code (390xxx): a generic
        # message carrying the code. The IdP hint is soft and only
        # for externalbrowser: a 390xxx refusal there may also be a
        # wrong user, role, or account.
        if code is not None and 390000 <= code < 391000:
            if authenticator == "externalbrowser":
                return (
                    f"Snowflake browser sign-in failed ({code:06d}): {detail} "
                    "If your account has no SAML identity provider configured, "
                    "use authenticator=oauth_authorization_code instead."
                )
            return f"Snowflake OAuth sign-in failed ({code:06d}): {detail}"
        return None
