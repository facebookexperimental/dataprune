# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Smoke: routed scans send real HTTP POSTs to local stand-ins for Slack webhooks.

The other notifier tests replace ``requests``; these do not, so the shipped SlackNotifier
posts over the wire. Covered: one routed message and a silent identical rescan, a
failing route that still lets the fallback deliver and exits 3 with URLs scrubbed, and a
rescan that resends only to the route that failed.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pytest
import yaml

from dataprune.adapters.duckdb_adapter import DuckDBAdapter
from dataprune.adapters.protocols import Known
from dataprune.cli.app import cli

pytest.importorskip("requests")


Webhook = tuple[str, list[dict[str, Any]]]


@pytest.fixture
def serve() -> Iterator[Callable[[int], Webhook]]:
    """Start local webhooks that record each POST and answer with the given status."""
    servers: list[HTTPServer] = []

    def start(status: int = 200) -> Webhook:
        posts: list[dict[str, Any]] = []

        class Hook(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                posts.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                self.send_response(status)
                self.end_headers()
                self.wfile.write(b"ok")

            def log_message(self, *args: Any) -> None:
                pass

        server = HTTPServer(("127.0.0.1", 0), Hook)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)
        return f"http://127.0.0.1:{server.server_port}/hook", posts

    yield start
    for server in servers:
        server.shutdown()
        server.server_close()


def _config(tmp_path: Path, monkeypatch, notification: dict[str, Any]) -> Path:
    """A store-backed DuckDB sample config whose platform team is renamed smoke-team."""
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    real_owner = DuckDBAdapter.resolve_owner

    def owner(self: DuckDBAdapter, table: str, column: str):
        found = real_owner(self, table, column)
        return Known("smoke-team") if found == Known("team-data-platform") else found

    monkeypatch.setattr(DuckDBAdapter, "resolve_owner", owner)
    config = tmp_path / "dataprune.yml"
    config.write_text(
        yaml.safe_dump(
            {
                "adapter": {"type": "duckdb"},
                "tables": [{"name": "synthetic_wide_table"}],
                "circuit_breaker": {"max_prune_fraction": 0.5},
                "store": {"path": str(tmp_path / "dataprune.db")},
                "notification": notification,
            }
        )
    )
    return config


def _route(env: str) -> dict[str, str]:
    return {"owner_team": "smoke-team", "type": "slack", "webhook_url_env": env}


def test_routed_scan_posts_once_and_an_identical_rescan_posts_nothing(
    tmp_path: Path, monkeypatch, serve, cli_runner
):
    url, posts = serve(200)
    monkeypatch.setenv("SMOKE_HOOK", url)
    config = _config(tmp_path, monkeypatch, {"routes": [_route("SMOKE_HOOK")]})

    first = cli_runner.invoke(cli, ["scan", "--config", str(config)])
    assert first.exit_code == 0, first.stdout + first.stderr
    assert len(posts) == 1, posts
    text = posts[0]["text"]
    assert "team `smoke-team`" in text
    assert "(smoke-team)" not in text, "a team-scoped message names the team once"
    assert "team-ads" not in text, "other teams' columns stay out of the routed message"
    assert "Sent notification for team smoke-team, status=200" in first.stdout

    second = cli_runner.invoke(cli, ["scan", "--config", str(config)])
    assert second.exit_code == 0, second.stdout + second.stderr
    assert len(posts) == 1, "an identical rescan sends nothing"
    assert "No new recommendations for table 'synthetic_wide_table'" in second.stdout


def test_a_failing_route_still_delivers_the_fallback_and_the_scan_exits_3(
    tmp_path: Path, monkeypatch, serve, cli_runner
):
    route_url, route_posts = serve(500)
    fallback_url, fallback_posts = serve(200)
    monkeypatch.setenv("ROUTE_HOOK", route_url)
    monkeypatch.setenv("FALLBACK_HOOK", fallback_url)
    config = _config(
        tmp_path,
        monkeypatch,
        {"type": "slack", "webhook_url_env": "FALLBACK_HOOK", "routes": [_route("ROUTE_HOOK")]},
    )

    result = cli_runner.invoke(cli, ["scan", "--config", str(config)])
    output = result.stdout + result.stderr
    assert result.exit_code == 3, output
    assert len(route_posts) == 1, "the failing route was attempted once"
    assert "team `smoke-team`" in route_posts[0]["text"]
    assert len(fallback_posts) == 1, "a failing route does not stop the fallback"
    fallback = fallback_posts[0]["text"]
    assert "No notification route for:" in fallback
    assert "team-ads" in fallback, "unrouted teams' columns reach the fallback"
    assert "smoke-team" not in fallback, "routed columns stay out of the fallback"
    assert "team 'smoke-team'" in output, "the failure names the route"
    assert route_url not in output and fallback_url not in output, "webhook URLs are scrubbed"


def test_a_rescan_after_a_failed_route_resends_only_to_that_route(
    tmp_path: Path, monkeypatch, serve, cli_runner
):
    down_url, _ = serve(500)
    route_url, route_posts = serve(200)
    fallback_url, fallback_posts = serve(200)
    monkeypatch.setenv("ROUTE_HOOK", down_url)
    monkeypatch.setenv("FALLBACK_HOOK", fallback_url)
    config = _config(
        tmp_path,
        monkeypatch,
        {"type": "slack", "webhook_url_env": "FALLBACK_HOOK", "routes": [_route("ROUTE_HOOK")]},
    )
    failed = cli_runner.invoke(cli, ["scan", "--config", str(config)])
    assert failed.exit_code == 3, failed.stdout + failed.stderr
    assert len(fallback_posts) == 1

    monkeypatch.setenv("ROUTE_HOOK", route_url)
    retry = cli_runner.invoke(cli, ["scan", "--config", str(config)])
    assert retry.exit_code == 0, retry.stdout + retry.stderr
    assert len(route_posts) == 1, "the failed route is sent again"
    assert "team `smoke-team`" in route_posts[0]["text"]
    assert len(fallback_posts) == 1, "the delivered fallback is not sent again"

    after = cli_runner.invoke(cli, ["scan", "--config", str(config)])
    assert after.exit_code == 0, after.stdout + after.stderr
    assert (len(route_posts), len(fallback_posts)) == (1, 1), "nothing is owed after delivery"
