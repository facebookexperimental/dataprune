# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""--actor: the flag names the decision's actor.

Covers the flag beating DATAPRUNE_ACTOR (history shows the flag's
actor for approve, reject, reopen, hold add, hold remove and emit),
the hold subcommands inheriting the group's value, and a blank
flag refusing with exit 2.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from helpers import make_run_record, seed_run

from dataprune.cli.app import cli
from dataprune.core.recommendations import resolve_actor

TABLE = "t"
STORE = "dataprune.db"


def _seed(store_path: Path) -> None:
    record = make_run_record(
        ["col_approve", "col_reject", "col_reopen", "col_keepalive", "col_emit"],
        table=TABLE,
        adapter="duckdb",
        run_id="run1",
    )
    seed_run(store_path, record)


def _history(cli_runner, store_path: Path, column: str) -> str:
    result = cli_runner.invoke(
        cli, ["history", "--table", TABLE, "--column", column, "--store", str(store_path)]
    )
    assert result.exit_code == 0, result.stdout + result.stderr
    return result.stdout


def test_flag_beats_env_and_history_shows_flag_actor(
    tmp_path: Path, monkeypatch, cli_runner
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATAPRUNE_ACTOR", "env-person")
    store_path = tmp_path / STORE
    _seed(store_path)

    def decide(args: list[str]) -> None:
        result = cli_runner.invoke(cli, args)
        assert result.exit_code == 0, result.stdout + result.stderr

    decide(
        [
            "approve",
            "--table",
            TABLE,
            "--column",
            "col_approve",
            "--reason",
            "ok",
            "--store",
            str(store_path),
            "--actor",
            "flag-approve",
        ]
    )
    decide(
        [
            "reject",
            "--table",
            TABLE,
            "--column",
            "col_reject",
            "--reason",
            "no",
            "--store",
            str(store_path),
            "--actor",
            "flag-reject",
        ]
    )
    decide(
        [
            "reject",
            "--table",
            TABLE,
            "--column",
            "col_reopen",
            "--reason",
            "no",
            "--store",
            str(store_path),
            "--actor",
            "flag-setup",
        ]
    )
    decide(
        [
            "reopen",
            "--table",
            TABLE,
            "--column",
            "col_reopen",
            "--reason",
            "again",
            "--store",
            str(store_path),
            "--actor",
            "flag-reopen",
        ]
    )
    decide(
        [
            "approve",
            "--table",
            TABLE,
            "--column",
            "col_emit",
            "--reason",
            "ok",
            "--store",
            str(store_path),
            "--actor",
            "flag-approve",
        ]
    )
    decide(["emit", "--format", "ddl", "--store", str(store_path), "--actor", "flag-emit"])
    decide(
        [
            "hold",
            "add",
            "--table",
            TABLE,
            "--column",
            "col_keepalive",
            "--reason",
            "hold",
            "--store",
            str(store_path),
            "--actor",
            "flag-keepalive",
        ]
    )
    decide(
        [
            "hold",
            "remove",
            "--table",
            TABLE,
            "--column",
            "col_keepalive",
            "--store",
            str(store_path),
            "--reason",
            "done",
            "--actor",
            "flag-lift",
        ]
    )

    for column, flag_actor in (
        ("col_approve", "flag-approve"),
        ("col_reject", "flag-reject"),
        ("col_reopen", "flag-reopen"),
        ("col_keepalive", "flag-keepalive"),
        ("col_emit", "flag-emit"),
    ):
        shown = _history(cli_runner, store_path, column)
        assert flag_actor in shown
        assert "env-person" not in shown
    # The lift event carries the lifter.
    shown = _history(cli_runner, store_path, "col_keepalive")
    assert "flag-lift" in shown


def test_blank_actor_is_exit_2(tmp_path: Path, monkeypatch, cli_runner) -> None:
    monkeypatch.chdir(tmp_path)
    store_path = tmp_path / STORE
    _seed(store_path)
    for blank in ("", "   "):
        result = cli_runner.invoke(
            cli,
            [
                "approve",
                "--table",
                TABLE,
                "--column",
                "col_approve",
                "--reason",
                "ok",
                "--store",
                str(store_path),
                "--actor",
                blank,
            ],
        )
        assert result.exit_code == 2
        assert "--actor must not be blank" in result.stderr


def test_resolve_actor_precedence(monkeypatch) -> None:
    monkeypatch.setenv("DATAPRUNE_ACTOR", "env-person")
    assert resolve_actor("flag-person") == "flag-person"
    assert resolve_actor("  flag-person  ") == "flag-person"
    assert resolve_actor("") == "env-person"
    assert resolve_actor("   ") == "env-person"
    assert resolve_actor() == "env-person"
    monkeypatch.delenv("DATAPRUNE_ACTOR")
    # OS login or unknown; never empty.
    assert resolve_actor()


def test_resolve_actor_refuses_lone_surrogate_from_env(monkeypatch) -> None:
    from dataprune.core.recommendations import SurrogateActorError

    monkeypatch.setenv("DATAPRUNE_ACTOR", "bob\udcff")
    with pytest.raises(SurrogateActorError, match="actor"):
        resolve_actor()


def test_resolve_actor_refuses_lone_surrogate_explicit() -> None:
    from dataprune.core.recommendations import SurrogateActorError

    with pytest.raises(SurrogateActorError, match="actor"):
        resolve_actor("bob\udcff")


def test_reopen_surrogate_actor_refuses_cleanly(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """A reopen whose actor holds a lone surrogate refuses with one line, exit 1."""
    from outcomes import assert_refused

    monkeypatch.chdir(tmp_path)
    store_path = tmp_path / STORE
    _seed(store_path)
    result = cli_runner.invoke(
        cli,
        [
            "reopen",
            "--table",
            TABLE,
            "--column",
            "col_reopen",
            "--reason",
            "again",
            "--store",
            str(store_path),
            "--actor",
            "bad\ud800name",
        ],
    )
    assert_refused(result, message="lone surrogate")


def test_resolve_actor_unknown_when_login_fails(monkeypatch) -> None:
    import dataprune.core.recommendations as recs

    def _fail() -> str:
        raise OSError("no login")

    monkeypatch.delenv("DATAPRUNE_ACTOR", raising=False)
    monkeypatch.setattr(recs.getpass, "getuser", _fail)
    assert resolve_actor() == "unknown"


def test_resolve_actor_unknown_when_login_raises_key_error(monkeypatch) -> None:
    import dataprune.core.recommendations as recs

    def _fail() -> str:
        raise KeyError("no passwd entry")

    monkeypatch.delenv("DATAPRUNE_ACTOR", raising=False)
    monkeypatch.setattr(recs.getpass, "getuser", _fail)
    assert resolve_actor() == "unknown"


def test_resolve_actor_unknown_when_login_module_missing(monkeypatch) -> None:
    import dataprune.core.recommendations as recs

    def _fail() -> str:
        raise ImportError("No module named 'pwd'")

    monkeypatch.delenv("DATAPRUNE_ACTOR", raising=False)
    monkeypatch.setattr(recs.getpass, "getuser", _fail)
    assert resolve_actor() == "unknown"


def test_resolve_actor_propagates_unexpected_login_error(monkeypatch) -> None:
    import dataprune.core.recommendations as recs

    def _fail() -> str:
        raise RuntimeError("hostile login")

    monkeypatch.delenv("DATAPRUNE_ACTOR", raising=False)
    monkeypatch.setattr(recs.getpass, "getuser", _fail)
    with pytest.raises(RuntimeError, match="hostile login"):
        resolve_actor()


def test_surrogate_actor_error_is_a_typed_internal_error() -> None:
    """A surrogate actor is an internal error, never ValueError."""
    from dataprune.core.recommendations import SurrogateActorError
    from dataprune.errors import DataPruneError

    assert issubclass(SurrogateActorError, DataPruneError)
    assert not issubclass(SurrogateActorError, ValueError)
