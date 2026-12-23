# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Hold rekey refuses cleanly when the canonical hook raises or answers badly.

A hook raising an unexpected error, or answering with a
non-string, empty or blank name, must never reach the user
as a traceback or be read as "not this adapter": each
command exits naming the adapter and the cause, and writes
nothing.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from output_safety_harness import cli_captured
from strict_cli_runner import StrictCliRunner

from dataprune.adapters import ADAPTER_REGISTRY
from dataprune.cli.app import cli
from dataprune.core.tag_keys import TAG_FORMAT_MARKER, encode_tag_key

TAG = {"tag": "keep", "reason": "hold"}
ADAPTER = "raisecanon"


def _raising_adapter(error: BaseException):
    class _RaisingCanonical:
        @classmethod
        def canonical_table_offline(cls, table, options=None):
            raise error

    return _RaisingCanonical


def _malformed_adapter(answer):
    class _MalformedCanonical:
        @classmethod
        def canonical_table_offline(cls, table, options=None):
            return answer

    return _MalformedCanonical


def _seed_hold(store: Path) -> None:
    from store_harness import SqliteStore

    with SqliteStore(store) as db:
        db.propose(ADAPTER, "orders", "cold", schema_fingerprint="fp", run_id="run1")
        db.decide(ADAPTER, "orders", "cold", actor="u", action="keep_alive", reason="hold")


def _assert_clean_refusal(result, out: str, err: str, *, phrase: str) -> None:
    """A refusal: non-zero, no traceback, adapter and cause named."""
    text = out + err
    assert result.exit_code != 0, text
    assert result.exception is None or isinstance(result.exception, SystemExit), repr(
        result.exception
    )
    assert "Traceback" not in text
    assert ADAPTER in text
    assert phrase in text


@pytest.mark.parametrize("error", [RuntimeError("hook exploded"), KeyError("missing")])
@pytest.mark.parametrize("scoped", [True, False])
def test_rekey_refuses_cleanly_on_raising_canonical_hook(
    tmp_path: Path, monkeypatch, error: BaseException, scoped: bool
) -> None:
    """Rekey names the adapter and the cause, with and without --table, and writes nothing."""
    monkeypatch.setitem(ADAPTER_REGISTRY, ADAPTER, _raising_adapter(error))
    monkeypatch.chdir(tmp_path)
    neighbor = tmp_path / "neighbor.json"
    neighbor.write_text(
        json.dumps({TAG_FORMAT_MARKER: 2, encode_tag_key("orders", "cold"): [dict(TAG)]})
    )
    before = neighbor.read_bytes()
    store = tmp_path / "store.db"
    _seed_hold(store)
    args = [
        "hold",
        "rekey",
        "--adapter",
        ADAPTER,
        "--store",
        str(store),
    ]
    if scoped:
        args += ["--table", "orders"]
    rekeyed = StrictCliRunner().invoke(cli, args)
    out, err = cli_captured(rekeyed)
    assert rekeyed.exit_code != 0, out + err
    assert rekeyed.exception is None or isinstance(rekeyed.exception, SystemExit), repr(
        rekeyed.exception
    )
    assert "Traceback" not in out + err
    assert ADAPTER in out + err
    assert "hook exploded" in out + err or "missing" in out + err
    assert neighbor.read_bytes() == before


@pytest.mark.parametrize("answer", [None, 42, ""])
@pytest.mark.parametrize("scoped", [True, False])
def test_rekey_malformed_canonical_answer_refuses(
    tmp_path: Path, monkeypatch, answer, scoped: bool
) -> None:
    """Rekey refuses a malformed canonical answer, writing nothing."""
    monkeypatch.setitem(ADAPTER_REGISTRY, ADAPTER, _malformed_adapter(answer))
    monkeypatch.chdir(tmp_path)
    neighbor = tmp_path / "neighbor.json"
    neighbor.write_text(
        json.dumps({TAG_FORMAT_MARKER: 2, encode_tag_key("orders", "cold"): [dict(TAG)]})
    )
    before = neighbor.read_bytes()
    store = tmp_path / "store.db"
    _seed_hold(store)
    args = ["hold", "rekey", "--adapter", ADAPTER, "--store", str(store)]
    if scoped:
        args += ["--table", "orders"]
    result = StrictCliRunner().invoke(cli, args)
    out, err = cli_captured(result)
    _assert_clean_refusal(result, out, err, phrase="canonical_table_offline")
    assert neighbor.read_bytes() == before
