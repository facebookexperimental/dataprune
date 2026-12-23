# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""resolve_candidate_commit: best-effort VCS commit, never raises."""

from __future__ import annotations

import subprocess

import pytest

from dataprune.core.recommendations import resolve_candidate_commit


def _result(*, returncode=0, stdout=""):
    return subprocess.CompletedProcess(
        args=["git", "rev-parse", "HEAD"], returncode=returncode, stdout=stdout
    )


def test_resolve_candidate_commit_returns_head(monkeypatch) -> None:
    import dataprune.core.recommendations as recs

    monkeypatch.setattr(recs.subprocess, "run", lambda *args, **kwargs: _result(stdout="abc123\n"))
    assert resolve_candidate_commit() == "abc123"


def test_resolve_candidate_commit_none_on_nonzero_exit(monkeypatch) -> None:
    import dataprune.core.recommendations as recs

    monkeypatch.setattr(
        recs.subprocess, "run", lambda *args, **kwargs: _result(returncode=128, stdout="")
    )
    assert resolve_candidate_commit() is None


def test_resolve_candidate_commit_none_on_timeout(monkeypatch) -> None:
    import dataprune.core.recommendations as recs

    def _timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired(cmd="git", timeout=10)

    monkeypatch.setattr(recs.subprocess, "run", _timeout)
    assert resolve_candidate_commit() is None


def test_resolve_candidate_commit_none_when_git_missing(monkeypatch) -> None:
    import dataprune.core.recommendations as recs

    def _missing(*args, **kwargs):
        raise OSError("no git")

    monkeypatch.setattr(recs.subprocess, "run", _missing)
    assert resolve_candidate_commit() is None


def test_resolve_candidate_commit_none_on_undecodable_output(monkeypatch) -> None:
    import dataprune.core.recommendations as recs

    def _undecodable(*args, **kwargs):
        raise UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid start byte")

    monkeypatch.setattr(recs.subprocess, "run", _undecodable)
    assert resolve_candidate_commit() is None


def test_resolve_candidate_commit_propagates_unexpected_error(monkeypatch) -> None:
    import dataprune.core.recommendations as recs

    def _boom(*args, **kwargs):
        raise RuntimeError("hostile subprocess")

    monkeypatch.setattr(recs.subprocess, "run", _boom)
    with pytest.raises(RuntimeError, match="hostile subprocess"):
        resolve_candidate_commit()
