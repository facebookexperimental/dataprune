# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""The generic exit helper prints one line on stderr and exits 1."""

from __future__ import annotations

import pytest

from dataprune.cli.output import exit_message


def test_default_message_goes_to_stderr_and_exits_1(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as excinfo:
        exit_message("refusing: bad input")
    assert excinfo.value.code == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "refusing: bad input" in captured.err


def test_explicit_stdout_channel(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as excinfo:
        exit_message("refusing: bad input", stderr=False)
    assert excinfo.value.code == 1
    captured = capsys.readouterr()
    assert "refusing: bad input" in captured.out
    assert captured.err == ""


def test_stderr_channel_leaves_stdout_empty(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as excinfo:
        exit_message("refusing: bad input", stderr=True)
    assert excinfo.value.code == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "refusing: bad input" in captured.err


def test_control_characters_print_literally(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        exit_message("bad\ninput")
    assert "bad\\ninput" in capsys.readouterr().err
