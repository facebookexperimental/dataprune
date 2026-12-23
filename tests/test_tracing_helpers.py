# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Trace and profile helpers put the previous function back.

Coverage installs its own tracer in each test worker, so a helper
that cleared the function on exit would leave every later test in
that worker unrecorded. The previous function here stands in for
coverage's: it is restored exactly, on every exit.
"""

from __future__ import annotations

import sys
import threading

import pytest
from helpers import profiling, tracing

_CASES = [
    pytest.param(tracing, sys.gettrace, threading.gettrace, id="tracing"),
    pytest.param(profiling, sys.getprofile, threading.getprofile, id="profiling"),
]


def _function():
    def function(frame, event, arg):
        return None

    return function


@pytest.mark.parametrize("context,current,for_threads", _CASES)
def test_restores_the_previous_function(context, current, for_threads) -> None:
    previous, own = _function(), _function()
    with context(previous):
        assert current() is previous
        with context(own):
            assert current() is own
        assert current() is previous


@pytest.mark.parametrize("context,current,for_threads", _CASES)
def test_restores_the_previous_function_after_an_exception(context, current, for_threads) -> None:
    previous, own = _function(), _function()
    with context(previous):
        with pytest.raises(RuntimeError, match="inside"), context(own):
            raise RuntimeError("inside")
        assert current() is previous


@pytest.mark.parametrize("context,current,for_threads", _CASES)
def test_no_previous_function_stays_none(context, current, for_threads) -> None:
    own = _function()
    with context(None):
        assert current() is None
        with context(own):
            assert current() is own
        assert current() is None


@pytest.mark.parametrize("context,current,for_threads", _CASES)
def test_threads_started_inside_see_the_function(context, current, for_threads) -> None:
    previous = _function()
    seen: list[tuple[str, str, str]] = []

    def recording(frame, event, arg):
        seen.append((threading.current_thread().name, frame.f_code.co_name, event))

    def target() -> None:
        return None

    with context(previous, threads=True):
        assert current() is previous
        assert for_threads() is previous
        with context(recording, threads=True):
            thread = threading.Thread(target=target, name="recorded-child")
            thread.start()
            thread.join(timeout=10)
            assert not thread.is_alive()
        assert current() is previous
        assert for_threads() is previous
    assert ("recorded-child", "target", "call") in seen
