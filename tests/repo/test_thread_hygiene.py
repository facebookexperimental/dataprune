# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""The thread-hygiene fixture joins product threads and reports a leak.

The check runs as the root conftest's fixture, so the self-test loads
that conftest as a plugin in a fresh subprocess. One test leaves a
closed queue's worker finishing its last item: the worker records an
environment value the test set, which it can only still read when the
join happens before the environment is put back. The other leaves a
queue open, and the backstop reports it at teardown. A further run
covers a thread past ``Thread._delete``: it has left the registry but
keeps its frames while the interpreter runs its exit tail, so the
fixture waits for its frames to go, or reports it at the bound. A
last run freezes the clock the test sees: the bound still uses the
real one, so the wait ends on time.
"""

from __future__ import annotations

import os

import pytest
from helpers import TESTS_DIR

pytest_plugins = "pytester"

REPO_ROOT = TESTS_DIR.parent


def test_product_threads_are_joined_before_the_environment_is_put_back(
    pytester, monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """A finishing worker is joined in time; a leaked queue is reported."""
    probe = tmp_path / "probe.txt"
    monkeypatch.setenv("THREAD_PROBE_OUT", str(probe))
    pytester.makeconftest('pytest_plugins = "tests.conftest"\n')
    pytester.makepyfile(
        test_threads="""
        import os
        import threading
        from pathlib import Path

        from dataprune.adapters.prefetch import PrefetchQueue


        def test_finishing_worker(monkeypatch):
            monkeypatch.setenv("DATAPRUNE_THREAD_PROBE", "still-set")
            queue = PrefetchQueue(max_workers=2)
            started = threading.Event()

            def finish():
                started.set()
                # Still running when the test returns: only a teardown
                # join can let this read the test's own value.
                threading.Event().wait(0.5)
                Path(os.environ["THREAD_PROBE_OUT"]).write_text(
                    os.environ.get("DATAPRUNE_THREAD_PROBE", "gone"), encoding="utf-8"
                )
                return 1

            queue.submit("k", finish)
            assert started.wait(timeout=10)
            queue.close(wait=False)


        def test_leaked_queue():
            import tests.conftest as root_conftest

            # The bound only decides when the leak is named; a short
            # one keeps this self-test quick.
            root_conftest._PRODUCT_THREAD_JOIN_SECONDS = 0.5
            queue = PrefetchQueue(max_workers=2)
            queue.submit("k", lambda: 1)
            assert queue.get("k") == 1
        """
    )
    paths = os.pathsep.join(
        part
        for part in (
            str(REPO_ROOT / "src"),
            str(REPO_ROOT),
            str(TESTS_DIR),
            os.environ.get("PYTHONPATH", ""),
        )
        if part
    )
    monkeypatch.setenv("PYTHONPATH", paths)
    result = pytester.runpytest_subprocess("-q", "-p", "no:cacheprovider", "-n", "0")
    assert result.ret != 0
    outcomes = result.parseoutcomes()
    assert outcomes.get("passed", 0) == 2
    assert outcomes.get("errors", 0) >= 1
    assert "left product threads running: prefetch-" in result.stdout.str()
    assert probe.read_text(encoding="utf-8") == "still-set"


def test_exiting_thread_is_waited_for_after_it_leaves_the_registry(
    pytester, monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """A thread past ``Thread._delete`` is waited for, or reported at the bound."""
    probe = tmp_path / "probe.txt"
    monkeypatch.setenv("THREAD_PROBE_OUT", str(probe))
    pytester.makeconftest(
        'pytest_plugins = "tests.conftest"\n'
        "import threading\n"
        "release_tail = threading.Event()\n"
        "def pytest_runtest_setup(item):\n"
        "    release_tail.clear()\n"
        "def pytest_runtest_teardown(item):\n"
        "    if item.nodeid.endswith("
        '"test_tail_is_joined_before_the_environment_is_put_back"'
        "):\n"
        "        release_tail.set()\n"
    )
    pytester.makepyfile(
        test_threads="""
        import os
        import threading
        from pathlib import Path


        def test_tail_is_joined_before_the_environment_is_put_back(monkeypatch):
            import conftest as tmp_conftest

            entered = threading.Event()
            real_delete = threading.Thread._delete

            def delete_and_wait(self):
                real_delete(self)
                entered.set()
                tmp_conftest.release_tail.wait(timeout=10)
                Path(os.environ["THREAD_PROBE_OUT"]).write_text(
                    os.environ.get("DATAPRUNE_THREAD_PROBE", "gone"), encoding="utf-8"
                )

            monkeypatch.setattr(threading.Thread, "_delete", delete_and_wait)
            monkeypatch.setenv("DATAPRUNE_THREAD_PROBE", "still-set")
            thread = threading.Thread(target=lambda: None, daemon=True)
            thread.start()
            assert entered.wait(timeout=10)
            assert all(sibling is not thread for sibling in threading.enumerate())


        def test_tail_is_reported_at_the_bound(monkeypatch):
            import conftest as tmp_conftest
            import tests.conftest as root_conftest

            # The bound only decides when the stuck tail is named; a
            # short one keeps this self-test quick.
            root_conftest._PRODUCT_THREAD_JOIN_SECONDS = 0.5
            entered = threading.Event()
            real_delete = threading.Thread._delete

            def delete_and_wait(self):
                real_delete(self)
                entered.set()
                tmp_conftest.release_tail.wait(timeout=10)

            monkeypatch.setattr(threading.Thread, "_delete", delete_and_wait)
            thread = threading.Thread(target=lambda: None, daemon=True)
            thread.start()
            assert entered.wait(timeout=10)
            assert all(sibling is not thread for sibling in threading.enumerate())
        """
    )
    paths = os.pathsep.join(
        part
        for part in (
            str(REPO_ROOT / "src"),
            str(REPO_ROOT),
            str(TESTS_DIR),
            os.environ.get("PYTHONPATH", ""),
        )
        if part
    )
    monkeypatch.setenv("PYTHONPATH", paths)
    result = pytester.runpytest_subprocess("-q", "-p", "no:cacheprovider", "-n", "0")
    assert result.ret != 0
    outcomes = result.parseoutcomes()
    assert outcomes.get("passed", 0) == 2
    assert outcomes.get("errors", 0) == 1
    assert "left threads with Python frames running" in result.stdout.str()
    assert probe.read_text(encoding="utf-8") == "still-set"


def test_frozen_clock_still_bounds_the_exit_wait(
    pytester, monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """A frozen clock cannot wedge the exit wait: the bound uses the real one."""
    pytester.makeconftest('pytest_plugins = "tests.conftest"\n')
    pytester.makepyfile(
        test_threads="""
        import threading
        import time


        def test_parked_thread_under_a_frozen_clock(monkeypatch):
            import tests.conftest as root_conftest

            # The bound only decides when the stuck thread is named; a
            # short one keeps this self-test quick.
            root_conftest._PRODUCT_THREAD_JOIN_SECONDS = 0.5
            monkeypatch.setattr(time, "monotonic", lambda: 0.0)
            monkeypatch.setattr(time, "sleep", lambda seconds: None)
            parked = threading.Event()
            thread = threading.Thread(target=parked.wait, daemon=True)
            thread.start()
        """
    )
    paths = os.pathsep.join(
        part
        for part in (
            str(REPO_ROOT / "src"),
            str(REPO_ROOT),
            str(TESTS_DIR),
            os.environ.get("PYTHONPATH", ""),
        )
        if part
    )
    monkeypatch.setenv("PYTHONPATH", paths)
    result = pytester.runpytest_subprocess("-q", "-p", "no:cacheprovider", "-n", "0", timeout=120)
    assert result.ret != 0
    outcomes = result.parseoutcomes()
    assert outcomes.get("passed", 0) == 1
    assert outcomes.get("errors", 0) == 1
    assert "left threads with Python frames running" in result.stdout.str()
