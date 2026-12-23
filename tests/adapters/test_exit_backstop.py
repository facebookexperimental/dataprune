# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""One process-wide exit backstop for adapter closes."""

import logging
import subprocess
import sys

import pytest

from dataprune.adapters import _accessors as accessors

_BACKSTOP_TABLES = (
    "_pending_exit_close",
    "_closed_adapters",
    "_failed_close_adapters",
    "_drain_attempted",
)


@pytest.fixture
def _isolated_backstop(monkeypatch):
    """Snapshot the backstop tables and hook flag; spy atexit.register.

    Tests start from empty tables with no hook registered, and the
    pre-test state is restored afterwards, so test order never
    matters. The spy records registrations without registering, so
    no test leaks a hook into the session exit.
    """
    import atexit as atexit_lib

    # Names missing on the base are skipped, so the count test runs
    # there and fails on its assertion instead of in setup.
    saved = {}
    for name in _BACKSTOP_TABLES:
        table = getattr(accessors, name, None)
        if table is not None:
            saved[name] = dict(table)
            table.clear()
    has_flag = hasattr(accessors, "_exit_backstop_hook_registered")
    saved_flag = getattr(accessors, "_exit_backstop_hook_registered", False)
    if has_flag:
        accessors._exit_backstop_hook_registered = False
    calls: list = []
    monkeypatch.setattr(atexit_lib, "register", lambda *args: calls.append(args))
    yield calls
    for name, table in saved.items():
        live = getattr(accessors, name)
        live.clear()
        live.update(table)
    if has_flag:
        accessors._exit_backstop_hook_registered = saved_flag


def _backstop_registrations(calls: list) -> list:
    """Registrations for the close backstop, ignoring unrelated hooks."""
    return [
        call
        for call in calls
        if getattr(call[0], "__name__", "")
        in {"drain_failed_closes", "_close_owned_at_exit", "_drain_exit_backstop"}
    ]


def test_build_adapter_registers_one_exit_hook(_isolated_backstop, monkeypatch) -> None:
    """N builds register at most one atexit hook for adapter closes."""
    from dataprune.adapters import ADAPTER_REGISTRY
    from dataprune.cli.app import build_adapter
    from dataprune.core.config import DataPruneConfig

    class _Closable:
        def __init__(self, table_name: str = "") -> None:
            self.table_name = table_name

        def close(self) -> None:
            pass

    monkeypatch.setitem(ADAPTER_REGISTRY, "closablefake", _Closable)
    cfg = DataPruneConfig(table="synthetic_wide_table")
    for _ in range(5):
        build_adapter(cfg, "closablefake", ())
    assert len(_backstop_registrations(_isolated_backstop)) == 1


def test_closed_slots_adapter_leaves_backstop(_isolated_backstop) -> None:
    """A close that returns releases the backstop hold; drains do not re-close."""

    from dataprune.adapters._accessors import (
        adapter_close,
        drain_failed_closes,
        register_exit_close,
    )

    calls: list[None] = []

    class _SlotsAdapter:
        __slots__ = ("x",)

        def close(self) -> None:
            calls.append(None)

    probe = _SlotsAdapter()
    register_exit_close(probe)
    assert id(probe) in accessors._pending_exit_close
    adapter_close(probe)
    assert id(probe) not in accessors._pending_exit_close
    drain_failed_closes()
    assert calls == [None]


def test_strong_pending_entries_are_bounded(_isolated_backstop, monkeypatch, caplog) -> None:
    """Past the bound the oldest strong entries leave unclosed, with a debug line."""
    from dataprune.adapters._accessors import register_exit_close

    monkeypatch.setattr(accessors, "_CLOSE_RETENTION_LIMIT", 5)
    caplog.set_level(logging.DEBUG, logger="dataprune.adapters._accessors")
    closed: list[int] = []

    class _SlotsAdapter:
        __slots__ = ("n",)

        def __init__(self, n: int) -> None:
            self.n = n

        def close(self) -> None:
            closed.append(self.n)

    adapters = [_SlotsAdapter(n) for n in range(8)]
    for adapter in adapters:
        register_exit_close(adapter)
    assert len(accessors._pending_exit_close) <= 5
    assert all(id(adapters[n]) not in accessors._pending_exit_close for n in range(3))
    assert all(id(adapters[n]) in accessors._pending_exit_close for n in range(3, 8))
    assert closed == []
    evicted = [
        record
        for record in caplog.records
        if record.levelno == logging.DEBUG and "not closed early" in record.getMessage()
    ]
    assert len(evicted) == 3


def test_collected_adapter_leaves_no_entry(_isolated_backstop) -> None:
    """A weakly held adapter that is collected leaves no pending entry."""
    import gc

    from dataprune.adapters._accessors import register_exit_close

    class _Adapter:
        def close(self) -> None:
            pass

    adapter = _Adapter()
    register_exit_close(adapter)
    assert len(accessors._pending_exit_close) == 1
    del adapter
    gc.collect()
    assert accessors._pending_exit_close == {}


def test_exit_hook_drains_pending_and_failed_once(_isolated_backstop, caplog) -> None:
    """The hook closes each pending adapter once and retries a failed close once."""

    from dataprune.adapters._accessors import adapter_close, register_exit_close

    pending_calls: list[None] = []

    class _Pending:
        def close(self) -> None:
            pending_calls.append(None)

    fail_calls: list[None] = []

    def _always_fail() -> None:
        fail_calls.append(None)
        raise RuntimeError("close failed")

    class _Failing:
        def close(self) -> None:
            _always_fail()

    pending = _Pending()
    register_exit_close(pending)
    failing = _Failing()
    with pytest.raises(RuntimeError, match="close failed"):
        adapter_close(failing)
    accessors._drain_exit_backstop()
    assert pending_calls == [None]
    assert fail_calls == [None, None]
    warnings = [
        record
        for record in caplog.records
        if record.getMessage() == "Failed to close adapter connection: close failed"
    ]
    assert len(warnings) == 1
    accessors._drain_exit_backstop()
    assert pending_calls == [None]
    assert fail_calls == [None, None]


def test_subprocess_exit_closes_each_once_with_one_hook(tmp_path) -> None:
    """A real interpreter exit closes 3 unclosed adapters once, with one hook."""
    import os
    from pathlib import Path

    import dataprune

    script = tmp_path / "exit_backstop_probe.py"
    script.write_text(
        "import atexit\n"
        "from dataprune.adapters._accessors import register_exit_close\n"
        "\n"
        "before = atexit._ncallbacks()\n"
        "\n"
        "\n"
        "class _Adapter:\n"
        "    def __init__(self, n):\n"
        "        self.n = n\n"
        "\n"
        "    def close(self):\n"
        '        print(f"closed-{self.n}", flush=True)\n'
        "\n"
        "\n"
        "held = [_Adapter(n) for n in range(3)]\n"
        "for adapter in held:\n"
        "    register_exit_close(adapter)\n"
        'print(f"callbacks={atexit._ncallbacks() - before}", flush=True)\n'
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(dataprune.__file__).resolve().parent.parent)
    proc = subprocess.run(
        [sys.executable, str(script)],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.count("closed-0") == 1
    assert proc.stdout.count("closed-1") == 1
    assert proc.stdout.count("closed-2") == 1
    assert "callbacks=1" in proc.stdout


@pytest.mark.parametrize("error", [KeyboardInterrupt(), SystemExit(3)])
def test_drain_close_candidates_close_all_past_interrupt(_isolated_backstop, error) -> None:
    """One interrupting close never stops the others; the first one still re-raises."""

    class _Adapter:
        def __init__(self, name, interrupt):
            self._name = name
            self._interrupt = interrupt

        def close(self):
            calls.append(self._name)
            if self._interrupt:
                raise error

    calls: list[str] = []
    first = _Adapter("first", False)
    middle = _Adapter("middle", True)
    last = _Adapter("last", False)
    with pytest.raises(type(error)) as excinfo:
        accessors._drain_close_candidates([first, middle, last])
    assert excinfo.value is error
    assert calls == ["first", "middle", "last"]


@pytest.mark.parametrize(
    ("statement", "name"),
    [
        ("raise KeyboardInterrupt()", "KeyboardInterrupt"),
        ("raise SystemExit(3)", "SystemExit: 3"),
    ],
    ids=["KeyboardInterrupt", "SystemExit"],
)
def test_subprocess_exit_closes_all_past_interrupt(tmp_path, statement, name) -> None:
    """A real exit closes every adapter past one interrupting close, then re-raises it."""
    import os
    from pathlib import Path

    import dataprune

    script = tmp_path / "exit_backstop_interrupt_probe.py"
    script.write_text(
        "from dataprune.adapters._accessors import register_exit_close\n"
        "\n"
        "\n"
        "class _Adapter:\n"
        "    def __init__(self, n, interrupt):\n"
        "        self.n = n\n"
        "        self.interrupt = interrupt\n"
        "\n"
        "    def close(self):\n"
        '        print(f"closed-{self.n}", flush=True)\n'
        "        if self.interrupt:\n"
        f"            {statement}\n"
        "\n"
        "\n"
        "held = [_Adapter(0, False), _Adapter(1, True), _Adapter(2, False)]\n"
        "for adapter in held:\n"
        "    register_exit_close(adapter)\n"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(dataprune.__file__).resolve().parent.parent)
    proc = subprocess.run(
        [sys.executable, str(script)],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.count("closed-0") == 1
    assert proc.stdout.count("closed-1") == 1
    assert proc.stdout.count("closed-2") == 1
    assert "Traceback (most recent call last):" in proc.stderr
    assert name in proc.stderr
