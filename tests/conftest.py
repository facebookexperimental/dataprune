# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Pytest fixtures for DataPrune — DuckDB synthetic 500-column schema."""

from __future__ import annotations

import inspect
import ipaddress
import os
import re
import signal
import socket
import sys
import threading
import time
import traceback
import weakref
from collections.abc import Callable, Iterable
from datetime import UTC
from pathlib import Path
from typing import Any

import pytest

import dataprune
import dataprune.cli.app
import dataprune.cli.output
from dataprune.adapters import ADAPTER_REGISTRY
from dataprune.adapters import discovery as discovery_mod
from dataprune.adapters import protocols as protocols_mod
from dataprune.adapters.discovery import _SEEN_ENTRY_POINTS, REJECTED_ENTRY_POINTS
from dataprune.adapters.duckdb_adapter import DuckDBAdapter
from dataprune.core.config import DataPruneConfig
from dataprune.core.models import ColumnMetadata

try:
    from strict_cli_runner import StrictCliRunner
except ImportError:
    # Loaded as the tests.conftest plugin, the plain test-module
    # path is absent; the package path resolves through the root.
    from tests.strict_cli_runner import StrictCliRunner

# The suite runs against this checkout's src/ tree, never an installed
# dataprune (a stale site-packages copy would pass vacuously here and
# fail in child processes). Fail loudly if the import resolved elsewhere.
# Conftest also loads as a plugin (tests.conftest), where helpers is not
# importable, so it computes the root from its own file.
_ROOT = Path(__file__).resolve().parent.parent
assert (Path(dataprune.__file__).resolve()).is_relative_to(_ROOT / "src"), (
    f"dataprune resolves to {dataprune.__file__}, not {_ROOT / 'src'}"
)

# The thread-hygiene fixture tears down before the test's patches
# are undone, so its deadlines and sleeps cannot use the test's
# possibly frozen `time` module: these are bound once, at import.
_real_monotonic = time.monotonic
_real_sleep = time.sleep


def pytest_collection_modifyitems(items):
    """Skip ``requires_nonroot`` tests as root, where mode bits do not bite.

    Root bypasses file permission bits, so a test that makes a path
    unreadable, unwritable or unsearchable cannot set up its fault
    there. The marker says so once, on the test (or on the one
    parameter that needs it), instead of each test checking the
    effective user itself. A platform without ``os.geteuid`` has no
    root in this sense, so nothing skips there.
    """
    geteuid = getattr(os, "geteuid", None)
    if geteuid is None or geteuid() != 0:
        return
    skip = pytest.mark.skip(reason="requires a non-root user: root bypasses permission bits")
    for item in items:
        if item.get_closest_marker("requires_nonroot") is not None:
            item.add_marker(skip)


@pytest.fixture(scope="session", autouse=True)
def _child_processes_find_src_layout():
    """Child processes (subprocess CLI runs) inherit PYTHONPATH=src.

    `python -m dataprune` in a child finds the package under src/ only
    through PYTHONPATH: the child's cwd (often a tmp dir) does not
    provide it. Tests that build their own child env keep prepending
    src themselves.
    """
    src = str(_ROOT / "src")
    parts = os.environ.get("PYTHONPATH", "").split(os.pathsep)
    if src not in parts:
        os.environ["PYTHONPATH"] = os.pathsep.join([src, *[p for p in parts if p]])
    yield


@pytest.fixture(scope="session", autouse=True)
def _discovery_skips_installed_notifier_plugins():
    """Notifier discovery sees only the plugins a test installs, never the environment's.

    The notifier tests expect the built-ins plus their own plugins, so a checkout with a
    plugin package installed runs them as CI does. A plugin's own tests register it
    themselves.
    """
    from dataprune.notifiers import discovery

    real = discovery.entry_points
    installed = {(ep.name, ep.value) for ep in real(group=discovery.ENTRY_POINT_GROUP)}

    def without_installed(group: str) -> list[Any]:
        return [ep for ep in real(group=group) if (ep.name, ep.value) not in installed]

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(discovery, "entry_points", without_installed)
        yield


# Environment variables the product reads (docs/environment.md).
# Tests must never see the runner's environment: a contributor who
# exports DATAPRUNE_STORE as the docs suggest would otherwise pollute
# their real audit trail just by running the tests. Prefixes cover
# every current and future variable under them; the explicit list
# covers the remaining documented variables outside those prefixes.
_HERMETIC_ENV_PREFIXES = ("DATAPRUNE_", "SNOWFLAKE_", "DATABRICKS_")
_HERMETIC_ENV_VARS = (
    "SSH_CONNECTION",
    "SSH_TTY",
    "DISPLAY",
    "WAYLAND_DISPLAY",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "NO_PROXY",
    "http_proxy",
    "https_proxy",
    "no_proxy",
    "REQUESTS_CA_BUNDLE",
    "CURL_CA_BUNDLE",
    "CI",
    "CONTINUOUS_INTEGRATION",
    "GITHUB_ACTIONS",
    "GITLAB_CI",
    "CIRCLECI",
    "BUILDKITE",
    "TEAMCITY_VERSION",
    "JENKINS_URL",
)


def _apply_hermetic_environment(tmp_path: Path) -> pytest.MonkeyPatch:
    """Clean environment, throwaway HOME and cwd, as a patch the caller undoes.

    Deletes every documented product variable the runner may have
    exported, and points HOME at a fresh tmp dir so no test reads
    or writes the runner's real home (config files, profiles).
    The working directory moves to the same tmp dir (HOME stays a
    separate subdir): CLI commands auto-load ``./dataprune.yml``
    and default store and keep-alive paths from the cwd, so a
    test running in the invocation directory could read a
    contributor's real config and record events in their real
    store. Tests that exercise cwd-relative behaviour set up
    their own files in the tmp dir; tests that read repo files
    anchor them to the repo root explicitly.
    """
    patch = pytest.MonkeyPatch()
    for name in list(os.environ):
        if name.startswith(_HERMETIC_ENV_PREFIXES) or name in _HERMETIC_ENV_VARS:
            patch.delenv(name, raising=False)
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    patch.setenv("HOME", str(home))
    patch.chdir(tmp_path)
    return patch


# (working directory at test start, the test's tmp dir), for the
# teardown hook below.
_WORKING_DIRECTORY: pytest.StashKey[tuple[Path, Path]] = pytest.StashKey()


@pytest.fixture(autouse=True)
def _hermetic_environment(tmp_path: Path, request: pytest.FixtureRequest):
    """Tests run with a clean environment, throwaway HOME, and tmp cwd.

    Tests that need a variable set it themselves, in the test body,
    which runs after this fixture and wins. The fixture owns its
    own patch: a test calling `monkeypatch.undo()` undoes only the
    test's own changes, never this fixture's deletions, the HOME
    redirect, or the cwd move.

    Undoing that patch cannot be the last cwd move, so the fixture
    records where the test started and a teardown hook restores it:
    fixture teardown order can put the test's ``monkeypatch`` after
    this fixture, and a test that calls ``monkeypatch.chdir``
    records this fixture's tmp dir as the directory to restore.
    """
    request.node.stash[_WORKING_DIRECTORY] = (Path.cwd(), tmp_path.resolve())
    patch = _apply_hermetic_environment(tmp_path)
    yield
    patch.undo()


def _restore_working_directory(nodeid: str, start: Path, tmp_path: Path) -> None:
    """Return to ``start`` after a test, failing on a leaked cwd.

    The tmp dir is the one residue the hermetic fixture owns (the
    test's ``monkeypatch`` restores it, as the fixture docstring
    explains); any other directory, or a deleted one, is a test
    leaving the worker somewhere later tests never asked for.
    The start directory is restored either way, so one leak
    cannot change what the rest of the session sees.
    """
    try:
        left: Path | None = Path.cwd()
    except OSError:
        left = None
    os.chdir(start)
    assert left in (start, tmp_path), f"{nodeid} left the working directory at {left}, not {start}"


@pytest.hookimpl(wrapper=True)
def pytest_runtest_teardown(item: pytest.Item, nextitem: pytest.Item | None):
    """Restore the working directory last, after every fixture."""
    yield
    recorded = item.stash.get(_WORKING_DIRECTORY, None)
    if recorded is not None:
        _restore_working_directory(item.nodeid, *recorded)


@pytest.fixture(autouse=True)
def _restore_sigint_handler():
    """A test must not leave the SIGINT handler changed.

    CLI ``main()`` resets SIGINT to ``SIG_DFL`` after a Ctrl-C, so a
    test driving ``main()`` through an interrupt leaves the worker
    with a handler that kills the process on the next self-interrupt
    instead of raising ``KeyboardInterrupt``. Save and restore the
    handler around each test.
    """
    previous = signal.getsignal(signal.SIGINT)
    yield
    signal.signal(signal.SIGINT, previous)


@pytest.fixture(autouse=True)
def _no_console_wrap(monkeypatch: pytest.MonkeyPatch):
    """CLI tests assert on logical lines: Rich must not wrap or fold output.

    Wrapping depends on terminal width and path length, so width-sensitive
    asserts flake. Tests that deliberately pin wrapping (e.g. COLUMNS=80)
    override this with their own monkeypatch calls, which run later.
    """
    monkeypatch.setattr(dataprune.cli.output.console, "soft_wrap", True)
    monkeypatch.setenv("COLUMNS", "10000")


@pytest.fixture(autouse=True)
def _restore_adapter_registry_state():
    """Discovery during a test must not leak registry state.

    A CLI scan registers discovered entry points into the global
    ADAPTER_REGISTRY, records warned rejections in _SEEN_ENTRY_POINTS,
    and records rejections in REJECTED_ENTRY_POINTS. Without this, a
    test that triggers discovery of a plugin named like a built-in
    leaves that entry behind and a later test comparing the registry
    against pyproject entry points fails — an order dependence that
    only bites under a reordering scheduler. Snapshot and restore
    those pieces per test. The loaded-entry-points cache starts cold
    in each test and is restored after it: an installed plugin
    discovered at collection must not hide the entry points a test
    substitutes, and a substituted set must not reach a later test.
    """
    # Built-ins register lazily: snapshot after the first lookup, so
    # the snapshot always holds them and restoring it never empties
    # the registry for a later test. The primed flag goes with the
    # snapshot: restoring the registry without it would let the next
    # read resurrect a built-in a test deliberately deleted.
    from dataprune.adapters import _ensure_builtins_registered

    _ensure_builtins_registered()
    registry_snapshot = dict(ADAPTER_REGISTRY)
    primed_snapshot = ADAPTER_REGISTRY._primed
    seen_snapshot = set(_SEEN_ENTRY_POINTS)
    rejected_snapshot = dict(REJECTED_ENTRY_POINTS)
    loaded_snapshot = discovery_mod._LOADED_ENTRY_POINTS
    discovery_mod._LOADED_ENTRY_POINTS = None
    yield
    ADAPTER_REGISTRY.clear()
    ADAPTER_REGISTRY.update(registry_snapshot)
    ADAPTER_REGISTRY._primed = primed_snapshot
    _SEEN_ENTRY_POINTS.clear()
    _SEEN_ENTRY_POINTS.update(seen_snapshot)
    REJECTED_ENTRY_POINTS.clear()
    REJECTED_ENTRY_POINTS.update(rejected_snapshot)
    discovery_mod._LOADED_ENTRY_POINTS = loaded_snapshot


@pytest.fixture(autouse=True)
def _adapter_class_dicts_unchanged(request):
    """A test must not leave an adapter class changed.

    A leaked class change (an attribute a patch failed to restore)
    changes what later tests in the same worker see the class
    provide. Snapshot the adapter classes' ``__dict__`` keys before
    the test and fail, naming the test, when any differ afterwards.
    """
    snapshots = {cls: set(cls.__dict__) for cls in ADAPTER_REGISTRY.values()}
    yield
    changed = []
    for cls, before in snapshots.items():
        after = set(cls.__dict__)
        if after != before:
            changed.append(
                f"{cls.__name__}: added={sorted(after - before)} removed={sorted(before - after)}"
            )
    assert not changed, f"{request.node.nodeid} left adapter class state changed: " + "; ".join(
        changed
    )


def _protocol_abc_snapshots() -> dict[str, tuple[frozenset[type], ...]] | None:
    """ABC cache contents per runtime protocol, or None without the dump.

    Each entry holds the live classes in the registry, the positive
    cache, and the negative cache, resolved through their weak
    references. Holding the classes keeps them alive for the test, so
    a check that populates a cache still shows up afterwards. The
    stdlib dump is the only read path: the cache contents live on the
    interpreter's per-class data, not on the class.
    """
    try:
        import _abc

        dump = _abc._get_dump
    except (ImportError, AttributeError):
        return None
    snapshots: dict[str, tuple[frozenset[type], ...]] = {}
    for name, obj in vars(protocols_mod).items():
        if (
            name in protocols_mod.__all__
            and isinstance(obj, type)
            and getattr(obj, "_is_runtime_protocol", False)
        ):
            dumped = _dump_protocol_caches(obj, dump)
            if dumped is not None:
                snapshots[name] = dumped
    return snapshots


def _dump_protocol_caches(
    protocol: type, dump: Callable[[type], tuple[Any, ...]]
) -> tuple[frozenset[type], ...] | None:
    """Cache groups of ``protocol``, or None when the dump fails.

    A broken protocol must not break the suite: the backstop reads
    the interpreter's dump, and a protocol that cannot dump is
    skipped instead of failing every test.
    """
    try:
        registry, cache, negative, _version = dump(protocol)
    except Exception:  # noqa: BLE001 - see docstring
        return None
    return tuple(_live_cache_entries(group) for group in (registry, cache, negative))


def _live_cache_entries(group: Iterable[Any]) -> frozenset[type]:
    """Live classes in one ABC cache group, dropping dead weak references."""
    live: set[type] = set()
    for entry in group:
        cls = entry() if isinstance(entry, weakref.ReferenceType) else entry
        if cls is not None:
            live.add(cls)
    return frozenset(live)


@pytest.fixture(autouse=True)
def _protocol_abc_caches_unchanged(request):
    """A test must not leave a raw protocol check behind.

    A raw ``isinstance`` against a runtime protocol populates that
    protocol's ABC cache, which keeps a class marked as a provider
    after its method is gone. Snapshot the caches before the test and
    fail, naming the test, when any entry appears or disappears
    afterwards. A test that deliberately exercises the stdlib check
    clears the caches before it returns, so its own snapshot matches.
    """
    before = _protocol_abc_snapshots()
    yield
    if before is None:
        return
    after = _protocol_abc_snapshots()
    if after is None:
        return
    changed = []
    for name, before_groups in before.items():
        after_groups = after.get(name)
        if after_groups is None:
            changed.append(f"{name}: protocol gone")
            continue
        for label, before_group, after_group in zip(
            ("registry", "cache", "negative cache"), before_groups, after_groups
        ):
            added = sorted(cls.__name__ for cls in after_group - before_group)
            removed = sorted(cls.__name__ for cls in before_group - after_group)
            if added or removed:
                changed.append(f"{name} {label}: added={added} removed={removed}")
    assert not changed, f"{request.node.nodeid} changed protocol ABC caches: " + "; ".join(changed)


def _nonempty_protocol_cache_entries(
    snapshots: dict[str, tuple[frozenset[type], ...]],
) -> list[str]:
    """Non-empty cache groups, as ``<protocol> <group>: [<classes>]`` lines."""
    entries: list[str] = []
    for name, groups in sorted(snapshots.items()):
        for label, group in zip(("registry", "cache", "negative cache"), groups):
            if group:
                entries.append(f"{name} {label}: {sorted(cls.__name__ for cls in group)}")
    return entries


@pytest.fixture(scope="session", autouse=True)
def _protocol_abc_caches_empty_at_session_bounds():
    """Protocol ABC caches start and end the session empty.

    The per-test check compares snapshots around each test, so a
    check at import time or in a module-scoped fixture leaves no
    single test changed and slips past it. Empty caches at both
    bounds catch those: anything left behind at the end, or already
    present before the first test, fails the session. Under xdist
    this runs once per worker, over that worker's tests.
    """
    before = _protocol_abc_snapshots()
    if before is None:
        yield
        return
    present = _nonempty_protocol_cache_entries(before)
    assert not present, "protocol ABC caches not empty at session start: " + "; ".join(present)
    yield
    after = _protocol_abc_snapshots()
    if after is None:
        return
    present = _nonempty_protocol_cache_entries(after)
    assert not present, "protocol ABC caches not empty at session end: " + "; ".join(present)


@pytest.fixture(autouse=True)
def _hermetic_dns_for_databricks(request, monkeypatch: pytest.MonkeyPatch):
    """Databricks tests must never depend on runner DNS speed.

    The Databricks adapter tests are hermetic: every connection target
    is a loopback fixture, a canned fake, or a stubbed error. A slow or
    failing resolver on a CI runner must not slow them down or change
    their outcome, so resolving a non-loopback name fails instantly. IP
    literals pass through (they involve no lookup), and loopback names
    resolve normally so the 127.0.0.1 fixtures keep working. Tests that
    expect a DNS failure still get one (gaierror / herror), only without
    the wait.
    """
    if "databricks" not in request.node.nodeid:
        return

    real_getaddrinfo = socket.getaddrinfo
    real_gethostbyname = socket.gethostbyname
    real_gethostbyname_ex = socket.gethostbyname_ex
    real_gethostbyaddr = socket.gethostbyaddr
    real_getfqdn = socket.getfqdn

    def _needs_lookup(host: object) -> bool:
        if not isinstance(host, str) or not host:
            return False
        try:
            ipaddress.ip_address(host)
        except ValueError:
            pass
        else:
            return False
        return host not in ("localhost", "localhost.localdomain", "ip6-localhost")

    def _guarded_getaddrinfo(host, port, *args, **kwargs):
        if _needs_lookup(host):
            raise socket.gaierror(socket.EAI_NONAME, "Name or service not known")
        return real_getaddrinfo(host, port, *args, **kwargs)

    def _guarded_gethostbyname(host):
        if _needs_lookup(host):
            raise socket.gaierror(socket.EAI_NONAME, "Name or service not known")
        return real_gethostbyname(host)

    def _guarded_gethostbyname_ex(host):
        if _needs_lookup(host):
            raise socket.gaierror(socket.EAI_NONAME, "Name or service not known")
        return real_gethostbyname_ex(host)

    def _guarded_gethostbyaddr(host):
        if _needs_lookup(host):
            # HOST_NOT_FOUND is 1 in netdb.h; socket exposes no constant for it.
            raise socket.herror(1, "Unknown host")
        return real_gethostbyaddr(host)

    def _guarded_getfqdn(name=""):
        if _needs_lookup(name):
            raise socket.gaierror(socket.EAI_NONAME, "Name or service not known")
        return real_getfqdn(name)

    monkeypatch.setattr(socket, "getaddrinfo", _guarded_getaddrinfo)
    monkeypatch.setattr(socket, "gethostbyname", _guarded_gethostbyname)
    monkeypatch.setattr(socket, "gethostbyname_ex", _guarded_gethostbyname_ex)
    monkeypatch.setattr(socket, "gethostbyaddr", _guarded_gethostbyaddr)
    monkeypatch.setattr(socket, "getfqdn", _guarded_getfqdn)


# The product starts threads in three places: prefetch workers, the
# Snowflake cancel round, and a warehouse session's bounded close.
# Their names catch a thread that has not been scheduled yet, when it
# has no product frame; the stack below catches every other thread
# running product code, a test helper inside an adapter call included.
_PRODUCT_THREAD_NAME = re.compile(r"(?:prefetch-\d+|snowflake-cancel|.+-close)\Z")

# How long teardown waits, in total, for a test's threads to
# finish: first the enumerated product threads are joined, then any
# remaining ident first seen during the test is waited out of the
# frame table. Closing an adapter queues the workers' stop items without
# waiting for them, so a clean test still has workers on their way
# out; they need a scheduling turn, not seconds. The bound only
# decides when a thread that never finishes is named instead of
# hanging the worker.
_PRODUCT_THREAD_JOIN_SECONDS = 10.0


def _product_threads(threads: Iterable[threading.Thread]) -> list[threading.Thread]:
    """The threads in ``threads`` that run product code, by name or stack."""
    frames = sys._current_frames()
    product = _ROOT / "src" / "dataprune"
    found = []
    for thread in threads:
        if _PRODUCT_THREAD_NAME.match(thread.name):
            found.append(thread)
            continue
        frame = frames.get(thread.ident)  # type: ignore[arg-type]
        while frame is not None:
            if Path(frame.f_code.co_filename).is_relative_to(product):
                found.append(thread)
                break
            frame = frame.f_back
    return found


def _thread_stack(thread: threading.Thread) -> str:
    """One thread's stack, or a note when it has no frame."""
    frame = sys._current_frames().get(thread.ident)  # type: ignore[arg-type]
    if frame is None:
        return "    (no Python frame)\n"
    return "".join(traceback.format_stack(frame))


def _ident_stack(ident: int) -> str:
    """One thread ident's stack, or a note when it has no frame."""
    frame = sys._current_frames().get(ident)
    if frame is None:
        return "    (no Python frame)\n"
    return "".join(traceback.format_stack(frame))


@pytest.fixture(autouse=True)
def _threads_do_not_outlive_the_test(_hermetic_environment, monkeypatch, request):
    """No thread the test started runs when the environment is put back.

    Requesting the hermetic environment and ``monkeypatch`` sets this
    fixture up after both, so it tears down before either undo: the
    threads a test started are joined before any environment change
    of theirs is restored. That ordering is a safety rule, not
    tidiness. Changing the process environment while another thread
    reads it is not thread-safe, and a thread on its way out of a
    timed wait can read it without any Python code asking it to (a
    preloaded time library does, from inside its clock hooks), which
    can crash the worker instead of failing a test.

    A thread still alive at the bound fails the test, naming it and
    where it is: the test must close what it opened, release a gate
    its fake holds, or join work the product deliberately abandons,
    such as a bounded close. Threads that were already running when
    the test started are not its to stop.
    """
    before = set(threading.enumerate())
    # Idents with Python frames, for the exit wait below: a thread
    # that finished its target has left the registry above, so the
    # join cannot see it, but its frames are still listed here.
    before_frames = set(sys._current_frames())
    main_ident = threading.main_thread().ident
    yield
    started = [thread for thread in threading.enumerate() if thread not in before]
    threads = _product_threads(started)
    deadline = _real_monotonic() + _PRODUCT_THREAD_JOIN_SECONDS
    for thread in threads:
        thread.join(timeout=max(0.0, deadline - _real_monotonic()))
    alive = [thread for thread in threads if thread.is_alive()]
    assert not alive, (
        f"{request.node.nodeid} left product threads running: "
        + ", ".join(thread.name for thread in alive)
        + "\n"
        + "\n".join(f"  {thread.name}:\n{_thread_stack(thread)}" for thread in alive)
    )
    # A thread that ran its target and left the registry is still an
    # OS thread running the interpreter's exit tail with Python
    # frames, and it waits for the GIL there, which is the same
    # hazard as a live thread: the join above cannot see it, so wait
    # for every ident first seen during the test to lose its frames,
    # whatever code it runs. Once the frames are gone the thread
    # holds the GIL until its thread state is deleted, so it cannot
    # overlap a write.
    while _real_monotonic() < deadline:
        lingering = [
            ident
            for ident in sys._current_frames()
            if ident != main_ident and ident not in before_frames
        ]
        if not lingering:
            break
        _real_sleep(0.005)
    lingering = [
        ident
        for ident in sys._current_frames()
        if ident != main_ident and ident not in before_frames
    ]
    names = {thread.ident: thread.name for thread in threading.enumerate()}
    assert not lingering, (
        f"{request.node.nodeid} left threads with Python frames running: "
        + ", ".join(names.get(ident, f"thread-{ident}") for ident in lingering)
        + "\n"
        + "\n".join(
            f"  {names.get(ident, f'thread-{ident}')}:\n{_ident_stack(ident)}"
            for ident in lingering
        )
    )


@pytest.fixture(scope="session")
def duckdb_adapter():
    adapter = DuckDBAdapter(table_name="synthetic_wide_table", num_columns=500, seed=42)
    # Force init
    adapter.get_all_columns("synthetic_wide_table")
    return adapter


def _pin_clock(monkeypatch: pytest.MonkeyPatch, pinned):
    """Pin the wall clock for the whole test.

    Fresh-vs-reused comparisons assume one calendar day: the synthetic
    adapter anchors fabricated creation dates to the day it runs, and
    ages render against the day they are read, so a UTC midnight
    between the scan and the evidence read makes the reused ages a
    day older than the fresh ones. The pinned instant is the real
    clock read once, so the test behaves like an ordinary run that
    never crosses midnight. Every product module's ``date``/``datetime``
    binding is frozen, bar the one module that only type-checks dates
    and reads no clock, including modules loaded lazily: the built-in
    adapters are primed first, so their modules exist before the walk,
    and a module evicted from ``sys.modules`` and re-imported can leave
    a second copy reachable as an attribute of its parent package, so
    the walk covers those copies too.
    """
    import sys
    import types
    from datetime import date as _real_date
    from datetime import datetime as _real_datetime

    from dataprune.adapters import _ensure_builtins_registered

    # Prime here so the pin does not depend on the autouse registry fixture running first.
    _ensure_builtins_registered()

    class _FrozenMeta(type):
        """isinstance checks against the frozen classes behave like the real ones.

        The fixture replaces each module's ``date``/``datetime`` binding with
        a subclass, so a plain subclass would make ``isinstance`` return
        False for real date values (a parent is not an instance of its
        subclass). Delegate both checks to the real types instead.
        """

        def __instancecheck__(cls, instance):
            return isinstance(instance, cls._real)

        def __subclasscheck__(cls, subclass):
            return issubclass(subclass, cls._real)

    class _FrozenDate(_real_date, metaclass=_FrozenMeta):
        _real = _real_date

        def __new__(cls, *args, **kwargs):
            # Construction yields an exact real date, as it does without
            # the pin: a typed adapter date is checked with
            # ``type(value) is date``, which a subclass instance fails.
            # The inherited ``fromisoformat``/``fromordinal`` family
            # builds through ``__new__``, so they stay exact too; only
            # ``today`` differs from the real class.
            return _real_date(*args, **kwargs)

        @classmethod
        def today(cls):
            return pinned.date()

    class _FrozenDatetime(_real_datetime, metaclass=_FrozenMeta):
        _real = _real_datetime

        @classmethod
        def now(cls, tz=None):
            if tz is None:
                return pinned.replace(tzinfo=None)
            return pinned.astimezone(tz)

    modules: set[types.ModuleType] = set()
    for module in list(sys.modules.values()):
        if module is None:
            continue
        if not getattr(module, "__name__", "").startswith("dataprune"):
            continue
        modules.add(module)
        for value in vars(module).values():
            if isinstance(value, types.ModuleType) and value.__name__.startswith("dataprune"):
                modules.add(value)
    for module in modules:
        # adapter_values reads no clock: its ``date`` is only the exact
        # type a typed adapter date is checked against, so rebinding it
        # would reject every real date a recorded adapter reports.
        if module.__name__ != "dataprune.core.adapter_values" and (
            getattr(module, "date", None) is _real_date
        ):
            monkeypatch.setattr(module, "date", _FrozenDate)
        if getattr(module, "datetime", None) is _real_datetime:
            monkeypatch.setattr(module, "datetime", _FrozenDatetime)
    return pinned


@pytest.fixture
def frozen_clock(monkeypatch: pytest.MonkeyPatch):
    """Pin the wall clock at the real instant read once."""
    from datetime import datetime as _real_datetime

    return _pin_clock(monkeypatch, _real_datetime.now(UTC))


@pytest.fixture
def fixed_clock(monkeypatch: pytest.MonkeyPatch):
    """Pin the wall clock at one constant instant."""
    from datetime import datetime as _real_datetime

    return _pin_clock(monkeypatch, _real_datetime(2098, 6, 1, 12, 0, tzinfo=UTC))


@pytest.fixture
def small_adapter():
    """Small deterministic adapter for unit tests."""
    adapter = DuckDBAdapter(table_name="test_table", num_columns=50, seed=123)
    adapter.get_all_columns("test_table")
    return adapter


@pytest.fixture
def sample_columns():
    """Hand-crafted minimal fixture for guard unit tests."""
    from datetime import date, timedelta

    today = date.today()
    return [
        ColumnMetadata(
            name="unused_old_col",
            table="test_table",
            query_count=0,
            created_date=(today - timedelta(days=200)).isoformat(),
            data_type="VARCHAR",
            owner="data-platform",
        ),
        ColumnMetadata(
            name="used_recent_col",
            table="test_table",
            query_count=100,
            created_date=(today - timedelta(days=5)).isoformat(),
            data_type="BIGINT",
            owner="growth",
        ),
        ColumnMetadata(
            name="low_usage_old",
            table="test_table",
            query_count=1,
            created_date=(today - timedelta(days=150)).isoformat(),
            data_type="DOUBLE",
            owner="ml-infra",
        ),
        ColumnMetadata(
            name="user_id",  # protected
            table="test_table",
            query_count=0,
            created_date=(today - timedelta(days=300)).isoformat(),
            data_type="VARCHAR",
            owner="payments",
        ),
        ColumnMetadata(
            name="legacy_unused",
            table="test_table",
            query_count=0,
            created_date=(today - timedelta(days=400)).isoformat(),
            data_type="VARCHAR",
            owner="search",
        ),
    ]


@pytest.fixture
def default_config():
    return DataPruneConfig(
        table="synthetic_wide_table",
        adapter={"type": "duckdb"},
    )


@pytest.fixture
def cli_runner():
    """StrictCliRunner with stderr captured separately, on click 8.1 and 8.2+.

    The strict runner fails the test when the command raises an
    unhandled exception, instead of leaving it in result.exception
    for the test to overlook. A test that expects the command to
    raise passes expect_exception to invoke.

    On click 8.1, the default runner mixes stderr
    into .output and .stderr raises. Newer click removed the opt-out flag,
    so pass it only where declared.

    Assert on .stdout/.stderr, never .output: on 8.1 .output is stdout only
    while on 8.2+ it is stdout plus stderr. Caveat: 8.1 reads the separated
    stderr stream without flushing, so unflushed writes that bypass
    click.echo(err=True) never appear in .stderr there (they do on 8.2+).
    """
    if "mix_stderr" in inspect.signature(StrictCliRunner).parameters:
        return StrictCliRunner(mix_stderr=False)
    return StrictCliRunner()
